# Inference engine design

> **Status:** M0 is implemented: GGUF loading (`F32`, `F16`, `BF16`) and a
> reference Qwen3 dense forward pass on the CPU. M0.5 adds the `gguf-dump`
> inspection tool. M1 is done: `Q8_0` and `Q4_0` load and run through
> scalar reference kernels, `gguf-dump blocks` shows their scales and stored
> integers, and the `tokenizer` module loads `tokenizer.json`. `sampler`
> (greedy, temperature, top-p) and `engine` (single-sequence generate loop
> with streaming text) generate text, and the `generate` tool runs them on a
> GGUF file. The first fast CPU path is in: AVX2 dot products,
> chosen at run time, with matvec rows and attention heads spread across
> cores by rayon. Quantised logits match llama.cpp within its own
> build-to-build spread (see [Reference checks](#reference-checks)).
> M2 is done: the `moe` module runs a router and its experts in place of the
> feed-forward block, `models::qwen3moe` is the architecture that uses it, and
> Qwen3-30B-A3B generates text on the CPU from a `Q4_0` file. `trace` records
> where a run sent its tokens, which M4's expert cache reads to start warm.
> The MoE path has no reference-logits fixture yet, so it is pinned against the
> dense path instead (see [Reference checks](#reference-checks)).
> M3 is under way behind the optional `cuda` feature: device and NVRTC plumbing,
> and three kernels that match the CPU — the LM head, QK norm with RoPE, and
> decode attention with the KV cache resident in VRAM — plus the benchmark and
> the measurement method that say which of them pays
> ([inference-profiling.md](inference-profiling.md),
> [#88](https://github.com/xinlifoobar/nerva/issues/88)).
> M4 and M5 are still design.

This document describes the first version of the `inference` crate: a minimal
engine that serves a Mixture-of-Experts (MoE) model on one local machine, using
the GPU, system RAM and SSD together. It covers the design goals, the reasoning
behind weight placement, the module layout and the milestones.

Hardware specs and performance numbers for specific machines are out of scope
for this document.

## Goals and non-goals

Goals for the first version:

- Serve one request at a time (batch size 1), with streaming token output.
- Run a ~30B-parameter MoE model on a consumer machine (a GPU with a few GB of
  VRAM, 32 GB of RAM, an NVMe SSD) at interactive speed.
- Match a reference implementation numerically.
- Keep the CPU path first-class. It is not a fallback.

Non-goals for the first version:

- Continuous batching, paged attention, speculative decoding.
- Multi-GPU or distributed inference.
- Training or fine-tuning.
- Supporting many model architectures at once. We add architectures one at a
  time, each with a reason: Qwen3 first, then LFM3. How the crate is organised
  for that is in [model-support.md](model-support.md).

## Background: why MoE changes the problem

In an MoE model, each transformer layer replaces the single feed-forward network
(FFN) with many smaller FFNs called experts, plus a router that picks the top-k
experts for each token. Most parameters live in the experts, but each token only
uses a few of them.

Target model: **Qwen3-30B-A3B** (figures from the model config, rounded).

| Property | Value |
|---|---|
| Total parameters | ~30.5B |
| Active parameters per token | ~3.3B |
| Layers | 48 |
| Experts per layer / active per token | 128 / 8 |
| Parameters per expert | ~4.7M (≈2.4 MB at 4-bit) |
| Non-expert parameters (attention, router, embeddings, LM head) | ~1.5B |
| Expert weights at 4-bit | ~15 GB |
| Expert weights read per decoded token | 48 × 8 = 384 experts ≈ 0.9 GB |
| KV cache per token (bf16) | ~96 KB |

At batch size 1, decoding is limited by how fast weights can be read, not by
compute. So the main design question is **where each weight lives and where it
is computed**, not how to do more FLOPs.

## Placement: move compute to the data

On consumer machines the memory paths are ordered roughly like this:

| Path | Typical bandwidth |
|---|---|
| GPU reading its own VRAM | hundreds of GB/s |
| CPU reading system RAM | tens of GB/s |
| Copying from RAM to the GPU over PCIe | ~10–25 GB/s |
| Reading from an NVMe SSD | a few GB/s |

Three rules follow from this:

1. **Experts that are not on the GPU are computed on the CPU.** The CPU reads
   RAM faster than PCIe can copy it to the GPU, so copying an expert to the GPU
   for a single token costs more than computing it where it is. The input to an
   expert is one hidden-state vector (a few KB), so sending the activation to
   the CPU is cheap.
2. **The SSD is a cold tier.** It is used for loading the model, and only for
   models that do not fit in RAM. It must not be on the per-token path for the
   target model.
3. **Prefill and decode are different.** Prefill processes many tokens at once
   and touches almost every expert in each layer. There, streaming a whole
   layer's experts to the GPU and running them as a batch can pay off, because
   the transfer is shared across many tokens. This is an optimisation for later,
   not part of the MVP.

### Tiers

```text
GPU    attention, router, LM head, KV cache, hot-expert cache (later)
 ▲
RAM    all expert weights (memory-mapped); missed experts run on the CPU
 ▲
SSD    model file; read on load, or when the model exceeds RAM
```

### VRAM use

VRAM is filled in this order, and whatever is left over becomes the hot-expert
cache:

1. Attention and router weights.
2. LM head.
3. KV cache, sized for the configured context length.
4. CUDA context and scratch space.
5. Hot-expert cache.

On a GPU with a few GB of VRAM, the expert cache can only hold a small fraction
of all experts, so it must hold the right ones. See
[Hot-expert cache](#hot-expert-cache).

### Per-token decode flow (target design)

1. Embedding lookup (CPU, it is just a row copy).
2. For each layer:
   1. Attention on the GPU, KV cache in VRAM.
   2. Router on the GPU, producing the top-8 expert IDs and gate weights.
   3. Split the expert IDs into GPU-cached and CPU sets. Run both sets in parallel.
   4. Combine the expert outputs with the gate weights.
3. LM head on the GPU, then sampling.

A later optimisation is to run the next layer's router on the current hidden
state to predict which experts are needed next, and prefetch them.

### Hot-expert cache

The GPU keeps copies of frequently used experts so that they run on the GPU
instead of the CPU. The copy in RAM is always the source of truth. Weights are
read-only, so evicting a cached expert just drops it: there is nothing to write
back and no coherence problem.

**Promotion never blocks a token.** A missed expert is computed on the CPU as
usual. Copying it to the GPU happens in the background and only helps later
tokens.

**Admission is by frequency, not recency.** Each token visits 48 × 8 = 384
experts, and the cache holds only a small fraction of all experts. Caching every
miss (LRU) would copy most of those experts every token, saturate PCIe and evict
the experts that are actually hot. Instead:

- Each `(layer, expert)` pair has a decaying score: +1 on every use, multiplied
  by a decay factor (for example 0.99) at the end of every token.
- At the end of each token, the highest-scoring missed experts are candidates.
  A candidate replaces the lowest-scoring cached expert only if its score is
  higher by a margin, so that two experts with similar scores do not keep
  swapping.
- At most K experts are promoted per token (configurable). This bounds PCIe
  traffic, and also the RAM bandwidth that the copies take away from CPU expert
  compute.
- At startup the cache is filled from recorded routing statistics, so it does
  not start cold. `RouteTrace` (M2) writes them: `generate --route-counts FILE`
  saves each `(layer, expert)` use count as JSON, and `--route-trace FILE`
  every token's choice as JSON Lines, for looking at how routing moves over a
  sequence. Either option also prints one line saying how much of the model the
  run touched and where it concentrated.

**Copy path.**

```text
memory-mapped GGUF (pageable RAM)
   │  CPU copy: the expert's slices of the gate, up and down tensors
   ▼
pinned staging ring (a few slots)
   │  cudaMemcpyAsync on a dedicated copy stream, then record an event
   ▼
VRAM slot pool (one allocation, split into equal-size slots)
```

- All experts in a model have the same quantised size, so VRAM is allocated
  once at startup and split into fixed-size slots.
- Copies go through pinned staging memory, because asynchronous copies from
  pageable memory are not truly asynchronous, and pinning a large file mapping
  is not reliable on all platforms.
- Staging is where the layout changes. GGUF stores an expert's gate, up and
  down weights in three separate tensors; a slot holds them as one contiguous
  block. Staging can also repack `Q4_0` blocks into a GPU-friendly layout
  (scales and 4-bit values stored separately).
- The GPU expert kernel takes an array of slot pointers, so cached experts do
  not need to be next to each other in VRAM.

**Slot states.**

```text
Free ──start copy──► Loading ──copy event done──► Ready
 ▲                                                  │
 └──── no kernel uses it any more ◄── Evicting ◄────┘ chosen as victim
```

- Only `Ready` slots count as hits. An expert that is still `Loading` is treated
  as a miss and computed on the CPU. Nothing waits for a copy.
- A kernel already queued on the compute stream may still read a slot that has
  been chosen for eviction. So the slot is first marked `Evicting` (no new
  kernel uses it), and the copy stream waits on an end-of-token event from the
  compute stream before overwriting it. This avoids per-slot reference counts,
  at the cost of reusing a slot one token later.

## Weight format

The first version reads **GGUF only**. We do not define our own format, and we
do not load Hugging Face safetensors.

Why GGUF:

- It is the standard format for local inference. llama.cpp, Ollama, LM Studio
  and other local runtimes use it, and quantised builds of our target models
  are already published in it.
- The target MoE model needs quantisation to fit in RAM. safetensors releases
  are usually full precision, and quantised safetensors come in many competing
  schemes. GGUF carries its quantisation in one well-defined format.
- It is designed to be memory-mapped and has a tensor index in its header.

What we support:

- Tensor types `F16`, `BF16`, `Q8_0` and `Q4_0`. Loading a file that uses any
  other type is an error. `Q4_0` and `Q8_0` are simple block formats (one scale
  per 32 weights), so their kernels are small. K-quants (`Q4_K` and others) give
  better quality and can be added later.
- Model files are produced with llama.cpp's tools: `convert_hf_to_gguf.py` for a
  lossless `BF16` file, and `llama-quantize --pure` for a file that uses one
  quantisation type throughout. We do not write a converter.

How we check correctness:

- `BF16` GGUF output is compared with `transformers` running the original
  Hugging Face weights. The conversion is lossless, so logits should match
  within floating-point tolerance.
- Quantised output is compared with llama.cpp running the same GGUF file.

The tokenizer is the exception. GGUF files embed tokenizer data, but rebuilding
a tokenizer from it is error-prone for large vocabularies. The first version
loads the model's original `tokenizer.json` instead. Reading the tokenizer from
GGUF metadata is later work, tested against `tokenizer.json`.

GGUF stores each layer's experts as three 3D tensors (gate, up, down), so
reading one expert means three reads instead of one. This does not matter while
experts live in RAM. If it turns out to matter for the SSD tier (M5), we can
generate a re-laid-out cache file from the GGUF file. That file would be a
derived cache, not a new model format.

### Reference checks

`scripts/inference/reference_logits.py` builds a GGUF file with llama.cpp's
converter and writes `transformers` float32 logits next to it. Setup and the
pinned llama.cpp commit are in
[CONTRIBUTING.md](../CONTRIBUTING.md#python-scripts).

- `tiny` mode creates a 2-layer random Qwen3 model and a 4-layer random
  LFM3 model (one layer of each kind, plus a second convolution) under
  `crates/inference/tests/fixtures`, which `tests/qwen3_tiny.rs` and
  `tests/lfm3_tiny.rs` check in CI. The tiny models have no tokenizer, so the script switches off the converter's
  vocabulary step; tensors and hyperparameters use the real conversion path.
  It also writes `Q8_0` and `Q4_0` copies, quantised with llama.cpp's gguf-py
  like `llama-quantize --pure`, with `transformers` logits for the dequantised
  weights. Quantised matmuls quantise their input vector to `Q8_0` and take
  integer dot products per block, as llama.cpp's CPU backend does, so these
  checks use a looser tolerance than `BF16`.
- `model` mode does the same for a downloaded model, for example
  `hf download Qwen/Qwen3-0.6B`. It also copies the model's `tokenizer.json`,
  and a test checks that the `tokenizer` module encodes the prompt to the same
  ids as `transformers`. Point `NERVA_QWEN3_DIR` at the output directory and
  run `cargo test -p inference --release -- --ignored`.
- **The MoE path has no fixture yet.** The script cannot build one: it
  quantises only two-dimensional tensors, and its name map cannot turn
  `transformers`' per-expert parameters into GGUF's fused `ffn_*_exps`
  tensors. Until it can, `tests/qwen3moe_dense_equivalence.rs` pins the MoE
  path against the dense one instead, which needs no fixture: with a router of
  zeros every expert ties, so top-k falls back to expert order, and a model
  whose chosen experts hold the dense feed-forward's weights must match the
  dense model **bit for bit**. That covers the router, the top-k tie-break,
  the weight normalisation and the combination, but not the quantised expert
  kernels, which only a fixture or a real model exercises.

The quantised `transformers` references keep activations in float, so they
differ from the engine by design: on Qwen3-0.6B by about 0.6, and by up to 5.0
at position 0, where a few huge activations make Q8_0 blocks lose the rest of
their values. The tests therefore also check each quantised file against
llama.cpp, which quantises activations the same way. The script builds
`scripts/inference/llama_logits`, a small program that runs llama.cpp's CPU
backend on the file and writes `<stem>.llama.bin` next to the `.ref.bin`:

- It uses llama.cpp's portable C kernels (no SIMD, no weight repacking), so
  the references don't depend on the machine that made them, with an F32 K/V
  cache and no flash attention, as in the engine. Thread count does not change
  its output.
- On the tiny model the engine matches it to 2.4e-7, apart from one logit at
  8.0e-3 where a Q8_0 activation rounds the other way. The tolerance is 0.03.
- On real models the order of float additions matters: llama.cpp's C and AVX2
  builds differ by up to 0.55 (Qwen3-0.6B) and 1.17 (Qwen3-4B), and the
  engine is within 0.69 and 0.80 of the C build. The tolerance is 1.5, at
  every position, and the best token must agree wherever the reference's lead
  is larger than that.

Qwen3-30B-A3B has no such comparison yet, so the MoE path's evidence on a real
model is that it generates sense. Converted with llama.cpp's
`convert_hf_to_gguf.py` and quantised with `llama-quantize --pure Q4_0` (17.2
GB, every tensor `Q4_0` but the norms and the router, which llama.cpp leaves
`F32`), `The capital of France is` continues `Paris. The capital of the United
Kingdom is London. ...`, and the routing counts hold together: 48 layers by 8
experts a token, no slot outside the top-8 ever touched. The counts are also
why M4 is worth building — 28 forward passes reached only 2214 of the 6144
`(layer, expert)` slots, and about eight experts carry half of any one layer's
traffic.

## Module layout

All modules live in the `inference` crate. We do not add a backend trait until a
second backend (CUDA) exists and we can see what it actually needs. Model
formats are different: `ModelSource` keeps the forward pass independent of GGUF,
and a test builds a model from an in-memory source to keep it that way.

| Module | Responsibility |
|---|---|
| `weights` | Format-independent `TensorType`, `Tensor` and the `ModelSource` trait (metadata and tensors by name). Each file format implements it; models only see this |
| `gguf` | GGUF parsing: metadata and tensor index in file order, every ggml type. `GgufFile` memory-maps the file and implements `ModelSource` with zero-copy tensors. Each index entry holds its `Tensor`, built at parse time for the types the engine can compute; `tensor` lends it or reports the unsupported type |
| `models` | The `Model` trait (`Arc<dyn Model>`), `ModelInfo`, `Scratch`, and `load`/`load_file`, which pick the architecture from `general.architecture` (`load_traced`/`load_traced_file` pick it too and attach a `RouteTrace`, which needs the concrete architecture that `Arc<dyn Model>` has erased). An architecture implements `step` and `new_scratch`; `Model::forward` is provided and drives them, so rejecting out-of-range tokens, reserving cache room and stepping one token at a time on a rayon worker are written once. See [model-support.md](model-support.md) |
| `models::meta` | `Meta`: a model's metadata under its architecture's key prefix, with the checks every architecture repeats (non-zero sizes, an even head size equal for keys and values, head counts that group, vocabulary size from `token_embd.weight`) |
| `models::qwen3` | `Qwen3Config` (hyperparameters, read from any `ModelSource`) and `Qwen3`, the Qwen3 dense forward pass |
| `models::qwen3moe` | `Qwen3MoeConfig` and `Qwen3Moe`: Qwen3's layers with `moe::MoeFfn` in place of the dense feed-forward, and an optional `RouteTrace` |
| `models::lfm3` | `Lfm3Config` and `Lfm3`, the LFM3 forward pass: short-convolution, full-attention and sliding-window layers, each layer's mixer an enum |
| `load` | A weight by name and shape: `blk` names, `matrix`, `vector`, `floats`, and `lm_head` with its tied-head fallback. Runs while a model is built, where `layers` runs per token |
| `layers` | Blocks architectures share: the `Attn` block the Qwen3 models run (`qk_norm_rope`, then `attend`, which writes the position and attends over the cached range, then the output projection), the `Ffn` SwiGLU block, short convolution, per-head output gate, embedding lookup. A block reads a normed input and writes an output, leaving the residual stream to the model |
| `tokenizer` | Wrap the `tokenizers` crate, loading the model's `tokenizer.json` |
| `chat` | API-independent chat types: `Message`, `Role`, `GenerateRequest`, `GenerateResponse`, `StopReason`, `Usage`. The IR of [inference-server.md](inference-server.md#ir); its JSON form and the endpoint `harness-core` calls are in `inference-server` |
| `chat_template` | `ChatTemplate`: render a conversation into a prompt with the model's Jinja template (`tokenizer.chat_template`). See [inference-server.md](inference-server.md#chat-template) |
| `tool_call` | `ToolCallFormat`: which format a template teaches its model for tool calls (`JsonInTags` or `XmlFunction`), and parsing the calls a reply ends with. See [tool-use.md](tool-use.md#parsing-tool-calls) |
| `ops::cpu` | matmul (including quantised), RMSNorm, RoPE (with optional per-pair frequency factors), softmax, SiLU, sigmoid. Scalar reference kernels, plus SIMD dot products in `ops::cpu::simd` that are tested against them |
| `ops::cuda` | `Cuda`: the device, its context and stream, device information, and compiling a kernel source to a callable function with NVRTC for the device's own compute capability. Kernel sources are `.cu` files under `ops/cuda/kernels/`, embedded with `include_str!`, with `kernels/common.cu` prepended to each by `Cuda::kernel`; see [inference-kernels.md](inference-kernels.md) for how this module is meant to grow. One submodule per block that has moved to the GPU. Behind the `cuda` feature, which is off by default |
| `ops::cuda::qk_norm_rope` | `QkNormRope`: per-head RMS norm then NeoX RoPE, one block per head and one rotated pair per thread. Correct, and measured slower than the CPU: the op does too little per byte to pay for a round trip of its own |
| `ops::cuda::attention` | `Attention`: decode-time attention, one block per query head. Two phases with different decompositions — over positions, then over output elements. Measured slower than eleven CPU threads at every context length, because the arm uploads the whole KV cache per call and because 13% occupancy is what batch-1 decode attention gives |
| `ops::placement` | `Device`, the one handle the loaders take, and `Placement<C>`, where one operator runs. A weight the device's kernels cannot read leaves that operator on the host instead of failing the load |
| `ops::cuda::matvec` | `Matvec`: a `Q4_0` matrix in device memory with its kernel. Nothing in it is specific to the LM head, which is just its only caller so far. The weight is uploaded and the kernel compiled when the model loads; per token it quantises the activation to `Q8_0`, copies it over, launches one block per output row and reads the logits back |
| `cache` | `Cache`: per-layer state for one sequence, allocated from each model's `LayerCacheSpec`s (`Full`, `Sliding`, `Conv`). Contiguous KV buffers, no paging |
| `moe` | Router, top-k selection and the experts a token runs. Expert placement and caching join it from M4 |
| `trace` | `RouteTrace`: how often each expert was used, and optionally every token's choice. Observation, so it is apart from `moe`; the counts warm M4's expert cache |
| `sampler` | Greedy first, then temperature and top-p |
| `engine` | Single-sequence generate loop with streaming output |

## Dependencies

Following the project's rule of few dependencies:

| Crate | Why |
|---|---|
| `memmap2` | Memory-mapped weight files |
| `half` | bf16 and f16 types |
| `tokenizers` | BPE tokenizer. Writing our own is possible later but not needed now |
| `rayon` | Work-stealing thread pool for matvec rows and attention heads. No Rust crate has fast GGUF block-quantised kernels (only ggml in C, or all of candle), so the kernels themselves are ours |
| `minijinja`, `minijinja-contrib` | Models' Jinja chat templates; `contrib` adds the Python string methods Hugging Face templates call |
| `cudarc` | CUDA driver and NVRTC bindings. Optional, behind `cuda`, with no cuBLAS until a dense bf16 GEMM needs it. Only the kernel launch is `unsafe` in its safe API, so the crate keeps one scoped `#[allow(unsafe_code)]` instead of many |

The GGUF header is a simple binary layout, so we parse it ourselves instead of
adding a crate.

## Platform notes

Windows is a first-class target, alongside Linux.

- **Native Windows, not WSL2.** WSL2 gets only part of the host RAM by default,
  which can be too little to hold the expert weights. Reading files on the
  Windows drive from WSL2 is also slow.
- **CUDA is an optional feature.** `cudarc` uses dynamic loading, so the crate
  builds and tests on CI machines without a GPU or the CUDA toolkit.
- **Kernels compile at runtime with NVRTC.** This avoids running `nvcc` from
  `build.rs`, which is a common source of Windows build problems. Dense bf16
  GEMM will use cuBLAS. `Cuda::function` asks the device for its compute
  capability and compiles for that: NVRTC's own default is `compute_52`, under
  which `__dp4a` and the bf16 intrinsics do not compile at all.
- **A GPU block is attached after the model is built, not during.**
  `Model::from_source` takes no device. Instead each architecture has a
  `with_device` builder that the registry calls, the same shape as
  `with_route_trace`, and the shared `layers::Head` holds the one
  implementation so the architectures do not repeat it. The weights are
  already memory-mapped by then, so uploading from there costs nothing extra.
- **Placement is per operator, and a refusal is a fallback.** An operator holds
  a `Placement<C>` rather than one `Option` per backend, so it cannot be in two
  places at once and a new backend makes the compiler name every site that has
  to handle it. A weight whose type a device's kernel cannot read leaves that
  one operator on the host; before this, a single `Q8_0` block failed the whole
  load with `--device cuda`.
- **`Model::step` returns `Result`.** A CPU matvec cannot fail; a device one
  can. The consequence is in `forward`: a failure part-way through a sequence
  leaves the tokens before it in the cache, because a step changes cache and
  mixer state in place, so the caller has to drop the sequence rather than
  retry it.
- **How to measure any of this is its own document.**
  [inference-profiling.md](inference-profiling.md) holds the method: why a host clock
  cannot time a kernel launch, the CUDA-event recipe that attributes a decode step to
  upload / kernel / readback / synchronise, how to size a measurement, and the roofline
  that says when a kernel is finished. Read it before quoting a performance number.
- **The LM head on the GPU is not yet faster, and was not expected to be by
  much.** Measured on an RTX 4050 Laptop against the AVX2 + 11-thread CPU path,
  alternating runs on a warm page cache, Qwen3-30B-A3B `Q4_0`, 96 tokens:
  decode 9.15 / 9.18 / 9.38 tokens/s on the CPU against 9.04 / 8.32 / 9.20 on
  the GPU, and prefill a wash at 4.8-5.7 either way. The head is about a tenth
  of what a decode step reads, so a tenth was the ceiling, and the per-token
  cost of copying the activation over, synchronising and reading 150k logits
  back spends it. The point of this step is a correct kernel and the plumbing
  under it, not the number; the speedup has to come from M3.3 onward, when the
  hidden state stays on the device between blocks instead of crossing PCIe
  twice per token. Measure cold and warm runs separately: the first read of a
  17 GB file through `mmap` costs more than everything here put together, and
  comparing a cold run against a warm one shows a speedup that is not real.
- **GPU logits are not bit-identical to CPU logits.** One CUDA block computes
  one output row, its threads splitting that row's blocks and folding the
  partial sums pairwise, so the additions happen in a different order than the
  CPU's left-to-right loop; NVRTC also contracts the two scalings into an FMA.
  Both paths quantise the activation identically, so the difference is
  rounding alone: under `1e-5` relative on a 2048-long row.
- **Rust kernels were measured and not taken.** Writing the kernels in Rust
  with NVIDIA's `cuda-oxide` codegen backend was the preferred outcome: they
  would share types and tests with `ops::cpu` instead of living as CUDA C
  strings. A spike built the same quantised matvec (`Q4_0 x Q8_0`, 4096 rows
  of 2048) three ways on an RTX 4050 — `cudarc` + NVRTC CUDA C, `cudarc` +
  `cuda-oxide` PTX, and NVIDIA's own `cuda-core` host with a `cuda-oxide`
  kernel. Kernel time (0.091 to 0.097 ms) and accuracy (6.104e-5 against the
  scalar CPU reference, bit-exact single-threaded with FMA contraction off)
  were the same in all three, so the choice came down to cost, and the
  benefit did not materialise: `cuda-oxide`'s safe kernel API indexes one
  output element per *thread*, while a quantised matvec reduces across a
  thread block and writes one element per *block*, which `#[launch_contract]`
  rejects outright. Without the contract, every shared-memory access is
  `unsafe` again — three `unsafe` blocks in the Rust kernel against one, at
  the launch, in the `cudarc` host. Against that stood a CUDA 13 toolkit, an
  LLVM install, vcpkg and libffi, a GPU-less build that no longer works, and
  a rustc-plugin codegen backend that would pin the whole workspace's
  toolchain to whatever `cuda-oxide` supports. It is also self-described as
  an early-stage v0.1.0 alpha. Worth revisiting once it is past alpha and
  either the contracted API can express a per-block reduction, or the engine
  has kernels that fit one output per thread (element-wise, RMSNorm, the
  sampler).
- **CPU kernels use `std::arch`.** The main hot path is a 4-bit dot product.
  Today it has an AVX2+FMA+F16C version, picked at run time, with a scalar
  fallback. AVX-512 and AVX-VNNI are later work. On CPUs with performance and
  efficiency cores, compute threads should run on performance cores. Kernels
  run on whichever rayon pool the caller sets up, and `generate` and
  `nerva-server` default to half the logical CPUs (`--threads` overrides it): on a 22-thread Core Ultra,
  decode was fastest with 8 to 12 threads and about 25% slower with all 22.
  Pinning threads to performance cores is later work.
- **SSD tier (M5).** Windows has no `io_uring`. Use unbuffered positioned reads
  (`FILE_FLAG_NO_BUFFERING`) on a thread pool, or the Windows 11 I/O ring API.
  Until then the OS page cache is the RAM tier, and `PrefetchVirtualMemory`
  (Windows) or `madvise` (Linux) can warm it.

## Milestones

Each milestone lands as a series of small PRs. We start with a dense model,
because a Qwen3 dense model and Qwen3 MoE share everything except the FFN block.

| Milestone | Scope | Done when |
|---|---|---|
| **M0: correctness** ✅ | GGUF loading, Qwen3-0.6B as `BF16` GGUF, CPU only | Logits match `transformers` within tolerance. CI runs the same check on a randomly initialised 2-layer model |
| **M0.5: GGUF inspection** ✅ | `gguf` header parser and the `gguf-dump` tool: metadata, tensor table, hex dump of any tensor | `gguf-dump` reads real GGUF files and matches llama.cpp's view of them |
| **M1: dense MVP** ✅ | `Q4_0`/`Q8_0` kernels, fast CPU path | Qwen3-4B generates text on the CPU; quantised output matches llama.cpp within tolerance |
| **M2: MoE on CPU** ✅ | Replace the FFN with router + experts; record routing traces | Qwen3-30B-A3B generates text on the CPU; routing traces are saved for analysis |
| **M3: CUDA** ([#88](https://github.com/xinlifoobar/nerva/issues/88)) | Attention, LM head and KV cache on the GPU; experts stay on the CPU. **Done for Qwen3 dense**: `Qwen3::step` runs all 36 layers and the head there, 652 launches a token over activations that never leave VRAM, with **one** `synchronize()` per token. There is **one** description of that forward pass, not one per backend: every operator in `layers.rs` carries its own `Placement` and takes `ops::buffer::Buffer`s, so the step body names no device. Measured on Qwen3-4B `Q4_0`: decode **11.93 → 22.52 tok/s** (1.9×) at a short prompt and **5.20 → 12.41 tok/s** (2.4×) at 2801, prefill **8.72 → 49.23 tok/s** (5.6×), same text either way; `Model::step` alone is **20.5 ms/token** against a 14.0 ms memory roof — 1.46× off it, and fully accounted for: the 253 matvecs sum to 14.07 ms (the roof) and the other 399 launches to 5.3 ms, which is a measured ~12.5 µs per-launch floor rather than arithmetic. The ~24 ms between that and the 44.4 ms end-to-end figure is **outside** the model, in the engine's sampling over a 151936-entry vocabulary, which the host path pays too. The decisive finding was that the cost was the per-call `synchronize()`, not the PCIe copies: the same four kernels chained with one drain instead of four measured 86.5 µs against 327.7 µs. Placement is all or nothing per step: one weight with no kernel sends the layers back to the host and leaves the head placed, which is what every version before the resident path did. `nerva-server --device cuda` serves from the same path |
| **M4: hot-expert cache** ([#89](https://github.com/xinlifoobar/nerva/issues/89)) | Frequency-based admission, background promotion, warm start from M2 routing statistics | Measured speedup over M3 |
| **M5: SSD tier** ([#90](https://github.com/xinlifoobar/nerva/issues/90)) | Explicit SSD reads, prefetching, models larger than RAM | A model that does not fit in RAM runs |
