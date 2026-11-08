# Inference engine design

> **Status: draft for review.** Nothing described here is implemented yet.

This document describes the first version of the `inference` crate: a minimal
engine that serves a Mixture-of-Experts (MoE) model on one local machine, using
the GPU, system RAM and SSD together. It covers the design goals, the reasoning
behind weight placement, the module layout and the milestones.

## Goals and non-goals

Goals for the first version:

- Serve one request at a time (batch size 1), with streaming token output.
- Run a ~30B-parameter MoE model on a laptop-class machine at interactive speed.
- Match a reference implementation (Hugging Face `transformers`) numerically.
- Keep the CPU path first-class. It is not a fallback.

Non-goals for the first version:

- Continuous batching, paged attention, speculative decoding.
- Multi-GPU or distributed inference.
- Training or fine-tuning.
- Supporting many model architectures. We support the Qwen3 family only and add
  others when there is a reason to.

## Reference hardware

The design targets the maintainer's machine. Numbers in this document are
approximate and should be replaced with measurements once the engine runs.

| Component | Spec | Approx. bandwidth |
|---|---|---|
| GPU | NVIDIA RTX 4050 Laptop, 6 GB VRAM | ~190 GB/s (VRAM) |
| GPU link | PCIe 4.0 x8 (typical for this GPU) | ~13 GB/s |
| RAM | 32 GB DDR5, dual channel | ~40–60 GB/s effective |
| SSD | 1 TB NVMe | ~5–7 GB/s |
| OS | Windows (native, not WSL2) | |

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
| KV cache per token (bf16) | ~96 KB (8k context ≈ 0.8 GB) |

At batch size 1, decoding is limited by how fast weights can be read, not by
compute. So the main design question is **where each weight lives and where it
is computed**, not how to do more FLOPs.

## Placement: move compute to the data

Time to read the ~0.9 GB of expert weights for one token, by location:

| Expert weights live in | Path | Approx. time per token |
|---|---|---|
| VRAM | GPU reads directly | ~5 ms |
| RAM, computed on CPU | CPU reads directly | ~15–20 ms |
| RAM, copied to GPU each token | over PCIe | ~70 ms |
| SSD | NVMe reads | ~150+ ms |

Three rules follow from this:

1. **Experts that are not on the GPU are computed on the CPU.** Copying an expert
   to the GPU for a single token costs more than computing it where it is. The
   input to an expert is one hidden-state vector (a few KB), so sending the
   activation to the CPU is cheap.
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
GPU (6 GB)   attention, router, LM head, KV cache, hot-expert cache (later)
   ▲
RAM (32 GB)  all expert weights (memory-mapped); missed experts run on the CPU
   ▲
SSD (1 TB)   packed weight file; read on load, or when the model exceeds RAM
```

### VRAM budget (target model)

| Use | Size |
|---|---|
| Attention and router weights (8-bit) | ~1.0 GB |
| LM head (8-bit) | ~0.3 GB |
| KV cache (bf16, 8k context) | ~0.8 GB |
| CUDA context and scratch space | ~0.5 GB |
| **Hot-expert cache (optional)** | **~3 GB ≈ 1,200 experts ≈ 6% of all experts** |

Whether a 6% expert cache helps depends on how skewed expert usage is. We do not
guess. The engine records routing decisions (see M2), and we decide on the cache
from that data.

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

## Weight format

We convert models into our own packed format with a converter tool, instead of
loading safetensors or GGUF directly at runtime.

- One file per model, memory-mapped with `memmap2`.
- A header with a name index: tensor name → offset, shape, dtype, quantisation.
- Every tensor starts on a 4 KB boundary. Each expert's weights (gate, up, down)
  are stored as one contiguous block, so loading an expert is one read.
- Quantisation: simple group-wise 4-bit for expert and dense FFN weights, 8-bit
  for attention and the LM head. We do not use GGUF K-quants, because their
  kernels are much more complex than we need.

The converter reads Hugging Face safetensors. During M0 the engine may read
safetensors directly, before the packed format exists.

## Module layout

All modules live in the `inference` crate. We do not add a backend trait until a
second backend (CUDA) exists and we can see what it actually needs.

| Module | Responsibility |
|---|---|
| `config` | Parse the model's `config.json` |
| `weights` | Memory-mapped loading and zero-copy tensor views |
| `tokenizer` | Wrap the `tokenizers` crate (may be replaced later) |
| `ops::cpu` | matmul (including quantised), RMSNorm, RoPE, softmax, SiLU |
| `ops::cuda` | GPU kernels, behind the `cuda` feature (from M3) |
| `kv_cache` | Contiguous per-layer KV buffers. No paging |
| `moe` | Router, top-k selection, expert placement and caching (from M2) |
| `sampler` | Greedy first, then temperature and top-p |
| `engine` | Single-sequence generate loop with streaming output |

## Dependencies

Following the project's rule of few dependencies:

| Crate | Why |
|---|---|
| `memmap2` | Memory-mapped weight files |
| `half` | bf16 and f16 types |
| `safetensors` | Reading Hugging Face weights (converter and M0) |
| `tokenizers` | BPE tokenizer. Writing our own is possible later but not needed now |
| `cudarc` | CUDA driver, cuBLAS and NVRTC bindings. Optional, behind `cuda` |

## Platform notes (Windows)

- **Native Windows, not WSL2.** WSL2 gets half of the host RAM by default
  (16 GB here), which cannot hold the ~15 GB of expert weights next to
  everything else. Reading files on the Windows drive from WSL2 is also slow.
- **CUDA is an optional feature.** `cudarc` uses dynamic loading, so the crate
  builds and tests on CI machines without a GPU or the CUDA toolkit.
- **Kernels compile at runtime with NVRTC.** This avoids running `nvcc` from
  `build.rs`, which is a common source of Windows build problems. Dense bf16
  GEMM uses cuBLAS.
- **CPU kernels use `std::arch`.** The main hot path is a 4-bit dot product with
  AVX2 (AVX-512 where available). On CPUs with performance and efficiency cores,
  compute threads should run on performance cores.
- **SSD tier (M5).** Windows has no `io_uring`. Use unbuffered positioned reads
  (`FILE_FLAG_NO_BUFFERING`) on a thread pool, or the Windows 11 I/O ring API.
  Until then the OS page cache (the standby list) is the RAM tier, and
  `PrefetchVirtualMemory` can warm it.

## Milestones

Each milestone lands as a series of small PRs. We start with a dense model,
because a Qwen3 dense model and Qwen3 MoE share everything except the FFN block.

| Milestone | Scope | Done when |
|---|---|---|
| **M0: correctness** | Qwen3-0.6B, CPU only, f32/bf16, read safetensors directly | Logits match `transformers` within tolerance. CI runs the same check on a randomly initialised 2-layer model |
| **M1: dense MVP** | 4-bit quantisation, packed format and converter, fast CPU kernels | Qwen3-4B generates text on the CPU at a measured, recorded speed |
| **M2: MoE on CPU** | Replace the FFN with router + experts; record routing traces | Qwen3-30B-A3B generates text on the CPU; routing traces are saved for analysis |
| **M3: CUDA** | Attention, router, LM head and KV cache on the GPU; experts stay on the CPU | Same outputs as M2, faster prefill and decode |
| **M4: hot-expert cache** | Only if M2 traces show enough skew | Measured speedup over M3 |
| **M5: SSD tier** | Explicit SSD reads, prefetching, models larger than RAM | A model that does not fit in RAM runs (slowly) |

Rough speed ceilings for Qwen3-30B-A3B on the reference machine, to be replaced
by measurements: about 25 tokens/s on the CPU only (M2) and about 40 tokens/s
with the GPU (M3). Real numbers will probably be about half of these.

### M0 breakdown (first PRs)

1. `config` + `weights`: parse the config and memory-map safetensors.
2. `tokenizer`: encode and decode, checked against Hugging Face output.
3. `ops::cpu`: reference implementations with unit tests.
4. Forward pass for Qwen3 dense, plus a script that generates test fixtures
   (tiny random model and reference logits) with `transformers`.
5. `sampler` + `engine`: greedy generation end to end.

## Open questions

- CPU model: decides AVX2 vs AVX-512 kernels and thread placement.
- Where test fixtures live: in the repository (only the tiny model), or
  downloaded by a script.
- Whether the converter is a binary in the `inference` crate or a separate tool.
