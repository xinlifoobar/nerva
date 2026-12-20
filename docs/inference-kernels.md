# How `inference::ops` grows

Why the kernels are organised the way they are, what the next stage looks like, and
what triggers it. Written after M3.2, when `ops/` held exactly one GPU kernel and the
question "why does every other project ship `.cu` files?" turned out to have a longer
answer than expected.

The crate's design is [inference.md](inference.md); this is only about `ops/` and the
`layers/` decision of where an op runs.

## What other projects do

Five were read: ggml/llama.cpp, candle, burn + cubecl, PyTorch ATen, and vLLM +
mistral.rs. The findings that changed or confirmed a decision here, with the evidence,
so a later reader can weigh them rather than take them:

| Question | Answer | Evidence |
|---|---|---|
| Is inlining CUDA C as a Rust string wrong? | No. PyTorch does the same thing | `AT_USE_JITERATOR()` / `jitted_gpu_kernel` hold an op body as a C string compiled by NVRTC, in `aten/src/ATen/native/cuda/AbsKernel.cu` |
| Then why does everyone have `.cu` files? | They compile ahead of time with `nvcc`, which takes files, not strings | ggml's CMake globs `*.cu`; candle, vLLM and mistral.rs each run `nvcc` from their build |
| What does `build.rs` + `nvcc` cost? | `candle-kernels` has never built on docs.rs, and candle's own CI cannot build its `cuda` feature | docs.rs build failures for 0.3.3, 0.4.1 and 0.10.2; `.github/workflows/rust-ci.yml` enables no CUDA feature and routes around it with a dummy backend plus a separate GPU workflow |
| Add a `Backend` trait? | Not at one GPU op | burn's backend traits declare ~444 methods, ~207 with no body. candle's `BackendStorage` has 31 required methods and no defaults — and `CustomOp1` (1 required, 3 erroring defaults) exists because that is too big to extend from outside |
| Add a dispatcher? | No. PyTorch's exists because its backends are unknown at compile time; ours are known | `DispatchKey` is hand-factored into 16 backends × ~30 functionalities to fit 64 bits, with comments about saving single instructions in the dispatch path |
| One file per op, or grouped? | One per op, from the first one | ggml PR #6269 split `ggml-cuda.cu` into 59 files, including 35-line ones, "to make it easier to work on the CUDA backend and improve compilation times". vLLM's written rule is sharper: split by *instantiation axis* — dtype, head size — never by line count (`csrc/AGENTS.md`) |
| Where do shared device helpers go? | Their own files, split by concern — and the quantised block layout belongs to neither backend | ggml's `ggml-common.h` defines `block_q4_0` and `QK4_0` once for the CPU and CUDA backends both; reductions, dequantisation and the integer dot products are separate headers |
| Write kernels in Rust with cubecl? | Mismatch for this crate | Its NVRTC call passes only `--gpu-architecture`, `--include-path` and `-lineinfo`, and disables FMA contraction on a source heuristic; no packed integer dot (dp4a) primitive was found; it is alpha and states breaking changes between minor versions |
| Does anyone test CPU against GPU? | Almost nobody | candle has no differential test at all — its `test_device!` macro runs the same hardcoded expectations per device. vLLM and mistral.rs compare against a reference written in the test, on the same device. Only ggml's `ggml_backend_compare_graph_backend` (node by node, against the CPU *reference* kernels, not its SIMD ones) and PyTorch's `test_compare_cpu` really do it |

Two patterns worth copying when the time comes, neither needed yet:

- **candle's `Map1`/`Map2`** (`candle-core/src/cuda_backend/utils.rs`): a trait whose only
  *required* method is the generic kernel body, with a *provided* method that does the
  dtype match once. This is AGENTS.md's "several types repeating the same function body …
  the fix is a trait with that body as a provided method", arrived at independently. It
  is a dtype seam, not a backend seam.
- **vLLM's capability contract** (`LinearKernel::is_supported` / `can_implement`): each
  returns `(bool, reason)`, and the reasons are collected into the error when no kernel
  fits. `Matvec::new` already names why it declined a non-`Q4_0` weight; this is that
  idea generalised.

## Stages

Where `ops/` is, and what each next step costs. A stage is entered when its trigger
fires, not on a schedule.

### Stage 0 — now

One module per GPU op under `ops/cuda/`, each owning its kernel source and launch
configuration. No trait and no device enum: `layers::Head` holds an `Option<Matvec>` and
is the single place that decides where the LM head runs. Device-side helpers live in one
`kernels/common.cu`, prepended to each kernel by `Cuda::kernel`.

### Stage 1 — M3.3 and M3.4, at roughly three to six kernels

Split `common.cu` by concern, as ggml did: reductions, `f16` conversion, quantised block
decode. Each op module still owns its own kernel and launch. Still no trait — a handful
of `Option<Gpu…>` fields on the structs that own the weights is less machinery than the
seam would be, and each one is visible at the call site.

**Trigger:** `common.cu` covering two unrelated concerns, or a second kernel needing a
helper the first does not.

### Stage 2 — when a kernel body is written a third time

Introduce the `Map1`-shaped seam above: a trait whose required method is the generic
body and whose provided method does the dtype or dispatch match once.

**Trigger:** the same quantise-copy-launch-read sequence appearing a third time, or a
second dtype family needing every existing kernel. Not before — at two implementations a
trait only moves the duplication.

### Stage 3 — only if a non-CUDA GPU backend becomes a goal

Revisit cubecl. It is the only Rust option that reaches Metal, Vulkan and ROCm without a
second kernel set, and its `comptime!` genuinely removes the tile-size and dtype variant
explosion. It was rejected here for reasons that are specific and may expire: it costs
the bit-level numeric control this crate needs to match llama.cpp, it adds an `unsafe`
block per launch site under `unsafe_code = "deny"`, and it has no primitive for the
4-bit-nibble-plus-f16-scale layout that `Q4_0` is.

**Trigger:** multi-vendor GPU support being asked for. Not kernel count.

### Not planned

A `Backend` trait, a `Device` enum, an operator registry or capability table, `build.rs`
+ `nvcc`, and ahead-of-time PTX. Each is recorded above with the evidence against it. If
one of them starts to look necessary, the thing to check first is whether the trigger for
a stage above has actually fired.

## Where the Rust-side seam goes

The stages above are about kernels. The matching question on the Rust side — can the CPU
and CUDA paths sit behind one trait? — has a shorter answer: yes, but not at the device,
and what decides it is an asymmetry in the signatures rather than anybody's taste.

`ops::cpu` is stateless free functions over host slices:

```rust
pub fn matvec(dtype: TensorType, w: &[u8], x: &[f32], out: &mut [f32])
```

The weight is an argument. A `Backend` trait would keep it one, and a CUDA implementation
of that signature would have to copy `w` to the device on every call — undoing the one
thing M3.2 is. `Matvec::new` uploads the weight, compiles the kernel and allocates both
staging buffers, so that a token costs a quantise, a small copy and a launch.

A `Tensor` is a cheap shared handle (`Arc<dyn AsRef<[u8]>>`, cloned without copying), so
either side *could* hold its weight in `self`. The asymmetry is that only the GPU has a
per-weight setup step whose result is worth keeping. That leaves a `Backend` trait with no
good signature: pass the weight per call and the GPU redoes the setup every token; hold it
in `self` and the thing is no longer a backend trait at all, but the per-operator type
this crate already has. The difference is the execution model, not the API — host memory
is already addressable, device memory has to be put somewhere and kept there.

**What that argument got wrong, and what fixed it.** The conclusion above — the unit is an
operator that owns its weights — is right, and it is what `ops::placement::Placement` and
every type in `layers.rs` now is. What it missed is that owning the weight is not enough:
an operator whose *inputs* are `&[f32]` has to upload and read back per call, so a model
that wanted its activations to stay in VRAM between operators had to describe its forward
pass a second time against device buffers — one more such file per architecture and per
backend, and 351 lines for Qwen3 alone, which is how this was first built before the
handle below replaced it. candle and burn both avoid that by
putting residency in the value: `Tensor` over `enum Storage { Cpu, Cuda, Metal }`, with
ops taking weights that are themselves device-resident. The missing piece here was the
same one, at the smallest size that is useful: `ops::buffer::Buffer<T>`, an activation
that is `Vec<T>` or `CudaSlice<T>`, with no shape, dtype or arithmetic. With it,
`Qwen3::step` names operators and buffers and never names a device, and there is one
description of the forward pass again.

It is worth being exact about what that does not buy. An operator on a device handed a
host buffer reports it rather than copying, so a step is placed whole or not at all —
`Qwen3::place` rolls the layers back to the host when one weight has no kernel, leaving
only the head placed, which is the arrangement that predates all of this and still pays
for itself through `Matvec`'s own host entry point. Per-operator fallback inside a step,
which is what ggml's scheduler does generically, needs a node to ask `supports_op` of and
a copy at each split; neither exists here.

The arity differs too. `ops::cpu::matvecs` takes a slice of matrices because the MoE
expert loop fuses them into one rayon pass; the GPU form of that is one launch with a grid
dimension over experts, not a loop around a one-matrix call.

So the unit of abstraction is an operator that owns its weights and knows where it runs,
not a device. `layers::Head` is already that one: the three `models/` call sites write
`self.output.matvec(&s.xn, logits)?` and cannot tell where it ran. It is simply not
spelled as a trait, because there is one of it.

**What the trait will be, when it arrives.** Not `Backend::matvec`. The body that repeats
once `Attention` and `Router` exist is `upload` — build the device counterpart, store it
in an `Option`, leave the CPU weights untouched — so the seam is a trait whose required
method builds the device side and whose provided method is that body: the `Map1` shape
from the table above, applied to offload rather than to dtype. The `#[cfg(feature =
"cuda")]` attributes collapse with it; `Head` alone carries four.

**A closed set of backends wants an enum, not `dyn`.** Dispatch did move to the op layer,
and every backend here is named in this crate's own `Cargo.toml`, so a match beats a
vtable. burn is the evidence: it removed the `<B: Backend>` parameter from `Tensor` and
from every model written against it, in favour of a `DispatchDevice` enum — having paid
the ecosystem-wide churn of the generic first. ggml's `ggml_backend_i` is a function-pointer table because llama.cpp loads
backends dynamically, and candle pays per-op dynamic dispatch for the same generality;
neither constraint applies here.

**One kernel per operation, not per caller.** The first GPU kernel was written for the LM
head and named after it, but its body mentions no LM head: it is a generic `Q4_0` mat-vec
whose only per-caller inputs, `rows` and `n_blocks`, are a grid dimension and a parameter.
It is therefore `matvec_q4_0` in `kernels/matvec.cu`, and the attention projections of M3.3
— the same arithmetic at other shapes — will call it unchanged. The CPU side has always
worked this way: `ops::cpu::matvec` is a one-matrix call into `matvecs`, serving the head
and the projections both. What does earn a second kernel is a change of instantiation axis,
as in vLLM's rule above: another dtype family, or prefill's mat-*mat*, which is a different
parallel shape rather than a loop around this one.

**Trigger:** the third `upload` body. Two is not enough — at two implementations a trait
only moves the duplication, the same rule Stage 2 applies to kernels.

## Launch geometry

One table for every kernel, so the choices are comparable instead of buried one file at a
time. Device limits, read from the driver: 20 SMs, warp 32, 1536 threads/SM, 1024
threads/block cap, 49152 B shared per block.

| | `matvec_q4_0` | `qk_norm_rope` | `attention_decode` |
|---|---|---|---|
| grid | `rows` | `n_heads` | `n_heads` |
| block | `block_threads(n_blocks)` | `block_threads(head_dim / 2)` | `block_threads(head_dim)` |
| a block owns | one output element and its row | one head's norm and rotations | one query head |
| a thread owns | some of the row's quantised blocks | one NeoX pair | positions, then output elements |
| reductions | 1 (sum) | 1 (sum, for the mean square) | 2 (max, then sum) |
| barriers | inside the reduction | inside the reduction only | **plus one between the phases** |
| scratch | `__shared__ red[NERVA_MAX_BLOCK]` | same | same, **plus scores in global** |

Three rules are visible in that table and are the ones to apply to the next kernel.

**A block per output row, never a thread.** Every kernel here reduces, and `__shared__`
with `__syncthreads()` exists only inside a block. Whatever a reduction is over is what
one block has to own.

**Size the block to the work, with a floor of one warp.** `block_threads` is shared by all
three; only what counts as an item differs. A fixed 256 once cost about 7% of decode at
hidden 1024, and below 32 the rest of the warp is idle regardless.

**A buffer whose size depends on the context length does not go in `__shared__`.**
`attention_decode`'s scores would fit at 4096 positions and not at 32k. A context limit
hidden inside a kernel is a latent bug, so they live in a global buffer sized once from
`max_positions`.

One departure worth reading, in `qk_norm_rope`: its two phases are **fused with no barrier
between them**, because each thread rotates the pair it just normalised and there is no
cross-thread dependency. The module comment says so, because an absent barrier is
otherwise indistinguishable from a forgotten one. `attention_decode`'s two phases do need
their barrier, because they decompose over different axes.

**Occupancy is recorded, not optimised — and it was not the binding constraint.**
`attention_decode` launches 32 heads x 128 threads = 4096 threads against a 30720-thread
device, about 13%. Batch-1 decode attention is intrinsically low-parallelism, and
flash-decoding splits the KV length across blocks to fix it. That number was read, before
measuring, as meaning the kernel could not win even with a resident cache. It can: at 4096
positions it beats eleven CPU threads by 3.2x once the cache stops crossing PCIe every
call. The split is still the next thing to try and the figure is still in the kernel
comment; what changed is that it is an optimisation rather than a precondition. See
[inference-profiling.md](inference-profiling.md) for the measurement and for why the
arithmetic that said otherwise was wrong.

## Rules that hold at every stage

**Kernels compile at run time from `.cu` files embedded with `include_str!`.** NVRTC
takes a string, so the source must be a string by the time it is compiled — but that does
not mean it must be written inside a Rust file. `include_str!` gives the string while
keeping a real `.cu` that an editor highlights, `clangd` can parse, and `nvcc -ptx` can
be pointed at. rustc records the dependency, so editing a `.cu` rebuilds the crate; no
`build.rs` runs and the GPU-less `Check (cuda feature)` CI job is unaffected.

**Device helpers are shared by composition, not `#include`.** cudarc does not expose
NVRTC's in-memory headers — its `create_program` passes `numHeaders = 0` — and
`--include-path` would read files from disk at run time, which would stop the binary
being self-contained. So `Cuda::kernel` prepends `kernels/common.cu` to each kernel's
source. A consequence worth knowing when reading an NVRTC error: its line numbers are for
the composed string, so a low line number is in `common.cu` and a high one is in the
kernel.

Composition costs an editor its jump to a helper's definition, so a kernel still writes
the `#include` behind a guard that `common.cu` itself defines:

```c
#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif
```

NVRTC never takes it — by then the prepended copy has defined `NERVA_COMMON_CU` — while an
editor, `clangd` or `nvcc -ptx` pointed at the file alone follows it and resolves the
helpers. Because the guard is defined by the very file the include names, the two paths
cannot both fire.

**The quantised block layout belongs to neither backend.** `QK`, `Q8_0_BYTES` and
`Q4_0_BYTES` live in `ops/mod.rs`, because both backends decode the same GGUF bytes.
`weights::TensorType::block_size` and `block_bytes` are the run-time form of the same
facts; they are not `const fn`, so the kernels need the constants as well.

**Every GPU kernel is tested against the CPU scalar reference, not the SIMD path.** The
scalar kernels in `ops/cpu` are the definition of the numerics; `ops/cpu/simd` is tested
against them and the GPU kernels are too. Tolerance is `1e-5 * expected.abs().max(1.0)`,
shared as `ops::testing::assert_close`, plus an assertion that the reference is not
degenerate — a kernel that returned zeros would otherwise pass against a zero reference.
Bit-exactness is not available: the GPU folds a block's partial sums pairwise across
threads rather than summing left to right, and NVRTC contracts the two scalings into an
FMA. Each block's integer sum is still exact in every kernel; only the order of the `f32`
additions differs, which is also the difference between llama.cpp's own scalar and SIMD
builds.

Two checks ggml's harness has that this crate's does not, worth adding when the kernel
count justifies a harness rather than per-kernel tests: NaN and infinity as hard failures
regardless of tolerance, and canary buffers placed around an output so an out-of-bounds
write is caught rather than silently tolerated.

**Measure cold and warm runs separately.** The first read of a multi-gigabyte model
through `mmap` costs more than any kernel here, so comparing a cold run against a warm one
invents a speedup that does not exist. Alternate the two paths on a warm page cache; see
the note in [inference.md](inference.md) for the case where this was got wrong, and
[inference-profiling.md](inference-profiling.md) for how to measure anything here at all —
including why a host clock around a kernel launch measures the wrong thing.
