# How to measure this engine

What to measure, how to measure it so the number is not a lie, and what other projects do.
Written after M3.2, when the GPU LM head came out ~4% slower than the CPU path and nothing
in the crate could say why.

The crate's design is [inference.md](inference.md); how `ops/` is organised is
[inference-kernels.md](inference-kernels.md).

## Start by re-measuring, not by explaining

The M3.2 figures were, over 96 tokens on Qwen3-30B-A3B `Q4_0`, alternating on a warm page
cache:

| | decode (tokens/s) |
|---|---|
| CPU | 9.15 / 9.18 / 9.38 |
| GPU | 9.04 / **8.32** / 9.20 |

Two of the three GPU runs sit inside the CPU's range. The 8.32 is one outlier pulling the
mean down. vLLM's own benchmark README, on far more controlled hardware, states that
**changes of around 5% are still meaningful** — i.e. anything smaller is not resolvable,
and a laptop part drifting under its power cap moves by more than that within a single
run.

So the honest reading of "~4% slower" is **not measurably different**. Explaining a
difference that has not been shown to exist is unbounded work. If that number matters,
re-measure it properly first: more repetitions, interleaved within one process, with the
throttle state logged. Only then ask where the time goes.

## Nothing here can be timed with one host clock

All timing today is one `Instant` pair in
[crates/inference/src/bin/generate.rs](../crates/inference/src/bin/generate.rs) around the
whole run, split at the first sampled token. A kernel launch and an async copy both return
before the work is done, so a host clock around them measures *enqueue*, not execution.
That is why the current numbers cannot separate the activation upload, the kernel, the
logits readback and the stream synchronise.

### The attribution recipe

Record events on the stream around each phase, and a host `Instant` around the whole
block. cudarc's own test at `src/driver/safe/launch.rs` is the reference pattern:

```rust
use cudarc::driver::sys;

// `record_event` creates the event and records it on the stream in one call.
let e0 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
//   upload the quantised activation
let e1 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
//   launch the kernel
let e2 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
//   copy the logits back
let e3 = stream.record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
stream.synchronize()?;

let upload_ms   = e0.elapsed_ms(&e1)?;
let kernel_ms   = e1.elapsed_ms(&e2)?;
let readback_ms = e2.elapsed_ms(&e3)?;
```

**The flag is not optional.** `CudaContext::new_event(None)` reads, verbatim in
cudarc 0.19.10:

```rust
let flags = flags.unwrap_or(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING);
```

An event created that way cannot be used for elapsed time, so the obvious first attempt
fails for a reason that looks like a driver problem. Pass `CU_EVENT_DEFAULT` explicitly.

Three more verified properties of the API, all of it safe — event timing costs no `unsafe`
under the workspace's `unsafe_code = "deny"`:

- **`elapsed_ms` blocks.** Its body calls `self.synchronize()?` then `end.synchronize()?`
  before reading the delta. Calling it inside the decode loop stalls the pipeline. To
  avoid that, harvest step *N*'s timings at the top of step *N+1*, gated on
  `try_is_complete()`.
- **`try_is_complete()` returns `Ok(true)` for an event that has never been recorded.**
  Its doc says so. A poll-one-step-late scheme must therefore track whether the events
  were ever recorded, or the first step reports a garbage interval.
- `elapsed_ms` returns `CUDA_ERROR_INVALID_CONTEXT` if the two events belong to different
  contexts, and the resolution is about 0.5 µs, taken from the GPU clock — which is why
  device events are immune to the WDDM submission jitter that a host span on Windows
  picks up.

**The number that names the culprit** is the host-measured span minus the sum of the three
device spans. That remainder is launch submission, time blocked in the synchronise, and
any host-side staging for pageable memory. A large device sum means the GPU work is the
cost; a large remainder means it is not, and no amount of kernel tuning will help.

## The one rule

**Everything that happens once is paid before the clock starts. Everything that must be
cold is made cold again every iteration.** Two separate disciplines; four projects
implement both independently.

| | Paid before the clock | Re-cooled every iteration |
|---|---|---|
| `llama-bench` | warmup with a **full-length** prompt, not one token; KV cache cleared inside the loop before the clock; `-d` prefill excluded from the window | — |
| Triton `do_bench` | one call, then a speed-estimation phase that doubles as warmup | a **256 MB** buffer zeroed before every timed iteration, so L2 holds none of the input |
| ggml `test-backend-ops perf` | one discarded `graph_compute` | inputs re-randomised between iterations, outside the clock |
| vLLM | 10 discarded warmup iterations; engine construction outside the timer | warmup uses **seed + 1**, and a unique `cache_salt` per request, so no cache is primed with the measured workload |
| PyTorch | `skip_first` / `wait` for the model; `Timer` runs `max(n/100, 2)` untimed iterations | — |

A naming trap worth knowing: PyTorch's `schedule(warmup=...)` warms up **the profiler**,
not the model — CUPTI's first buffer allocation would otherwise be charged to the first
ops. `skip_first` and `wait` are the model's warmup.

## The cold-cache trap, and the structural fix

A cold-versus-warm comparison on this project once produced an apparent decode speedup of
+34% and prefill +174%. Neither existed. The CPU runs were cold — first read of a 17 GB
GGUF through `mmap` — and the GPU runs that followed inherited a warm page cache. The first
read of the file costs more than every kernel in the engine put together.

`llama.cpp` does not defend against this with a flag. It is structural: model load happens
once per configuration, **outside every timed window**, and the loader pushes the kernel to
populate the mapping during load — `MAP_POPULATE` and `POSIX_MADV_WILLNEED` on Linux,
**`PrefetchVirtualMemory` on Windows** — instead of letting pages fault lazily during the
first decode. Then warmup runs a full-length prompt. `llama-bench`'s result table has **no
load-time column at all**.

The rules that follow:

- Never let the first read of the model file fall inside a measured region.
- If load time is reported, report it as its own metric with the cache state named. Never
  fold it into tokens/s.
- Alternate the configurations being compared within one session, on a warm cache. Running
  all of A then all of B measures the machine's temperature as much as the code.

## Sizing a measurement

**Derive the iteration count; do not pick one.** Two independent implementations of the
same idea:

- **Triton `do_bench(warmup=25, rep=100)`** — those arguments are *milliseconds of wall
  budget, not counts*. It times five calls, then derives the warmup and repeat counts from
  the measured speed, so a fast kernel gets thousands of repetitions and a slow one gets a
  handful, each costing the same wall time.
- **ggml `eval_perf`** — targets 100 GFLOP of arithmetic on a device, or 32 GB of memory
  traffic for ops that report no FLOPs, and divides by the per-op cost. It then appends the
  op to the graph that many times, so **launch overhead is amortised rather than
  measured**, and loops until at least one wall-clock second has accumulated.

**Report a distribution, not a number.** `do_bench`'s idiomatic call asks for quantiles
`[0.5, 0.2, 0.8]` — the median resists the single iteration where a clock boost dropped,
and the pair gives the spread needed to tell a 3% win from noise. `llama-bench` reports
`mean ± sample stddev` over 5 repetitions by default and keeps the raw per-repetition
array in its JSON.

**Print the configuration beside the result.** Every column of `llama-bench`'s table except
the last is a configuration key — model, size, params, backend, layers offloaded, thread
count, test. That is what makes a number comparable later, and what its comparison script
joins on. A number without its spread and its parameters is not reproducible.

## Worked example: what a context sweep is for

The question M3.3 opened with — is attention worth moving to the GPU? — is not answerable
from one benchmark run, because **nothing in a decode step scales with context except
attention**. So the degradation across a context sweep *is* attention's cost, with no
instrumentation at all.

Qwen3-0.6B `Q4_0`, 64 generated tokens at each prompt length, warm page cache, three runs
per point:

| Cached positions | Runs (decode tok/s) | Mean | Spread | ms/token |
|---|---|---|---|---|
| 77 | 48.0 / 39.5 / 43.6 | 43.70 | 22% | 22.88 |
| 411 | 30.3 / 30.7 / 36.9 | 32.63 | 22% | 30.65 |
| 1639 | 22.0 / 18.2 / 19.8 | 19.99 | 21% | 50.03 |
| 3277 | 12.4 / 13.3 | 12.86 | 8% | 77.76 |

A least-squares fit of time against position count separates the two:

```
ms/token = 22.55  +  0.01686 × positions
           ^^^^^     ^^^^^^^
           weights   attention
```

| Cached positions | Attention | Share of a decode step |
|---|---|---|
| 77 | 1.3 ms | **6%** |
| 411 | 6.9 ms | 23% |
| 1639 | 27.6 ms | 55% |
| 3277 | 55.3 ms | **71%** |

**The 96-token benchmark M3.2 was measured with was in the wrong regime entirely.** At that
length attention is 6% of a step and no amount of work on it could have shown up; at 3277
it is 71%. A measurement that does not sweep the parameter the cost depends on reports a
number that is true and useless.

Note the run-to-run spread: **about 22%** at the three shorter points, on a laptop, which
is larger than most of the differences anyone will want to claim. The context effect
survives it by an order of magnitude; a 20% kernel improvement would not. Report the
spread, not the best run — and prefer a parameter sweep over a point comparison whenever
there is a parameter to sweep.

## Where the mat-vec kernel's ceiling is

A `Q4_0` matvec reads every weight exactly once and reuses nothing:

- 167 MiB read per call, ≈311 M weights ⇒ arithmetic intensity **≈3.6 op/byte**.
- The RTX 4050 Laptop's ridge point is **≈63 op/byte**. The kernel sits about 17× to the
  left of it. **No configuration of this kernel is compute-bound.**
- Hard floor: 175 MB ÷ 192 GB/s ≈ **0.91 ms** per call.

**Measured: 1.79 ms, or 97.7 GB/s — 50.9% of the roof.** So the kernel is *not* finished,
and the band this section used to predict (1.07–1.14 ms, from a guessed 80–85% of spec)
was optimistic by most of a factor of two. Corrected rather than deleted, because the guess
is instructive: a roofline says what cannot be beaten, never what will be achieved, and
only a measurement closes that gap.

The most likely cause is in the kernel's own addressing, and it is the second diagnosis
below rather than the first: thread `t` reads the weight at `wr + t · 18`, so adjacent
threads land 18 bytes apart and no warp ever issues a contiguous 128-byte request. A
`Q4_0` block being 18 bytes is what makes the natural one-thread-per-block decomposition
uncoalesced. Confirming that is an `ncu` run, not an argument; the metric that settles it
is
`gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed`: above ~80% with SM throughput low
means DRAM-bound and near the roof. DRAM throughput *well below* peak with nothing else
saturated is the opposite diagnosis — not a bandwidth problem but too few bytes in flight,
which for a matvec means too few blocks or uncoalesced loads.

## Why there is no per-op instrumentation

ggml had per-tensor timing — `GGML_PERF`, with `perf_runs` and `perf_cycles` on every
tensor — and **deleted it** in PR #8017. It was not replaced by better hot-path
instrumentation; it was replaced by a coarse `llama_perf_*` API plus a separate harness
that runs one op in isolation. The reason generalises: instrumenting every node either
costs the thing you are measuring, or forces barriers that destroy the overlap you are
trying to measure.

This crate's equivalent, when it is needed, is not a span per op. It is:

- a `profiling` cargo feature and a plain accumulator owned by the decode loop —
  `struct StepTimings { upload_ns, kernel_ns, readback_ns, sync_ns }` — filled from the
  event pairs above, compiled out otherwise;
- a `benches/` target for single kernels, gated `#[cfg(feature = "cuda")]` with a fallback
  `fn main() {}`. criterion, not divan: `iter_custom(|iters| -> Duration)` is the hook that
  lets a closure return its own event-measured duration, and divan has no equivalent.
  Note that `cargo bench` uses `profile.bench`, which inherits `release` — tuning
  `[profile.release]` alone changes nothing — and that criterion runs bench bodies once
  under `cargo test`, which the `#[cfg]` guard also covers.

The second is now built, as `benches/matvec.rs`; the first is not. What the bench turned
into is worth recording, because it is not the two-arm comparison this section imagined:

```rust
/// One way to compute `out = W · x`, whatever it runs on.
struct Arm { name: &'static str, run: Run }
```

A table of named arms over one shared input, each checked against the first for agreement
before any is timed, with `Throughput::Bytes` set to the weight's size so criterion's
throughput line *is* the achieved read bandwidth. The GPU will have several matvecs before
long — a `Q8_0` sibling, and whatever the coalescing question above turns up — so the
extension point had to be "add a row", not "add a branch". Two arms are absent and the
reasons are instructive:

- **`cpu/scalar`.** `ops::cpu::matvec` picks the AVX2 path at run time and
  `ops::cpu::simd` is private, so the scalar reference is unreachable from a bench target.
  Widening the API to reach it would be a public item that exists for a benchmark.
- **A kernel-only arm.** It needs the CUDA events above recorded *inside* `Matvec`, which
  is the `profiling` feature that is still not built. Until then every `cuda/*` arm times
  the full scope, which is the only one comparable to a CPU arm anyway.

**A tolerance that was quietly too tight.** `ops::testing::assert_close`'s
`1e-5 * expected.abs().max(1.0)` passes the GPU unit tests because they reduce tens of
terms. A real LM head row reduces `cols` of them, and summing the same products in two
different orders diverges roughly as `sqrt(n)`: measured at `cols = 2048`, CPU against GPU,
the worst relative disagreement was **5.6e-5** against a `1e-5` allowance. The bench scales
its bound by `sqrt(cols)`, which is still four orders tighter than any wrong unpacking
would land. A differential test that only ever ran on small shapes had not had to notice.

**Do not set `target-cpu=native`.** It would not change the explicit `#[target_feature]`
AVX2 kernels at all, but it *would* autovectorise the scalar reference those kernels and
the GPU kernels are tested against — making the baseline dishonest while appearing to
change nothing. Record `RUSTFLAGS` alongside any number.

## Comparing the CPU and GPU mat-vec

The question M3.3 onwards keeps asking is "is this op worth offloading?", and it is
answered wrongly more easily than it is answered at all. Three things have to be fixed
before a number means anything.

**Fix the scope first.** Two numbers for the same kernel differ by a lot:

| Scope | Spans | Answers |
|---|---|---|
| Kernel only | `e1 → e2` of the recipe above | Is the kernel itself done? Compare against the roofline band, not against the CPU |
| What a token pays | quantise + upload + launch + readback + synchronise | Should this op run on the GPU at all? Compare against the CPU |

Quoting the first against a CPU number is the same error as the cold/warm mix-up that the
note opens with: it compares a part against a whole and finds a speedup that the model
never sees. **Only the second scope may be compared to the CPU.**

**Fix what "the CPU path" means.** It is the `#[target_feature]` AVX2 kernels at the
thread count the product uses — not `ops::cpu`'s scalar reference, which exists to define
the numerics for the differential tests and is far slower. Benchmarking against the scalar
one manufactures a win. This is the same trap as `target-cpu=native` above, from the other
side.

**Then predict before measuring.** A `Q4_0` matvec is DRAM-bound on *both* sides — 3.6
op/byte is below any current ridge point, host or device — so to first order the
comparison is a memory-bandwidth ratio, and the floor on each side is the same division:

```
167 MiB of weights  ÷  that side's achieved bandwidth
```

Both figures are now measured, and the result is the one finding here that changed a
decision:

| Shape | `cpu` | `cuda/matvec_q4_0` (full scope) | Ratio |
|---|---|---|---|
| 151936 × 2048 — the real LM head | 5.36 ms, 30.4 GiB/s | **1.79 ms, 91.0 GiB/s** | **3.0×** |
| 4096 × 2048 — a q projection | 246 µs, 17.9 GiB/s | 112 µs, 39.2 GiB/s | 2.2× |

**The kernel is three times faster than the CPU at the shape M3.2 shipped it for, in the
full scope, and M3.2 still measured the whole model as ~4% slower.** Both numbers are
right; they answer different questions. The isolated kernel reads a resident weight from
VRAM, and the whole model reads 0.9 GB of expert weights per token through the host memory
system either way, so the head's ~10% share could only ever have moved decode by a few
per cent — and the per-token cost of crossing PCIe spent it.

The lesson is the one this note opens with, now with a number attached: an op being faster
in isolation says nothing about the model being faster, and the only thing that settles the
second question is the end-to-end measurement. Keep both; quote neither for the other's
question.

What the GPU pays on top, at vocab 151936 and hidden 2048:

| Transfer | Size | Note |
|---|---|---|
| Weights, VRAM → SM | 167 MiB | resident; no PCIe traffic per call |
| Logits, device → host | **594 KiB** | `151936 × 4 B`, every call |
| Activation, host → device | 2.1 KiB | `2048/32 × 34 B` |

The readback is **~280× the upload**, which inverts the usual intuition that the input
transfer is the one to worry about: the LM head's output is vocab-sized and its input is
one hidden state. Any attempt to pin host memory for these two buffers has to treat them
differently, for the write-combining reason in the last section.

**Mechanics.** criterion's `iter_custom(|iters| -> Duration)` is what lets the GPU arm
return an event-measured duration while the CPU arm uses criterion's own timer, so both
arms land in one report. Alternate the two arms on a warm page cache, per the one rule
above. Assert the two agree to `ops::testing::assert_close` before timing either — a
kernel that is wrong is also, usually, fast.

## Every kernel, measured

All three GPU kernels against the CPU path, on an idle machine, criterion's mean of 100
samples. Every `cuda` arm is the **full per-token scope** — quantise or upload, launch,
read back, synchronise — because that is the only scope comparable to a CPU arm. Every
`cpu` arm is the real parallel path at the product's thread count.

| Kernel | Shape | `cpu` | `cuda` | |
|---|---|---|---|---|
| `matvec_q4_0` | 151936 × 2048 | 5.36 ms | **1.79 ms** | GPU 3.0× |
| `matvec_q4_0` | 4096 × 2048 | 246 µs | **112 µs** | GPU 2.2× |
| `qk_norm_rope` | 16 heads × 128 | **20.9 µs** | 58.8 µs | CPU 2.8× |
| `qk_norm_rope` | 32 heads × 128 | **40.5 µs** | 64.6 µs | CPU 1.6× |
| `attention_decode`, cache uploaded per call | 128 positions | **95.0 µs** | 200.8 µs | CPU 2.1× |
| `attention_decode`, cache uploaded per call | 512 positions | **321.2 µs** | 570.6 µs | CPU 1.8× |
| `attention_decode`, cache uploaded per call | 2048 positions | **1.145 ms** | 1.862 ms | CPU 1.6× |
| `attention_decode`, cache uploaded per call | 4096 positions | **2.327 ms** | 3.931 ms | CPU 1.7× |
| `attention_decode`, **cache resident** | 128 positions | 95.0 µs | 91.5 µs | wash |
| `attention_decode`, **cache resident** | 512 positions | 321.2 µs | **152.3 µs** | GPU 2.1× |
| `attention_decode`, **cache resident** | 2048 positions | 1.145 ms | **397.3 µs** | GPU 2.9× |
| `attention_decode`, **cache resident** | 4096 positions | 2.327 ms | **731.3 µs** | GPU 3.2× |

Run-to-run, the `cpu` arms move by about 10% on this laptop and the `cuda` arms by rather
less, so treat a ratio inside 1.2× as a wash. These were all taken in one sitting; an
earlier set taken while two other jobs were running put `qk_norm_rope` at 6× rather than
2.8×, which is the whole argument for measuring on an idle machine and saying when you
did not.

**The pattern is residency, not kernel quality.** The same `attention_decode` appears
twice in that table, once losing by 1.7× and once winning by 3.2×, and *the kernel is
byte-identical between the two rows* — the differential test asserts the two paths agree
bit for bit. All that changes is who wrote the buffers. `matvec_q4_0` wins for the same
reason: its weight is uploaded once at load and read from VRAM every call.

**And this is where arithmetic was not a substitute for measuring.** Before the resident
arm existed, this note reasoned that 16.8 MB over PCIe is about 1.7 ms of the measured
4.0 ms, so removing it would leave ~2.3 ms against the CPU's 2.33 ms — a wash, blamed on
the 13% occupancy recorded in [inference-kernels.md](inference-kernels.md). **That was
wrong.** The resident arm measures 731 µs, so the upload was costing about 3.2 ms rather
than 1.7 ms: it was not only PCIe seconds but host-side staging and serialisation against
the kernel, none of which a bandwidth division predicts. The occupancy figure is real and
still worth fixing, but it was not the binding constraint and the arithmetic said it was.

The general lesson is the one this note opens with, now from the other direction: a
calculation can tell you a ceiling cannot be beaten, but it cannot tell you what is
currently being paid. Only a second arm did that — which is the argument for the arm table
being a table.

## What the synchronise cost, and the end-to-end number

The table above has one row per kernel, and every `cuda` arm in it carries a per-call
`synchronize()` because that is what a host-slice entry point has to do. Seven kernels
later, the pattern in those rows was impossible to miss and impossible to explain from
them: a `cuda` arm cost 60–100 µs almost regardless of the size of its data, and the
worst of them, `embed_q4_0`, **has no upload at all**.

One operator cannot settle that, because one operator always has exactly one synchronise.
`benches/chain.rs` runs a sequence instead — quantise, matvec, normalise, add, at
`n = 256`, where the kernels themselves are nearly free:

| arm | time | |
|---|---|---|
| `cpu` | 57.6 µs | |
| `cuda/chained`, one synchronise at the end | **86.5 µs** | |
| `cuda/per-call`, four | 327.7 µs | 3.8× worse |

The per-call arm is four times the ~82 µs a single operator measures; the chained arm is
one of them, for the same four kernels over the same numbers with the same launch
geometries. **The fixed cost is per synchronise, not per operator.**

That is worth stating plainly because the plan this work followed had it the other way
round: it attributed the cost to "543 PCIe round trips per token" and treated keeping the
weights resident as the larger win. The round trips are nearly free. The 543 pipeline
drains are not, and removing them is the bigger of the two effects.

### Qwen3-4B `Q4_0`, every operation on the device

With the activations resident and one drain per token, `models::qwen3_cuda` runs all 36
layers and the head on the GPU. Measured on an idle RTX 4050 Laptop against the AVX2 +
11-thread CPU path, same file, warm page cache, greedy decode — **both paths produce the
same text**:

| prompt tokens | `cpu` decode | `cuda` decode | | `cpu` prefill | `cuda` prefill | |
|---|---|---|---|---|---|---|
| 5 | 11.93 tok/s | **22.52 tok/s** | GPU 1.9× | 8.72 tok/s | **49.23 tok/s** | GPU 5.6× |
| 501 | 8.03 tok/s | **15.33 tok/s** | GPU 1.9× | 11.53 tok/s | **40.75 tok/s** | GPU 3.5× |
| 2801 | 5.20 tok/s | **12.41 tok/s** | GPU 2.4× | 8.70 tok/s | **30.18 tok/s** | GPU 3.5× |

Three runs per point at 501 and 2801, means except where noted; the 5-token point is a
single run each.

**Report the spread, because at 2801 it is the finding.** The three `cuda` decode runs were
12.44 / 12.42 / 12.37 tok/s — a 0.3% spread. The three `cpu` runs were 5.20 / 4.89 / 2.95,
a factor of **1.8 between best and worst**, with each run slower than the last (325 s,
391 s, 429 s of wall time) on a laptop whose cooling gives out under seven minutes of
eleven-thread AVX2. The 5.20 above is therefore the **best** CPU run, not the mean, so the
2.4× is the ratio least flattering to the GPU; against the mean it is 2.9×. A GPU path
that holds its throughput while the host path degrades under its own heat is a real
property of this machine and not an artefact to average away.

The trend across the three rows is the one M3.3's context sweep predicted: the GPU's
advantage **grows with context**, because attention is 6% of a decode step at 77 positions
and 71% at 3277, and attention is the part residency helps most.

### Where those 44.4 ms go

2.11 GiB of weights at this device's measured 192.0 GB/s is 14.0 ms a token, so 71.5
tok/s. The end-to-end figure is 44.4 ms. An earlier revision of this note stopped there,
called ~27 ms "unattributed", and said to measure it rather than argue about it. Measuring
it took three steps, and the first two were wrong about where to look.

**Step one: the per-call benches cannot be decomposed.** Every `cuda` arm in the table
above carries an upload, a readback and a `synchronize()` — about 82 µs. Subtracting that
constant does not work: at 9728 × 2560 it puts the kernel at 232 GB/s, above the device's
192 GB/s peak. A fixed cost that yields an impossible remainder is not a fixed cost.

**Step two: measure the launch, not the call.** `benches/matvec.rs`'s `matvec_dev` group
and `benches/chain.rs`'s `resident` group use criterion's `iter_custom` to queue a whole
iteration count and drain **once**, so what is left per iteration is the kernel plus its
submission — which is exactly what the resident path pays. At Qwen3-4B's own shapes:

| kernel | shape | per launch | per token | share |
|---|---|---|---|---|
| `matvec_q4_0` | 9728 × 2560 (gate, up) | 97.2 µs | ×72 | 7.00 ms |
| `matvec_q4_0` | 2560 × 9728 (down) | 66.7 µs | ×36 | 2.40 ms |
| `matvec_q4_0` | 2560 × 2560 (q, o) | 25.1 µs | ×72 | 1.81 ms |
| `matvec_q4_0` | 1024 × 2560 (k, v) | 15.9 µs | ×72 | 1.15 ms |
| `matvec_q4_0` | 151936 × 2560 (head) | 1.72 ms | ×1 | 1.72 ms |
| `quantize_q8_0` | 2560 | 13.0 µs | ×109 | 1.42 ms |
| `qk_norm_rope` | 32 × 128 | 14.1 µs | ×72 | 1.02 ms |
| `rms_norm` | 2560 | 13.3 µs | ×73 | 0.97 ms |
| `add` | 2560 | 12.3 µs | ×72 | 0.89 ms |
| `quantize_q8_0` | 9728 | 13.7 µs | ×36 | 0.49 ms |
| `swiglu` | 9728 | 12.5 µs | ×36 | 0.45 ms |
| `attention_decode` | short context | ~12.5 µs | ×36 | 0.45 ms |
| `embed_q4_0` | 2560 | 12.7 µs | ×1 | 0.01 ms |
| | | | **652** | **19.8 ms** |

The 253 matvecs come to **14.07 ms**, which is the memory roof to within a rounding error:
the kernels are reading the weights at essentially the speed the device can read them, and
there is nothing left to win there. The other 399 launches come to **5.3 ms**.

**And the 399 are not arithmetic.** Look down the small-kernel rows: `add` over 2560
elements and `swiglu` over 9728 cost 12.3 and 12.5 µs; `embed`, which reads 1440 bytes,
costs 12.7 µs. Every one of them is 12–14 µs whatever it does and however much it touches.
That is a **per-launch floor**, not kernel time — so those 5.3 ms are submission, and the
only ways to spend less are to issue fewer launches (fusing the small ops into the matvecs
on either side of them) or to issue them more cheaply (CUDA graphs). It is now a measured
5.3 ms rather than the "543 × ~5 µs ≈ 2.7 ms" this note guessed before, which was low by
about a factor of two, and against the wrong launch count: a step runs **652** launches,
not 543, because the plan that produced that figure did not count the 145 activation
quantisations.

**Step three: measure the step, and the gap turns out not to be in it.**
`tests/cuda_decode_budget.rs` times `Model::step` alone on the real model:

```
cuda  Model::step alone:   20.48 ms/token ( 48.82 tok/s)
```

20.5 ms against 19.8 ms predicted — **the device path is fully accounted for**. Four runs
gave 20.56 / 20.48 / 20.04 / 20.54 ms, so that is not luck.

Which means the ~24 ms that is left was never on the GPU at all: it is **outside
`Model::step`**, in the engine — sampling over a 151936-entry vocabulary, cache
bookkeeping, detokenisation. The host path pays it too, which is why the end-to-end ratio
of 1.9× understates the step ratio, and why the next thing to look at is not a kernel.

Against the roof the honest statement is therefore: the resident step reaches **20.5
ms/token where the weights alone cost 14.0**, so it is **1.46× off the memory roof**, not
the 3.2× the end-to-end figure suggests. The 6.5 ms between them is the 5.3 ms launch
floor plus attention.

There is no host arm in `cuda_decode_budget`, deliberately: a `Device::Cpu` arm in the
same process measured 145 ms a token against `generate`'s 84 ms, because loading twice
maps the 2.3 GB file twice and uploads 2.11 GiB to VRAM in between, so its weight reads
are not served by the page cache the way `generate`'s are. Setting rayon to `generate`'s
eleven threads changed nothing. The host figures in the table above come from `generate`,
which is the only place this comparison is fair.

Prefill is where the GPU is unambiguous — **5.6×** at a short prompt and **3.5×** at 501 —
because prefill is the same 253 matvecs per token with no sampling in between, so the
launch overhead amortises over the batch and the memory roof is what is left.

## Appendix: the external profilers, not installed

Deliberately not a dependency, and not installed. Recorded so that reaching for one later
is a decision with a known cost.

**Nsight Systems** — the timeline that shows CUDA API calls, kernels and memory copies on
separate rows, which is the same host-versus-device split the event recipe gives, but
without touching the code:

```powershell
nsys profile -t cuda,nvtx -o lmhead --force-overwrite true --stats true target\release\generate.exe <model.gguf> <tokenizer.json> "prompt"
```

```powershell
nsys stats --report cuda_gpu_kern_sum --report cuda_gpu_mem_time_sum --format csv -o . lmhead.nsys-rep
```

```powershell
nsys analyze lmhead.nsys-rep
```

`nsys analyze` runs an expert system whose **"Asynchronous memcpy with pageable memory"**
rule finds transfers that behave synchronously because the host buffer is not pinned —
which is the single most likely explanation for an unexplained gap here, so run it first.
Its "GPU Starvation" rule defaults to a 500 ms threshold and will never fire on a 1 ms
kernel; lower it. Note that `cudaStreamSynchronize` is among the calls Nsight skips by
default, so put an NVTX range around the synchronise if it is a suspect.

**Nsight Compute** — for the one question of whether the kernel is at the memory roof:

```powershell
ncu -o matvec_ncu -k regex:matvec -s 20 -c 5 --section SpeedOfLight --section MemoryWorkloadAnalysis target\release\generate.exe <model.gguf> <tokenizer.json> "prompt"
```

`-s 20 -c 5` skips the warmup launches, which matters more here than usual: the first
launch includes NVRTC compiling the kernel and the driver loading the module.

Both need elevation on Windows: the `nsys` CLI must run as administrator, and `ncu` needs
GPU performance counters enabled (NVIDIA App → System → Advanced → Developer → Manage GPU
Performance Counters) or an elevated prompt. `ncu` also locks SM clocks by default; if a
run is killed it can leave them locked, which `ncu --clock-control reset` undoes.

For clock stability, `nvidia-smi -lgc MIN,MAX` is the current mechanism —
`--applications-clocks` is deprecated. Log throttling throughout with
`nvidia-smi --query-gpu=clocks_throttle_reasons.active,clocks.current.sm,clocks.current.memory,temperature.gpu,power.draw --format=csv -l 1`;
`sw_power_cap` going active during a sustained memory-bound loop on a laptop part is the
expected failure mode, and it will make a later run look slower for reasons unrelated to
the code.

## What is verified, and what is not

Verified against cudarc 0.19.10's own source in this machine's registry: the
`CU_EVENT_DISABLE_TIMING` default in `new_event`, that `elapsed_ms` synchronises both
events internally, that `try_is_complete` returns `Ok(true)` for an unrecorded event, the
`sys::CUevent_flags::CU_EVENT_DEFAULT` spelling, and the `record_event` pattern. Verified
by measurement on this machine: NVRTC's default target being `compute_52` and `__dp4a`
failing to compile under it (see [inference-kernels.md](inference-kernels.md)), and the
decode figures in the first table.

**Not verified, and load-bearing if used:**

- ~~192 GB/s spec memory bandwidth, from third-party spec databases.~~ **Now from the
  driver**: `Cuda::peak_bandwidth()` reads `CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE` and
  `CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH` and applies the formula CUDA's own
  `deviceQuery` prints, `clock · 2 · bus / 8` — the two because GDDR transfers on both
  clock edges. This device reports **8001000 kHz × 96-bit ⇒ 192.0 GB/s**, so the spec
  databases were right, and the number no longer rests on them.
- ~~This machine's host memory bandwidth has not been measured at all.~~ **Now measured**
  at **30.4 GiB/s (32.7 GB/s)** achieved, by `benches/matvec.rs`'s `cpu` arm on the
  151936 × 2048 weight — the real path at the product's thread count, not a synthetic
  probe. The same arm at 4096 × 2048 reports only 17.9 GiB/s, which is not a slower memory
  but a 246 µs call in which rayon's fork and join are a visible share; a bandwidth figure
  needs a working set large enough that the overhead disappears.
- Practical PCIe 4.0 x8 throughput, pinned versus pageable, on a laptop part. The
  11–13 GB/s pinned / 3–8 GB/s pageable range is inferred from the link rate and
  third-party reports, not documented. Measure before relying on it.
- Whether `nvidia-smi -lgc` works on this GeForce laptop part. Ada qualifies by
  architecture, but NVIDIA documents only limited support across the GeForce brand.
- Whether `nvidia-smi dmon` works here at all; its man page scopes PCIe throughput
  reporting to Linux for GeForce products.
- `cudarc`'s `alloc_pinned` uses `CU_MEMHOSTALLOC_WRITECOMBINED`. That is right for a
  buffer the CPU writes and the GPU reads, such as the activation upload, and **wrong for
  the logits readback**, which the CPU then reads — write-combined memory is slow to read
  back without streaming loads. Worth measuring before anyone "optimises" by pinning it.
