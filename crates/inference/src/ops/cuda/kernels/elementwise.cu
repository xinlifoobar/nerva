// The elementwise binary operations a decode step runs, `a[i] = f(a[i],
// b[i])` over equal-length vectors, in place in `a`.
//
// One file because they share everything that is not the one line of
// arithmetic: the same shape check, the same launch geometry, the same
// buffers, the same reasoning below. The Rust side is one type over all of
// them, picking an entry point by name. Two types repeating that would be the
// duplication AGENTS.md asks to write once.
//
//   * `add` — the residual connection, `layers::add`'s `x += y`. 72 of these
//     a token: two per layer.
//   * `swiglu` — the FFN gate, `layers::swiglu`'s `gate = silu(gate) * up`,
//     with `silu(x) = x / (1 + exp(-x))` exactly as `ops::cpu::silu` writes
//     it. 36 of these a token, one per layer.
//
// Nothing here calls into common.cu, but the guarded include is kept so the
// file still compiles on its own in an editor; see matvec.cu.
//
// Launch geometry, which the Rust side must match:
//
//   * block **256** threads, flat. Unlike every other kernel in this module
//     there is no reduction here — each element is independent of every other
//     — so `block_threads` does not apply and the block size is not bounded by
//     `NERVA_MAX_BLOCK`. 256 is the smallest multiple of the warp that keeps
//     the per-block launch bookkeeping amortised while still giving a 2560
//     element residual more than one block to spread over the SMs.
//   * grid `ceil(n / 256)` — one thread per element, which is as parallel as
//     this gets. At hidden 2560 that is 10 blocks on a 20-SM device and at
//     the FFN's 9728 it is 38; neither saturates the card. That is not worth
//     fixing by making each thread do more work: 10 KiB in and 10 KiB out is
//     three orders below anything this device is bandwidth-bound on, so the
//     call costs its ~5 us launch latency and nothing else. The fix if 108
//     launches a token ever matters is fusing these into the matvec on either
//     side of them, not reshaping the grid.
//
// The guard is `i < n` rather than a stride loop because the grid already
// covers every element: only the last block has idle lanes, and only when `n`
// is not a multiple of 256.
//
// Both pointers are `__restrict__`: a caller passing the same buffer twice
// would be asking for `x += x` or `silu(x) * x`, which neither operation means
// and the Rust side has no way to express.

#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif

extern "C" __global__ void add(
    float* __restrict__ a,
    const float* __restrict__ b,
    const int n)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        a[i] += b[i];
    }
}

extern "C" __global__ void swiglu(
    float* __restrict__ gate,
    const float* __restrict__ up,
    const int n)
{
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        const float g = gate[i];
        // `expf` and not `__expf`: the latter is the fast approximation, a
        // couple of ulp short of what the host's `f32::exp` gives, and this
        // value goes straight into the FFN's down projection.
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}
