// RMS normalisation of one vector: `out = x / sqrt(mean(x^2) + eps) * weight`.
//
// The arithmetic mirrors `ops::cpu::rms_norm`: the mean square is over all `n`
// elements, the scale is `1 / sqrt(mean_sq + eps)`, and each element is then
// scaled and multiplied by its own weight.
//
// `nerva_block_reduce_sum` and `NERVA_MAX_BLOCK` come from common.cu, which
// `Cuda::kernel` prepends. See matvec.cu for why the `#include` below is
// guarded.
//
// Launch geometry, which the Rust side must match:
//
//   * grid **1** — a single block, for the whole vector. This looks alarming
//     on a 20-SM card and it is not an oversight: the mean square is a
//     reduction over every element, and `__shared__` and `__syncthreads()`
//     only exist inside a block, so splitting the vector across blocks would
//     need either a second kernel for the cross-block fold or atomics plus a
//     grid-wide barrier. What a single block costs is parallelism; what it
//     buys is one launch. At a hidden size of 2560 the vector is 10 KiB, which
//     is three orders below anything this device is bandwidth-bound on, so
//     the cost of this operation is its ~5 us launch latency either way and
//     the second launch a split would add is the larger of the two numbers. A
//     decode step runs 73 of these (`qwen3` normalises twice a layer plus
//     once at the end), so ~0.4 ms/token of the ~14 ms budget. The fix if
//     that ever matters is fusing this into the matvec that follows it, not
//     widening the grid.
//   * block `block_threads(n)` on the Rust side — a power of two in
//     `[32, NERVA_MAX_BLOCK]`, so 256 threads at any hidden size a real model
//     has. The stride loops below then give each thread `ceil(n / 256)`
//     elements (ten at hidden 2560), consecutive lanes reading consecutive
//     addresses so each round is one coalesced transaction per warp.
//
// `x` is read twice, once for the mean square and once for the scaling, rather
// than being held in registers between the two: holding it would need an array
// of `ceil(n / blockDim.x)` floats per thread, whose length is not a compile
// time constant, which NVRTC would spill to local memory. Re-reading 10 KiB
// that is certainly still in L2 is cheaper than that.
//
// `out` may alias `x`, which is how `ops::cpu::rms_norm_inplace` is expressed
// here: every thread writes only the indices it read, and it reads them after
// the barrier that ends the reduction, so no thread can read an element
// another has already overwritten. Neither pointer is `__restrict__` for that
// reason — promising the compiler they do not alias and then handing it the
// same pointer twice is exactly the lie `__restrict__` is not allowed to be.
// `weight` is never one of them, so it keeps the qualifier.

#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif

extern "C" __global__ void rms_norm(
    const float* x,
    const float* __restrict__ weight,
    float* out,
    const int n,
    const float eps)
{
    float sq = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float v = x[i];
        sq += v * v;
    }

    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum(sq, red);
    // `sqrtf` and not `rsqrtf`: the latter is a fast approximation, and this
    // scale multiplies every element of the vector.
    const float scale = 1.0f / sqrtf(total / (float)n + eps);

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        out[i] = x[i] * scale * weight[i];
    }
}
