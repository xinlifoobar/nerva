// RMSNorm then NeoX RoPE over each head of a Q or K projection: one block per
// head.
//
// The arithmetic mirrors `layers::qk_norm_rope`, which is
// `ops::cpu::rms_norm_inplace` followed by `ops::cpu::rope_neox_factors` with
// no frequency factors: the mean square is over all `head_dim` elements of the
// head, the scale is `1 / sqrt(mean_sq + eps)`, and pair `i` is element `i`
// with element `i + head_dim/2`, rotated by `pos * theta^(-2i/head_dim)`.
//
// `nerva_block_reduce_sum` and `NERVA_MAX_BLOCK` come from common.cu, which
// `Cuda::kernel` prepends. See matvec.cu for why the `#include` below is
// guarded.
//
// Launch geometry, which the Rust side must match:
//
//   * grid `n_heads` — one block per head. The mean square is a reduction over
//     the head, and `__shared__` and `__syncthreads()` only exist inside a
//     block, so a head cannot be split across blocks. Heads are independent of
//     each other, so nothing has to cross one.
//   * block `head_dim/2` threads, clamped to a power of two in
//     `[32, NERVA_MAX_BLOCK]` by `block_threads` on the Rust side (64 threads
//     at the head_dim of 128 every Qwen3 uses). That is exactly one rotated
//     pair per thread with no idle lane, and the norm phase then reduces the
//     two elements that same pair is made of, so both phases walk the same
//     indices and each half of the head is read in order across the warp.
//
// Pairing each thread with the pair it will rotate is also why there is no
// `__syncthreads()` between normalising and rotating: a rotation reads two
// elements of the *normalised* head, but they are the two this thread just
// normalised, so they never leave its registers. The only barrier needed is
// the one at the end of `nerva_block_reduce_sum`, which is what makes `scale`
// readable by every thread. Splitting the two phases into separate loops would
// need a barrier and a round trip through global memory for nothing.
//
// The loops are written with a stride so that a clamped block (a `head_dim`
// above 512, which no model here has) still covers the whole head.
//
// The angle is computed in double, as the CPU path does: at a position in the
// thousands, `float` loses the low bits of `pos * inv_freq` before the sine is
// taken, and Q and K must be rotated by the same angle as each other and as
// the positions already in the KV cache.

#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif

extern "C" __global__ void qk_norm_rope(
    float* __restrict__ heads,
    const float* __restrict__ norm,
    const int head_dim,
    const float eps,
    const int pos,
    const float theta)
{
    float* head = heads + (size_t)blockIdx.x * (size_t)head_dim;
    const int half = head_dim / 2;

    // Each thread sums the squares of the pair it will rotate, so the head is
    // covered exactly once.
    float sq = 0.0f;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float a = head[i];
        const float b = head[i + half];
        sq += a * a + b * b;
    }

    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum(sq, red);
    // `sqrtf` and not `rsqrtf`: the latter is a fast approximation, and this
    // scale multiplies every element of the head.
    const float scale = 1.0f / sqrtf(total / (float)head_dim + eps);

    const double d = (double)head_dim;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        const float a = head[i] * scale * norm[i];
        const float b = head[i + half] * scale * norm[i + half];

        const double inv_freq = pow((double)theta, -2.0 * (double)i / d);
        double sin_d, cos_d;
        sincos((double)pos * inv_freq, &sin_d, &cos_d);
        const float sin_a = (float)sin_d;
        const float cos_a = (float)cos_d;

        head[i] = a * cos_a - b * sin_a;
        head[i + half] = b * cos_a + a * sin_a;
    }
}
