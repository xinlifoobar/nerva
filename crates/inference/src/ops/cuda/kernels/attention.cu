// Decode-time scaled dot-product attention with grouped-query heads: one
// token's `q` against `n_positions` cached keys and values.
//
// Mirrors `layers::attention` exactly. `q` and `out` are `[head][head_dim]`,
// `keys` and `values` are `[position][kv_head][head_dim]`, a query head `h`
// reads kv head `h / (n_heads / n_kv_heads)`, and the scores are scaled by
// `1 / sqrt(head_dim)` before the softmax.
//
// `nerva_f16_to_f32`, `nerva_block_reduce_sum` and `NERVA_MAX_BLOCK` come from
// common.cu, which `Cuda::kernel` prepends.
//
// # Launch geometry
//
// Grid is `n_heads`: one block per query head. A head cannot be split across
// blocks because both of its reductions — the softmax denominator and the
// score maximum — need `__shared__` and `__syncthreads()`, which exist only
// inside a block. Heads are independent, so `n_heads` of them run at once,
// which is the same decomposition `layers::attention`'s rayon loop uses.
//
// Block is 128 threads for a `head_dim` of 128 (see `block_threads` on the
// Rust side): a power of two, because `nerva_block_reduce_sum` folds the block
// in half each round, within 32..=NERVA_MAX_BLOCK.
//
// # The two phases decompose differently, and that is the confusing part
//
// **Phase 1 splits the threads over positions (`t`).** Each thread strides
// over the cache computing whole score rows: it owns `t = threadIdx.x`,
// `t + blockDim.x`, and so on, and for each it reduces the full `head_dim` dot
// product itself. Then the block reduces twice for a numerically stable
// softmax — first the maximum score, then `sum of exp(x - max)`.
//
// **Phase 2 splits the threads over output elements (`d`).** Each thread owns
// `d = threadIdx.x`, `d + blockDim.x`, ... of `head_dim` and loops over *all*
// `n_positions`, accumulating `p[t] * values[t][d]`. Nothing a thread touched
// in phase 1 is what it touches in phase 2, so the `__syncthreads()` between
// them is load-bearing: without it a thread would read probabilities another
// thread had not finished writing. This is also why phase 2's reads of
// `values` are coalesced — adjacent threads read adjacent `d` — while phase
// 1's reads of `keys` are not.
//
// # Scores live in global memory, not `__shared__`
//
// At 2048 positions a score row is 8 KB and would fit in shared memory; at
// 32k it is 128 KB and would not. A kernel that held them in `__shared__`
// would impose a context limit from inside the kernel, discoverable only as a
// launch failure, so the caller allocates the rows from its own
// `max_positions` instead. Each block uses the row at `scores + h *
// n_positions`.
//
// # Occupancy, honestly
//
// At Qwen3-30B-A3B's shape, 32 heads x 128 threads = 4096 threads against
// this GPU's 20 SMs x 1536 threads/SM = 30720 of capacity: about 13%. Batch-1
// decode attention simply does not have more parallelism to offer at this
// decomposition — one block per head is all the independent work there is.
// The next step is flash-decoding: split the KV length across several blocks
// per head, each producing a partial softmax and a partial weighted sum, then
// combine them in a second pass. That is not implemented here.

// See matvec.cu: the include is for an editor opening this file alone. NVRTC
// never takes it, because the prepended copy has defined the guard.
#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif

// Largest value across the block, folded pairwise exactly as
// `nerva_block_reduce_sum` folds a sum, and with the same contract: `scratch`
// is a `__shared__` array of at least `blockDim.x` floats, `blockDim.x` is a
// power of two, and the result is returned to every thread because the last
// round is followed by a barrier.
//
// This belongs in common.cu beside the sum — every kernel that needs a stable
// softmax needs it. It is here, under a kernel-local name, only because
// common.cu is owned by another change in flight; moving it over is a rename
// and a cut, and the name avoids colliding with the `nerva_block_reduce_max`
// that lands there.
__device__ __forceinline__ float attention_block_reduce_max(float x, float *scratch) {
    scratch[threadIdx.x] = x;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            scratch[threadIdx.x] = fmaxf(scratch[threadIdx.x], scratch[threadIdx.x + s]);
        }
        __syncthreads();
    }
    return scratch[0];
}

extern "C" __global__ void attention_decode(
    const float* __restrict__ q,
    const float* __restrict__ keys,
    const float* __restrict__ values,
    float* __restrict__ scores,
    float* __restrict__ out,
    const int n_kv_heads,
    const int head_dim,
    const int n_positions)
{
    // `n_heads` is the grid dimension rather than a parameter, as `rows` is in
    // matvec.cu: one block per head is the whole point of the geometry.
    const int h = (int)blockIdx.x;
    const int hd = head_dim;
    const int group = (int)gridDim.x / n_kv_heads;
    const int kv_off = (h / group) * hd;
    const int kv_stride = n_kv_heads * hd;
    const float scale = 1.0f / sqrtf((float)hd);

    const float* __restrict__ qh = q + (size_t)h * (size_t)hd;
    float* __restrict__ sc = scores + (size_t)h * (size_t)n_positions;

    __shared__ float red[NERVA_MAX_BLOCK];

    // Phase 1, over positions. `-FLT_MAX` rather than `-INFINITY` so the
    // kernel needs no header; a thread keeps it only when `n_positions` is
    // below the block width, and `fmaxf` then ignores it.
    float best = -3.402823466e+38f;
    for (int t = (int)threadIdx.x; t < n_positions; t += (int)blockDim.x) {
        const float* __restrict__ k = keys + (size_t)t * (size_t)kv_stride + (size_t)kv_off;
        float s = 0.0f;
        for (int i = 0; i < hd; ++i) {
            s += qh[i] * k[i];
        }
        s *= scale;
        sc[t] = s;
        best = fmaxf(best, s);
    }
    const float peak = attention_block_reduce_max(best, red);

    // Each thread re-reads only the `t` it wrote above, so no barrier is
    // needed here beyond the one the reduction already ended with.
    float sum = 0.0f;
    for (int t = (int)threadIdx.x; t < n_positions; t += (int)blockDim.x) {
        const float e = expf(sc[t] - peak);
        sc[t] = e;
        sum += e;
    }
    const float total = nerva_block_reduce_sum(sum, red);
    for (int t = (int)threadIdx.x; t < n_positions; t += (int)blockDim.x) {
        sc[t] /= total;
    }

    // The decomposition changes here: from `t` to `d`. Every thread is about
    // to read every position's probability, including the ones other threads
    // just wrote.
    __syncthreads();

    // Phase 2, over output elements.
    float* __restrict__ oh = out + (size_t)h * (size_t)hd;
    for (int d = (int)threadIdx.x; d < hd; d += (int)blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t < n_positions; ++t) {
            acc += sc[t] * values[(size_t)t * (size_t)kv_stride + (size_t)kv_off + (size_t)d];
        }
        oh[d] = acc;
    }
}
