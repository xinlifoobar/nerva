// `logits = W . x` for a Q4_0 weight matrix: one output row per block.
//
// The block's threads split that row's quantised blocks between them and then
// reduce in shared memory. The arithmetic mirrors `ops::cpu::matvec`'s Q4_0
// path, which is llama.cpp's: unpack each nibble pair, subtract the zero point
// of 8, accumulate in integers, and scale by the two f16 scales.
//
// `nerva_f16_to_f32`, `nerva_block_reduce_sum` and `NERVA_MAX_BLOCK` come from
// common.cu, which `Cuda::kernel` prepends. The 18 and 34 below are
// `ops::Q4_0_BYTES` and `ops::Q8_0_BYTES`.
//
// Nothing here is specific to the LM head: `rows` is the grid dimension and
// `n_blocks` is a parameter, so any `Q4_0` matrix-by-vector product uses it.

// Prepending is not an `#include`, so an editor opening this file alone would
// see those three as undefined and offer no jump to them. This include gives it
// one. NVRTC never takes it: the prepended copy has already defined the guard.
#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif

extern "C" __global__ void matvec_q4_0(
    const unsigned char* __restrict__ w,
    const unsigned char* __restrict__ xq,
    float* __restrict__ out,
    const int n_blocks)
{
    const int row = blockIdx.x;
    const unsigned char* wr = w + (size_t)row * (size_t)n_blocks * 18;

    float sum = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const unsigned char* wb = wr + (size_t)b * 18;
        const unsigned char* xb = xq + (size_t)b * 34;
        float dw = nerva_f16_to_f32((unsigned short)wb[0] | ((unsigned short)wb[1] << 8));
        float dx = nerva_f16_to_f32((unsigned short)xb[0] | ((unsigned short)xb[1] << 8));
        int acc = 0;
        for (int i = 0; i < 16; ++i) {
            int q = (int)wb[2 + i];
            int lo = (q & 0x0f) - 8;
            int hi = (q >> 4) - 8;
            acc += lo * (int)(signed char)xb[2 + i];
            acc += hi * (int)(signed char)xb[2 + 16 + i];
        }
        sum += (float)acc * dw * dx;
    }

    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum(sum, red);
    if (threadIdx.x == 0) {
        out[row] = total;
    }
}
