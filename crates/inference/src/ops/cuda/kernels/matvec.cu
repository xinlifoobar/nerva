// `out = W . x` for a Q4_0 weight matrix: one output row per block.
//
// The block's threads split that row's quantised blocks between them and then
// reduce in shared memory. The arithmetic mirrors `ops::cpu::matvec`'s Q4_0
// path, which is llama.cpp's: unpack each nibble pair, subtract the zero point
// of 8, accumulate in integers, and scale by the two f16 scales.
//
// `nerva_f16_to_f32`, `nerva_block_reduce_sum` and `NERVA_MAX_BLOCK` come from
// common.cu, which `Cuda::kernel` prepends.
//
// Nothing here is specific to the LM head: `rows` is the grid dimension and
// `n_blocks` is a parameter, so any `Q4_0` matrix-by-vector product uses it.
//
// ## Why the scales arrive apart from the quants
//
// A Q4_0 block in a GGUF file is 18 bytes and a Q8_0 one is 34, neither a
// multiple of four, so nothing inside them can be loaded as an aligned word.
// Reading them a byte at a time cost more than every other part of this kernel
// put together: measured against probes that read the same bytes with trivial
// arithmetic, fifty-two 8-bit loads per block ran at 49% of the memory roof
// while the same bytes read as words ran at 95%. `__dp4a` on its own bought
// 3%, because the multiply-adds were never the cost.
//
// So `Matvec` splits both operands at upload -- scales into their own array,
// quants into another -- which makes a weight block 16 bytes and an activation
// block 32. Both are multiples of 16, and both arrays start on a 256-byte
// boundary, so a block's quants are one `uint4` for the weight and two for the
// activation: **five** loads per block replace fifty-two, and `__dp4a` then
// does four products per instruction.
//
// Measured, one thread's loads per block and what the kernel reaches:
//
//     52 x  8-bit   103 GB/s   54%   (the packed layout this replaced)
//     14 x 32-bit   133 GB/s   69%   (split, `unsigned int` loads)
//      5 x 128-bit  162 GB/s   84%   (split, `uint4` loads -- this)
//
// The last row is faster than a probe that reads the same bytes and does no
// arithmetic at all, as long as that probe loads them a byte at a time. See
// `probe_where_the_bandwidth_goes`.
//
// ## Why the zero point is applied once per block
//
// `sum((q - 8) * x)` cannot be computed by biasing the packed nibbles:
// subtracting `0x08080808` from four of them borrows across byte boundaries
// whenever a nibble is under 8. Accumulating `sum(q * x)` and `sum(x)`
// separately and folding `- 8 * sum(x)` in at the end avoids that, which is
// what llama.cpp's activation format carries a precomputed sum for.

#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif

extern "C" __global__ void matvec_q4_0(
    const unsigned short* __restrict__ w_scale,
    const uint4* __restrict__ w_quant,
    const unsigned short* __restrict__ x_scale,
    const uint4* __restrict__ x_quant,
    float* __restrict__ out,
    const int n_blocks)
{
    const int row = blockIdx.x;

    float sum = 0.0f;
    for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
        const int wb = row * n_blocks + b;
        const float dw = nerva_f16_to_f32(w_scale[wb]);
        const float dx = nerva_f16_to_f32(x_scale[b]);
        // A block's 16 nibble bytes are one `uint4`; its 32 activation quants
        // are two, the first holding elements 0-15 and the second 16-31.
        const uint4 w = w_quant[wb];
        const uint4 xl = x_quant[b * 2];
        const uint4 xh = x_quant[b * 2 + 1];

        int qx = 0;
        int sx = 0;
        // Lane L of all three holds the same four element positions, which is
        // what makes the pairing a plain field access: byte k of `w.L` holds
        // element `4j + k` in its low nibble and `4j + k + 16` in its high one,
        // matching `xl.L` and `xh.L` respectively. That is the layout
        // `TensorType::Q4_0` documents; host and device are both
        // little-endian, so byte order survives the reinterpretation.
#define NERVA_MATVEC_LANE(L)                                                   \
    qx = __dp4a((int)(w.L & 0x0f0f0f0fu), (int)xl.L, qx);                      \
    qx = __dp4a((int)((w.L >> 4) & 0x0f0f0f0fu), (int)xh.L, qx);               \
    sx = __dp4a((int)0x01010101, (int)xl.L, sx);                               \
    sx = __dp4a((int)0x01010101, (int)xh.L, sx);
        NERVA_MATVEC_LANE(x)
        NERVA_MATVEC_LANE(y)
        NERVA_MATVEC_LANE(z)
        NERVA_MATVEC_LANE(w)
#undef NERVA_MATVEC_LANE
        sum += (float)(qx - 8 * sx) * dw * dx;
    }

    __shared__ float red[NERVA_MAX_BLOCK];
    const float total = nerva_block_reduce_sum(sum, red);
    if (threadIdx.x == 0) {
        out[row] = total;
    }
}
