// One token's embedding, gathered and dequantised out of a `Q4_0`
// `[n_tokens, hidden]` matrix: `out = dequant(rows[token])`.
//
// This is `layers::embed`, which is a row offset followed by
// `ops::cpu::decode`. The arithmetic is the `Q4_0` decode that path uses and
// that matvec.cu's inner loop uses: the block's f16 scale times `nibble - 8`,
// with byte `i` of the block holding element `i` in its low nibble and element
// `i + 16` in its high one. That interleaved pairing is llama.cpp's layout,
// not a choice made here.
//
// `nerva_f16_to_f32` comes from common.cu, which `Cuda::kernel` prepends. See
// matvec.cu for why the `#include` below is guarded.
//
// Launch geometry, which the Rust side must match:
//
//   * block **256** threads, flat, and grid `ceil(n_blocks / 256)` — one
//     thread per quantised block, so each thread writes 32 consecutive floats
//     and the row is covered exactly once. No reduction, so `block_threads`
//     does not apply. At a hidden size of 2560 the row is 80 blocks, which is
//     a single block of 256 with 176 lanes idle; a token reads 1440 bytes and
//     writes 10 KiB, so there is nothing here for more parallelism to buy. The
//     grid is written in terms of `n_blocks` anyway because a vocabulary
//     embedding of hidden 8192 would need two blocks.
//
// Unlike matvec.cu this reads GGUF's packed bytes as bytes, not as `uint4`
// words out of a split scale/quant layout. The split is what makes the matvec
// fast — it reads megabytes per call, and every load being aligned measured
// worth more than everything else in that kernel together. Here the call reads
// one row, 1440 bytes at hidden 2560, once per token. Splitting a 208 MiB
// embedding matrix to save a few hundred unaligned byte loads would double
// what that matrix costs in VRAM to speed up something already far below the
// launch latency around it.
//
// `token` is a kernel argument rather than something the Rust side offsets
// before launching, so a token's embedding costs a launch and no upload: the
// matrix goes over once when the model loads and never again.

#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif

extern "C" __global__ void embed_q4_0(
    const unsigned char* __restrict__ rows,
    float* __restrict__ out,
    const int token,
    const int n_blocks)
{
    const int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= n_blocks) {
        return;
    }

    // 18 bytes a block: the f16 scale and 16 bytes of nibble pairs. `size_t`
    // because a vocabulary embedding is hundreds of megabytes and the product
    // overflows `int` well before that.
    const unsigned char* blk =
        rows + ((size_t)token * (size_t)n_blocks + (size_t)b) * 18;
    const float d = nerva_f16_to_f32(
        (unsigned short)blk[0] | ((unsigned short)blk[1] << 8));

    float* o = out + (size_t)b * 32;
    for (int i = 0; i < 16; i++) {
        const unsigned int q = blk[2 + i];
        o[i] = d * (float)((int)(q & 0x0fu) - 8);
        o[i + 16] = d * (float)((int)(q >> 4) - 8);
    }
}
