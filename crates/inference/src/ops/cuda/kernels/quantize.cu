// Quantises an activation to `Q8_0`, in the split layout the matvec reads.
//
// This is `ops::cpu::quantize_q8_0`, which is llama.cpp's
// `quantize_row_q8_0_ref`: per 32-element block, `d = max|x| / 127` stored as
// an f16, and each element `round(x / d)` as an `i8`. Both paths must produce
// the same bytes, or a GPU matvec and a CPU matvec would be multiplying
// different numbers -- the rounding below is written to match, not merely to
// be reasonable.
//
// What it is for: `Matvec` quantises on the host today, which is fine while a
// call starts from a host slice. Once the activation lives in VRAM the host
// no longer has it, and copying it back to quantise would be the round trip
// residency exists to remove. So the quantise has to happen on the device,
// and it has to write the same split scale/quant arrays `matvec.cu` loads --
// scales apart from quants, quants as 32-bit words, for the alignment that
// measured worth more than everything else in that kernel together.
//
// `nerva_f32_to_f16` comes from common.cu, which `Cuda::kernel` prepends. See
// matvec.cu for why the `#include` below is guarded.
//
// Launch geometry, which the Rust side must match:
//
//   * block **256** threads, flat, and grid `ceil(n_blocks / 256)` -- one
//     thread per 32-element block, each reducing its own 32 elements for the
//     maximum and then writing one scale and eight words. No reduction across
//     threads, so `block_threads` does not apply and nothing needs
//     `__shared__`.
//
// One thread per block rather than one warp per block, which would make the
// 32-element maximum a warp reduction and the reads coalesced: at hidden 2560
// this touches 10 KiB in and 2.6 KiB out, three orders below anything this
// device is bandwidth-bound on, so the strided reads cost nothing worth a
// cross-lane reduction and the shape stays the same as embed.cu's. If an
// activation ever gets large enough for this to matter the fix is a warp per
// block and `__reduce_max_sync`, not a different grid.

#ifndef NERVA_COMMON_CU
#include "common.cu"
#endif

extern "C" __global__ void quantize_q8_0(
    const float* __restrict__ x,
    unsigned short* __restrict__ scale,
    unsigned int* __restrict__ quant,
    const int n_blocks)
{
    const int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= n_blocks) {
        return;
    }

    const float* src = x + (size_t)b * 32;

    float amax = 0.0f;
    for (int i = 0; i < 32; i++) {
        amax = fmaxf(amax, fabsf(src[i]));
    }

    // llama.cpp scales by the unrounded `1 / d` but stores `d` rounded to
    // f16, so the two are deliberately not reciprocals of each other. Keeping
    // that asymmetry is what makes these bytes equal the host's.
    const float d = amax / 127.0f;
    const float id = (d == 0.0f) ? 0.0f : 1.0f / d;
    scale[b] = nerva_f32_to_f16(d);

    // Eight words of four quants, little-endian within the word, which is the
    // byte order `split_blocks` produces on the host and `matvec.cu` reads.
    unsigned int* dst = quant + (size_t)b * 8;
    for (int w = 0; w < 8; w++) {
        unsigned int word = 0u;
        for (int j = 0; j < 4; j++) {
            // `roundf` rounds half away from zero, as Rust's `f32::round`
            // does and as C's `roundf` does; the scaled value is within +-127
            // by construction, so the cast cannot saturate.
            const int q = (int)roundf(src[w * 4 + j] * id);
            word |= ((unsigned int)(q & 0xff)) << (j * 8);
        }
        dst[w] = word;
    }
}
