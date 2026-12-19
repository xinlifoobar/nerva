// Device-side helpers every kernel in `ops::cuda` may use.
//
// NVRTC compiles one source string, and cudarc does not expose NVRTC's
// in-memory headers (`create_program` passes `numHeaders = 0`), so there is no
// `#include` to reach this file with. `Cuda::kernel` prepends it to each
// kernel's own source instead. Keep it free of `__global__` entry points: it
// is compiled into every module.
//
// The guard below is what lets a kernel still write `#include "common.cu"` for
// an editor's benefit: the prepended copy defines it, so the include compiles
// to nothing under NVRTC. See matvec.cu.
#define NERVA_COMMON_CU 1

// Threads a kernel may be launched with at most. The reduction scratch below
// is indexed by `threadIdx.x`, so a caller sizes its `__shared__` array at
// this and launches no wider. `ops::cuda::matvec::MAX_BLOCK` on the Rust
// side must agree with this value.
#define NERVA_MAX_BLOCK 256

// `half` to `float`, spelled out rather than using `__half2float` so that the
// decode is visibly the same one `half`'s `f16` does on the host, subnormals
// included. A GPU kernel that read a block scale differently from the CPU
// would be wrong in a way no single-backend test would catch.
__device__ __forceinline__ float nerva_f16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp = (h >> 10) & 0x1fu;
    unsigned int man = h & 0x3ffu;
    unsigned int bits;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            int e = -1;
            do { man <<= 1; e++; } while ((man & 0x400u) == 0u);
            man &= 0x3ffu;
            bits = sign | (((unsigned int)(112 - e)) << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    return __int_as_float((int)bits);
}

// `float` to `half`, as the hardware's own conversion instruction.
//
// The inverse of `nerva_f16_to_f32`, and the device's half of what `half`'s
// `f16::from_f32` does on the host: `cvt.rn.f16.f32` is IEEE
// round-to-nearest-even with subnormals and with infinities on overflow,
// which is the same conversion the `half` crate implements in software. This
// is inline PTX rather than `__float2half_rn` because that one lives in
// `cuda_fp16.h`, and NVRTC compiles a single source string with no headers
// (see the file comment).
//
// A kernel that wrote a block scale differently from the host would produce
// weights the CPU path decodes as other numbers, which is why this exists
// rather than each quantising kernel rolling its own rounding.
__device__ __forceinline__ unsigned short nerva_f32_to_f16(float f) {
    unsigned short h;
    asm("{ cvt.rn.f16.f32 %0, %1; }" : "=h"(h) : "f"(f));
    return h;
}

// Sums `x` across the block, folding pairwise. `scratch` must be a
// `__shared__` array of at least `blockDim.x` floats, and `blockDim.x` must be
// a power of two: the fold halves it each round.
//
// The result is returned to every thread, not just thread 0 — the last round
// is followed by a barrier, so `scratch[0]` is readable by all of them. This
// is why a caller may use the value without re-synchronising.
//
// The pairwise order is why a GPU result is not bit-identical to the CPU's
// left-to-right loop. Each block's integer sum is still exact; only the order
// of the `f32` additions differs.
__device__ __forceinline__ float nerva_block_reduce_sum(float x, float *scratch) {
    scratch[threadIdx.x] = x;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            scratch[threadIdx.x] += scratch[threadIdx.x + s];
        }
        __syncthreads();
    }
    return scratch[0];
}
