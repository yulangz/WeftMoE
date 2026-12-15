// Compare the routed backward helpers with the original, independent FP32 path.
#include "fused/impls/block_fp8.cuh"
#include <cstdio>
#include <stdexcept>

namespace fp8 = weftmoe::sm100::block_fp8;

__device__ float bf16_value(unsigned bits) {
    return __uint_as_float(bits << 16);
}

__device__ unsigned reference_byte(unsigned bits, unsigned exponent) {
    if (exponent == 255)
        return 0x7f;
    const float inverse = __uint_as_float((254 - exponent) << 23);
    return __nv_cvt_float_to_fp8(__fmul_rn(bf16_value(bits), inverse), __NV_SATFINITE, __NV_E4M3);
}

__global__ void check_pairs(unsigned *errors) {
    const unsigned lo = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned hi = lo ^ 0xb55bu;  // Different signs, magnitudes and exceptions in each half.
    if (lo < 32768) {
        const unsigned peer = 32767 - lo;
        const auto exps = fp8::dab_exponents_from_pair(fp8::raw_bf16x2(lo | (peer << 16)));
        if (exps.x != (__float_as_uint(fp8::quant_scale(lo << 16)) >> 23) ||
            exps.y != (__float_as_uint(fp8::quant_scale(peer << 16)) >> 23))
            atomicAdd(errors, 1u);
    }

    // Every signed BF16 pattern and every reachable E8M0 scale, including
    // the FP32 fallback below 15 and the sentinel for poisoned groups.
    unsigned mismatches = 0;
    for (unsigned i = 0; i < 248; ++i) {
        const unsigned a = i == 247 ? 255 : i + 1;
        const unsigned b = i == 0 ? 255 : 248 - i;
        const auto actual = fp8::scale_and_cast_bf16_pair(lo | (hi << 16), a, b);
        const auto expected = reference_byte(lo, a) | (reference_byte(hi, b) << 8);
        mismatches += actual != expected;
    }
    if (mismatches)
        atomicAdd(errors + 1, mismatches);
}

__global__ void check_octets(unsigned *errors) {
    // One octet per peak, with the two maxima in different lanes. Include
    // signed zeros, subnormals, all rounding boundaries, infinities and NaNs.
    const unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned lane = tid % 8, a = tid / 8, b = a ^ 0x3543u;
    uint4 words;
    float da[4], db[4];
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned x = (lane == 2 && j == 1 ? a : a / (1 + lane + j)) | ((j & 1) << 15);
        const unsigned y = (lane == 5 && j == 2 ? b : b / (1 + 8 - lane + j)) | ((lane & 1) << 15);
        reinterpret_cast<unsigned *>(&words)[j] = x | (y << 16);
        da[j] = bf16_value(x);
        db[j] = bf16_value(y);
    }
    const auto got = fp8::pack_paired_octet(words);
    const float sa = fp8::quant_scale(a << 16), sb = fp8::quant_scale(b << 16);
    if (got.exp_da != (__float_as_uint(sa) >> 23) || got.exp_db != (__float_as_uint(sb) >> 23) ||
        got.da != fp8::pack4(da[0], da[1], da[2], da[3], sa) ||
        got.db != fp8::pack4(db[0], db[1], db[2], db[3], sb))
        atomicAdd(errors + 2, 1u);
}

static void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

int main() {
    unsigned *errors;
    check(cudaMallocManaged(&errors, 3 * sizeof(unsigned)));
    check(cudaMemset(errors, 0, 3 * sizeof(unsigned)));
    check_pairs<<<256, 256>>>(errors);
    check(cudaGetLastError());
    check_octets<<<1024, 256>>>(errors);
    check(cudaGetLastError());
    check(cudaDeviceSynchronize());
    std::printf("SM103 dAB mismatches: scales %u/32768, pairs %u/16252928, packed lanes %u/262144\n",
                errors[0], errors[1], errors[2]);
    const bool failed = errors[0] || errors[1] || errors[2];
    check(cudaFree(errors));
    return failed;
}
