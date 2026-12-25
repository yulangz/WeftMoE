// Encode sixteen consecutive BF16 values, with one E4M3 block scale.
#pragma once
#include <cmath>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <type_traits>

namespace weft_nvfp4 {
struct alignas(8) Encoded {
    uint64_t pairs;
    uint8_t scale;
};

__device__ __forceinline__ float2 as_float2(__nv_bfloat162 v) { return __bfloat1622float2(v); }
__device__ __forceinline__ float2 as_float2(float2 v) { return v; }

template <bool ExactScale, bool ForwardWeight = false, class Pair>
__device__ __forceinline__ Encoded encode_block(const Pair (&v)[8], float layer, float inv_layer) {
    float maximum;
    if constexpr (std::is_same_v<Pair, __nv_bfloat162>) {
        __nv_bfloat162 largest = __habs2(v[0]);
#pragma unroll
        for (int j = 1; j < 8; ++j)
            largest = __hmax2(largest, __habs2(v[j]));
        auto mx = as_float2(largest);
        maximum = fmaxf(mx.x, mx.y);
    } else {
        maximum = 0;
#pragma unroll
        for (auto pair : v)
            maximum = fmaxf(maximum, fmaxf(fabsf(pair.x), fabsf(pair.y)));
    }
    // A rounded reciprocal can put an exact E4M3 midpoint on the wrong side.
    __nv_fp8_e4m3 sf(ExactScale ? __fdiv_rn(maximum, 6.f * layer) : maximum * (inv_layer * (1.f / 6.f)));
    float divisor = static_cast<float>(sf);
    float inv;
    asm("rcp.approx.ftz.f32 %0,%1;" : "=f"(inv) : "f"(fmaxf(divisor, 0x1p-9f)));
    const float2 in = {inv, inv}, neg = {-divisor, -divisor};
    uint64_t packed = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        float2 a = as_float2(v[j]);
        float2 q;
        if constexpr (ExactScale) {
            const float denominator = divisor * layer;
            q = denominator > 0.f ? make_float2(__fdiv_rn(a.x, denominator), __fdiv_rn(a.y, denominator))
                                  : make_float2(0.f, 0.f);
        } else {
            a = __fmul2_rn(a, {inv_layer, inv_layer});
            q = __fmul2_rn(a, in);
            q = __ffma2_rn(__ffma2_rn(neg, q, a), in, q);
        }
        uint8_t code = __nv_fp4x2_e2m1(q).__x;
        if constexpr (ForwardWeight && !ExactScale) {
            // Reciprocal refinement can lose the sign of zero and of overflowed
            // quotients.
            const uint32_t inputs = __float_as_uint(__bfloat1622float2(v[j]).x);
            const uint32_t second = __float_as_uint(__bfloat1622float2(v[j]).y);
            code = (code & 0x77) | ((inputs >> 28) & 8) | ((second >> 24) & 128);
        }
        packed |= uint64_t(code) << (8 * j);
    }
    if constexpr (ForwardWeight) {
        if (!sf.__x)
            packed = 0;
    }
    return {packed, sf.__x};
}

__device__ __forceinline__ int64_t sf_offset(int row, int group, int k) {
    return (((int64_t(row / 128) * (k / 64) + group / 4) * 128 + row % 32 * 4 + row % 128 / 32) * 4 + group % 4);
}

template <class Pair> __device__ __forceinline__ Encoded encode_gradient(const Pair (&values)[8], float scale) {
    if constexpr (std::is_same_v<Pair, float2>)
        return encode_block<true>(values, scale, 1.f / scale);
    return (__float_as_uint(scale) & 0x7fffff) == 0 ? encode_block<false>(values, scale, 1.f / scale)
                                                    : encode_block<true>(values, scale, 1.f / scale);
}

} // namespace weft_nvfp4
