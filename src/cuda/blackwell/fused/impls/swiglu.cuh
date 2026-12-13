#pragma once
#include "fused/common/math.cuh"
#include <cuda_bf16.h>

namespace weftmoe::sm100 {
struct SwiGLUValues {
    float2 sigmoid, silu, activation, weighted;
};

// Both the forward result and its backward rematerialization start with the
// same BF16 gate/up and FP32 route weight, including the rounding of each
// multiply.
template <bool FastMath = true, float Clamp = __builtin_inff()>
CUTLASS_DEVICE SwiGLUValues swiglu(__nv_bfloat162 gate, __nv_bfloat162 up, float2 weight) {
    if constexpr (Clamp != __builtin_inff()) {
        gate = __hmin2(gate, {Clamp, Clamp});
        up = __hmin2(__hmax2(up, {-Clamp, -Clamp}), {Clamp, Clamp});
    }
    const auto a = __bfloat1622float2(gate);
    const float2 exp_neg = {FastMath ? __expf(-a.x) : expf(-a.x), FastMath ? __expf(-a.y) : expf(-a.y)};
    const auto denom = __fadd2_rn({1.f, 1.f}, exp_neg);
    const float2 sigmoid = {FastMath ? math::fast_rcp(denom.x) : 1.f / denom.x,
                            FastMath ? math::fast_rcp(denom.y) : 1.f / denom.y};
    const float2 silu = FastMath ? __fmul2_rn(a, sigmoid) : make_float2(a.x / denom.x, a.y / denom.y);
    const auto activation = __fmul2_rn(silu, __bfloat1622float2(up));
    return {sigmoid, silu, activation, __fmul2_rn(activation, weight)};
}
struct SwiGLUGradient {
    __nv_bfloat162 da, db;
};

template <bool Quantized>
CUTLASS_DEVICE SwiGLUGradient swiglu_gradient(float2 du, float weight, __nv_bfloat162 gate, __nv_bfloat162 up,
                                              const SwiGLUValues &value) {
    const auto weighted = __fmul2_rn(du, {weight, weight});
    const auto a = __bfloat1622float2(gate);
    const auto b = __bfloat1622float2(up);
    const float2 one{1.f, 1.f};
    const auto complement = __fadd2_rn(one, {-value.sigmoid.x, -value.sigmoid.y});
    const auto deriv = Quantized ? __fadd2_rn(one, __fmul2_rn(a, complement)) : __ffma2_rn(a, complement, one);
    const auto da = __fmul2_rn(__fmul2_rn(weighted, b), __fmul2_rn(value.sigmoid, deriv));
    return {__float22bfloat162_rn(da), __float22bfloat162_rn(__fmul2_rn(weighted, value.silu))};
}
} // namespace weftmoe::sm100
