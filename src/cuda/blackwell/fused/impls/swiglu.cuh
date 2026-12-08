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
template <bool Quantized>
CUTLASS_DEVICE float2 swiglu_gradient(float dy, float weight, float a, float b, float sig, float silu) {
    const float deriv = Quantized ? __fadd_rn(1.f, __fmul_rn(a, 1.f - sig)) : fmaf(a, 1.f - sig, 1.f);
    const float weighted = dy * weight;
    return {weighted * b * (sig * deriv), weighted * silu};
}
} // namespace weftmoe::sm100
