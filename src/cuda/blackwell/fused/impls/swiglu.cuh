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
// All routed formats share the same BF16 local expert. Standalone SiLU
// rounds before the multiply. Fused Inductor (3/4) and TE (5/6) round once
// and use div.full and div.rn respectively.
template <int Mode>
CUTLASS_DEVICE __nv_bfloat162 shared_swiglu(__nv_bfloat162 gate, __nv_bfloat162 up) {
    const auto g = __bfloat1622float2(gate);
    auto silu = [](float x) {
        const float denom = 1.f + expf(-x);
        if constexpr (Mode >= 5)
            return __fdiv_rn(x, denom);
        if constexpr (Mode >= 3) {
            float y;
            asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(x), "f"(denom));
            return y;
        } else
            return x / denom;
    };
    const float2 f = {silu(g.x), silu(g.y)};
    if constexpr (Mode >= 3)
        return __float22bfloat162_rn(__fmul2_rn(f, __bfloat1622float2(up)));
    return __hmul2(__float22bfloat162_rn(f), up);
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
