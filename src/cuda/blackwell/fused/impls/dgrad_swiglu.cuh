#pragma once
#include "backward_quant.cuh"
#include "swiglu.cuh"
#include <cutlass/bfloat16.h>

namespace weftmoe::sm100 {
struct DgradState {
    const cutlass::bfloat16_t *ab;
    const float *gate;
    cutlass::bfloat16_t *u, *dab;
    float *partial;
    uint8_t *packed, *sf;
    float scale;
};

struct ActivationStripe {
    alignas(16) cutlass::bfloat16_t da[16 * 136], db[16 * 136];
    alignas(16) float u[16 * 136];
};

template <class Scalar>
CUTLASS_DEVICE void store_gradient_column(const Scalar *stripe, BackwardQuant::Packed output, int row, int width,
                                          int column, int lane, float scale) {
    using Pair = std::conditional_t<std::is_same_v<Scalar, float>, float2, __nv_bfloat162>;
    Pair pairs[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const auto *v = stripe + (2 * j) * 136 + lane;
        if constexpr (std::is_same_v<Scalar, float>)
            pairs[j] = {v[0], v[136]};
        else
            pairs[j] = __halves2bfloat162(reinterpret_cast<const __nv_bfloat16 *>(v)[0],
                                          reinterpret_cast<const __nv_bfloat16 *>(v)[136]);
    }
    auto q = weft_nvfp4::encode_gradient(pairs, scale);
    const int64_t base = int64_t(row / 128) * 128 * width / 16;
    const int group = row % 128 / 16;
    reinterpret_cast<uint64_t *>(output.d)[base + column * 8 + group] = q.pairs;
    output.sf[base + weft_nvfp4::sf_offset(column, group, 128)] = q.scale;
}

// Each lane owns one FP4 block. Eight adjacent lanes reduce a row's dGate
// contribution in a fixed order; the FC1 epilogue later sums channel tiles.
template <bool FP4, int M, int I>
CUTLASS_DEVICE void backward_activation(const DgradState &g, cutlass::bfloat16_t *tile, int row, int channel, int rows,
                                        unsigned tid, const BackwardQuant &quant, ActivationStripe *stripe) {
    using BF = cutlass::bfloat16_t;
    for (int r = tid / 8; r < rows; r += 16) {
        const int col = (tid % 8) * 16;
        const int64_t index = int64_t(row + r) * 2 * I + channel + col;
        const float gate = g.gate[row + r];
        alignas(16) BF da[16], db[16];
        alignas(16) __nv_bfloat162 u[8];
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            auto gate_pair = *reinterpret_cast<const __nv_bfloat162 *>(g.ab + index + j);
            auto up_pair = *reinterpret_cast<const __nv_bfloat162 *>(g.ab + index + I + j);
            const auto value = swiglu(gate_pair, up_pair, {gate, gate});
            if constexpr (FP4)
                *reinterpret_cast<float2 *>(stripe->u + (r % 16) * 136 + col + j) = value.weighted;
            else
                u[j / 2] = __float22bfloat162_rn(value.weighted);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                int c = col + j + t;
                const float du = float(tile[c / 64 * M * 64 + r * 64 + ((c % 64) ^ ((r % 8) * 8))]);
                const float a = float(g.ab[index + j + t]), b = float(g.ab[index + I + j + t]);
                const float sig = t ? value.sigmoid.y : value.sigmoid.x;
                const float deriv = FP4 ? __fadd_rn(1.f, __fmul_rn(a, 1.f - sig)) : fmaf(a, 1.f - sig, 1.f);
                da[j + t] = BF((du * gate * b) * (sig * deriv));
                db[j + t] = BF(du * gate * (t ? value.silu.y : value.silu.x));
                sum = __fadd_rn(sum, __fmul_rn(du, t ? value.activation.y : value.activation.x));
            }
        }
        BF *dst_da, *dst_db;
        if constexpr (FP4) {
            dst_da = stripe->da + (r % 16) * 136 + col;
            dst_db = stripe->db + (r % 16) * 136 + col;
        } else {
            dst_da = g.dab + index;
            dst_db = g.dab + index + I;
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            if constexpr (!FP4) {
                auto *dst = g.u + int64_t(row + r) * I + channel + col;
                reinterpret_cast<uint4 *>(dst)[j] = reinterpret_cast<const uint4 *>(u)[j];
            }
            reinterpret_cast<uint4 *>(dst_da)[j] = reinterpret_cast<uint4 *>(da)[j];
            reinterpret_cast<uint4 *>(dst_db)[j] = reinterpret_cast<uint4 *>(db)[j];
        }
        if constexpr (FP4) {
            const int barrier = 5 + (threadIdx.x / 128 - 2);
            ptx::sync_aligned(128, barrier);
            const int stripe_row = row + r / 16 * 16, c = channel + tid;
            store_gradient_column(stripe->da, quant.dab_t, stripe_row, 2 * I, c, tid, g.scale);
            store_gradient_column(stripe->db, quant.dab_t, stripe_row, 2 * I, I + c, tid, g.scale);
            store_gradient_column(stripe->u, quant.u_t, stripe_row, I, c, tid, quant.su);
            ptx::sync_aligned(128, barrier);
        }
        if constexpr (FP4) {
            for (int half = 0; half < 2; ++half) {
                auto &v = *reinterpret_cast<__nv_bfloat162(*)[8]>(half ? db : da);
                auto encoded = weft_nvfp4::encode_gradient(v, g.scale);
                int group = (channel + col + half * I) / 16;
                reinterpret_cast<uint64_t *>(g.packed)[int64_t(row + r) * (2 * I / 16) + group] = encoded.pairs;
                g.sf[weft_nvfp4::sf_offset(row + r, group, 2 * I)] = encoded.scale;
            }
        }
#pragma unroll
        for (int offset = 4; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffff, sum, offset, 8);
        if (!(tid % 8))
            g.partial[int64_t(row + r) * (I / 128) + channel / 128] = sum;
    }
}
} // namespace weftmoe::sm100
