// Adapted from DeepSeek MegaMoE (MIT), see ../LICENSE-DeepSeek.
// Two-CTA expert GEMM shared by routed forward and activation gradients.
#pragma once
#include "fused/common/tma_copy.cuh"
#include "fused/common/utils.cuh"
#include "fused/mma/sm100.cuh"
#include "fused/ptx/tcgen05.cuh"
#include "fused/scheduler/mega_moe.cuh"

namespace weftmoe::sm100 {

template <bool FP4, uint32_t M, uint32_t K> struct ExpertTile {
    static constexpr uint32_t scale_rows = (M + 127) / 128 * 128;
    static constexpr uint32_t scale_cols = scale_rows / 32 + 4;
    static constexpr uint32_t slots = FP4 ? math::constexpr_min(K / 64, (512 - 2 * M) / scale_cols) : 0;
    static constexpr uint32_t tmem_cols = utils::get_num_aligned_tmem_cols<2 * M + slots * scale_cols>();
};

// Transpose an eight-token TMEM fragment into the 128-byte swizzled BF16 output tile.
template <int Rows, class Element, class Values>
CUTLASS_DEVICE void store_expert_atom(Element *base, uint32_t row, uint32_t warp, uint32_t lane, const Values &v) {
    auto *dst = reinterpret_cast<cutlass::bfloat16_t *>(base) + (warp / 2) * Rows * 64 + (row + lane % 8) * 64 +
                (((warp % 2) * 4 + lane / 8) ^ (lane % 8)) * 8;
    ptx::SM90_U32x4_STSM_T<uint32_t>::copy(
        math::cast_into_bf16_and_pack(v[0], v[1]), math::cast_into_bf16_and_pack(v[2], v[3]),
        math::cast_into_bf16_and_pack(v[4], v[5]), math::cast_into_bf16_and_pack(v[6], v[7]), dst);
}

// One CTA owns 128 output channels. Together the pair covers the token tile.
// BF16 dGrad reads the original [output,input] weight with an MN-major descriptor.
template <bool FP4, uint32_t M, uint32_t K, uint32_t Stages, bool TransposeWeight = false, bool MixedGradients = false,
          class Scheduler, class Storage, class Pipeline>
CUTLASS_DEVICE void expert_gemm(Scheduler &scheduler, Storage &s, Pipeline &pipeline) {
    using namespace cute::UMMA;
    constexpr auto act_major = Major::K;
    constexpr auto weight_major = TransposeWeight ? Major::MN : Major::K;
    constexpr uint32_t swizzle = FP4 ? K / 2 : 128;
    constexpr uint32_t atom_k = FP4 ? K / 2 : 64;
    using Tile = ExpertTile<FP4, M, K>;
    constexpr uint32_t scale_m = Tile::scale_rows, slots = Tile::slots;
    static_assert(!FP4 || (!TransposeWeight && slots > 0));
    auto instr = [] {
        if constexpr (FP4)
            return make_instr_desc_block_scaled<cutlass::float_e2m1_t, cutlass::float_e2m1_t, float,
                                                cutlass::float_ue4m3_t, 256, M, Major::K, Major::K>();
        else
            return make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float, 256, M, weight_major, act_major>();
    }();
    auto act = mma::sm100::make_umma_desc<act_major, M / 2, atom_k, swizzle>(s.smem_a[0], 0, 0);
    auto weight = mma::sm100::make_umma_desc<weight_major, 128, atom_k, swizzle>(s.smem_b[0], 0, 0);
    const auto dg_act = act;
    auto dw_act = act;
    if constexpr (MixedGradients && !FP4)
        dw_act = mma::sm100::make_umma_desc<Major::MN, M / 2, 64, 128>(s.smem_a[0], 0, 0);
    const uint32_t act_base = act.lo, weight_base = weight.lo;
    uint32_t stage = 0, phase = 0, iteration = 0;
    typename Scheduler::task_info_t task;
    while (scheduler.get_next_task(task)) {
        bool dw = false;
        if constexpr (MixedGradients && !FP4) {
            dw = task.is_wgrad();
            instr.b_major_ = uint32_t(dw ? Major::MN : Major::K);
            act = dw ? dw_act : dg_act;
        }
        mma::sm100::update_instr_desc_with_umma_n(instr, task.get_umma_aligned_valid_m());
        const auto acc = iteration % 2;
        pipeline.tmem_empty_barriers[acc].wait(((iteration++ / 2) & 1) ^ 1);
        ptx::tcgen05_after_thread_sync();
        const auto blocks = task.shape_k / K;
#pragma unroll 2
        for (uint32_t block = 0; block < blocks; ++block) {
            pipeline.full_barriers[stage].wait(phase);
            ptx::tcgen05_after_thread_sync();
            const uint32_t a = (dw ? dw_act.lo : act_base) + stage * sizeof(s.smem_a[0]) / 16;
            const uint32_t b = weight_base + stage * sizeof(s.smem_b[0]) / 16;
            if (cute::elect_one_sync()) {
                if constexpr (FP4) {
                    constexpr uint32_t sa = 2 * M, sb = sa + slots * (scale_m / 32);
                    auto sf = mma::sm100::make_sf_desc(nullptr);
                    using Copy = cute::SM100_UTCCP_4x32dp128bit_2cta;
#pragma unroll
                    for (uint32_t base = 0; base < K / 64; base += slots) {
#pragma unroll
                        for (uint32_t j = 0; j < slots && base + j < K / 64; ++j) {
#pragma unroll
                            for (uint32_t i = 0; i < scale_m / 128; ++i) {
                                mma::sm100::replace_smem_desc_addr(sf,
                                                                   s.smem_sfa[stage] + (base + j) * scale_m + i * 128);
                                Copy::copy(sf, sa + j * (scale_m / 32) + i * 4);
                            }
                            mma::sm100::replace_smem_desc_addr(sf, s.smem_sfb[stage] + (base + j) * 128);
                            Copy::copy(sf, sb + j * 4);
                        }
#pragma unroll
                        for (uint32_t j = 0; j < slots && base + j < K / 64; ++j) {
                            act.lo = a + (base + j) * 2;
                            weight.lo = b + (base + j) * 2;
                            ptx::SM100_MMA_NVF4_2x1SM_SS::fma(
                                weight, act, acc * M, block || base + j,
                                mma::sm100::make_runtime_instr_desc_with_sf_id(instr, 0, 0), sb + j * 4,
                                sa + j * (scale_m / 32));
                        }
                    }
                } else {
                    static_assert(K == 64);
#pragma unroll
                    for (uint32_t k = 0; k < K; k += 16) {
                        act.lo =
                            mma::sm100::advance_umma_desc_lo<act_major, M / 2, swizzle, cutlass::bfloat16_t>(a, 0, k);
                        if constexpr (MixedGradients) {
                            if (dw)
                                act.lo =
                                    mma::sm100::advance_umma_desc_lo<Major::MN, M / 2, swizzle, cutlass::bfloat16_t>(
                                        a, 0, k);
                        }
                        weight.lo =
                            mma::sm100::advance_umma_desc_lo<weight_major, 128, swizzle, cutlass::bfloat16_t>(b, 0, k);
                        ptx::SM100_MMA_F16BF16_2x1SM_SS::fma(weight, act, acc * M, block || k,
                                                             uint64_t(static_cast<uint32_t>(instr)) << 32);
                    }
                }
            }
            __syncwarp();
            cutlass::arch::umma_arrive_multicast_2x1SM(reinterpret_cast<uint64_t *>(&pipeline.empty_barriers[stage]),
                                                       3);
            if (block + 1 == blocks)
                cutlass::arch::umma_arrive_multicast_2x1SM(
                    reinterpret_cast<uint64_t *>(&pipeline.tmem_full_barriers[acc]), 3);
            __syncwarp();
            if (++stage == Stages) {
                stage = 0;
                phase ^= 1;
            }
        }
    }
    if (iteration)
        pipeline.tmem_empty_barriers[(iteration - 1) % 2].wait(((iteration - 1) / 2) & 1);
}
} // namespace weftmoe::sm100
