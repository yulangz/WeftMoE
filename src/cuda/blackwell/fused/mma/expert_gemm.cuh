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

// Layout written by store_expert_atom and consumed by the 2-D TMA store.
template <int M> CUTLASS_DEVICE int expert_output_offset(int row, int col) {
    return (col / 64 * M + row) * 64 + ((col % 64) ^ ((row % 8) * 8));
}

// A K128 stage carries four E8M0 exponents for the four K32 MMA instructions.
// dGrad reads the original block-scaled weights through an MN-major descriptor.
template <bool Trans, int M, class Storage>
CUTLASS_DEVICE void issue_block_fp8(Storage &s, unsigned stage, unsigned acc, bool accumulate,
                                   unsigned valid_m) {
    using namespace cute::UMMA;
    using F8 = cutlass::float_e4m3_t;
    using Copy = cute::SM100_UTCCP_4x32dp128bit_2cta;
    constexpr auto major = Trans ? Major::MN : Major::K;
    constexpr unsigned sf = M == 256 ? M : 2 * M;
    if (cute::elect_one_sync()) {
        auto w = mma::sm100::make_umma_desc<major, 128, 128, 128>(s.smem_b[stage], 0, 0);
        auto a = mma::sm100::make_umma_desc<Major::K, M / 2, 128, 128>(s.smem_a[stage], 0, 0);
        auto instr = make_instr_desc_block_scaled<F8, F8, float, cutlass::float_ue8m0_t, 256, M, major, Major::K>();
        mma::sm100::update_instr_desc_with_umma_n(instr, valid_m);
        Copy::copy(mma::sm100::make_sf_desc(s.smem_sfb[stage]), sf);
        CUTLASS_PRAGMA_UNROLL
        for (int i = 0; i < (M + 127) / 128; ++i)
            Copy::copy(mma::sm100::make_sf_desc(s.smem_sfa[stage] + 128 * i), sf + 4 + 4 * i);

        const auto base = w.lo;
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
            w.lo = mma::sm100::advance_umma_desc_lo<major, 128, 128, uint8_t>(base, 0, j * 32);
            ptx::SM100_MMA_MXF8_2x1SM_SS::fma(w, a, acc * M, accumulate || j,
                mma::sm100::make_runtime_instr_desc_with_sf_id(instr, j, j), sf, sf + 4);
            a.lo += 2;
        }
    }
}

// One CTA owns 128 output channels. Together the pair covers the token tile.
// BF16 dGrad reads the original [output,input] weight with an MN-major descriptor.
enum class ExpertFormat { BF16, NVFP4, BlockFP8 };

template <ExpertFormat Format, uint32_t M, uint32_t PanelK, uint32_t MainStages, bool Backward = false,
          uint32_t SharedSlot = 0,
          class Scheduler, class Storage, class Pipeline, class Observer = decltype(nullptr)>
CUTLASS_DEVICE void expert_gemm(Scheduler &scheduler, Storage &storage, Pipeline &pipeline, Observer observe = nullptr) {
    using namespace cute::UMMA;
    constexpr bool RoutedFP4 = Format == ExpertFormat::NVFP4, RoutedFP8 = Format == ExpertFormat::BlockFP8;
    constexpr bool TransposeWeight = Backward && !RoutedFP4;
    static_assert(!SharedSlot || (!Backward && ((RoutedFP4 && PanelK == 256) || (RoutedFP8 && PanelK == 128))));
    constexpr int accumulators = RoutedFP8 && M == 256 ? 1 : 2;
    uint32_t iteration = 0;
    // The operand rings may have different depths. The TMEM accumulators
    // remain live across the phase change, so their iteration never resets.
    auto compute = [&]<bool WeightGrad, uint32_t Stages, bool Local = false>(auto &s, auto &operands, uint32_t &stage,
                                                        uint32_t &phase, const auto &task) {
        // K256 NVFP4, K128 FP8 and K64 BF16 rows each occupy 128 bytes.
        // Only the logical operand type changes, never the ring phase or TMEM slot.
        constexpr bool FP4 = RoutedFP4 && !Local, BlockFP8 = RoutedFP8 && !Local;
        constexpr uint32_t K = Local ? 64 : PanelK;
        auto operand = [](auto *p) {
            if constexpr (Local)
                return reinterpret_cast<cutlass::bfloat16_t *>(p);
            else
                return p;
        };
        constexpr auto act_major = WeightGrad ? Major::MN : Major::K;
        constexpr auto weight_major = TransposeWeight ? Major::MN : Major::K;
        constexpr uint32_t swizzle = FP4 ? K / 2 : 128;
        constexpr uint32_t atom_k = BlockFP8 ? 128 : FP4 ? K / 2 : 64;
        using Tile = ExpertTile<FP4, M, K>;
        constexpr uint32_t slots = Tile::slots;
        static_assert(!FP4 || (!TransposeWeight && slots > 0));
        auto instr = [] {
            if constexpr (FP4)
                return make_instr_desc_block_scaled<cutlass::float_e2m1_t, cutlass::float_e2m1_t, float,
                                                    cutlass::float_ue4m3_t, 256, M, Major::K, Major::K>();
            else
                return make_instr_desc<cutlass::bfloat16_t, cutlass::bfloat16_t, float, 256, M, weight_major, act_major>();
        }();
        auto act = mma::sm100::make_umma_desc<act_major, M / 2, atom_k, swizzle>(operand(s.smem_a[0]), 0, 0);
        auto weight = mma::sm100::make_umma_desc<weight_major, 128, atom_k, swizzle>(operand(s.smem_b[0]), 0, 0);
        const uint32_t act_base = act.lo, weight_base = weight.lo;
        constexpr int k_tiles = [] {
            if constexpr (RoutedFP8) return Storage::k_tiles;
            else return 1;
        }();
        mma::sm100::update_instr_desc_with_umma_n(instr, task.get_umma_aligned_valid_m());
        if constexpr (BlockFP8)
            if (!task.shape_k)
                return;
        auto acc = iteration % accumulators;
        pipeline.tmem_empty_barriers[acc].wait(((iteration++ / accumulators) & 1) ^ 1);
        ptx::tcgen05_after_thread_sync();
        const auto blocks = task.shape_k / K;
#pragma unroll 2
        for (uint32_t block = 0; block < blocks; ++block) {
            auto part = block % k_tiles;
            if (!part) {
                operands.full_barriers[stage].wait(phase);
                ptx::tcgen05_after_thread_sync();
            }
            if constexpr (!std::is_same_v<Observer, decltype(nullptr)>) {
                if (block == 0 || block + 1 == blocks) observe(task, block == 0);
            }
            if constexpr (BlockFP8) {
                static_assert(K == 128 && M % 16 == 0);
                if (TransposeWeight && M != 256 && !task.is_wgrad())
                    issue_block_fp8<true, M>(s, stage * k_tiles + part, acc, block != 0, task.get_umma_aligned_valid_m());
                else
                    issue_block_fp8<false, M>(s, stage * k_tiles + part, acc, block != 0, task.get_umma_aligned_valid_m());
            } else if (cute::elect_one_sync()) {
                const uint32_t index = stage * k_tiles + part;
                const uint32_t a = act_base + index * sizeof(s.smem_a[0]) / 16;
                const uint32_t b = weight_base + index * sizeof(s.smem_b[0]) / 16;
                if constexpr (FP4) {
                    constexpr uint32_t scale_m = Tile::scale_rows;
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
                        weight.lo =
                            mma::sm100::advance_umma_desc_lo<weight_major, 128, swizzle, cutlass::bfloat16_t>(b, 0, k);
                        ptx::SM100_MMA_F16BF16_2x1SM_SS::fma(weight, act, acc * M, block || k,
                                                             uint64_t(static_cast<uint32_t>(instr)) << 32);
                    }
                }
            }
            __syncwarp();
            if (part + 1 < k_tiles && block + 1 < blocks)
                continue;
            cutlass::arch::umma_arrive_multicast_2x1SM(reinterpret_cast<uint64_t *>(&operands.empty_barriers[stage]),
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
    };
    uint32_t stage = 0, phase = 0, dw_stage = 0, dw_phase = 0;
    typename Scheduler::task_info_t task;
    while (scheduler.get_next_task(task)) {
        if constexpr (SharedSlot != 0) {
            if (task.local_expert_idx == SharedSlot) {
                compute.template operator()<false, MainStages, true>(storage, pipeline, stage, phase, task);
                continue;
            }
        }
        if constexpr (Backward && !RoutedFP4 && !RoutedFP8) {
            if (task.is_wgrad()) {
                constexpr auto depth = std::extent_v<decltype(storage.dw_pipe.full_barriers)>;
                compute.template operator()<true, depth>(storage.dw, storage.dw_pipe, dw_stage, dw_phase, task);
            } else {
                compute.template operator()<false, MainStages>(storage.main, pipeline, stage, phase, task);
            }
        } else if constexpr (Backward && RoutedFP4) {
            compute.template operator()<false, MainStages>(storage.main, pipeline, stage, phase, task);
        } else {
            compute.template operator()<false, MainStages>(storage, pipeline, stage, phase, task);
        }
    }
    if (iteration)
        pipeline.tmem_empty_barriers[(iteration - 1) % accumulators].wait(((iteration - 1) / accumulators) & 1);
}
} // namespace weftmoe::sm100
