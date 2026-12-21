#pragma once
#include "fused/layout/shared_expert.h"

namespace weftmoe::sm100::block_fp8 {

using LocalExpert = layout::BlockShared<cute::TmaDescriptor>;

CUTLASS_DEVICE void timestamp(uint64_t *dst) {
    uint64_t clock;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(clock) :: "memory");
    *dst = clock;
}

// One BF16 K64 panel occupies exactly one E4M3 K128 panel. Use the same
// two-CTA phase counters even with two panels per barrier. No FP8 scales
// or other routed metadata are associated with these local tiles.
template <int M, int Parts, int Stages>
CUTLASS_DEVICE void load_shared(const LocalExpert &local, auto &s, auto &pipe,
                                const sched::TaskInfo &task, unsigned &stage, unsigned &phase) {
    using T = cutlass::bfloat16_t;
    const bool fc1 = task.block_phase == sched::BlockPhase::Linear1;
    const int member = side(), column = (task.n_cluster_idx * 2 + member) * 128;
    const int row = task.m_block_idx * M + member * task.get_umma_aligned_valid_m() / 2;
    for (unsigned k = 0; k < task.shape_k; k += 64 * Parts) {
        pipe.empty_barriers[stage].wait(phase ^ 1);
        auto *bar = &pipe.full_barriers[stage];
        if (cute::elect_one_sync()) {
            CUTLASS_PRAGMA_UNROLL
            for (int p = 0; p < Parts; ++p) {
                const int index = stage * Parts + p, c = k + 64 * p;
                if (threadIdx.x < 160) {
                    tma::copy<64, M / 2, 128, T>(fc1 ? &local.x : &local.mid_load, bar,
                        reinterpret_cast<T *>(s.smem_a[index]), c, row, 2);
                } else {
                    auto *dst = reinterpret_cast<T *>(s.smem_b[index]);
                    if (fc1)
                        tma::copy_nd<64, 128, 128, T, 5>(&local.w1, bar, dst, 2, c, 0, 0, column / 16, 0);
                    else
                        tma::copy_nd<64, 128, 128, T, 3>(&local.w2, bar, dst, 2, c, column, 0);
                }
                if (!member)
                    bar->arrive_and_expect_tx(2 * (threadIdx.x < 160 ? M / 2 : 128) * 128);
                else
                    bar->arrive(0u);
            }
        }
        __syncwarp();
        if (++stage == Stages) {
            stage = 0;
            phase ^= 1;
        }
    }
}

template <int Mode>
CUTLASS_DEVICE __nv_bfloat162 local_product(__nv_bfloat162 gate, __nv_bfloat162 up) {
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

template <int H, int I, int M, int Mode>
CUTLASS_DEVICE void store_shared(const LocalExpert &local, const auto &s, const sched::TaskInfo &task) {
    const int worker = threadIdx.x - 256, base = task.m_block_idx * M;
    if (task.block_phase == sched::BlockPhase::Linear1) {
        const int lane = worker % 8, col = (task.n_cluster_idx * 2 + side()) * 64 + lane * 8;
        for (int r = worker / 8; r < task.valid_m; r += 32) {
            auto g = *reinterpret_cast<const uint4 *>(s.output + expert_output_offset<M>(r, lane * 16));
            auto u = *reinterpret_cast<const uint4 *>(s.output + expert_output_offset<M>(r, lane * 16 + 8));
            if (local.gate_up) {
                auto *dst = local.gate_up + int64_t(base + r) * (2 * I) + col;
                *reinterpret_cast<uint4 *>(dst) = g;
                *reinterpret_cast<uint4 *>(dst + I) = u;
            }
            uint4 out;
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < 4; ++j)
                reinterpret_cast<__nv_bfloat162 *>(&out)[j] = local_product<Mode>(
                    reinterpret_cast<__nv_bfloat162 *>(&g)[j], reinterpret_cast<__nv_bfloat162 *>(&u)[j]);
            *reinterpret_cast<uint4 *>(local.mid + int64_t(base + r) * I + col) = out;
        }
        ptx::fence_async_global();
    } else {
        const int c = worker % 16 * 8, col = (task.n_cluster_idx * 2 + side()) * 128 + c;
        for (int r = worker / 16; r < task.valid_m; r += 16)
            *reinterpret_cast<uint4 *>(local.output + int64_t(base + r) * H + col) =
                *reinterpret_cast<const uint4 *>(s.output + expert_output_offset<M>(r, c));
    }
    ptx::sync_aligned(256, 1);
}

} // namespace weftmoe::sm100::block_fp8
