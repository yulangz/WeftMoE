#pragma once
#include "fused/mma/expert_gemm.cuh"
#include "fused/ptx/tma.cuh"

namespace weftmoe::sm100 {
template <bool FP4, int M>
CUTLASS_DEVICE void read_gradient_tile(cutlass::bfloat16_t *output, unsigned acc, unsigned rows, unsigned epi,
                                       unsigned lane, float scale, unsigned first_row) {
    for (unsigned r = 0; r < rows; r += 8) {
        uint32_t v[8], addr = acc * M + first_row + r;
        cute::SM100_TMEM_LOAD_16dp256b1x::copy(addr, v[0], v[1], v[2], v[3]);
        cute::SM100_TMEM_LOAD_16dp256b1x::copy(addr | 0x00100000, v[4], v[5], v[6], v[7]);
        cutlass::arch::fence_view_async_tmem_load();
        if constexpr (FP4) {
#pragma unroll
            for (int j = 0; j < 8; ++j)
                v[j] = __float_as_uint(__uint_as_float(v[j]) * scale);
        }
        store_expert_atom<M>(output, first_row + r, epi, lane, v);
    }
}

template <int M>
CUTLASS_DEVICE void store_gradient_rows(const cute::TmaDescriptor *desc, cutlass::bfloat16_t *output, unsigned col,
                                        unsigned row, unsigned rows) {
    cute::tma_store_fence();
    for (unsigned r = 0; r < rows; r += 128) {
        cute::SM90_TMA_STORE_2D::copy(desc, output + r * 64, col, row + r);
        cute::SM90_TMA_STORE_2D::copy(desc, output + (M + r) * 64, col + 64, row + r);
    }
    cute::tma_store_arrive();
}

// The scheduler warp reserves both dW phases from one monotonic counter.
template <int H, int I, int E, int M> CUTLASS_DEVICE sched::TaskInfo claim_wgrad(const int *ends, uint32_t *counter) {
    constexpr int rows2 = (H + M - 1) / M, cols2 = (I + 255) / 256, rows1 = (2 * I + M - 1) / M,
                  cols1 = (H + 255) / 256;
    constexpr int boundary = E * rows2 * cols2;
    unsigned ticket = 0;
    if (ptx::get_lane_idx() == 0)
        ticket = ptx::atomic_add(counter, 1u);
    ticket = ptx::exchange(ticket, 0);
    if (ticket >= boundary + E * rows1 * cols1)
        return {};
    const bool fc2 = ticket < boundary;
    const int id = fc2 ? ticket : ticket - boundary;
    const int cols = fc2 ? cols2 : cols1, rows = fc2 ? rows2 : rows1, expert = id / (rows * cols);
    const int r = id / cols % rows, start = expert ? ends[expert - 1] : 0;
    return {fc2 ? sched::BlockPhase::Weight2 : sched::BlockPhase::Weight1,
            unsigned(expert),
            unsigned(r),
            id % unsigned(cols),
            unsigned(start),
            unsigned(min(M, (fc2 ? H : 2 * I) - r * M)),
            unsigned(fc2 ? I : H),
            unsigned(ends[expert] - start)};
}

template <bool FP4, int H, int I, int M, int K, class Storage, class Map, class Barrier>
CUTLASS_DEVICE void load_wgrad(const sched::TaskInfo &t, Storage &s, const Map &map, Barrier *barrier, int warp,
                               int peer, int stage, int token) {
    const bool fc2 = t.block_phase == sched::BlockPhase::Weight2;
    int c = warp ? (2 * t.n_cluster_idx + peer) * 128 : t.m_block_idx * M + peer * t.valid_m / 2;
    auto *dst = warp ? s.smem_b[stage] : s.smem_a[stage];
    if constexpr (FP4) {
        static_assert(K == 128);
        if (warp)
            tma::copy_nd<64, 128, 64, uint8_t, 3>(&map.w, barrier, dst, 2, 0, c, token / 128);
        else
            tma::copy_nd<64, M / 2, 64, uint8_t, 3>(&map.dy, barrier, dst, 2, 0, c, token / 128);
        const int width = warp ? (fc2 ? I : H) : (fc2 ? H : 2 * I);
        tma::copy_nd<128, 1, 0, uint32_t, 3>(warp ? &map.sw : &map.sdy, barrier,
                                             warp ? s.smem_sfb[stage] : s.smem_sfa[stage], 2, 0, 0,
                                             (token / 128) * (width / 128) + c / 128);
    } else {
        if (warp)
            tma::copy<128, K, 128>(&map.w, barrier, dst, c, token, 2);
        else
            tma::copy<M / 2, K, 128>(&map.dy, barrier, dst, c, token, 2);
    }
}

} // namespace weftmoe::sm100
