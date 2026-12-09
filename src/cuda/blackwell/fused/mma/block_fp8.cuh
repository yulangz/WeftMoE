#pragma once
#include "fused/mma/expert_gemm.cuh"
#include "fused/layout/block_fp8.h"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

namespace weftmoe::sm100::block_fp8 {
using BF = __nv_bfloat16;
using F8 = cutlass::float_e4m3_t;
using Barrier = cutlass::arch::ClusterTransactionBarrier;
using Maps = TensorMaps<cute::TmaDescriptor>;
using Args = Arguments<BF>;

struct alignas(16) PackedRows {
    F8 tile[128][144];
    uint32_t scale[128];

    // Transpose the 32-by-4 row index so a lane can read four adjacent channels
    // from each of four logical rows without serializing a whole shared bank.
    CUTLASS_DEVICE static int physical(int row) { return (row % 4) * 32 + row / 4; }
};

template <int M, bool Back> struct EpilogueTile {
    alignas(1024) cutlass::bfloat16_t output[M * 128];
};
template <int M> struct EpilogueTile<M, true> {
    struct Stripe {
        float value[32][128];
        BF da[32][128], db[32][128];
    };
    union alignas(1024) {
        Stripe stripe;
        PackedRows x_rows;
    };
    alignas(1024) cutlass::bfloat16_t output[M * 128];
};

template <int M, bool Back>
struct alignas(1024) Storage : EpilogueTile<M, Back> {
    static constexpr int rows = M, sf_rows = (M + 127) / 128 * 128;
    // Reserve shared storage for dispatch and the epilogue before sizing the K pipeline.
    static constexpr int stage_bytes = (M / 2 + 128) * 128 + (sf_rows + 128) * 4 + 16;
    static constexpr int stages =
        Back ? 4 : math::constexpr_min(8, (229376 - 24 * 1024 - M * 128 * 2) / stage_bytes);
    alignas(1024) uint8_t smem_a[stages][M / 2 * 128], smem_b[stages][128 * 128];
    alignas(16) uint32_t smem_sfa[stages][sf_rows], smem_sfb[stages][128];
    Barrier full_barriers[stages], empty_barriers[stages], tmem_full_barriers[2], tmem_empty_barriers[2];
    Barrier pull[4], tasks_full[2], tasks_empty[2], returned;
    sched::TaskInfo tasks[2];
    uint32_t tmem;
    union alignas(16) {
        unsigned counts[2048];
        uint8_t dispatch_rows[4 * 4096];
        PackedRows dy;
        BF dy_rows[Back ? 2 : 1][32][136];
    };
};

CUTLASS_DEVICE int side() {
    return cute::block_rank_in_cluster();
}

struct Matrix {
    const uint8_t *hi;
    const float *scale;
    int height, width, expert, span;
    CUTLASS_DEVICE float sf(int row, int col) const {
        return scale[(int64_t(expert) * (height / 32) + row / 32) * (width / 32) + col / 32];
    }
};

template <bool Back, int H, int I>
CUTLASS_DEVICE void load(auto &s, const Maps &maps, const Args &a, const sched::TaskInfo &t, int k, int stage,
                         bool weight, int data_row, int sf_block) {
    using Tile = std::remove_reference_t<decltype(s)>;
    constexpr int M = Tile::rows, SF = Tile::sf_rows;
    bool first = t.block_phase == sched::BlockPhase::Linear1,
         dw2 = t.block_phase == sched::BlockPhase::Weight2;
    bool dw = t.is_wgrad(), pair = !Back && first;
    bool fc1 = dw ? !dw2 : Back != first;
    Matrix w = fc1 ? Matrix{a.hi1, a.sw1, 2 * I, H, int(t.local_expert_idx), I / 2}
                   : Matrix{a.hi2, a.sw2, H, I, int(t.local_expert_idx), H / 2};
    auto *bar = &s.full_barriers[stage];
    int lane = threadIdx.x % 32, peer = side(), n = (t.n_cluster_idx * 2 + peer) * 128;
    if (pair)
        n = t.n_cluster_idx * 128;
    if (!dw && n >= (Back ? w.width : w.height))
        n = 0;
    if (weight) {
        auto *wm = dw ? (dw2 ? &maps.ut : &maps.xt) : fc1 ? maps.w1 : maps.w2;
        if (!dw) {
            // A logical 128x128 tile has sixteen E8M0 exponents. Each quad
            // packs a word for one output group, then the warp fans out those
            // words in UTCCP row order. FC1 interleaves gate/up in groups of 8.
            int group = (lane / 4) % 4;
            int channel = pair ? n + peer * 64 + (group % 2) * 32 + (group / 2) * I : n + group * 32;
            int kc = k * 128 + (lane % 4) * 32;
            float sf = Back ? w.sf(kc, channel) : w.sf(channel, kc);
            uint32_t word = (__float_as_uint(sf) >> 23) << (8 * (lane % 4));
            word |= __shfl_xor_sync(~0u, word, 1);
            word |= __shfl_xor_sync(~0u, word, 2);
            uint4 words;
            CUTLASS_PRAGMA_UNROLL
            for (int q = 0; q < 4; ++q) {
                int g = pair ? q / 2 + ((lane & 8) ? 2 : 0) : q;
                reinterpret_cast<uint32_t *>(&words)[q] = __shfl_sync(~0u, word, g * 4);
            }
            *reinterpret_cast<uint4 *>(s.smem_sfb[stage] + lane * 4) = words;
            cutlass::arch::fence_view_async_shared();
        }
        __syncwarp();
        if (lane)
            return;
        int width = dw2 ? I : H;
        if (dw && n >= width)
            n = 0;
        if (pair) {
            int col = n + peer * 64;
            int domain = w.hi && col >= w.span;
            tma::copy_nd<128, 128, 128, uint8_t, 5>(wm + domain, bar, s.smem_b[stage], 2, k * 128, 0, 0,
                                                    (col - domain * w.span) / 8, w.expert);
        } else {
            // Use half-tile loads for layouts whose die boundary can fall inside K128.
            auto copy_rows = [&](auto row_count) {
                constexpr int rows = decltype(row_count)::value;
                CUTLASS_PRAGMA_UNROLL
                for (int off = 0; off < 128; off += rows) {
                    int r = (dw ? k * width + n : Back ? k * 128 : n) + off;
                    int domain = 0;
                    if (!dw) {
                        if (w.hi) {
                            domain = (r / w.span) % 2;
                            r = w.expert * (w.height / 2) + r / (2 * w.span) * w.span + r % w.span;
                        } else
                            r += w.expert * w.height;
                    }
                    tma::copy<128, rows, 128>(wm + domain, bar, s.smem_b[stage] + off * 128,
                                              dw     ? 0
                                              : Back ? n
                                                     : k * 128,
                                              r, 2);
                }
            };
            if (dw || !w.hi || w.span % 128 == 0)
                copy_rows(cute::Int<128>{});
            else
                copy_rows(cute::Int<64>{});
        }
        if (dw)
            tma::copy<128, 1, 0>(dw2 ? &maps.ut_sf : &maps.xt_sf, bar, s.smem_sfb[stage], 0,
                                 k * (width / 128) + n / 128, 2);
        if (!peer)
            bar->arrive_and_expect_tx(2 * (128 * 128 + 512 * int(dw)));
        else
            bar->arrive(0u);
    } else if (!lane) {
        auto *am = dw ? (dw2 ? &maps.dyt : &maps.dat) : first ? &maps.first : &maps.second;
        auto *as = dw ? (dw2 ? &maps.dyt_sf : &maps.dat_sf) : first ? &maps.first_sf : &maps.second_sf;
        int width = dw ? (dw2 ? H : 2 * I) : first ? H : Back ? 2 * I : I;
        int row = dw ? k * width + t.m_block_idx * M : data_row;
        int sf_tile = dw ? k * (width / 128) + t.m_block_idx : sf_block * (width / 128) + k;
        tma::copy<128, M / 2, 128>(am, bar, s.smem_a[stage], dw ? 0 : k * 128,
                                   row + peer * t.get_umma_aligned_valid_m() / 2, 2);
        tma::copy<SF, 1, 0>(as, bar, s.smem_sfa[stage], 0, sf_tile, 2);
        if (!peer)
            bar->arrive_and_expect_tx(2 * (M / 2 * 128 + SF * 4));
        else
            bar->arrive(0u);
    }
}

CUTLASS_DEVICE void store_accum(auto &s, int offset, int valid_rows, float *dst, int stride) {
    int warp = (threadIdx.x - 256) / 32, lane = threadIdx.x % 32, c = warp % 4 * 32 + lane;
    for (int row = warp / 4 * 8; row < valid_rows; row += 16) {
        uint32_t x[8];
        cute::SM100_TMEM_LOAD_32dp32b8x::copy(s.tmem + offset + row, x[0], x[1], x[2], x[3], x[4], x[5], x[6],
                                              x[7]);
        cutlass::arch::fence_view_async_tmem_load();
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j)
            dst[int64_t(row + j) * stride + c] = __uint_as_float(x[j]);
    }
    ptx::tcgen05_before_thread_sync();
}
} // namespace weftmoe::sm100::block_fp8
