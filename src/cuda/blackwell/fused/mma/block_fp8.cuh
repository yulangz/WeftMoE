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
        uint32_t dab_words[32 * 128];
    };
    union alignas(1024) {
        Stripe stripe;
        PackedRows x_rows;
        // FC1 dGrad runs after the X transpose and in a separate epilogue
        // from the gate stripes. Reuse their 32 KiB even with five K stages.
        uint4 dx_rows[M * 128 / 8];
    };
    alignas(1024) cutlass::bfloat16_t output[M * 128];
};

template <bool Enabled> struct GateTapeStage {};
template <> struct GateTapeStage<true> {
    static constexpr int gate_rows = 32;
    static constexpr int chunks_per_plane = gate_rows * 128 / 8;
    alignas(1024) uint4 gate_tape[2][2 * chunks_per_plane];
    alignas(16) float route_weight[128];
};

template <bool Back, int KTiles, int Depth>
inline constexpr bool stage_gate_tape = Back && (!Depth || Depth * KTiles <= 4);

template <int M, bool Back, int KTiles = 1, int Depth = 0>
struct alignas(1024) TileData : EpilogueTile<M, Back>, GateTapeStage<stage_gate_tape<Back, KTiles, Depth>> {
    static constexpr bool stages_gate_tape = stage_gate_tape<Back, KTiles, Depth>;
    static constexpr int k_tiles = KTiles;
    static_assert(KTiles == 1 || KTiles == 2);
    static constexpr int rows = M, sf_rows = (M + 127) / 128 * 128;
    // Reserve shared storage for dispatch and the epilogue before sizing the K pipeline.
    static constexpr int stage_bytes = (M / 2 + 128) * 128 + (sf_rows + 128) * 4 + 16;
    static constexpr int default_slots =
        Back ? 4 : math::constexpr_min(8, (229376 - 24 * 1024 - M * 128 * 2) / stage_bytes);
    static constexpr int stages = Depth ? Depth : default_slots / KTiles;
    static constexpr int slots = stages * KTiles;
    alignas(1024) uint8_t smem_a[slots][M / 2 * 128], smem_b[slots][128 * 128];
    alignas(16) uint32_t smem_sfa[slots][sf_rows], smem_sfb[slots][128];
};

// Keep both sets of barrier phases alive across the handoff. Only the operand
// and output arrays overlap. Communication may still be producing X columns.
template <int Stages> struct Pipeline {
    Barrier full_barriers[Stages], empty_barriers[Stages], tmem_full_barriers[2], tmem_empty_barriers[2];
    Barrier tasks_full[2], tasks_empty[2];
    sched::TaskInfo tasks[2];

    CUTLASS_DEVICE void init(int tid, int parts) {
        if (tid < Stages) {
            full_barriers[tid].init(4 * parts);
            empty_barriers[tid].init(1);
        }
        if (tid < 2) {
            tasks_full[tid].init(1);
            tasks_empty[tid].init(512);
            tmem_full_barriers[tid].init(1);
            tmem_empty_barriers[tid].init(512);
        }
    }
};

// dY rows are the M dimension of dW2. dW1 has 2*I rows, always
// a multiple of 256. Keep the original schedule for partial dW2 tiles.
template <int H> inline constexpr bool wide_wgrad = H % 256 == 0;
using WideTile = TileData<256, false, 1, 4>;

template <int M, bool Back, int KTiles = 1, int Depth = 0>
struct alignas(1024) Storage {
    using Tile = TileData<M, Back, KTiles, Depth>;
    union {
        Tile main;
        std::conditional_t<Back, WideTile, Tile> wide;
    };
    Pipeline<Tile::stages> pipe;
    Pipeline<WideTile::stages> dw;
    Barrier pull[4], returned, transition;
#ifdef WEFT_GIN_FUSED_RETURN
    Barrier pack_barriers[4];
#endif
    uint32_t tmem;
    union alignas(16) {
        unsigned counts[2048];
        uint8_t dispatch_rows[4 * 4096];
        PackedRows dy;
    };
};

CUTLASS_DEVICE int side() {
    return cute::block_rank_in_cluster();
}

struct Matrix {
    const uint8_t *hi;
    int height, width, expert, span;
};

template <bool Back, int H, int I>
CUTLASS_DEVICE void load(auto &s, auto &pipe, const Maps &maps, const Args &a, const sched::TaskInfo &t, int k, int stage,
                         bool weight, int data_row, int sf_block) {
    using Tile = std::remove_reference_t<decltype(s)>;
    constexpr int M = Tile::rows, SF = Tile::sf_rows;
    bool first = t.block_phase == sched::BlockPhase::Linear1,
         dw2 = t.block_phase == sched::BlockPhase::Weight2;
    constexpr bool wide = Back && wide_wgrad<H>;
    bool dw = wide ? M == 256 : t.is_wgrad(), pair = !Back && first;
    bool fc1 = dw ? !dw2 : Back != first;
    Matrix w = fc1 ? Matrix{a.hi1, 2 * I, H, int(t.local_expert_idx), I / 2}
                   : Matrix{a.hi2, H, I, int(t.local_expert_idx), H / 2};
    auto *bar = &pipe.full_barriers[stage / Tile::k_tiles];
    int lane = threadIdx.x % 32, peer = side(), n = (t.n_cluster_idx * 2 + peer) * 128;
    if (pair)
        n = t.n_cluster_idx * 128;
    if (!dw && n >= (Back ? w.width : w.height))
        n = 0;
    if (weight) {
        auto *wm = dw ? (dw2 ? &maps.ut : &maps.xt) : fc1 ? maps.w1 : maps.w2;
        if (lane)
            return;
        if (!dw) {
            int width = Back ? w.height : w.width, height = Back ? w.width : w.height;
            int tile = pair ? t.n_cluster_idx * 2 + peer : n / 128;
            int index = (w.expert * (height / 128) + tile) * (width / 128) + k;
            auto *scale = fc1 ? &maps.w1_sf : &maps.w2_sf;
            if (pair)
                tma::copy_nd<4, 32, 0, uint32_t, 5>(scale, bar, s.smem_sfb[stage], 2, 0, 0, 0, 0, index);
            else
                tma::copy_nd<4, 32, 0, uint32_t, 3>(scale, bar, s.smem_sfb[stage], 2, 0, 0, index);
        }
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
                            if (fc1) {
                                // Each die stores its gate rows followed by its up rows.
                                const bool up = r >= I;
                                const int channel = r - up * I;
                                domain = channel >= I / 2;
                                r = w.expert * I + (up - domain) * (I / 2) + channel;
                            } else {
                                domain = r >= H / 2;
                                r += (w.expert - domain) * (H / 2);
                            }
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
            bar->arrive_and_expect_tx(2 * (128 * 128 + 512));
        else
            bar->arrive(0u);
    } else if (!lane) {
        auto *am = dw ? (dw2 ? &maps.dyt : &maps.dat) : first ? &maps.first : &maps.second;
        auto *as = dw ? (dw2 ? &maps.dyt_sf : &maps.dat_sf) : first ? &maps.first_sf : &maps.second_sf;
        int width = dw ? (dw2 ? H : 2 * I) : first ? H : Back ? 2 * I : I;
        int row = dw ? k * width + t.m_block_idx * M : data_row;
        int sf_tile = dw ? k * (width / 128) + t.m_block_idx : sf_block * (width / 128) + k;
        if constexpr (Back && M == 256) {
            // dW uses the original 64-row TMA boxes and K128 scale layout.
            CUTLASS_PRAGMA_UNROLL
            for (int part = 0; part < 2; ++part) {
                tma::copy<128, 64, 128>(am, bar, s.smem_a[stage] + part * 64 * 128, 0,
                                        row + peer * 128 + part * 64, 2);
                tma::copy<128, 1, 0>(as, bar, s.smem_sfa[stage] + part * 128, 0,
                                     k * (width / 128) + t.m_block_idx * 2 + part, 2);
            }
        } else {
            tma::copy<128, M / 2, 128>(am, bar, s.smem_a[stage], dw ? 0 : k * 128,
                                       row + peer * t.get_umma_aligned_valid_m() / 2, 2);
            tma::copy<SF, 1, 0>(as, bar, s.smem_sfa[stage], 0, sf_tile, 2);
        }
        if (!peer)
            bar->arrive_and_expect_tx(2 * (M / 2 * 128 + SF * 4));
        else
            bar->arrive(0u);
    }
}

template <class Grad>
CUTLASS_DEVICE void store_accum(uint32_t tmem, int offset, int valid_rows, Grad *dst, int stride, bool overwrite) {
    int warp = (threadIdx.x - 256) / 32, lane = threadIdx.x % 32, c = warp % 4 * 32 + lane;
    for (int row = warp / 4 * 8; row < valid_rows; row += 16) {
        uint32_t x[8];
        cute::SM100_TMEM_LOAD_32dp32b8x::copy(tmem + offset + row, x[0], x[1], x[2], x[3], x[4], x[5], x[6],
                                              x[7]);
        cutlass::arch::fence_view_async_tmem_load();
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 8; ++j) {
            auto &out = dst[int64_t(row + j) * stride + c];
            const float dw = __uint_as_float(x[j]);
            out = Grad(overwrite ? dw : float(out) + dw);
        }
    }
    ptx::tcgen05_before_thread_sync();
}
} // namespace weftmoe::sm100::block_fp8
