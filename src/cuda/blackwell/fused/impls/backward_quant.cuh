#pragma once
#include "nvfp4_encode.cuh"

namespace weftmoe::sm100 {
struct BackwardQuant {
    struct Packed {
        uint8_t *d, *sf;
    } dy, dy_t, u_t, dab_t;
    float sx, sw1, su, sw2, sdy, sdab;
};

// One lane issues each source row. The whole group consumes the tile after the common barrier.
template <int Rows, int Bytes, class Tile, class Source>
CUTLASS_DEVICE void load_quant_rows(Tile &tile, Source source, int tid,
                                    cutlass::arch::ClusterTransactionBarrier *loaded, unsigned &phase) {
    if (tid < Rows)
        ptx::tma_load_1d(tile[tid], source(tid), loaded, Bytes);
    if (!tid)
        loaded->arrive_and_expect_tx(Rows * Bytes);
    loaded->wait(phase);
    phase ^= 1;
}

// The communication warpgroup pulls BF16 dY once and encodes both GEMM orientations.
template <int C, class Source>
CUTLASS_DEVICE void pack_backward_input(const void *input, BackwardQuant::Packed col, int rows, float scale,
                                        void *scratch, BackwardQuant::Packed row, Source source,
                                        cutlass::arch::ClusterTransactionBarrier *loaded, uint32_t *ready) {
    constexpr int Threads = 128, Extent = 128;
    struct Scratch {
        alignas(16) __nv_bfloat16 tile[64][136];
        uint64_t packed[128][5];
        alignas(4) uint8_t sf[128][4];
        int valid[64];
    };
    static_assert(sizeof(Scratch) <= 24 * 1024);
    auto &s = *reinterpret_cast<Scratch *>(scratch);
    const auto *src = static_cast<const __nv_bfloat16 *>(input);
    const int tid = threadIdx.x % Threads;
    auto sync = [] { ptx::sync_aligned(Threads, 3); };
    unsigned phase = 0;
    for (int tile = blockIdx.x; tile < (rows / 64) * (C / 128); tile += gridDim.x) {
        const int r0 = (tile / (C / 128)) * 64, c0 = tile % (C / 128) * 128;
        load_quant_rows<64, 256>(
            s.tile,
            [&](int r) {
                const auto *ptr = source(r0 + r);
                s.valid[r] = ptr != nullptr;
                return (ptr ? ptr : src) + c0;
            },
            tid, loaded, phase);
        sync();
        for (int j = tid; j < 512; j += Threads) {
            const int r = j / 8, g = j % 8;
            const int64_t offset = int64_t(r0 + r) * C + c0 + g * 16;
            auto *dest = reinterpret_cast<uint4 *>(&s.tile[r][g * 16]);
            if (!s.valid[r]) {
                dest[0] = {};
                dest[1] = {};
            }
            const auto &values = *reinterpret_cast<const __nv_bfloat162(*)[8]>(dest);
            auto q = weft_nvfp4::encode_gradient(values, scale);
            reinterpret_cast<uint64_t *>(row.d)[offset / 16] = q.pairs;
            row.sf[weft_nvfp4::sf_offset(r0 + r, c0 / 16 + g, C)] = q.scale;
        }
        sync();
        for (int j = tid; j < 512; j += Threads) {
            int c = j % 128, g = j / 128;
            __nv_bfloat162 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                v[i] = __halves2bfloat162(s.tile[g * 16 + 2 * i][c], s.tile[g * 16 + 2 * i + 1][c]);
            auto q = weft_nvfp4::encode_gradient(v, scale);
            s.packed[c][g] = q.pairs;
            s.sf[c][g] = q.scale;
        }
        sync();
        int64_t base = int64_t(r0 / Extent) * Extent * C;
        int group = r0 % Extent / 16;
        for (int j = tid; j < 512; j += Threads) {
            int c = j / 4, g = j % 4;
            reinterpret_cast<uint64_t *>(col.d + base / 2)[int64_t(c0 + c) * (Extent / 16) + group + g] =
                s.packed[c][g];
        }
        if (tid < 128) {
            int c = tid;
            auto *dest = col.sf + base / 16 + weft_nvfp4::sf_offset(c0 + c, group, Extent);
            *reinterpret_cast<uint32_t *>(dest) = *reinterpret_cast<uint32_t *>(s.sf[c]);
        }
        // Order generic shared accesses before the next TMA overwrites this tile.
        cutlass::arch::fence_view_async_shared();
        ptx::fence_async_global();
        sync();
        if (!tid)
            ptx::red_add_rel(ready + r0 / 128, 1u);
        sync();
    }
}
} // namespace weftmoe::sm100
