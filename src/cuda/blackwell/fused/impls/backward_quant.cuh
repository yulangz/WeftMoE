#pragma once
#include "nvfp4_encode.cuh"

namespace weftmoe::sm100 {
struct BackwardQuant {
    struct Packed {
        uint8_t *d, *sf;
    } dy, dy_t, u_t, dab_t, x_t;
    float sx, sw1, su, sw2, sdy, sdab;
};

// Both inputs use 64x128 tiles. A communication warpgroup encodes dY on both
// axes; the epilogue warpgroups only encode local X along the token axis.
template <int C, class Source = decltype(nullptr)>
CUTLASS_DEVICE void pack_backward_input(const void *input, BackwardQuant::Packed col, int rows, float scale,
                                        void *scratch, BackwardQuant::Packed row = {}, Source source = nullptr,
                                        cutlass::arch::ClusterTransactionBarrier *loaded = nullptr,
                                        uint32_t *ready = nullptr) {
    constexpr bool remote = !std::is_same_v<Source, decltype(nullptr)>;
    constexpr int Threads = remote ? 128 : 256, Extent = 128;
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
    auto sync = [] { ptx::sync_aligned(Threads, remote ? 3 : 4); };
    unsigned phase = 0;
    for (int tile = blockIdx.x; tile < (rows / 64) * (C / 128); tile += gridDim.x) {
        const int r0 = (tile / (C / 128)) * 64, c0 = tile % (C / 128) * 128;
        if constexpr (remote) {
            if (tid < 64) {
                const auto *ptr = source(r0 + tid);
                s.valid[tid] = ptr != nullptr;
                ptx::tma_load_1d(s.tile[tid], (ptr ? ptr : src) + c0, loaded, 256);
            }
            if (!tid)
                loaded->arrive_and_expect_tx(64 * 256);
            loaded->wait(phase);
            phase ^= 1;
            sync();
        }
        for (int j = tid; j < 512; j += Threads) {
            const int r = j / 8, g = j % 8;
            const int64_t offset = int64_t(r0 + r) * C + c0 + g * 16;
            auto *dest = reinterpret_cast<uint4 *>(&s.tile[r][g * 16]);
            if constexpr (remote) {
                if (!s.valid[r]) {
                    dest[0] = {};
                    dest[1] = {};
                }
                const auto &values = *reinterpret_cast<const __nv_bfloat162(*)[8]>(dest);
                auto q = weft_nvfp4::encode_gradient(values, scale);
                reinterpret_cast<uint64_t *>(row.d)[offset / 16] = q.pairs;
                row.sf[weft_nvfp4::sf_offset(r0 + r, c0 / 16 + g, C)] = q.scale;
            } else {
                const auto *from = reinterpret_cast<const uint4 *>(src + offset);
                dest[0] = from[0];
                dest[1] = from[1];
            }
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
        if constexpr (remote) {
            // Order generic shared accesses before the next TMA overwrites this tile.
            cutlass::arch::fence_view_async_shared();
            ptx::fence_async_global();
            sync();
            if (!tid)
                ptx::red_add_rel(ready + r0 / 128, 1u);
        }
        sync();
    }
}
} // namespace weftmoe::sm100
