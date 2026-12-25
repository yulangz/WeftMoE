#pragma once
#include "nvfp4_encode.cuh"

namespace weftmoe::sm100 {
struct BackwardQuant {
    struct Packed {
        uint8_t *d, *sf;
    } dy, dy_t, u_t, dab_t, x_t;
    float sx, sw1, su, sw2, sdy, sdab;
};

// One lane issues each source row. The whole group consumes the tile after the common barrier.
template <int Rows, int Bytes, class Tile, class Source>
CUTLASS_DEVICE void load_quant_rows(Tile &tile, Source source, int tid,
                                    cutlass::arch::ClusterTransactionBarrier *loaded, unsigned &phase) {
    if (tid < Rows)
        ptx::tma_load_1d(&tile[tid], source(tid), loaded, Bytes);
    if (!tid)
        loaded->arrive_and_expect_tx(Rows * Bytes);
    loaded->wait(phase);
    phase ^= 1;
}

// Local scratch for transposing the saved row-quantized X.
struct alignas(16) FP4XRow {
    uint64_t data[8];
    uint8_t sf[8];
};

// Each thread transposes two channels of sixteen already-quantized expert rows.
// The layer factor cancels when the row values are requantized along the token axis.
template <int H, int Threads, class Load>
CUTLASS_DEVICE void fp4_columns(BackwardQuant::Packed col, int r0, int c0, int tid, Load load) {
    for (int j = tid; j < 4 * 64; j += Threads) {
        int row = j / 64 * 16, c = j % 64 * 2;
        __half2 values[16], mx = __float2half2_rn(0.f);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            auto v = load(row + i, c);
            __nv_fp4x2_e2m1 q;
            q.__x = v.x;
            __nv_fp8_e4m3 sf;
            sf.__x = v.y;
            values[i] = __hmul2(__half2(q), __float2half2_rn(float(sf)));
            mx = __hmax2(mx, __habs2(values[i]));
        }
        float2 m = __half22float2(mx);
        auto scale = [](float v) { return v ? fmaxf(0x1p-9f, v * (1.f / 6.f)) : 0.f; };
        __nv_fp8x2_e4m3 sf(make_float2(scale(m.x), scale(m.y)));
        float2 den = __half22float2(__half2(sf));
        auto reciprocal = [](float f) {
            float r;
            asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(fmaxf(f, 0x1p-9f)));
            return r;
        };
        float2 inv = {reciprocal(den.x), reciprocal(den.y)};
        // For ratios of (E2M1 * E4M3) / E4M3, rounding to half preserves
        // every E2M1 midpoint decision, including ties. Pack all 16 tokens
        // in registers so each channel needs only one aligned 64-bit store.
        uint64_t out0 = 0, out1 = 0;
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
            auto lo = __float22half2_rn(__fmul2_rn(__half22float2(values[j]), inv));
            auto hi = __float22half2_rn(__fmul2_rn(__half22float2(values[j + 1]), inv));
            out0 |= uint64_t(__nv_fp4x2_e2m1(__lows2half2(lo, hi)).__x) << (j * 4);
            out1 |= uint64_t(__nv_fp4x2_e2m1(__highs2half2(lo, hi)).__x) << (j * 4);
        }
        const int token = r0 + row, channel = c0 + c, g = token % 128 / 16;
        auto *data = reinterpret_cast<uint64_t *>(col.d) + int64_t(token / 128) * H * 8 + channel * 8 + g;
        data[0] = m.x ? out0 : 0;
        data[8] = m.y ? out1 : 0;
        auto *out = col.sf + int64_t(token / 128) * H * 8 + weft_nvfp4::sf_offset(channel, g, 128);
        out[0] = sf.__x;
        out[16] = sf.__x >> 8;
    }
}

template <int H, int Threads, int Sync>
CUTLASS_DEVICE void prepare_fp4_x(const auto &io, BackwardQuant::Packed xt, FP4XRow *rows, uint32_t *ready) {
    const auto *x = reinterpret_cast<const uint8_t *>(io.x);
    const auto *sf = x + int64_t(io.rows) * (H / 2);
    const int tid = threadIdx.x % Threads;
    for (int tile = blockIdx.x; tile < io.rows / 64 * (H / 128); tile += gridDim.x) {
        int r0 = tile / (H / 128) * 64, c0 = tile % (H / 128) * 128;
        for (int j = tid; j < 64 * 4; j += Threads) {
            int r = j / 4, v = j % 4;
            reinterpret_cast<uint4 *>(rows[r].data)[v] = *reinterpret_cast<const uint4 *>(
                x + int64_t(r0 + r) * (H / 2) + c0 / 2 + v * 16);
        }
        if (tid < 64)
            *reinterpret_cast<uint64_t *>(rows[tid].sf) = *reinterpret_cast<const uint64_t *>(
                sf + int64_t(r0 + tid) * (H / 16) + c0 / 16);
        ptx::sync_aligned(Threads, Sync);
        fp4_columns<H, Threads>(xt, r0, c0, tid, [&](int r, int c) {
            return make_uchar2(reinterpret_cast<const uint8_t *>(rows[r].data)[c / 2], rows[r].sf[c / 16]);
        });
        ptx::fence_async_global();
        ptx::sync_aligned(Threads, Sync);
        if (!tid)
            ptx::red_add_rel(ready + r0 / 128, 1u);
    }
}

#ifdef WEFT_GIN_DY_PIPE
// Keep the original 136-element row pitch. TMA touches only the first 256
// bytes, leaving room for the validity word in each row's alignment padding.
struct DyPipePanel {
    struct alignas(16) Row {
        __nv_bfloat16 data[128];
        uint32_t valid;

        CUTLASS_DEVICE __nv_bfloat16 &operator[](int c) { return data[c]; }
    } tile[64];
};
static_assert(sizeof(DyPipePanel) == 17 * 1024);
#endif

// The communication warpgroup pulls BF16 dY once and encodes both GEMM orientations.
template <int C, class Source>
CUTLASS_DEVICE void pack_backward_input(const void *input, BackwardQuant::Packed col, int rows, float scale,
                                        void *scratch, BackwardQuant::Packed row, Source source,
                                        cutlass::arch::ClusterTransactionBarrier *loaded, uint32_t *ready, uint32_t *columns) {
    constexpr int Threads = 128, Extent = 128;
#ifdef WEFT_GIN_DY_PIPE
    auto *panels = reinterpret_cast<DyPipePanel *>(scratch);
#else
    struct Scratch {
        alignas(16) __nv_bfloat16 tile[64][136];
        uint64_t packed[128][5];
        alignas(4) uint8_t sf[128][4];
        int valid[64];
    };
    static_assert(sizeof(Scratch) <= 24 * 1024);
    auto &s = *reinterpret_cast<Scratch *>(scratch);
#endif
    const auto *src = static_cast<const __nv_bfloat16 *>(input);
    const int tid = threadIdx.x % Threads;
    auto sync = [] { ptx::sync_aligned(Threads, 3); };
#ifdef WEFT_GIN_DY_PIPE
    unsigned iteration = 0;
    auto issue = [&](int tile, unsigned slot) {
        if (tid < 64) {
            const int r = tile / (C / 128) * 64 + tid, c = tile % (C / 128) * 128;
            const auto *ptr = source(r);
            auto &dst = panels[slot].tile[tid];
            dst.valid = ptr != nullptr;
            ptx::tma_load_1d(dst.data, (ptr ? ptr : src) + c, loaded + slot, 256);
        }
        if (!tid)
            loaded[slot].arrive_and_expect_tx(64 * 256);
    };
#else
    unsigned phase = 0;
#endif
    for (int tile = blockIdx.x; tile < (rows / 64) * (C / 128); tile += gridDim.x) {
        const int r0 = (tile / (C / 128)) * 64, c0 = tile % (C / 128) * 128;
#ifdef WEFT_GIN_DY_PIPE
        // Prime once, then prefetch only the next tile owned by this CTA.
        // The prior iteration's proxy fence and group sync retire its slot
        // before reuse. Each barrier advances once per TWO iterations.
        const unsigned slot = iteration & 1;
        if (!iteration)
            issue(tile, slot);
        const int next = tile + gridDim.x;
        if (next < (rows / 64) * (C / 128))
            issue(next, slot ^ 1);
        loaded[slot].wait((iteration >> 1) & 1);
        ++iteration;
        auto &s = panels[slot];
#else
        load_quant_rows<64, 256>(
            s.tile,
            [&](int r) {
                const auto *ptr = source(r0 + r);
                s.valid[r] = ptr != nullptr;
                return (ptr ? ptr : src) + c0;
            },
            tid, loaded, phase);
#endif
        sync();
        for (int j = tid; j < 512; j += Threads) {
            const int r = j / 8, g = j % 8;
            const int64_t offset = int64_t(r0 + r) * C + c0 + g * 16;
            auto *dest = reinterpret_cast<uint4 *>(&s.tile[r][g * 16]);
#ifdef WEFT_GIN_DY_PIPE
            if (!s.tile[r].valid) {
#else
            if (!s.valid[r]) {
#endif
                dest[0] = {};
                dest[1] = {};
            }
            const auto &values = *reinterpret_cast<const __nv_bfloat162(*)[8]>(dest);
            auto q = weft_nvfp4::encode_gradient(values, scale);
            reinterpret_cast<uint64_t *>(row.d)[offset / 16] = q.pairs;
            row.sf[weft_nvfp4::sf_offset(r0 + r, c0 / 16 + g, C)] = q.scale;
        }
        ptx::fence_async_global();
        sync();
        if (!tid)
            ptx::red_add_rel(ready + r0 / 128, 1u);
#ifdef WEFT_GIN_DY_PIPE
        // All four groups of one column already belong to a single lane.
        // Keep their exact bytes in registers instead of a shared transpose.
        uint64_t pairs[4];
        uint32_t scales = 0;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int c = tid;
#else
        for (int j = tid; j < 512; j += Threads) {
            int c = j % 128, g = j / 128;
#endif
            __nv_bfloat162 v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
                v[i] = __halves2bfloat162(s.tile[g * 16 + 2 * i][c], s.tile[g * 16 + 2 * i + 1][c]);
            auto q = weft_nvfp4::encode_gradient(v, scale);
#ifdef WEFT_GIN_DY_PIPE
            pairs[g] = q.pairs;
            scales |= uint32_t(q.scale) << (8 * g);
#else
            s.packed[c][g] = q.pairs;
            s.sf[c][g] = q.scale;
#endif
        }
#ifndef WEFT_GIN_DY_PIPE
        sync();
#endif
        int64_t base = int64_t(r0 / Extent) * Extent * C;
        int group = r0 % Extent / 16;
#ifdef WEFT_GIN_DY_PIPE
        // Each half of a 128-token block starts at group 0 or 4. Both
        // addresses are aligned and the two writers own disjoint halves.
        auto *dst = reinterpret_cast<uint64_t *>(col.d + base / 2) + int64_t(c0 + tid) * (Extent / 16) + group;
        auto *vec = reinterpret_cast<ulonglong2 *>(dst);
        vec[0] = make_ulonglong2(pairs[0], pairs[1]);
        vec[1] = make_ulonglong2(pairs[2], pairs[3]);
        auto *sf = col.sf + base / 16 + weft_nvfp4::sf_offset(c0 + tid, group, Extent);
        *reinterpret_cast<uint32_t *>(sf) = scales;
#else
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
#endif
        // Order generic shared accesses before the next TMA overwrites this tile.
        cutlass::arch::fence_view_async_shared();
        ptx::fence_async_global();
        sync();
        if (!tid)
            ptx::red_add_rel(columns + r0 / 128, 1u);
        sync();
    }
}
} // namespace weftmoe::sm100
