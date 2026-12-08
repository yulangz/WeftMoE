// Save FC1's actual FP4 input in token-axis blocks for dW1.
#pragma once

#include <cooperative_groups.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include "fused/layout/mega_moe.cuh"
#include "fused/scheduler/mega_moe.cuh"

namespace weftmoe::sm100 {

template <int H, int M, int K, int Threads, class Storage>
CUTLASS_DEVICE void save_x_columns(Storage &s, const layout::BF16Checkpoint &tape,
                                   const sched::TaskInfo &task, int stage, int kb, int tid) {
    constexpr int bytes = K / 2, sf_rows = (M + 127) / 128 * 128;
    const int side = cute::block_rank_in_cluster(), half = task.get_umma_aligned_valid_m() / 2;
    const int first = side ? (half + 15) / 16 : 0;
    const int stop = side ? (task.valid_m + 15) / 16 : (half + 15) / 16;
    const int start = tape.expert_starts[task.local_expert_idx] + task.m_block_idx * M;
    auto *local = reinterpret_cast<uint8_t *>(s.smem_a[stage]);
    auto *peer = cooperative_groups::this_cluster().map_shared_rank(local, 1 - side);
    // The CTA owning the first row of a 16-token group writes both columns.
    // The CTA split can fall halfway through the group, on an eight-row boundary.
    for (int job = first * bytes + tid; job < stop * bytes; job += Threads) {
        const int group = job / bytes, row = group * 16, col = job % bytes * 2;
        __half2 values[16], mx = __float2half2_rn(0.f);
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            int first_row = row + 8 * part;
            bool upper = first_row >= half;
            const auto *tile = upper == side ? local : peer;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int r = first_row + j;
                __half2 val = __float2half2_rn(0.f);
                if (r < task.valid_m) {
                    int off = (r - int(upper) * half) * bytes + col / 2;
                    off ^= (off >> 3) & (bytes - 16);
                    __nv_fp4x2_e2m1 q;
                    q.__x = tile[off];
                    int sr = r / 128 * 128 + r % 32 * 4 + r % 128 / 32;
                    uint8_t f = s.smem_sfa[stage][col / 64 * sf_rows + sr] >> (col / 16 % 4 * 8);
                    auto factor = __half2(__nv_cvt_fp8x2_to_halfraw2(uint16_t(f) * 257u, __NV_E4M3));
                    val = __hmul2(__half2(q), factor);
                }
                values[part * 8 + j] = val;
                mx = __hmax2(mx, __habs2(val));
            }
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
        const int token = start + row, channel = kb * K + col, g = token % 128 / 16, c = channel % 128;
        int64_t panel = int64_t(token / 128) * (H / 128) + channel / 128;
        auto *data = reinterpret_cast<uint64_t *>(tape.x) + panel * 1024 + c * 8 + g;
        data[0] = m.x ? out0 : 0;
        data[8] = m.y ? out1 : 0;
        auto *out = tape.x_sf + panel * 1024 + (g / 4 * 128 + c % 32 * 4 + c / 32) * 4 + g % 4;
        out[0] = sf.__x;
        out[16] = sf.__x >> 8;
    }
}
} // namespace weftmoe::sm100
