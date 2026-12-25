#pragma once
#include "fused/mma/block_fp8.cuh"

#include "backward_wgrad.cuh"
#include "shared_block_fp8.cuh"
#include "backward_comm.cuh"
#include "fused/scheduler/decode.cuh"

namespace weftmoe::sm100::block_fp8 {

CUTLASS_DEVICE float warp_sum(float x) {
    for (int i = 16; i; i /= 2)
        x += __shfl_xor_sync(~0u, x, i);
    return x;
}
CUTLASS_DEVICE float quant_scale(unsigned bits) {
    if (bits >= 0x7f800000u)
        return __uint_as_float(0x7fc00000u);  // E8M0 encodes NaN as 0xff.
    int exponent = bits ? max(1, int(bits >> 23) - 8 + int((bits & 0x7fffff) > 0x600000)) : 127;
    return __uint_as_float(exponent << 23);
}
CUTLASS_DEVICE uint32_t pack4(float x0, float x1, float x2, float x3, float sf) {
    if (__float_as_uint(sf) >= 0x7f800000u)
        return 0x7f7f7f7fu;  // Four E4M3 NaNs.
    float inv = __uint_as_float(0x7f000000 - __float_as_uint(sf));
    uint32_t lo = __nv_cvt_float2_to_fp8x2({x0 * inv, x1 * inv}, __NV_SATFINITE, __NV_E4M3);
    uint32_t hi = __nv_cvt_float2_to_fp8x2({x2 * inv, x3 * inv}, __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}
CUTLASS_DEVICE unsigned max2_bits(float a, float b) {
    return max(__float_as_uint(fabsf(a)), __float_as_uint(fabsf(b)));
}
CUTLASS_DEVICE unsigned max4(float a, float b, float c, float d) {
    return max(max2_bits(a, b), max2_bits(c, d));
}
template <class T> CUTLASS_DEVICE float4 read_quad(const T *p) {
    if constexpr (std::is_same_v<T, float>)
        return *reinterpret_cast<const float4 *>(p);
    else if constexpr (std::is_same_v<T, BF>) {
        uint2 bits = *reinterpret_cast<const uint2 *>(p);
        auto lo = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bits.x));
        auto hi = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bits.y));
        return {lo.x, lo.y, hi.x, hi.y};
    } else {
        static_assert(std::is_same_v<T, F8>);
        uint32_t bits = *reinterpret_cast<const uint32_t *>(p);
        auto l = __nv_cvt_fp8x2_to_halfraw2(bits, __NV_E4M3);
        auto h = __nv_cvt_fp8x2_to_halfraw2(bits >> 16, __NV_E4M3);
        auto lo = __half22float2(l), hi = __half22float2(h);
        return {lo.x, lo.y, hi.x, hi.y};
    }
}
// Each octet of lanes reduces 32 values. Different octets quantize
// independent channels (column layout) or channel groups (row layout).
template <int Lanes>
CUTLASS_DEVICE float group_scale(unsigned bits, unsigned active = ~0u) {
    CUTLASS_PRAGMA_UNROLL
    for (int offset = Lanes / 2; offset; offset /= 2)
        bits = max(bits, __shfl_xor_sync(active, bits, offset, Lanes));
    return quant_scale(bits);
}

template <int Threads, class Read>
CUTLASS_DEVICE void store_columns32(Panel out, int m, int ch, int width, int group, Read read) {
    int tid = threadIdx.x % Threads, r = (tid % 8) * 4;
    int64_t base = int64_t(m) * width + ch;
    for (int col = tid / 8 * 4; col < 128; col += Threads / 2) {
        float4 q[4];
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j)
            q[j] = read(r + j, col);
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
            float v[4];
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < 4; ++j)
                v[j] = reinterpret_cast<const float *>(&q[j])[c];
            float sf = group_scale<8>(max4(v[0], v[1], v[2], v[3]));
            if (!(tid % 8))
                out.store_group(base, col + c, group, sf);
            reinterpret_cast<uint32_t *>(out.data)[(base + col + c) * 32 + group * 8 + tid % 8] =
                pack4(v[0], v[1], v[2], v[3], sf);
        }
    }
}

// One rowwise FP8 packet per source token, with a 16-byte-aligned TMA payload.
template <int H> constexpr int dy_row_bytes = H + ((H / 32 + 15) / 16) * 16;

template <int H, int Threads>
CUTLASS_DEVICE void stage_dy_rows(const Args &a, const Sizes &z, uint8_t *dst, int rows, int offset) {
    for (int64_t j = int64_t(blockIdx.x) * Threads + threadIdx.x; j < int64_t(rows) * (H / 4);
         j += gridDim.x * Threads) {
        int row = j / (H / 4), c = j % (H / 4) * 4;
        auto *p = a.source_dy + (row + offset) * z.dy_stride + c * z.dy_inner;
        float4 v;
        if (z.dy_inner == 1 && !(reinterpret_cast<uintptr_t>(p) & 7))
            v = read_quad(p);
        else
            v = {float(p[0]), float(p[z.dy_inner]), float(p[2 * z.dy_inner]), float(p[3 * z.dy_inner])};
        float sf = group_scale<8>(max4(v.x, v.y, v.z, v.w));
        auto *packet = dst + int64_t(row) * dy_row_bytes<H>;
        reinterpret_cast<uint32_t *>(packet)[c / 4] = pack4(v.x, v.y, v.z, v.w, sf);
        if (!(threadIdx.x % 8))
            packet[H + c / 32] = __float_as_uint(sf) >> 23;
    }
}

template <int H, int Top>
CUTLASS_DEVICE void gather_dy_rows(auto &s, const Args &a, const Sizes &z, uint32_t *ready) {
    constexpr int chunk = math::constexpr_gcd(H, 4096);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    unsigned phase = 0;
    for (int m = blockIdx.x; m < z.blocks; m += gridDim.x) {
        for (int r = warp; r < 128; r += 4) {
            int row = m * 128 + r, slot = a.orig[row];
            auto *dst = a.dy.data + int64_t(row) * H;
            auto *packet = slot < 0 ? nullptr : a.peer[slot / z.cap] + (slot % z.cap / Top) * dy_row_bytes<H>;
            if (!packet) {
                for (int c = lane; c < H / 4; c += 32)
                    reinterpret_cast<uint32_t *>(dst)[c] = 0;
            } else if (!lane) {
                auto *scratch = s.dispatch_rows + warp * chunk;
                for (int c = 0; c < H; c += chunk) {
                    comm::begin_pull<chunk>(scratch, packet + c, &s.pull[warp]);
                    comm::finish_pull<chunk>(dst + c, scratch, &s.pull[warp], phase);
                }
            }
            for (int k = lane; k < H / 128; k += 32) {
                uint32_t word = 0x7f7f7f7fu;
                if (packet)
                    word = reinterpret_cast<const uint32_t *>(packet + H)[k];
                a.dy.word(int64_t(m) * H + k * 128, r) = word;
            }
        }
        ptx::fence_async_global();
        ptx::sync_aligned(128, 3);
        if (!tid)
            ptx::red_add_rel(ready + m, H / 128);
    }
}

// The dispatch ring is tiled by FWD M. Training also preserves the same rows in
// canonical K128 panels so the backward operand layout is independent of FWD M.
template <int H, int Top, int M, bool Save>
CUTLASS_DEVICE void pull_forward(auto &s, const Args &a, const Sizes &z, unsigned row, unsigned physical,
                                 unsigned sf_tile, unsigned tile_row, int orig, unsigned &phase) {
    constexpr int SF = (M + 127) / 128 * 128;
    constexpr int chunk = H <= 4096 ? H : math::constexpr_gcd(H, 4096);
    unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    auto *peer = a.peer[orig / int(z.cap)];
    int slot = orig % int(z.cap), token = slot / Top;
    auto *src = peer + int64_t(token) * H;
    auto *dst = a.x.data + int64_t(physical) * H;
    auto *scratch = s.dispatch_rows + warp * chunk;
    if (!lane) {
        for (int c = 0; c < H; c += chunk) {
            comm::begin_pull<chunk>(scratch, src + c, &s.pull[warp]);
            if (c + chunk < H)
                comm::finish_pull<chunk>(dst + c, scratch, &s.pull[warp], phase);
        }
    }
    for (int k = lane; k < H / 128; k += 32) {
        uint32_t word = reinterpret_cast<const uint32_t *>(peer + z.sf)[int64_t(token) * (H / 128) + k];
        auto ofs = (int64_t(sf_tile) * (H / 128) + k) * SF;
        a.x.word(ofs + tile_row / 128 * 128, tile_row % 128) = word;
        if constexpr (Save)
            a.saved_x_sf[int64_t(physical / 128) * H + k * 128 + Panel::sf_row(physical % 128)] = word;
    }
    if (!lane) {
        a.orig[row] = orig;
        a.gate[row] = reinterpret_cast<float *>(peer + z.gate)[slot];
        comm::finish_pull<chunk>(dst + H - chunk, scratch, &s.pull[warp], phase);
    }
    ptx::fence_async_global();
    __syncwarp();
}

template <int H, int I, int E, int Top, int World, int SMs, int Ring, int M, bool Save, bool Decode, bool Trace, class Scheduler>
CUTLASS_DEVICE void dispatch(const Args &a, const Sizes &z, Scheduler &scheduler, auto &s,
                             const layout::SymBuffer<World> &sym, uint32_t *ready, uint32_t *empty,
                             uint64_t *trace) {
    if constexpr (Trace)
        if (!threadIdx.x) timestamp(trace + 8 * blockIdx.x);
    if constexpr (!Decode) {
        auto *counts = s.counts;
        if constexpr (!Save) {
            for (int i = threadIdx.x; i < E * World; i += 128)
                counts[i] = 0;
            ptx::sync_aligned(128, 3);
        }
        layout::BF16Checkpoint checkpoint{a.ordinals, a.bounds};
        comm::dispatch_training<E * World, Top, World, SMs, 128, 3, 0, Save>(scheduler.workspace, a.routes, sym,
                                                                             z.tokens, counts, checkpoint);
        comm::nvlink_barrier<World, SMs, 128, 0, 42>(
            scheduler.workspace, sym, blockIdx.x, threadIdx.x, [] { ptx::sync_aligned(128, 3); }, false, true);
    }
    scheduler.fetch_expert_recv_count();
    if constexpr (Trace)
        if (!threadIdx.x) timestamp(trace + 8 * blockIdx.x + 1);
    int warp = blockIdx.x * 4 + threadIdx.x / 32;
    unsigned phase = 0;
    if constexpr (Save)
        for (int t = warp; t < E * 128; t += SMs * 4) {
            unsigned e = t / 128, n = scheduler.get_num_tokens(e), base = e ? a.ends[e - 1] : 0,
                     row = base + n + t % 128;
            if (row >= a.ends[e])
                continue;
            unsigned lane = threadIdx.x % 32;
            for (int c = lane; c < 2 * I / 8; c += 32)
                reinterpret_cast<uint4 *>(a.ab + int64_t(row) * 2 * I)[c] = {};
            for (int c = lane; c < H / 16; c += 32)
                reinterpret_cast<uint4 *>(a.x.data + int64_t(row) * H)[c] = {};
            for (int k = lane; k < H / 128; k += 32)
                a.saved_x_sf[int64_t(row / 128) * H + k * 128 + Panel::sf_row(row % 128)] = Panel::pack(1.f);
            if (!lane) {
                a.orig[row] = -1;
                a.gate[row] = 0;
            }
        }
    comm::PullCursor<World> cursor;
    for (unsigned t = warp; ; t += SMs * 4) {
        if constexpr (Decode && E <= 32 && World <= 32) {
            if (!decode::locate(scheduler, t, cursor)) break;
        } else if (!cursor.template locate_round_robin<M, E>(scheduler, t)) break;
        unsigned e = cursor.current_expert_idx, src = cursor.current_rank_in_expert_idx;
        unsigned logical = cursor.expert_pool_block_offset * M + cursor.token_idx_in_expert;
        int slot = *scheduler.workspace.get_src_token_topk_idx_ptr(e, src, cursor.token_idx_in_rank);
        unsigned row = Save ? (e ? a.ends[e - 1] : 0) + cursor.token_idx_in_expert : logical;
        using Pool = layout::RowPool<Save || Decode, M, Ring * M>;
        if constexpr (!Save && !Decode) {
            unsigned target = Pool::generation(logical / M) * (2 * I / 128);
            while (ptx::ld_acq(empty + Pool::block(logical / M)) < target) {
            }
        }
        if constexpr (Trace)
            if (!threadIdx.x && t == warp) timestamp(trace + 8 * blockIdx.x + 2);
        pull_forward<H, Top, M, Save>(s, a, z, row, Save ? row : Pool::row(logical), Pool::block(logical / M),
                                logical % M, src * z.cap + slot, phase);
        if (threadIdx.x % 32 == 0)
            ptx::red_add_rel(ready + logical / M, 1u);
        if constexpr (Trace)
            if (!threadIdx.x && t == warp) timestamp(trace + 8 * blockIdx.x + 7);
    }
    if constexpr (Trace)
        if (!threadIdx.x) timestamp(trace + 8 * blockIdx.x + 3);
}

// dW consumes whole 128-row blocks. Keep every column of a block on
// one CTA so a single release covers all its transposed data and scales.
template <int H, int Threads>
CUTLASS_DEVICE void prepare_columns(PackedRows &rows, Panel src, Panel dst, int blocks, uint32_t *ready,
                                    const uint32_t *input = nullptr) {
    constexpr int barrier = Threads == 128 ? 3 : 4;
    constexpr int panels = H / 128;
    const int tid = threadIdx.x % Threads;
    // Walk adjacent panels, then skip to this CTA's next block. Keep this
    // loop flat to avoid the slower nested-loop codegen on SM103.
    for (int t = blockIdx.x * panels; t < blocks * panels;) {
        const int m = t / panels, ch = t % panels * 128;
        const bool last = ch + 128 == H;
        if (input && !ch) {
            while (ptx::ld_acq(input + m) < panels) {
            }
            ptx::fence_async_global();
        }
        if (tid < 128)
            rows.scale[tid] = src.word(int64_t(m) * H + ch, tid);
        for (int j = tid; j < 128 * 8; j += Threads) {
            int r = j / 8, c = j % 8 * 16;
            *reinterpret_cast<uint4 *>(rows.tile[PackedRows::physical(r)] + c) =
                *reinterpret_cast<const uint4 *>(src.data + (int64_t(m) * 128 + r) * H + ch + c);
        }
        ptx::sync_aligned(Threads, barrier);
        for (int group = 0; group < 4; ++group)
            store_columns32<Threads>(dst, m, ch, H, group, [&](int r, int c) {
                r += group * 32;
                auto q = read_quad(rows.tile[PackedRows::physical(r)] + c);
                float sf = __uint_as_float(((rows.scale[r] >> (c / 32 * 8)) & 255u) << 23);
                return float4{q.x * sf, q.y * sf, q.z * sf, q.w * sf};
            });
        // Only the last panel publishes to the async consumer. The shared
        // staging buffer still needs a barrier before each reuse.
        if (last)
            ptx::fence_async_global();
        ptx::sync_aligned(Threads, barrier);
        if (!tid && last)
            ptx::red_add_rel(ready + m, panels);
        t += last ? 1 + (gridDim.x - 1) * panels : 1;
    }
}
template <int I, int M>
CUTLASS_DEVICE void forward_gate(auto &s, const Args &a, int row, int physical, int sf_tile, int n, int valid) {
    // One octet writes 64 contiguous channels. Four lanes reduce each 32-channel scale.
    const int worker = threadIdx.x - 256, lane = worker % 8, half = side() * 64;
    constexpr int SF = (M + 127) / 128 * 128;
    for (int r = worker / 8; r < valid; r += 32) {
        int c = lane * 8, interleaved = lane * 16;
        uint4 gate = *reinterpret_cast<const uint4 *>(s.output + expert_output_offset<M>(r, interleaved));
        uint4 up = *reinterpret_cast<const uint4 *>(s.output + expert_output_offset<M>(r, interleaved + 8));
        int64_t dst = (int64_t(row) + r) * (2 * I) + n + half + c;
        if (a.ab) {
            *reinterpret_cast<uint4 *>(a.ab + dst) = gate;
            *reinterpret_cast<uint4 *>(a.ab + dst + I) = up;
        }
        float g = a.gate[row + r];
        unsigned amax = 0;
        float2 values[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            values[j] = swiglu(reinterpret_cast<__nv_bfloat162 *>(&gate)[j],
                               reinterpret_cast<__nv_bfloat162 *>(&up)[j], {g, g}).weighted;
            amax = max(amax, max2_bits(values[j].x, values[j].y));
        }
        float sf = group_scale<4>(amax, __activemask());
        if (!(lane % 4))
            a.mid.store_group((int64_t(sf_tile) * (I / 128) + n / 128) * SF + r / 128 * 128,
                              r % 128, (half + c) / 32, sf);
        auto mid = a.mid.data + (int64_t(physical) + r) * I + n + half + c;
        uint2 packed;
        packed.x = pack4(values[0].x, values[0].y, values[1].x, values[1].y, sf);
        packed.y = pack4(values[2].x, values[2].y, values[3].x, values[3].y, sf);
        *reinterpret_cast<uint2 *>(mid) = packed;
    }
}

CUTLASS_DEVICE uint16_t scale_and_cast_bf16_pair(uint32_t bits, unsigned exp_lo, unsigned exp_hi) {
    if (min(exp_lo, exp_hi) < 15 || max(exp_lo, exp_hi) == 255) {
        const auto ab = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bits));
        const float x = exp_lo == 255 ? __uint_as_float(0x7fc00000u)
                                      : __fmul_rn(ab.x, __uint_as_float((254u - exp_lo) << 23));
        const float y = exp_hi == 255 ? __uint_as_float(0x7fc00000u)
                                      : __fmul_rn(ab.y, __uint_as_float((254u - exp_hi) << 23));
        const auto pair = uint16_t(__nv_cvt_float2_to_fp8x2({x, y}, __NV_SATFINITE, __NV_E4M3));
        return (pair & (exp_lo == 255 ? 0xff00 : 0xffff) & (exp_hi == 255 ? 0x00ff : 0xffff)) |
               (exp_lo == 255 ? 0x007f : 0) | (exp_hi == 255 ? 0x7f00 : 0);
    }
    const uint32_t factors = ((254u - exp_lo) << 7) | ((254u - exp_hi) << 23);
    uint32_t scaled;
    uint16_t result;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(scaled) : "r"(bits), "r"(factors));
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(result) : "r"(scaled));
#else
    const auto pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&scaled));
    result = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
#endif
    return result;
}

struct DABPair {
    uint32_t da, db;
    unsigned exp_da, exp_db;
};

CUTLASS_DEVICE uint16_t cast_scaled_pair(uint32_t bits, uint32_t factors) {
    uint32_t scaled;
    uint16_t result;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(scaled) : "r"(bits), "r"(factors));
#if __CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 2)
    asm("cvt.rn.satfinite.e4m3x2.bf16x2 %0, %1;" : "=h"(result) : "r"(scaled));
#else
    const auto pair = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&scaled));
    result = __nv_cvt_float2_to_fp8x2(pair, __NV_SATFINITE, __NV_E4M3);
#endif
    return result;
}

CUTLASS_DEVICE __nv_bfloat162 raw_bf16x2(unsigned bits) {
    return *reinterpret_cast<const __nv_bfloat162 *>(&bits);
}

CUTLASS_DEVICE unsigned raw_bits(__nv_bfloat162 value) {
    return *reinterpret_cast<const unsigned *>(&value);
}

CUTLASS_DEVICE uint2 dab_exponents_from_pair(__nv_bfloat162 peak) {
    const auto bits = raw_bits(peak);
    const unsigned lo = bits & 0x7fffu, hi = (bits >> 16) & 0x7fffu;
    // The BF16 significands adjacent to 1.75 stay on their respective sides
    // of the E8M0 ceiling after the FP32 multiplication by 1/448.
    constexpr float inv_limit = 1.f / 448.f;
    const auto scaled = __fmul2_rn(__bfloat1622float2(peak), {inv_limit, inv_limit});
    uint16_t sf;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %2, %1;" : "=h"(sf) : "f"(scaled.x), "f"(scaled.y));
    return {lo >= 0x7f80u ? 255u : lo ? max(1u, unsigned(sf & 255u)) : 127u,
            hi >= 0x7f80u ? 255u : hi ? max(1u, unsigned(sf >> 8)) : 127u};
}

CUTLASS_DEVICE __nv_bfloat162 dab_pair_local_max(uint4 duo) {
    const auto a = __hmax2_nan(raw_bf16x2(duo.x & 0x7fff7fffu), raw_bf16x2(duo.y & 0x7fff7fffu));
    const auto b = __hmax2_nan(raw_bf16x2(duo.z & 0x7fff7fffu), raw_bf16x2(duo.w & 0x7fff7fffu));
    return __hmax2_nan(a, b);
}


CUTLASS_DEVICE DABPair pack_paired_values(uint4 duo, uint2 scale) {
    const unsigned exp_da = scale.x, exp_db = scale.y;
    uint16_t q0, q1, q2, q3;
    if (min(exp_da, exp_db) < 15 || max(exp_da, exp_db) == 255) {
        q0 = scale_and_cast_bf16_pair(duo.x, exp_da, exp_db);
        q1 = scale_and_cast_bf16_pair(duo.y, exp_da, exp_db);
        q2 = scale_and_cast_bf16_pair(duo.z, exp_da, exp_db);
        q3 = scale_and_cast_bf16_pair(duo.w, exp_da, exp_db);
    } else {
        const uint32_t factors = ((254u - exp_da) << 7) | ((254u - exp_db) << 23);
        q0 = cast_scaled_pair(duo.x, factors);
        q1 = cast_scaled_pair(duo.y, factors);
        q2 = cast_scaled_pair(duo.z, factors);
        q3 = cast_scaled_pair(duo.w, factors);
    }
    const uint32_t q01 = q0 | (uint32_t(q1) << 16), q23 = q2 | (uint32_t(q3) << 16);
    return {__byte_perm(q01, q23, 0x6420), __byte_perm(q01, q23, 0x7531), exp_da, exp_db};
}

CUTLASS_DEVICE DABPair pack_paired_octet(uint4 duo) {
    auto peak = dab_pair_local_max(duo);
    CUTLASS_PRAGMA_UNROLL
    for (int off = 4; off; off /= 2)
        peak = __hmax2_nan(peak, raw_bf16x2(__shfl_xor_sync(~0u, raw_bits(peak), off, 8)));
    return pack_paired_values(duo, dab_exponents_from_pair(peak));
}

// Bank assignment is a permutation for both a warp writing a row and four
// octets transposing the columns. A word contains the gate and up derivatives.
CUTLASS_DEVICE int dab_column_offset(int row, int col) {
    const int cg = col / 4;
    const int bank = ((cg % 4) * 8) | ((row / 4) ^ (cg / 4));
    return (((cg / 4) * 4 + row % 4) * 4 + col % 4) * 32 + bank;
}

CUTLASS_DEVICE float short_gate_exp(float gate) {
    const float exponent = __fmul_rn(gate, -0x1.715476p+0f);
    float exp;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(exp) : "f"(exponent));
    return exp;
}

CUTLASS_DEVICE SwiGLUValues epilogue_swiglu(__nv_bfloat162 gate, __nv_bfloat162 up, float g) {
    // FP32 exp underflows only where adding it to 1 already rounds away.
    const auto a = __bfloat1622float2(gate);
    const auto denom = __fadd2_rn({1.f, 1.f}, {short_gate_exp(a.x), short_gate_exp(a.y)});
    const float2 sigmoid{math::fast_rcp(denom.x), math::fast_rcp(denom.y)};
    const auto silu = __fmul2_rn(a, sigmoid);
    const auto activation = __fmul2_rn(silu, __bfloat1622float2(up));
    return {sigmoid, silu, activation, __fmul2_rn(activation, {g, g})};
}

CUTLASS_DEVICE void wait_gate_tape() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
}

template <int I, class Tile>
CUTLASS_DEVICE void prefetch_gate_stripe(Tile &s, const Args &a, int m, int n, int stripe) {
    constexpr int values_per_copy = 8;
    constexpr int copies_per_row = 128 / values_per_copy;
    constexpr int per_plane = Tile::chunks_per_plane;
    const int worker = threadIdx.x - 256;
    CUTLASS_PRAGMA_UNROLL
    for (int idx = worker; idx < 2 * per_plane; idx += 256) {
        const int plane = idx / per_plane;
        const int r = stripe * Tile::gate_rows + idx % per_plane / copies_per_row;
        const int c = idx % copies_per_row * values_per_copy;
        const auto *src = a.ab + (int64_t(m) * 128 + r) * (2 * I) + n + plane * I + c;
        const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(&s.gate_tape[stripe & 1][idx]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
    }
    if (stripe == 0 && worker < 32) {
        const auto *src = a.gate + m * 128 + worker * 4;
        const auto dst = static_cast<uint32_t>(__cvta_generic_to_shared(s.route_weight + worker * 4));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Threads, int I>
CUTLASS_DEVICE void produce_gate_stripe(auto &stripe, auto &s, const Args &a, int m, int n, int group) {
    int tid = threadIdx.x % Threads, lane = tid % 32;
    for (int step = 0; step < 32 / (Threads / 32); ++step) {
        const int local = tid / 32 + step * (Threads / 32);
        int r = group * 32 + local;
        int c = lane * 4;
        int64_t base = (int64_t(m) * 128 + r) * (2 * I) + n + c;
        alignas(8) BF gate[4], up[4], da[4], db[4];
        alignas(16) float u[4];
        auto *gate_src = reinterpret_cast<const uint2 *>(a.ab + base);
        auto *up_src = reinterpret_cast<const uint2 *>(a.ab + base + I);
        using Tile = std::remove_cvref_t<decltype(s)>;
        if constexpr (Tile::stages_gate_tape) {
            const auto *tape = reinterpret_cast<const BF *>(s.gate_tape[group & 1]);
            gate_src = reinterpret_cast<const uint2 *>(tape + local * 128 + c);
            up_src = reinterpret_cast<const uint2 *>(tape + (local + Tile::gate_rows) * 128 + c);
        }
        *reinterpret_cast<uint2 *>(gate) = *gate_src;
        *reinterpret_cast<uint2 *>(up) = *up_src;
        auto grad4 = read_quad(reinterpret_cast<const BF *>(s.output + expert_output_offset<128>(r, c)));
        auto *du = reinterpret_cast<const float *>(&grad4);
        float g;
        if constexpr (Tile::stages_gate_tape)
            g = s.route_weight[r];
        else
            g = a.gate[m * 128 + r];
        float sum = 0;
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const auto gate_pair = *reinterpret_cast<const __nv_bfloat162 *>(gate + j);
            const auto up_pair = *reinterpret_cast<const __nv_bfloat162 *>(up + j);
            const auto grad = *reinterpret_cast<const float2 *>(du + j);
            const auto value = epilogue_swiglu(gate_pair, up_pair, g);
            *reinterpret_cast<float2 *>(u + j) = value.weighted;
            const auto d_gate = __fmul2_rn(grad, value.activation);
            sum = __fadd_rn(__fadd_rn(sum, d_gate.x), d_gate.y);
            const auto a = __bfloat1622float2(gate_pair);
            const auto b = __bfloat1622float2(up_pair);
            const auto weighted = __fmul2_rn(grad, {g, g});
            const float2 one{1.f, 1.f};
            const auto deriv = __fadd2_rn(one, __fmul2_rn(a, __fadd2_rn(one, {-value.sigmoid.x, -value.sigmoid.y})));
            const auto d_gate_input = __fmul2_rn(__fmul2_rn(weighted, b), __fmul2_rn(value.sigmoid, deriv));
            const auto d_up_input = __fmul2_rn(weighted, value.silu);
            *reinterpret_cast<__nv_bfloat162 *>(da + j) = __float22bfloat162_rn(d_gate_input);
            *reinterpret_cast<__nv_bfloat162 *>(db + j) = __float22bfloat162_rn(d_up_input);
        }
        sum = warp_sum(sum);
        if (!lane)
            a.partial[(int64_t(m) * 128 + r) * (I / 128) + n / 128] = sum;
        *reinterpret_cast<float4 *>(&stripe.value[local][c ^ ((local / 4 % 8) * 4)]) =
            *reinterpret_cast<float4 *>(u);
        uint4 duo;
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j) {
            const auto bits = __bfloat16_as_ushort(da[j]) | (uint32_t(__bfloat16_as_ushort(db[j])) << 16);
            reinterpret_cast<unsigned *>(&duo)[j] = bits;
            stripe.dab_words[dab_column_offset(local, c + j)] = bits;
        }
        const auto packed = pack_paired_octet(duo);
        if (!(lane % 8)) {
            a.mid.store_group(int64_t(m) * 2 * I + n, r, lane / 8, __uint_as_float(packed.exp_da << 23));
            a.mid.store_group(int64_t(m) * 2 * I + n + I, r, lane / 8, __uint_as_float(packed.exp_db << 23));
        }
        *reinterpret_cast<uint32_t *>(a.mid.data + base) = packed.da;
        *reinterpret_cast<uint32_t *>(a.mid.data + base + I) = packed.db;
    }
}

template <int Threads, int I>
CUTLASS_DEVICE void consume_gate_stripe(const auto &stripe, const Args &a, int m, int n, int group) {
    store_columns32<Threads>(a.ut, m, n, I, group, [&](int r, int c) {
        return read_quad(&stripe.value[r][c ^ ((r / 4 % 8) * 4)]);
    });
    const int worker = threadIdx.x % Threads;
    const int lane = worker % 8, row = lane * 4;
    const int64_t base = int64_t(m) * (2 * I) + n;
    for (int cg = (worker / 8) * 4; cg < 128; cg += Threads / 2) {
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
            const int col = cg + c;
            uint4 duo;
            CUTLASS_PRAGMA_UNROLL
            for (int j = 0; j < 4; ++j)
                reinterpret_cast<unsigned *>(&duo)[j] = stripe.dab_words[dab_column_offset(row + j, col)];
            const auto packed = pack_paired_octet(duo);
            if (!lane) {
                a.dat.store_group(base, col, group, __uint_as_float(packed.exp_da << 23));
                a.dat.store_group(base + I, col, group, __uint_as_float(packed.exp_db << 23));
            }
            auto *dst = reinterpret_cast<uint32_t *>(a.dat.data) + (base + col) * 32 + group * 8 + lane;
            dst[0] = packed.da;
            dst[I * 32] = packed.db;
        }
    }
}

template <int I> CUTLASS_DEVICE void backward_gate(auto &s, const Args &a, int m, int n) {
    using Tile = std::remove_cvref_t<decltype(s)>;
    for (int group = 0; group < 4; ++group) {
        // The other buffer remains owned by the copy until the barrier below.
        if constexpr (Tile::stages_gate_tape)
            if (group < 3)
                prefetch_gate_stripe<I>(s, a, m, n, group + 1);
        produce_gate_stripe<256, I>(s.stripe, s, a, m, n, group);
        ptx::sync_aligned(256, 1);
        consume_gate_stripe<256, I>(s.stripe, a, m, n, group);
        if constexpr (Tile::stages_gate_tape)
            if (group < 3)
                wait_gate_tape();
        // The final stripe is covered by the epilogue's publication barrier.
        if (group < 3)
            ptx::sync_aligned(256, 1);
    }
}

// Both dW schedules use the same K order and output layout. Each CTA
// owns 128 output columns. Release TMEM before the asynchronous store.
template <int H, int I, int E, bool DWFloat, int GradBytes>
CUTLASS_DEVICE void store_wgrad(auto &tile, auto &pipe, auto &scheduler, const sched::TaskInfo &task,
                                const Args &a, const Maps &maps, uint32_t tmem, unsigned &iteration,
                                const GradientTargets<GradBytes ? 2 * E : 0> &targets, const uintptr_t *remote_dw) {
    using Grad = std::conditional_t<GradBytes == 4, float, cutlass::bfloat16_t>;
    constexpr int rows = std::remove_reference_t<decltype(tile)>::rows;
    constexpr int slots = rows == 256 ? 1 : 2;
    const int tid = threadIdx.x;
    const bool fc2 = task.block_phase == sched::BlockPhase::Weight2;
    const int h = fc2 ? H : 2 * I, w = fc2 ? I : H;
    const int n = (task.n_cluster_idx * 2 + side()) * 128;
    const int expert = task.local_expert_idx, row = task.m_block_idx * rows;
    const int dest = expert * h + row;
    Grad *local = nullptr;
    if constexpr (GradBytes)
        local = reinterpret_cast<Grad *>(targets.words[1 + (fc2 ? E : 0) + expert]) + int64_t(row) * w;
    if constexpr (!DWFloat && !GradBytes) {
        if (tid == 256)
            cute::tma_store_wait<0>();
        ptx::sync_aligned(256, 1);
    }
    const unsigned acc = iteration % slots;
    pipe.tmem_full_barriers[acc].wait((iteration++ / slots) & 1);
    ptx::tcgen05_after_thread_sync();
    scheduler.release_task_info();
    if constexpr (DWFloat) {
        if (n < w) {
            if constexpr (GradBytes) {
                store_accum(tmem, acc * rows, rows, local + n, w, targets.words[0] != 0);
            } else {
                auto *dst = reinterpret_cast<float *>(fc2 ? a.dw2 : a.dw1);
                store_accum(tmem, acc * rows, rows, dst + int64_t(dest) * w + n, w, true);
            }
        }
    } else {
        read_gradient_tile<false, rows>(tile.output, acc, rows / 2, tid / 32 % 4, tid % 32, 1.f,
                                        (tid - 256) / 128 * (rows / 2));
    }
    ptx::tcgen05_before_thread_sync();
    pipe.tmem_empty_barriers[acc].arrive(0u);
    if constexpr (!DWFloat) {
        ptx::sync_aligned(256, 1);
        if constexpr (GradBytes) {
            // Match the original TMA store's BF16 rounding even for FP32 targets.
            const auto remote = remote_dw ? remote_dw[expert] : 0;
            if (remote) {
                auto *mailbox = reinterpret_cast<cutlass::bfloat16_t *>(remote) + (fc2 ? 2LL * I * H : 0);
                add_gradient_rows<rows, 256>(mailbox + int64_t(row) * w, tile.output, w, n, rows, tid - 256, true);
            } else {
                add_gradient_rows<rows, 256>(local, tile.output, w, n, rows, tid - 256, targets.words[0] != 0);
            }
            // The narrow pipeline can immediately reuse output for a dGrad tile.
            ptx::sync_aligned(256, 1);
        } else if (tid == 256 && n < w)
            store_gradient_rows<rows>(fc2 ? &maps.dw2 : &maps.dw1, tile.output, n, dest, rows);
    }
}

template <int H, int I, int E, int Top, int World, bool Back, bool DWFloat, bool Affinity,
          int SMs, int Ring, int M, bool Save, int KTiles = 1, int Depth = 0,
          int DecodeCapacity = 0, int Groups = 1, bool Bounded = false, int GradBytes = 0, int SharedMode = 0>
__global__ __launch_bounds__(512, 1) void routed_block_fp8(Args a, Sizes z,
        const __grid_constant__ Maps maps, const __grid_constant__ BackwardRail rail,
        const __grid_constant__ GradientTargets<GradBytes ? 2 * E : 0> targets, const uintptr_t *remote_dw,
        const int32_t *placement,
        const __grid_constant__ std::conditional_t<SharedMode != 0, LocalExpert, uint32_t> local) {
    constexpr bool WithShared = SharedMode != 0, Trace = SharedMode == 2 || SharedMode == 6;
    static_assert(!WithShared || (!Back && !DecodeCapacity && H % 256 == 0 && I % 128 == 0));
    uint64_t *trace = nullptr;
    // Sequence parallel mode receives all eight local row slices. Each rank
    // owns a 64- or 128-wide BF16 FFN shard, rounded up to one 128-wide tile.
    constexpr int SharedI = SharedMode == 4 ? 128 : I;
    static_assert(SharedMode != 4 || (I == 512 || I == 1024));
    if constexpr (Trace) trace = local.trace;
    static_assert(!GradBytes || (Back && (GradBytes == 2 || GradBytes == 4)));
    extern __shared__ __align__(1024) uint8_t storage[];
    using Shared = Storage<M, Back, KTiles, Depth>;
    using Tile = typename Shared::Tile;
    constexpr bool wide = Back && wide_wgrad<H>;
    constexpr int stages = Tile::stages;
    // Two M256 accumulators would consume all 512 TMEM columns, leaving none for scales.
    constexpr int accumulators = M == 256 ? 1 : 2;
    constexpr auto tmem_cols = utils::get_num_aligned_tmem_cols<accumulators * M + 4 + Tile::sf_rows / 32>();
    static_assert(sizeof(Shared) <= 229376 && (!Back || M == 128));
    static_assert(E * World <= 2048);
    auto &shared = *reinterpret_cast<Shared *>(storage);
    auto &s = shared.main;
    int tid = threadIdx.x, warp = tid / 32;
    // The warmup, reservation, cluster task publication and dW tail are shared
    // with the BF16/NVFP4 pipeline. Only the operands and the epilogue differ.
    constexpr int first_width = Back ? I : 2 * I, first = (first_width + 255) / 256;
    constexpr sched::ScheduleColumns schedule(first_width, H, Affinity);
    layout::SymBuffer<World> sym{};
    sym.rank_idx = z.rank;
    sym.base = reinterpret_cast<int64_t>(a.peer[z.rank] + z.directory);
    for (int r = 0; r < World; ++r)
        sym.offsets[r] = a.peer[r] - a.peer[z.rank];
    layout::Workspace workspace(sym.get_base_ptr(), World, E * World, z.cap / Top, Top, 0);
    constexpr bool Decode = DecodeCapacity != 0;
    static_assert(!Decode || (!Back && !Save && Ring >= layout::worst_case_blocks(int64_t(DecodeCapacity) * World * Top, E, M)));
    static_assert(!Bounded || (!Back && !Save && !Decode));
    sched::MegaMoEScheduler<M, 128, 128, schedule.first, H, schedule.second, Back ? 2 * I : I, E, SMs, World,
                            Ring, Bounded && !Affinity ? 1 : schedule.domains, Decode, false, 0, Bounded>
        scheduler(workspace, shared.pipe.tasks_full, shared.pipe.tasks_empty, shared.pipe.tasks);
    if (tid < 4)
        shared.pull[tid].init(1);
    shared.pipe.init(tid, KTiles);
    if constexpr (wide) {
        shared.dw.init(tid, 1);
        if (!tid)
            shared.transition.init(1);
    }
    if (!tid)
        shared.returned.init(256);
    cutlass::arch::fence_barrier_init();
    cute::cluster_sync();
    if (warp == 8)
        cute::TMEM::Allocator2Sm().allocate(tmem_cols, &shared.tmem);
    cute::cluster_sync();
    const int blocks = z.blocks;
    auto *activated = reinterpret_cast<uint32_t *>(a.ready), *pulled = activated + blocks,
         *columns = pulled + blocks,
         *x_columns = columns + blocks, *counters = x_columns + (Back ? blocks : 0), *dw_cursor = counters + 4;
    using Pool = layout::RowPool<Decode, M, Ring * M>;
    constexpr bool masked = !Back && I <= 4096;
    using Dependency = sched::L2KBlockDependency<masked ? 2 * I : 256, 128, 128>;
    auto *mask = reinterpret_cast<uint64_t *>(a.ready + ((3 * blocks + 7) & ~1));
    auto *first_empty = reinterpret_cast<uint32_t *>(mask) + (masked ? 2 * blocks : 0),
         *second_empty = first_empty + Ring;
    // dX stores depend on the FC1 reduction length. Keep the I/H test
    // for X staging separate: short reductions also favor vectors at 2I > H.
    constexpr bool vector_return = I <= 512;
    constexpr int pull_tasks = H / 128;
    BackwardIO io{};
    io.peers = reinterpret_cast<const int64_t *>(a.peer);
    io.dx = reinterpret_cast<cutlass::bfloat16_t *>(a.y);
    io.dg = a.dg;
    io.routes32 = a.routes;
    // Wait for the physical worker, but recover gate slots from logical routes.
    if constexpr (Back)
        io.placement = placement;
    io.dx_offset = z.out;
    io.dg_offset = z.dg;
    io.rank = z.rank;
    io.capacity = z.cap / Top;
    io.tokens = z.tokens;
    io.topk = Top;
    io.origins = a.orig;
    if constexpr (Back) {
        for (int j = blockIdx.x * blockDim.x + tid; j < 4 * blocks + 7; j += gridDim.x * blockDim.x)
            a.ready[j] = 0;
        comm::grid_sync<SMs, 1>(workspace, blockIdx.x, tid, [] { __syncthreads(); });
#ifndef WEFT_USE_GIN
        stage_dy_rows<H, 512>(a, z, a.peer[z.rank], z.tokens, 0);
        __syncthreads();
#endif
        if (warp < 4) {
            BackwardComm<World, SMs> comm(io, z.directory);
#ifdef WEFT_USE_GIN
            dispatch_gradient<SMs>(rail, dy_row_bytes<H>, comm, [&](const BackwardWindow &w, uint8_t *dst, int offset) {
                stage_dy_rows<H, 128>(a, z, dst, w.rows, offset);
            });
#else
            comm.template sync<61>();
#endif
        }
    }
    if constexpr (Decode) {
        // The source histogram aliases the row staging buffers. The receive
        // directory must remain valid until the scheduler has read it.
        // Every FP8 replay zeroes the control page before the peer barrier.
        __shared__ unsigned received[E];
        if (warp < 4)
            decode::dispatch<false, E * World, Top, World, SMs, 128, 3, 0>(
                workspace, a.routes, sym, z.tokens, received, 1u);
        __syncthreads();
        scheduler.decode_counts = received;
    }
    if (warp < 4) {
        if constexpr (!Back) {
            dispatch<H, I, E, Top, World, SMs, Ring, M, Save, Decode, Trace>(
                a, z, scheduler, shared, sym, pulled, first_empty, trace);
        } else {
            gather_dy_rows<H, Top>(shared, a, z, pulled);
            prepare_columns<H, 128>(shared.dy, a.dy, a.dyt, blocks, columns, pulled);
        }
    }
    if constexpr (Back) {
        // Narrow SwiGLU leaves room before the first epilogue. For wide experts
        // start that epilogue immediately and reuse the dY scratch after pull.
        if constexpr (2 * I < H) {
            if (warp >= 8)
                prepare_columns<H, 256>(s.x_rows, a.x, a.xt, blocks, x_columns);
        } else if (warp < 4) {
            prepare_columns<H, 128>(shared.dy, a.x, a.xt, blocks, x_columns);
        }
    }
    auto load_panel = [&](auto &tile, auto &pipe, const sched::TaskInfo &task, unsigned &stage, unsigned &phase) {
        using Data = std::remove_reference_t<decltype(tile)>;
        constexpr int parts = Data::k_tiles;
        const bool dw = wide ? Data::rows == 256 : task.is_wgrad();
        const bool producer = task.block_phase == sched::BlockPhase::Linear1;
        int begin = dw ? task.pool_block_idx / 128 : 0, m = task.pool_block_idx;
        int sf_tile = !Back && !Save ? Pool::block(m) : m;
        int data_row = Save ? (task.local_expert_idx ? a.ends[task.local_expert_idx - 1] : 0) +
                                                 task.m_block_idx * M
                                           : sf_tile * M;
        Dependency dependency(mask + (masked ? m : 0), 0);
        if (!dw && warp == 4) {
            if (producer) {
                unsigned expected = Back ? pull_tasks : task.valid_m;
                while (ptx::ld_acq(pulled + m) < expected) {
                }
            } else if constexpr (!masked) {
                while (ptx::ld_acq(activated + m) < 2 * first) {
                }
            }
            ptx::fence_async_global();
        }
        if (dw) {
            bool dw2 = task.block_phase == sched::BlockPhase::Weight2;
            if ((warp == 4) == dw2)
                acquire_wgrad_panels(dw2 ? columns : x_columns, task, H / 128);
            else
                acquire_wgrad_panels(activated, task, 2 * first);
        }
        for (unsigned b = 0; b < task.shape_k / 128; ++b) {
            int k = begin + b;
            if constexpr (masked) {
                if (!producer && warp == 4) {
                    dependency.wait(b);
                    ptx::fence_async_global();
                }
            }
            unsigned part = b % parts;
            if (!part)
                pipe.empty_barriers[stage].wait(phase ^ 1);
            load<Back, H, I>(tile, pipe, maps, a, task, k, stage * parts + part, warp == 5, data_row, sf_tile);
            __syncwarp();
            if constexpr (parts == 2) {
                if (!part && b + 1 < task.shape_k / 128)
                    continue;
                // An expert with an odd number of K128 panels has a one-atom tail.
                if (!part && threadIdx.x % 32 == 0)
                    pipe.full_barriers[stage].arrive(0u);
            }
            if (++stage == Data::stages) {
                stage = 0;
                phase ^= 1;
            }
        }
    };
    auto load_task = [&](const sched::TaskInfo &task, unsigned &stage, unsigned &phase) {
        load_panel(s, shared.pipe, task, stage, phase);
    };
    auto reserve = [&]() {
        if constexpr (wide)
            scheduler.template mainloop<I, H>(a.domains, a.ends, counters, [] { return sched::TaskInfo{}; });
        else if constexpr (Back)
            schedule_backward<H, I, E, 128>(scheduler, a.domains, a.ends, counters, dw_cursor);
        else
            scheduler.template mainloop<first_width, H, WithShared, SharedI>(
                a.domains, nullptr, nullptr, nullptr, z.tokens * (SharedMode == 4 ? 8 : 1));
    };
    unsigned iter = 0;
    auto epilogue = [&](const sched::TaskInfo &task) {
        if constexpr (Back && !wide) {
            if (task.is_wgrad()) {
                store_wgrad<H, I, E, DWFloat, GradBytes>(s, shared.pipe, scheduler, task, a, maps, shared.tmem,
                                                          iter, targets, remote_dw);
                return;
            }
        }
        const bool producer = task.block_phase == sched::BlockPhase::Linear1;
        int m = task.pool_block_idx, e = task.local_expert_idx;
        int row = Save && !(WithShared && e == E) ?
                  (e ? a.ends[e - 1] : 0) + task.m_block_idx * M : m * M;
        int n = (task.n_cluster_idx * 2 + side()) * 128;
        if (!Back && producer)
            n = task.n_cluster_idx * 128;
        if constexpr (Tile::stages_gate_tape) {
            if (producer && n < I)
                prefetch_gate_stripe<I>(s, a, m, n, 0);
        } else if constexpr (Back) {
            const int worker = threadIdx.x - 256;
            const int r = worker / 2, col = (worker % 2) * 64;
            if (producer && n < I && r < 64) {
                const BF *gate = a.ab + (int64_t(m) * 128 + r) * (2 * I) + n + col;
                asm volatile("prefetch.global.L1 [%0]; prefetch.global.L1 [%1];"
                             :: "l"(gate), "l"(gate + I));
            }
        }
        unsigned acc = iter % accumulators;
        shared.pipe.tmem_full_barriers[acc].wait((iter++ / accumulators) & 1);
        ptx::tcgen05_after_thread_sync();
        scheduler.release_task_info();
        unsigned first_row = (tid - 256) / 128 * (M / 2);
        int valid = max(0, min(int(task.valid_m) - int(first_row), M / 2));
        read_gradient_tile<false, M>(s.output, acc, valid, warp % 4, tid % 32, 1.f, first_row);
        ptx::tcgen05_before_thread_sync();
        shared.pipe.tmem_empty_barriers[acc].arrive(0u);
        if constexpr (Tile::stages_gate_tape)
            if (producer && n < I)
                wait_gate_tape();
        ptx::sync_aligned(256, 1);
        if constexpr (WithShared) {
            if (e == E) {
                store_shared<H, SharedI, M, SharedMode>(local, s, task);
                return;
            }
        }
        if (producer) {
            if constexpr (Back) {
                if (n < I)
                    backward_gate<I>(s, a, m, n);
            } else {
                int physical = Save ? m : Pool::block(m);
                if constexpr (!Save && !Decode) {
                    unsigned target = Pool::generation(m) * 2 * ((H + 255) / 256);
                    while (ptx::ld_acq(second_empty + physical) < target) {
                    }
                }
                forward_gate<I, M>(s, a, row, Save ? row : physical * M, physical, n,
                                            task.valid_m);
                if (!Save && !Decode && tid == 256)
                    ptx::red_add_rel(first_empty + physical, 1u);
            }
            ptx::fence_async_global();
            ptx::sync_aligned(256, 1);
            if (tid == 256) {
                if constexpr (masked)
                    Dependency::arrive(mask + m, task.n_cluster_idx * 2 + side());
                else
                    ptx::red_add_rel(activated + m, 1u);
            }
        } else {
            if (n < H) {
                auto read = [&](int r, int col) {
                    return *reinterpret_cast<const uint4 *>(s.output + expert_output_offset<M>(r, col));
                };
                using Comm = BackwardComm<World, SMs>;
                if constexpr (Back) {
                    // GIN packs token-major slots on the local rail peer. Single-node
                    // combine reads slot-major rows from the original token rank.
                    // For short FC1 reductions, two vector writers avoid the
                    // shared-memory repack and drain of the bulk path.
                    if constexpr (vector_return)
                        Comm::template return_tile_vector<H, I>(
                            io, a.partial, row, n, task.valid_m, tid - 256, z.local_return, read);
                    else
                        Comm::template return_tile_bulk<H, I>(
                            io, a.partial, row, n, task.valid_m, tid - 256, s.dx_rows, z.local_return, read);
                } else {
                    Comm::template return_tile<H, I, Back, 256>(
                        io, a.partial, row, n, task.valid_m, tid - 256, z.local_return, read);
                }
            }
            if constexpr (!Back)
                if (!Save && !Decode && tid == 256)
                    ptx::red_add_rel(second_empty + Pool::block(m), 1u);
        }
        ptx::sync_aligned(256, 1);
    };
    auto combine = [&]() {
        if (z.local_return) {
            BackwardComm<World, SMs> comm(io, z.directory);
            if constexpr (Trace) {
                if (!blockIdx.x && !tid) {
                    trace[4] = Groups;
                    trace[5] = 4;
                }
                comm.template combine<H, E * World, Back, Groups>([&](unsigned row, bool done) {
                    constexpr int cols = (2 * I + H) / 256;
                    timestamp(trace + 8 * SMs + 2 * (((z.tokens + M - 1) / M) * cols + row) + done);
                });
            } else
                comm.template combine<H, E * World, Back, Groups>();
        }
#ifdef WEFT_USE_GIN
        else if constexpr (Back) {
            BackwardComm<World, SMs> comm(io, z.directory);
#ifdef WEFT_GIN_FUSED_RETURN
            return_gradients<H, false, 4096>(rail, comm, shared.dispatch_rows, shared.pack_barriers);
#else
            return_gradients<H, false>(rail, comm);
#endif
        }
#endif
    };
    if constexpr (WithShared) {
        // Only the A loader needs the complete shared intermediate. It meets
        // the epilogue before either waits for a shared FC2 accumulator. Empty
        // and short stripes also participate exactly once, after their last task.
        auto tail = [](const auto &t) {
            return t.local_expert_idx == E && t.block_phase == sched::BlockPhase::Linear2;
        };
        auto join = [&] {
            if (warp >= 8) shared.returned.arrive();  // release routed combine
            ptx::sync_unaligned(288, 5);
            if (warp == 4) {
                comm::grid_sync<SMs, 1>(workspace, blockIdx.x, tid - 128, [] { __syncwarp(); });
                ptx::fence_async_global();
            }
        };
        bool joined = false;
        sched::TaskInfo task;
        if (warp < 4) {
            shared.returned.wait(0);
            combine();
        } else if (warp < 6) {
            unsigned stage = 0, phase = 0;
            while (scheduler.get_next_task(task)) {
                if (task.local_expert_idx == E) {
                    if (warp == 4 && !joined && tail(task)) {
                        join();
                        joined = true;
                    }
                    load_shared<M, KTiles, stages>(local, s, shared.pipe, task, stage, phase);
                } else
                    load_task(task, stage, phase);
            }
            if (warp == 4 && !joined) join();
        } else if (warp == 6) {
            if (!side()) {
                auto observe = [&](const auto &t, bool begin) {
                    if constexpr (Trace) {
                        if (t.local_expert_idx == E && tid == 192) {
                            int tile = t.m_block_idx * ((2 * I + H) / 256) + t.n_cluster_idx +
                                       (tail(t) ? 2 * I / 256 : 0);
                            timestamp(trace + 8 * SMs + 2 * tile + !begin);
                        }
                    }
                };
                expert_gemm<ExpertFormat::BlockFP8, M, 128, stages, false, E>(scheduler, s, shared.pipe, observe);
            }
        } else if (warp == 7) {
            if (!side()) reserve();
        } else {
            while (scheduler.get_next_task(task)) {
                if (!joined && tail(task)) {
                    join();
                    joined = true;
                }
                epilogue(task);
            }
            if (!joined) join();
        }
    } else {
        run_expert_pipeline<ExpertFormat::BlockFP8, M, 128, stages, Back>(
            scheduler, s, shared.pipe, load_task, reserve, epilogue, combine, shared.returned);
    }
    if constexpr (wide) {
        if (warp >= 4) {
            // Both CTAs must drain the dGrad pipeline before either starts to
            // overwrite shared operands. Warps 0-3 can combine concurrently.
            cutlass::arch::fence_view_async_shared();
            ptx::sync_unaligned(384, 5);
            if (tid == 128)
                shared.transition.arrive(1u - side());
            shared.transition.wait(0);
            ptx::sync_unaligned(384, 5);
            ptx::tcgen05_after_thread_sync();
            auto &data = shared.wide;
            auto &pipe = shared.dw;
            decltype(scheduler) next(workspace, pipe.tasks_full, pipe.tasks_empty, pipe.tasks);
            auto fetch = [&](const sched::TaskInfo &task, unsigned &stage, unsigned &phase) {
                load_panel(data, pipe, task, stage, phase);
            };
            auto claim = [&]() {
                while (true) {
                    pipe.tasks_empty[next.sched_stage_idx].wait(next.sched_phase ^ 1);
                    auto task = claim_wgrad<H, I, E, 256>(a.ends, dw_cursor);
                    next.publish_task(task);
                    if (!task.is_valid())
                        break;
                }
            };
            unsigned dw_iter = 0;
            auto store = [&](const sched::TaskInfo &task) {
                store_wgrad<H, I, E, DWFloat, GradBytes>(data, pipe, next, task, a, maps, shared.tmem,
                                                          dw_iter, targets, remote_dw);
            };
            run_expert_pipeline<ExpertFormat::BlockFP8, 256, 128, WideTile::stages, true, false>(
                next, data, pipe, fetch, claim, store, [] {}, shared.returned);
        }
    }
    if constexpr (Back && !DWFloat && !GradBytes)
        if (tid == 256)
            ptx::tma_store_wait<0>();
    cute::cluster_sync();
    if (warp == 8)
        cute::TMEM::Allocator2Sm().free(shared.tmem, tmem_cols);
}
} // namespace weftmoe::sm100::block_fp8
