#pragma once
#include "fused/mma/block_fp8.cuh"

#include "backward_wgrad.cuh"
#include "backward_comm.cuh"
#include "fused/comm/dispatch.cuh"

namespace weftmoe::sm100::block_fp8 {

CUTLASS_DEVICE float warp_sum(float x) {
    for (int i = 16; i; i /= 2)
        x += __shfl_xor_sync(~0u, x, i);
    return x;
}
CUTLASS_DEVICE float quant_scale(unsigned bits) {
    int exponent = bits ? max(1, int(bits >> 23) - 8 + int((bits & 0x7fffff) > 0x600000)) : 127;
    return __uint_as_float(exponent << 23);
}
CUTLASS_DEVICE uint32_t pack4(float x0, float x1, float x2, float x3, float sf) {
    float inv = __uint_as_float(0x7f000000 - __float_as_uint(sf));
    uint32_t lo = __nv_cvt_float2_to_fp8x2({x0 * inv, x1 * inv}, __NV_SATFINITE, __NV_E4M3);
    uint32_t hi = __nv_cvt_float2_to_fp8x2({x2 * inv, x3 * inv}, __NV_SATFINITE, __NV_E4M3);
    return lo | (hi << 16);
}
CUTLASS_DEVICE unsigned max4(float a, float b, float c, float d) {
    return __float_as_uint(fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d))));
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
CUTLASS_DEVICE float group_scale(unsigned bits) {
    CUTLASS_PRAGMA_UNROLL
    for (int offset = Lanes / 2; offset; offset /= 2)
        bits = max(bits, __shfl_xor_sync(~0u, bits, offset, Lanes));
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

template <int H, int Top>
CUTLASS_DEVICE void pull_dy_panel(auto &s, const Args &a, const Sizes &z, int m, int ch, uint32_t *ready) {
    int tid = threadIdx.x;
    const int warp = tid / 32, lane = tid % 32;
    // Pull original BF16 dY at the expert so both orientations have independent scales.
    int64_t base = int64_t(m) * H + ch;
    // The two 32-row TMA buffers fit inside the existing X-transpose scratch.
    // Each barrier is used twice per panel and starts the next panel at phase zero.
    auto start = [&](int group) {
        if (tid < 32) {
            int slot = max(0, a.orig[m * 128 + group * 32 + tid]);
            auto *peer = reinterpret_cast<const BF *>(a.peer[slot / int(z.cap)]);
            ptx::tma_load_1d(s.dy_rows[group % 2][tid], peer + int64_t(slot % z.cap / Top) * H + ch,
                             &s.pull[group % 2], 256);
        }
        if (!tid)
            s.pull[group % 2].arrive_and_expect_tx(32 * 256);
    };
    start(0);
    for (int group = 0; group < 4; ++group) {
        if (group + 1 < 4)
            start(group + 1);
        s.pull[group % 2].wait(group / 2);
        auto &tile = s.dy_rows[group % 2];
        for (int r = warp; r < 32; r += 4) {
            int row = group * 32 + r;
            auto *src = &tile[r][lane * 4];
            if (a.orig[m * 128 + row] < 0)
                *reinterpret_cast<uint2 *>(src) = {};
            auto q = read_quad(src);
            float sf = group_scale<8>(max4(q.x, q.y, q.z, q.w));
            if (!(lane % 8))
                a.dy.store_group(base, row, lane / 8, sf);
            *reinterpret_cast<uint32_t *>(a.dy.data + int64_t(m * 128 + row) * H + ch + lane * 4) =
                pack4(q.x, q.y, q.z, q.w, sf);
        }
        ptx::fence_async_global();
        ptx::sync_aligned(128, 3);
        if (!tid && group == 3)
            ptx::red_add_rel(ready + m, 1u);
        store_columns32<128>(a.dyt, m, ch, H, group, [&](int r, int c) { return read_quad(&tile[r][c]); });
        cutlass::arch::fence_view_async_shared();
        ptx::sync_aligned(128, 3);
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
        auto scales = reinterpret_cast<const float4 *>(peer + z.sf)[int64_t(token) * (H / 128) + k];
        uint32_t word = (__float_as_uint(scales.x) >> 23) | ((__float_as_uint(scales.y) >> 23) << 8) |
                        ((__float_as_uint(scales.z) >> 23) << 16) | ((__float_as_uint(scales.w) >> 23) << 24);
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

template <int H, int I, int E, int Top, int World, int SMs, int Ring, int M, bool Save, class Scheduler>
CUTLASS_DEVICE void dispatch(const Args &a, const Sizes &z, Scheduler &scheduler, auto &s,
                             const layout::SymBuffer<World> &sym, uint32_t *ready, uint32_t *empty) {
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
    scheduler.fetch_expert_recv_count();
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
    for (unsigned t = warp; cursor.template locate_round_robin<M, E>(scheduler, t); t += SMs * 4) {
        unsigned e = cursor.current_expert_idx, src = cursor.current_rank_in_expert_idx;
        unsigned logical = cursor.expert_pool_block_offset * M + cursor.token_idx_in_expert;
        int slot = *scheduler.workspace.get_src_token_topk_idx_ptr(e, src, cursor.token_idx_in_rank);
        unsigned row = Save ? (e ? a.ends[e - 1] : 0) + cursor.token_idx_in_expert : logical;
        using Pool = layout::RowPool<Save, M, Ring * M>;
        if constexpr (!Save) {
            unsigned target = Pool::generation(logical / M) * (2 * I / 128);
            while (ptx::ld_acq(empty + Pool::block(logical / M)) < target) {
            }
        }
        pull_forward<H, Top, M, Save>(s, a, z, row, Save ? row : Pool::row(logical), Pool::block(logical / M),
                                logical % M, src * z.cap + slot, phase);
        if (threadIdx.x % 32 == 0)
            ptx::red_add_rel(ready + logical / M, 1u);
    }
}

// One CTA owns each 128-token by 128-channel panel. Only the dW1 operand
// loader waits on these counters; dGrad and dW2 may make progress independently.
template <int H, int Threads>
CUTLASS_DEVICE void prepare_x_columns(PackedRows &rows, const Args &a, int blocks, uint32_t *ready) {
    constexpr int barrier = Threads == 128 ? 3 : 4;
    const int tid = threadIdx.x % Threads;
    for (int t = blockIdx.x; t < blocks * (H / 128); t += gridDim.x) {
        int m = t / (H / 128), ch = t % (H / 128) * 128;
        if (tid < 128)
            rows.scale[tid] = a.x.word(int64_t(m) * H + ch, tid);
        for (int j = tid; j < 128 * 8; j += Threads) {
            int r = j / 8, c = j % 8 * 16;
            *reinterpret_cast<uint4 *>(rows.tile[PackedRows::physical(r)] + c) =
                *reinterpret_cast<const uint4 *>(a.x.data + (int64_t(m) * 128 + r) * H + ch + c);
        }
        ptx::sync_aligned(Threads, barrier);
        for (int group = 0; group < 4; ++group)
            store_columns32<Threads>(a.xt, m, ch, H, group, [&](int r, int c) {
                r += group * 32;
                auto q = read_quad(rows.tile[PackedRows::physical(r)] + c);
                float sf = __uint_as_float(((rows.scale[r] >> (c / 32 * 8)) & 255u) << 23);
                return float4{q.x * sf, q.y * sf, q.z * sf, q.w * sf};
            });
        ptx::fence_async_global();
        ptx::sync_aligned(Threads, barrier);
        if (!tid)
            ptx::red_add_rel(ready + m, 1u);
    }
}
template <int I, int M>
CUTLASS_DEVICE void forward_gate(auto &s, const Args &a, int row, int physical, int sf_tile, int n, int valid) {
    int lane = threadIdx.x % 32, half = side() * 64;
    constexpr int SF = (M + 127) / 128 * 128;
    for (int r = (threadIdx.x - 256) / 32; r < valid; r += 8) {
        int c = lane * 2;
        int interleaved = c / 8 * 16 + c % 8;
        auto read_pair = [&](int col) {
            return *reinterpret_cast<const __nv_bfloat162 *>(s.output + expert_output_offset<M>(r, col));
        };
        auto gate = read_pair(interleaved), up = read_pair(interleaved + 8);
        int64_t dst = (int64_t(row) + r) * (2 * I) + n + half + c;
        if (a.ab) {
            *reinterpret_cast<__nv_bfloat162 *>(a.ab + dst) = gate;
            *reinterpret_cast<__nv_bfloat162 *>(a.ab + dst + I) = up;
        }
        float g = a.gate[row + r];
        auto u = swiglu(gate, up, {g, g}).weighted;
        float sf = group_scale<16>(__float_as_uint(fmaxf(fabsf(u.x), fabsf(u.y))));
        if (!(lane % 16))
            a.mid.store_group((int64_t(sf_tile) * (I / 128) + n / 128) * SF + r / 128 * 128,
                              r % 128, (half + c) / 32, sf);
        float inv = __uint_as_float(0x7f000000 - __float_as_uint(sf));
        auto mid = a.mid.data + (int64_t(physical) + r) * I + n + half + c;
        *reinterpret_cast<uint16_t *>(mid) =
            __nv_cvt_float2_to_fp8x2({u.x * inv, u.y * inv}, __NV_SATFINITE, __NV_E4M3);
    }
}

template <int Threads, int I>
CUTLASS_DEVICE void produce_gate_stripe(auto &stripe, const auto &s, const Args &a, int m, int n, int group) {
    int tid = threadIdx.x % Threads, lane = tid % 32;
    for (int local = tid / 32; local < 32; local += Threads / 32) {
        int r = group * 32 + local;
        int c = lane * 4;
        int64_t base = (int64_t(m) * 128 + r) * (2 * I) + n + c;
        alignas(8) BF gate[4], up[4], da[4], db[4];
        alignas(16) float u[4];
        *reinterpret_cast<uint2 *>(gate) = *reinterpret_cast<const uint2 *>(a.ab + base);
        *reinterpret_cast<uint2 *>(up) = *reinterpret_cast<const uint2 *>(a.ab + base + I);
        auto grad4 = read_quad(reinterpret_cast<const BF *>(s.output + expert_output_offset<128>(r, c)));
        auto *du = reinterpret_cast<const float *>(&grad4);
        float g = a.gate[m * 128 + r], sum = 0;
#pragma unroll
        for (int j = 0; j < 4; j += 2) {
            const auto value = swiglu(*reinterpret_cast<__nv_bfloat162 *>(gate + j),
                                      *reinterpret_cast<__nv_bfloat162 *>(up + j), {g, g});
            *reinterpret_cast<float2 *>(u + j) = value.weighted;
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                float x = gate[j + c], b = up[j + c], dy = du[j + c];
                float sig = c ? value.sigmoid.y : value.sigmoid.x;
                sum = __fadd_rn(sum, __fmul_rn(dy, c ? value.activation.y : value.activation.x));
                const auto grad = swiglu_gradient<true>(dy, g, x, b, sig, c ? value.silu.y : value.silu.x);
                da[j + c] = __float2bfloat16(grad.x);
                db[j + c] = __float2bfloat16(grad.y);
            }
        }
        sum = warp_sum(sum);
        if (!lane)
            a.partial[(int64_t(m) * 128 + r) * (I / 128) + n / 128] = sum;
        *reinterpret_cast<float4 *>(&stripe.value[local][c ^ ((local / 4 % 8) * 4)]) =
            *reinterpret_cast<float4 *>(u);
        int offset = c ^ ((local / 4 % 8) * 4);
        *reinterpret_cast<uint2 *>(&stripe.da[local][offset]) = *reinterpret_cast<uint2 *>(da);
        *reinterpret_cast<uint2 *>(&stripe.db[local][offset]) = *reinterpret_cast<uint2 *>(db);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const BF *d = j ? db : da;
            float sf = group_scale<8>(max4(d[0], d[1], d[2], d[3]));
            if (!(lane % 8))
                a.mid.store_group(int64_t(m) * 2 * I + n + j * I, r, lane / 8, sf);
            *reinterpret_cast<uint32_t *>(a.mid.data + base + j * I) = pack4(d[0], d[1], d[2], d[3], sf);
        }
    }
}

template <int Threads, int I>
CUTLASS_DEVICE void consume_gate_stripe(const auto &stripe, const Args &a, int m, int n, int group) {
    store_columns32<Threads>(a.ut, m, n, I, group, [&](int r, int c) {
        return read_quad(&stripe.value[r][c ^ ((r / 4 % 8) * 4)]);
    });
    for (int side = 0; side < 2; ++side)
        store_columns32<Threads>(a.dat, m, n + side * I, 2 * I, group, [&](int r, int c) {
            return read_quad(&(side ? stripe.db : stripe.da)[r][c ^ ((r / 4 % 8) * 4)]);
        });
}

template <int I> CUTLASS_DEVICE void backward_gate(auto &s, const Args &a, int m, int n) {
    for (int group = 0; group < 4; ++group) {
        produce_gate_stripe<256, I>(s.stripe, s, a, m, n, group);
        ptx::sync_aligned(256, 1);
        consume_gate_stripe<256, I>(s.stripe, a, m, n, group);
        ptx::sync_aligned(256, 1);
    }
}

template <int H, int I, int E, int Top, int World, bool Back, bool DWFloat, bool Affinity,
          int SMs, int Ring, int M, bool Save>
__global__ __launch_bounds__(512, 1) void routed_block_fp8(Args a, Sizes z,
                                                           const __grid_constant__ Maps maps, const __grid_constant__ BackwardRail rail) {
    extern __shared__ __align__(1024) uint8_t storage[];
    using Tile = Storage<M, Back>;
    constexpr int stages = Tile::stages;
    // Two M256 accumulators would consume all 512 TMEM columns, leaving none for scales.
    constexpr int accumulators = M == 256 ? 1 : 2;
    constexpr auto tmem_cols = utils::get_num_aligned_tmem_cols<accumulators * M + 4 + Tile::sf_rows / 32>();
    static_assert(sizeof(Tile) <= 229376 && (!Back || M == 128));
    static_assert(E * World <= 2048);
    auto &s = *reinterpret_cast<Tile *>(storage);
    int tid = threadIdx.x, warp = tid / 32;
    // The warmup, reservation, cluster task publication and dW tail are shared
    // with the BF16/NVFP4 pipeline. Only the operands and the epilogue differ.
    constexpr int first_width = Back ? I : 2 * I, first = (first_width + 255) / 256;
    constexpr int unit = Affinity && first_width > 256 && H > 256 ? 512 : 256;
    constexpr int n1 = (first_width + unit - 1) / unit * unit, n2 = (H + unit - 1) / unit * unit;
    constexpr int domains = n1 % 512 == 0 && n2 % 512 == 0 ? 2 : 1;
    layout::SymBuffer<World> sym{};
    sym.rank_idx = z.rank;
    sym.base = reinterpret_cast<int64_t>(a.peer[z.rank] + z.directory);
    for (int r = 0; r < World; ++r)
        sym.offsets[r] = a.peer[r] - a.peer[z.rank];
    layout::Workspace workspace(sym.get_base_ptr(), World, E * World, z.cap / Top, Top, 0);
    sched::MegaMoEScheduler<M, 128, 128, n1, H, n2, Back ? 2 * I : I, E, SMs, World, 1, domains, false, false,
                            0>
        scheduler(workspace, s.tasks_full, s.tasks_empty, s.tasks);
    if (tid < 4)
        s.pull[tid].init(1);
    if (tid < stages) {
        s.full_barriers[tid].init(4);
        s.empty_barriers[tid].init(1);
    }
    if (tid < 2) {
        s.tasks_full[tid].init(1);
        s.tasks_empty[tid].init(512);
        s.tmem_full_barriers[tid].init(1);
        s.tmem_empty_barriers[tid].init(512);
    }
    if (!tid)
        s.returned.init(256);
    cutlass::arch::fence_barrier_init();
    cute::cluster_sync();
    if (warp == 8)
        cute::TMEM::Allocator2Sm().allocate(tmem_cols, &s.tmem);
    cute::cluster_sync();
    const int blocks = z.blocks;
    auto *activated = reinterpret_cast<uint32_t *>(a.ready), *pulled = activated + blocks,
         *columns = pulled + blocks,
         *x_columns = columns + blocks, *counters = x_columns + (Back ? blocks : 0), *dw_cursor = counters + 4;
    using Pool = layout::RowPool<false, M, Ring * M>;
    constexpr bool masked = !Back && I <= 4096;
    using Dependency = sched::L2KBlockDependency<masked ? 2 * I : 256, 128, 128>;
    auto *mask = reinterpret_cast<uint64_t *>(a.ready + ((3 * blocks + 7) & ~1));
    auto *first_empty = reinterpret_cast<uint32_t *>(mask) + (masked ? 2 * blocks : 0),
         *second_empty = first_empty + Ring;
    constexpr int pull_tasks = H / 128;
    BackwardIO io{};
    io.peers = reinterpret_cast<const int64_t *>(a.peer);
    io.dx = reinterpret_cast<cutlass::bfloat16_t *>(a.y);
    io.dg = a.dg;
    io.routes32 = a.routes;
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
        if (warp < 4) {
            io.dy = reinterpret_cast<const cutlass::bfloat16_t *>(a.source_dy);
            io.dy_peers = io.peers;
            io.dy_stride = z.dy_stride;
            io.dy_inner = z.dy_inner;
            BackwardComm<World, SMs> comm(io, z.directory);
            comm.template dispatch_dy<H>(rail);
        }
    }
    if (warp < 4) {
        if constexpr (!Back) {
            dispatch<H, I, E, Top, World, SMs, Ring, M, Save>(a, z, scheduler, s, sym, pulled, first_empty);
        } else {
            for (int t = blockIdx.x; t < blocks * pull_tasks; t += gridDim.x) {
                int m = t / pull_tasks;
                pull_dy_panel<H, Top>(s, a, z, m, t % pull_tasks * 128, pulled);
                ptx::fence_async_global();
                ptx::sync_aligned(128, 3);
                if (!tid)
                    ptx::red_add_rel(columns + m, 1u);
            }
        }
    }
    if constexpr (Back) {
        // Narrow SwiGLU leaves room before the first epilogue. For wide experts
        // start that epilogue immediately and reuse the dY scratch after pull.
        if constexpr (2 * I < H) {
            if (warp >= 8)
                prepare_x_columns<H, 256>(s.x_rows, a, blocks, x_columns);
        } else if (warp < 4) {
            prepare_x_columns<H, 128>(s.dy, a, blocks, x_columns);
        }
    }
    auto load_task = [&](const sched::TaskInfo &task, unsigned &stage, unsigned &phase) {
        bool dw = task.is_wgrad(), producer = task.block_phase == sched::BlockPhase::Linear1;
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
        auto *ready = activated;
        unsigned target = 2 * first;
        // Most dW tiles reach a fully published expert. Acquire its K panels once
        // while preserving per-panel waits for dW overlapping the last dGrad tiles.
        bool all_ready = false;
        if (dw) {
            bool dw2 = task.block_phase == sched::BlockPhase::Weight2;
            if ((warp == 4) == dw2) {
                ready = dw2 ? columns : x_columns;
                target = H / 128;
            }
            bool ok = true;
            for (unsigned b = threadIdx.x % 32; b < task.shape_k / 128; b += 32)
                ok &= ptx::ld_acq(ready + begin + b) >= target;
            all_ready = __all_sync(~0u, ok);
            if (all_ready) {
                __syncwarp();
                ptx::fence_async_global();
            }
        }
        for (unsigned b = 0; b < task.shape_k / 128; ++b) {
            int k = begin + b;
            if (dw) {
                if (!all_ready) {
                    while (ptx::ld_acq(ready + k) < target) {
                    }
                    ptx::fence_async_global();
                }
            } else if constexpr (masked) {
                if (!producer && warp == 4) {
                    dependency.wait(b);
                    ptx::fence_async_global();
                }
            }
            s.empty_barriers[stage].wait(phase ^ 1);
            load<Back, H, I>(s, maps, a, task, k, stage, warp == 5, data_row, sf_tile);
            __syncwarp();
            if (++stage == stages) {
                stage = 0;
                phase ^= 1;
            }
        }
    };
    auto reserve = [&]() {
        if constexpr (Back)
            schedule_backward<H, I, E, 128>(scheduler, a.domains, a.ends, counters, dw_cursor);
        else
            scheduler.template mainloop<first_width, H>(a.domains);
    };
    unsigned iter = 0;
    auto epilogue = [&](const sched::TaskInfo &task) {
        bool dw = task.is_wgrad(), producer = task.block_phase == sched::BlockPhase::Linear1;
        int m = task.pool_block_idx, e = task.local_expert_idx;
        int row = Save ? (e ? a.ends[e - 1] : 0) + task.m_block_idx * M : m * M;
        int n = (task.n_cluster_idx * 2 + side()) * 128;
        if (!Back && producer)
            n = task.n_cluster_idx * 128;
        if constexpr (Back && !DWFloat)
            if (dw) {
                if (tid == 256)
                    ptx::tma_store_wait<0>();
                ptx::sync_aligned(256, 1);
            }
        unsigned acc = iter % accumulators;
        s.tmem_full_barriers[acc].wait((iter++ / accumulators) & 1);
        ptx::tcgen05_after_thread_sync();
        scheduler.release_task_info();
        auto read_bf16 = [&]() {
            unsigned first_row = (tid - 256) / 128 * (M / 2);
            int valid = max(0, min(int(task.valid_m) - int(first_row), M / 2));
            read_gradient_tile<false, M>(s.output, acc, valid, (tid / 32) % 4, tid % 32, 1.f, first_row);
            ptx::tcgen05_before_thread_sync();
        };
        if constexpr (DWFloat) {
            if (dw) {
                bool fc2 = task.block_phase == sched::BlockPhase::Weight2;
                int h = fc2 ? H : 2 * I, w = fc2 ? I : H;
                auto *dst = reinterpret_cast<float *>(fc2 ? a.dw2 : a.dw1);
                if (n < w)
                    store_accum(s, acc * M, task.valid_m, dst + (int64_t(e) * h + task.m_block_idx * M) * w + n, w);
            } else
                read_bf16();
        } else
            read_bf16();
        s.tmem_empty_barriers[acc].arrive(0u);
        ptx::sync_aligned(256, 1);
        if (dw) {
            bool fc2 = task.block_phase == sched::BlockPhase::Weight2;
            int h = fc2 ? H : 2 * I, w = fc2 ? I : H;
            if (n < w) {
                if (!DWFloat && tid == 256) {
                    store_gradient_rows<M>(fc2 ? &maps.dw2 : &maps.dw1, s.output, n,
                                           e * h + task.m_block_idx * M, task.valid_m);
                }
            }
        } else if (producer) {
            if constexpr (Back) {
                if (n < I)
                    backward_gate<I>(s, a, m, n);
            } else {
                int physical = Save ? m : Pool::block(m);
                if constexpr (!Save) {
                    unsigned target = Pool::generation(m) * 2 * ((H + 255) / 256);
                    while (ptx::ld_acq(second_empty + physical) < target) {
                    }
                }
                forward_gate<I, M>(s, a, row, Save ? row : physical * M, physical, n,
                                            task.valid_m);
                if (!Save && tid == 256)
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
            if (n < H)
                BackwardComm<World, SMs>::template return_tile<H, I, Back, 256>(
                    io, a.partial, row, n, task.valid_m, tid - 256, z.local_return, [&](int r, int col) {
                        return *reinterpret_cast<const uint4 *>(s.output + expert_output_offset<M>(r, col));
                    });
            if constexpr (!Back)
                if (!Save && tid == 256)
                    ptx::red_add_rel(second_empty + Pool::block(m), 1u);
        }
        ptx::sync_aligned(256, 1);
    };
    auto combine = [&]() {
        if (z.local_return) {
            BackwardComm<World, SMs>(io, z.directory).template combine<H, E * World, Back>();
        }
#ifdef WEFT_USE_GIN
        else if constexpr (Back) {
            BackwardComm<World, SMs> comm(io, z.directory);
            return_gradients<H, false>(rail, comm);
        }
#endif
    };
    run_expert_pipeline<ExpertFormat::BlockFP8, M, 128, stages, Back>(scheduler, s, s, load_task, reserve,
                                                                     epilogue, combine);
    if constexpr (Back && !DWFloat)
        if (tid == 256)
            ptx::tma_store_wait<0>();
    cute::cluster_sync();
    if (warp == 8)
        cute::TMEM::Allocator2Sm().free(s.tmem, tmem_cols);
}
} // namespace weftmoe::sm100::block_fp8
