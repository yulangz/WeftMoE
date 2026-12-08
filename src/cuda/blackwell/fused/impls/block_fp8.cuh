#pragma once
#include "fused/mma/block_fp8.cuh"
#include <cooperative_groups.h>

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
// One warp quantizes four channels along the token axis, with one scale per K128.
template <int Threads, class Read>
CUTLASS_DEVICE void store_fp8_columns(Panel out, int m, int ch, int width, Read read) {
    int tid = threadIdx.x % Threads, lane = tid % 32, r = lane * 4;
    int64_t base = int64_t(m) * width + ch;
    for (int col = tid / 32 * 4; col < 128; col += Threads / 8) {
        float4 q[4];
        CUTLASS_PRAGMA_UNROLL
        for (int j = 0; j < 4; ++j)
            q[j] = read(r + j, col);
        CUTLASS_PRAGMA_UNROLL
        for (int c = 0; c < 4; ++c) {
            float x0 = reinterpret_cast<const float *>(&q[0])[c], x1 = reinterpret_cast<const float *>(&q[1])[c],
                  x2 = reinterpret_cast<const float *>(&q[2])[c], x3 = reinterpret_cast<const float *>(&q[3])[c];
            float sf = quant_scale(__reduce_max_sync(~0u, max4(x0, x1, x2, x3)));
            if (!lane)
                out.store(base, col + c, sf);
            reinterpret_cast<uint32_t *>(out.data)[(base + col + c) * 32 + lane] = pack4(x0, x1, x2, x3, sf);
        }
    }
}

template <int Threads, int H>
CUTLASS_DEVICE void requantize_columns(PackedRows &rows, Panel dst, int m, int ch) {
    store_fp8_columns<Threads>(dst, m, ch, H, [&](int r, int c) {
        auto q = read_quad(rows.tile[PackedRows::physical(r)] + c);
        float sf = rows.scale[r];
        return float4{q.x * sf, q.y * sf, q.z * sf, q.w * sf};
    });
}

template <int H, int Top>
CUTLASS_DEVICE void pack_remote_dy(auto &s, const Args &a, const Sizes &z, int m, int ch, unsigned &phase,
                                   uint32_t *ready) {
    int tid = threadIdx.x;
    auto &dy = s.dy;
    load_quant_rows<128, 128>(
        dy.tile,
        [&](int r) {
            r = PackedRows::logical(r);
            int ref = a.orig[m * 128 + r], slot = max(ref, 0);
            auto peer = a.peer[slot / int(z.cap)];
            auto token = slot % int(z.cap) / Top;
            dy.scale[r] =
                ref < 0 ? 0.f
                        : reinterpret_cast<const float *>(peer + z.sf)[int64_t(token) * (H / 128) + ch / 128];
            return peer + int64_t(token) * H + ch;
        },
        tid, s.pull, phase);
    ptx::sync_aligned(128, 3);
    a.dy.store(int64_t(m) * H + ch, tid, dy.scale[tid] ? dy.scale[tid] : 1.f);
    for (int j = tid; j < 128 * 8; j += 128) {
        int r = j / 8, c = j % 8;
        auto &block = reinterpret_cast<uint4 *>(dy.tile[PackedRows::physical(r)])[c];
        if (!dy.scale[r])
            block = {};
        *reinterpret_cast<uint4 *>(a.dy.data + (int64_t(m) * 128 + r) * H + ch + c * 16) = block;
    }
    ptx::fence_async_global();
    ptx::sync_aligned(128, 3);
    if (!tid)
        ptx::red_add_rel(ready + m, 1u);
    requantize_columns<128, H>(dy, a.dyt, m, ch);
    cutlass::arch::fence_view_async_shared();
    ptx::sync_aligned(128, 3);
}
// The dispatch ring is tiled by FWD M. Training also preserves the same rows in
// canonical K128 panels so the backward operand layout is independent of FWD M.
template <int H, int I, int Top, int M, bool Save>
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
        float sf = reinterpret_cast<float *>(peer + z.sf)[int64_t(token) * (H / 128) + k];
        auto ofs = (int64_t(sf_tile) * (H / 128) + k) * SF;
        a.x.store(ofs + tile_row / 128 * 128, tile_row % 128, sf);
        if constexpr (Save)
            a.checkpoint_sf[(int64_t(physical / 128) * (H / 128) + k) * 128 + Panel::sf_row(physical % 128)] =
                Panel::pack(sf);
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
            for (int c = lane; c < H / 16; c += 32)
                reinterpret_cast<uint4 *>(a.x.data + int64_t(row) * H)[c] = {};
            for (int c = lane; c < 2 * I / 8; c += 32)
                reinterpret_cast<uint4 *>(a.ab + int64_t(row) * 2 * I)[c] = {};
            for (int k = lane; k < H / 128; k += 32)
                a.checkpoint_sf[(int64_t(row / 128) * (H / 128) + k) * 128 + Panel::sf_row(row % 128)] =
                    Panel::pack(1.f);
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
        pull_forward<H, I, Top, M, Save>(s, a, z, row, Save ? row : Pool::row(logical),
                                         Pool::block(logical / M), logical % M, src * z.cap + slot, phase);
        if (threadIdx.x % 32 == 0)
            ptx::red_add_rel(ready + logical / M, 1u);
    }
}
template <int H, int Threads>
CUTLASS_DEVICE void transpose_input(PackedRows &rows, Panel src, Panel dst, int m, int ch) {
    constexpr int barrier = Threads == 128 ? 3 : 4;
    int tid = threadIdx.x % Threads;
    if (tid < 128)
        rows.scale[tid] = src.load(int64_t(m) * H + ch, tid);
    for (int j = tid; j < 128 * 8; j += Threads) {
        int r = j / 8, c = j % 8 * 16;
        *reinterpret_cast<uint4 *>(rows.tile[PackedRows::physical(r)] + c) =
            *reinterpret_cast<const uint4 *>(src.data + (int64_t(m) * 128 + r) * H + ch + c);
    }
    ptx::sync_aligned(Threads, barrier);
    requantize_columns<Threads, H>(rows, dst, m, ch);
    ptx::sync_aligned(Threads, barrier);
}
CUTLASS_DEVICE void exchange_epi(auto &s, unsigned &phase) {
    ptx::sync_aligned(256, 1);
    if (threadIdx.x == 256) {
        s.exchanged.arrive(0u);
        s.exchanged.arrive(1u);
    }
    s.exchanged.wait(phase);
    phase ^= 1;
    ptx::sync_aligned(256, 1);
}
template <int I, int M>
CUTLASS_DEVICE void forward_gate(auto &s, const Args &a, int row, int physical, int sf_tile, int n, int valid,
                                 unsigned &phase) {
    int lane = threadIdx.x % 32, half = side() * 64;
    // TMA puts 64 gate and 64 up channels in each CTA. Only the row maxima
    // cross the cluster when forming the 1x128 activation scale.
    constexpr int SF = (M + 127) / 128 * 128;
    float2 u[M / 8];
#pragma unroll
    for (int j = 0; j < M / 8; ++j) {
        int r = int((threadIdx.x - 256) / 32) + j * 8, c = lane * 2;
        if (r >= valid)
            continue;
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
        u[j] = swiglu(gate, up, {g, g}).weighted;
        unsigned mx = __reduce_max_sync(~0u, __float_as_uint(fmaxf(fabsf(u[j].x), fabsf(u[j].y))));
        if (!lane)
            s.maxima[r] = mx;
    }
    exchange_epi(s, phase);
    auto other = cooperative_groups::this_cluster().map_shared_rank(s.maxima, 1 - side());
#pragma unroll
    for (int j = 0; j < M / 8; ++j) {
        int r = int((threadIdx.x - 256) / 32) + j * 8;
        if (r >= valid)
            continue;
        float sf = quant_scale(max(s.maxima[r], other[r]));
        if (!lane && !side())
            a.mid.store((int64_t(sf_tile) * (I / 128) + n / 128) * SF + r / 128 * 128, r % 128, sf);
        float inv = __uint_as_float(0x7f000000 - __float_as_uint(sf));
        auto dst = a.mid.data + (int64_t(physical) + r) * I + n + half + lane * 2;
        *reinterpret_cast<uint16_t *>(dst) =
            __nv_cvt_float2_to_fp8x2({u[j].x * inv, u[j].y * inv}, __NV_SATFINITE, __NV_E4M3);
    }
    exchange_epi(s, phase);
}

CUTLASS_DEVICE int gate_gradient_offset(int row, int channel) {
    // Keep the two 64-column halves of dU disjoint while reusing its shared tile for dA.
    return (channel / 64 * 128 + row) * 64 + ((channel % 64) ^ ((row / 4 % 16) * 4));
}
template <int I> CUTLASS_DEVICE void backward_gate(auto &s, const Args &a, int m, int n) {

    int lane = threadIdx.x % 32;
    for (int r = (threadIdx.x - 256) / 32; r < 128; r += 8) {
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
        *reinterpret_cast<float4 *>(&s.value[r][(lane * 4) ^ ((r / 4 % 8) * 4)]) =
            *reinterpret_cast<float4 *>(u);
        __syncwarp();
        int offset = gate_gradient_offset(r, c);
        *reinterpret_cast<uint2 *>(s.output + offset) = *reinterpret_cast<uint2 *>(da);
        *reinterpret_cast<uint2 *>(s.db + offset) = *reinterpret_cast<uint2 *>(db);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const BF *d = j ? db : da;
            float sf = quant_scale(__reduce_max_sync(~0u, max4(d[0], d[1], d[2], d[3])));
            if (!lane)
                a.mid.store(int64_t(m) * 2 * I + n + j * I, r, sf);
            *reinterpret_cast<uint32_t *>(a.mid.data + base + j * I) = pack4(d[0], d[1], d[2], d[3], sf);
        }
    }
    ptx::sync_aligned(256, 1);
    store_fp8_columns<256>(a.ut, m, n, I,
                           [&](int r, int c) { return read_quad(&s.value[r][c ^ ((r / 4 % 8) * 4)]); });
    for (int which = 0; which < 2; ++which)
        store_fp8_columns<256>(a.dat, m, n + which * I, 2 * I, [&](int r, int c) {
            auto *p = which ? s.db : s.output;
            return read_quad(reinterpret_cast<const BF *>(p + gate_gradient_offset(r, c)));
        });
}

template <int H, int I, int E, int Top, int World, bool Back, bool DWFloat, bool Affinity,
          int SMs, int Ring, int M>
__global__ __launch_bounds__(512, 1) void routed_block_fp8(Args a, Sizes z,
                                                           const __grid_constant__ Maps maps) {
    extern __shared__ __align__(1024) uint8_t storage[];
    using Tile = Storage<M, Back>;
    constexpr int stages = Tile::stages;
    constexpr auto tmem_cols = utils::get_num_aligned_tmem_cols<2 * M + 4 + Tile::sf_rows / 32>();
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
    if (!tid) {
        s.exchanged.init(2);
        s.returned.init(256);
    }
    cutlass::arch::fence_barrier_init();
    cute::cluster_sync();
    if (warp == 8)
        cute::TMEM::Allocator2Sm().allocate(tmem_cols, &s.tmem);
    cute::cluster_sync();
    const int blocks = z.blocks;
    auto *activated = reinterpret_cast<uint32_t *>(a.ready), *pulled = activated + blocks,
         *columns = pulled + blocks, *x_columns = columns + blocks,
         *counters = x_columns + (Back ? blocks : 0), *dw_cursor = counters + 4;
    using Pool = layout::RowPool<false, M, Ring * M>;
    constexpr bool masked = !Back && I <= 4096;
    using Dependency = sched::L2KBlockDependency<masked ? 2 * I : 256, 128, 128>;
    auto *mask = reinterpret_cast<uint64_t *>(a.ready + ((3 * blocks + 7) & ~1));
    auto *first_empty = reinterpret_cast<uint32_t *>(mask) + (masked ? 2 * blocks : 0),
         *second_empty = first_empty + Ring;
    constexpr int pull_tasks = H / 128;
    unsigned pull_phase = 0;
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
    auto pack_x = [&]<int T>(PackedRows &scratch) {
        const int total = blocks * (H / 128);
        // Wide SwiGLU keeps both epilogue groups busy. For narrow experts they
        // can prepare three quarters of X while dispatch fetches dY.
        const int cut = 2 * I >= H ? 0 : math::ceil_div(total, SMs) * 3 / 4 * SMs;
        int end = T == 128 ? total : min(cut, total);
        for (int t = blockIdx.x + (T == 128 ? cut : 0); t < end; t += SMs) {
            int m = t / (H / 128);
            transpose_input<H, T>(scratch, a.x, a.xt, m, t % (H / 128) * 128);
            ptx::fence_async_global();
            ptx::sync_aligned(T, T == 128 ? 3 : 4);
            if (threadIdx.x % T == 0)
                ptx::red_add_rel(x_columns + m, 1u);
        }
    };
    if (warp < 4) {
        if constexpr (!Back) {
            if (a.bounds)
                dispatch<H, I, E, Top, World, SMs, Ring, M, true>(a, z, scheduler, s, sym, pulled,
                                                                  first_empty);
            else
                dispatch<H, I, E, Top, World, SMs, Ring, M, false>(a, z, scheduler, s, sym, pulled,
                                                                   first_empty);
        } else {
            for (int t = blockIdx.x; t < blocks * pull_tasks; t += gridDim.x) {
                int m = t / pull_tasks;
                pack_remote_dy<H, Top>(s, a, z, m, t % pull_tasks * 128, pull_phase, pulled);
                ptx::fence_async_global();
                ptx::sync_aligned(128, 3);
                if (!tid)
                    ptx::red_add_rel(columns + m, 1u);
            }
            pack_x.template operator()<128>(s.dy);
        }
    } else if (warp >= 8) {
        if constexpr (Back && 2 * I < H)
            pack_x.template operator()<256>(s.x_rows);
    }
    auto load_task = [&](const sched::TaskInfo &task, unsigned &stage, unsigned &phase) {
        bool dw = task.is_wgrad(), producer = task.block_phase == sched::BlockPhase::Linear1;
        int begin = dw ? task.pool_block_idx / 128 : 0, m = task.pool_block_idx;
        int sf_tile = !Back && !a.bounds ? Pool::block(m) : m;
        int data_row = (!Back && a.bounds) ? (task.local_expert_idx ? a.ends[task.local_expert_idx - 1] : 0) +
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
        uint32_t lane_scale = 0x7f7f7f7f;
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
            uint32_t word = 0x7f7f7f7f;
            if constexpr (Back) {
                if (!dw && warp == 5) {
                    if (b % 32 == 0) {
                        Matrix w = producer
                                       ? Matrix{a.hi2, a.sw2, H, I, int(task.local_expert_idx), H / 2}
                                       : Matrix{a.hi1, a.sw1, 2 * I, H, int(task.local_expert_idx), I / 2};
                        int n = (task.n_cluster_idx * 2 + side()) * 128;
                        int kb = min(unsigned(b + tid % 32), task.shape_k / 128 - 1) * 128;
                        lane_scale = Panel::pack(w.sf(kb, n < w.width ? n : 0));
                    }
                    word = __shfl_sync(~0u, lane_scale, b % 32);
                }
            }
            s.empty_barriers[stage].wait(phase ^ 1);
            load<Back, H, I>(s, maps, a, task, k, stage, warp == 5, data_row, sf_tile, word);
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
    unsigned iter = 0, exchange = 0;
    auto epilogue = [&](const sched::TaskInfo &task) {
        bool dw = task.is_wgrad(), producer = task.block_phase == sched::BlockPhase::Linear1;
        int m = task.pool_block_idx, e = task.local_expert_idx;
        int row = (!Back && a.bounds) ? (e ? a.ends[e - 1] : 0) + task.m_block_idx * M : m * M;
        int n = (task.n_cluster_idx * 2 + side()) * 128;
        if (!Back && producer)
            n = task.n_cluster_idx * 128;
        if constexpr (Back && !DWFloat)
            if (dw) {
                if (tid == 256)
                    ptx::tma_store_wait<0>();
                ptx::sync_aligned(256, 1);
            }
        unsigned acc = iter % 2;
        s.tmem_full_barriers[acc].wait((iter++ / 2) & 1);
        ptx::tcgen05_after_thread_sync();
        scheduler.release_task_info();
        auto read_bf16 = [&]() {
            unsigned first_row = (tid - 256) / 128 * (M / 2);
            int valid = max(0, min(int(task.valid_m) - int(first_row), M / 2));
            read_gradient_tile<false, M>(s.output, acc, valid, (tid / 32) % 4, tid % 32, 1.f, first_row);
            ptx::tcgen05_before_thread_sync();
        };
        if constexpr (DWFloat) {
            if (dw)
                read_accum(s, acc * M, task.valid_m);
            else
                read_bf16();
        } else
            read_bf16();
        s.tmem_empty_barriers[acc].arrive(0u);
        ptx::sync_aligned(256, 1);
        if (dw) {
            bool fc2 = task.block_phase == sched::BlockPhase::Weight2;
            int h = fc2 ? H : 2 * I, w = fc2 ? I : H;
            if (n < w) {
                if constexpr (DWFloat) {
                    for (int j = tid - 256; j < M * 32; j += 256) {
                        int r = j / 32, c = j % 32 * 4;
                        auto off = (int64_t(e) * h + task.m_block_idx * M + r) * w + n + c;
                        *reinterpret_cast<float4 *>(reinterpret_cast<float *>(fc2 ? a.dw2 : a.dw1) + off) =
                            *reinterpret_cast<const float4 *>(&s.value[r][c]);
                    }
                } else if (tid == 256) {
                    store_gradient_rows<M>(fc2 ? &maps.dw2 : &maps.dw1, s.output, n,
                                           e * h + task.m_block_idx * M, task.valid_m);
                }
            }
        } else if (producer) {
            if constexpr (Back) {
                if (n < I)
                    backward_gate<I>(s, a, m, n);
            } else {
                int physical = a.bounds ? m : Pool::block(m);
                if (!a.bounds) {
                    unsigned target = Pool::generation(m) * 2 * ((H + 255) / 256);
                    while (ptx::ld_acq(second_empty + physical) < target) {
                    }
                }
                forward_gate<I, M>(s, a, row, a.bounds ? row : physical * M, physical, n,
                                            task.valid_m, exchange);
                if (!a.bounds && tid == 256)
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
                if (!a.bounds && tid == 256)
                    ptx::red_add_rel(second_empty + Pool::block(m), 1u);
        }
        ptx::sync_aligned(256, 1);
    };
    auto combine = [&]() {
        if (z.local_return) {
            BackwardComm<World, SMs>(io, z.directory).template combine<H, E * World, Back>();
        }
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
