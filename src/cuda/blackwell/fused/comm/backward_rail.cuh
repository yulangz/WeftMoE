#pragma once
#include "fused/layout/backward_rail.h"
#include "gin.cuh"

namespace weftmoe::sm100 {
template <class Size>
CUTLASS_DEVICE void exchange_window(const BackwardWindow &w, size_t stride, Size size, bool broadcast, size_t offset = 0, int step = 0) {
    auto &link = *reinterpret_cast<const GinConnection *>(w.connection);
    int stripe = blockIdx.x * 4 + threadIdx.x / 32;
    if (!(threadIdx.x % 32) && stripe < link.contexts)
        exchange_stripe(link.comm, link.windows, broadcast ? 0 : w.send + offset,
                        broadcast ? 0 : w.recv + offset, stride, size, broadcast,
                        link.contexts, stripe, link.drain, step);
}

template <int SMs, class Comm, class Stage>
CUTLASS_DEVICE void dispatch_gradient(const BackwardRail &rail, int wire_row, Comm &comm, Stage stage) {
    int offset = 0;
    for (const auto &w : rail.windows) {
        if (!w.connection)
            break;
        size_t stride = w.cap * wire_row;
        stage(w, w.buffer + w.node * stride, offset);
        offset += w.rows;
        comm.grid_sync();
#if defined(WEFT_GIN_FUSED_RETURN) || defined(WEFT_ORDERED_GRADIENT)
        const int reserved = (reinterpret_cast<const GinConnection *>(w.connection)->contexts + 3) / 4;
        auto copy = [&](int peer, int first, int64_t words) {
            if (blockIdx.x < first) return;
            const auto *source = reinterpret_cast<const uint4 *>(w.buffer + peer * stride);
            auto *target = reinterpret_cast<uint4 *>(w.dy_stage + peer * stride);
            for (int64_t word = (blockIdx.x - first) * 128 + threadIdx.x; word < words; word += (SMs - first) * 128)
                target[word] = source[word];
        };
        exchange_window(w, stride, [&](int) { return w.rows * wire_row; }, true);
        if (reserved < SMs)
            copy(w.node, reserved, w.rows * wire_row / 16);
        comm.grid_sync();
        for (int peer = 0; peer < w.nodes; ++peer)
            if (peer != w.node || reserved >= SMs)
                copy(peer, 0, stride / 16);
#else
        exchange_window(
            w, stride, [&](int) { return w.rows * wire_row; }, true);
        comm.grid_sync();
        // The expert only pulls routed rows. The sender transmits live rows only.
        for (int64_t i = blockIdx.x * 128 + threadIdx.x; i < w.nodes * int64_t(stride / 4); i += SMs * 128)
            reinterpret_cast<uint32_t *>(w.dy_stage)[i] =
                reinterpret_cast<const uint32_t *>(w.buffer)[i];
#endif
    }
    comm.template sync<61>();
}

#ifdef WEFT_GIN_FUSED_RETURN
template <int H, bool SlotMajor, int Scratch, class Comm>
CUTLASS_DEVICE void return_gradients(const BackwardRail &rail, Comm &comm, uint8_t *scratch,
                                     cutlass::arch::ClusterTransactionBarrier *barriers) {
    using BF = cutlass::bfloat16_t;
    constexpr int payload = sizeof(BF) * H;
    static_assert(payload % 16 == 0 && Scratch % 128 == 0);
    const auto &io = comm.io;
    const int k = io.topk;
    const int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    comm.template sync<63>();
    auto *stage = scratch + (threadIdx.x / 32) * Scratch;
    auto &barrier = barriers[threadIdx.x / 32];
    uint32_t phase = 0;
    if (!lane) {
        barrier.init(1);
        cutlass::arch::fence_barrier_init();
    }
    for (const auto &w : rail.windows) {
        if (!w.connection)
            break;
        const int slots = w.cap * k;
        const auto *mail = reinterpret_cast<const BF *>(w.mail);
        // A reducer may differ from the token owner. Only the dX prefix
        // follows it. Every FP32 dGate still returns to the source slot.
        assert(w.nodes == 4 && w.desc && w.dest);
        const int cap = w.cap, span = 4 * cap;
        const int64_t stride = w.stride - int64_t(cap) * payload;
        auto full_rows = [&](int peer) -> int64_t {
            return w.end[(peer + 1) * span - 1] - w.base[peer];
        };
        // A relay can redirect dX independently of the gate gradients.
        // Assign all terms for a destination to the same wave, including
        // gates whose original owner is that destination. A warp owns its
        // TMA scratch and barrier phase across all three pack calls.
        auto pack_wave = [&](int target, int reserved) {
            const int worker = warp - reserved;
            const int workers = gridDim.x * 4 - reserved;
            for (int peer = 0; peer < 4; ++peer) {
                if (peer == w.node || target != peer) continue;
                auto *gate = reinterpret_cast<float *>(w.buffer + w.send + peer * stride + full_rows(peer) * payload);
                for (int slot = worker * 32 + lane; slot < slots; slot += workers * 32) {
                    const int index = peer * slots + slot, pos = w.prefix[index];
                    if (pos > (slot ? w.prefix[index - 1] : 0))
                        gate[pos - 1] = w.gates[index];
                }
            }
            // All non-leading contributions are still unmodified BF16 slots.
            // For the leading run reuse the global logical order, including
            // the +0 initial accumulator. Never round a partial sum to BF16.
            for (int n = worker; n < 4 * cap; n += workers) {
                const int peer = w.dest[n];
                const int code = w.desc[n], first = code >> 4, count = code & 15;
                if (peer == w.node || target != peer || !count) continue;
                const int index = peer * span + n;
                const int start = (index ? w.end[index - 1] : 0) - w.base[peer];
                auto *dst = w.buffer + w.send + peer * stride + int64_t(start) * payload;
                auto row = [&](int j) -> const BF * {
                    const int64_t slot = SlotMajor ? int64_t(j) * io.capacity + n : n * k + w.perm[n * k + j];
                    return mail + slot * H;
                };
                if (!first && count > 2) {
                    for (int col = lane * 4; col < H; col += 128) {
                        float4 sum = {0, 0, 0, 0};
                        for (int j = 0; j < count; ++j) {
                            alignas(8) BF v[4];
                            *reinterpret_cast<uint2 *>(v) = *reinterpret_cast<const uint2 *>(row(j) + col);
                            sum.x = __fadd_rn(sum.x, float(v[0]));
                            sum.y = __fadd_rn(sum.y, float(v[1]));
                            sum.z = __fadd_rn(sum.z, float(v[2]));
                            sum.w = __fadd_rn(sum.w, float(v[3]));
                        }
                        if (count == k) {
                            alignas(8) BF out[4] = {BF(sum.x), BF(sum.y), BF(sum.z), BF(sum.w)};
                            reinterpret_cast<uint2 *>(dst)[col / 4] = *reinterpret_cast<uint2 *>(out);
                        } else {
                            reinterpret_cast<float4 *>(dst)[col / 4] = sum;
                        }
                    }
                } else if (!lane) {
                    for (int i = 0; i < count; ++i) {
                        auto *src = reinterpret_cast<const uint8_t *>(row(first + i));
                        for (int offset = 0; offset < payload; offset += Scratch) {
                            const int length = min(Scratch, payload - offset);
                            ptx::tma_load_1d(stage, src + offset, &barrier, length);
                            barrier.arrive_and_expect_tx(length);
                            barrier.wait(phase);
                            phase ^= 1;
                            ptx::tma_store_1d(dst + i * payload + offset, stage, length);
                            cute::tma_store_arrive();
                            ptx::tma_store_wait<0>();
                        }
                    }
                }
            }
            if (!lane) ptx::fence_async_global();
        };
        auto wire_bytes = [&](int peer) {
            return full_rows(peer) * payload + int64_t(w.prefix[(peer + 1) * slots - 1]) * sizeof(float);
        };
        const auto &link = *reinterpret_cast<const GinConnection *>(w.connection);
        const int reserved = (link.contexts + 3) / 4 * 4;
        assert(reserved < gridDim.x * 4);
        pack_wave((w.node + 1) % 4, 0);
        comm.grid_sync();
#pragma unroll 1
        for (int hop = 1; hop <= 3; ++hop) {
            exchange_window(w, stride, wire_bytes, false, 0, hop);
            if (hop < 3) {
                if (warp >= reserved)
                    pack_wave((w.node + hop + 1) % 4, reserved);
                comm.grid_sync();
            }
        }
        comm.grid_sync();
    }
}
#else
template <int H, bool SlotMajor, class Comm>
CUTLASS_DEVICE void return_gradients(const BackwardRail &rail, Comm &comm) {
    using BF = cutlass::bfloat16_t;
    constexpr int bytes = sizeof(BF) * H + sizeof(float);
    const auto &io = comm.io;
    const int k = io.topk, bk = 1 << (32 - __clz(k - 1));
    const int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    comm.template sync<63>();
    int source_row = 0;
    for (const auto &w : rail.windows) {
        if (!w.connection)
            break;
        // Two-node FP8 completes the ordered return after the expert kernel.
        if (!w.prefix) continue;
        const int slots = w.cap * k;
        const auto *mail = reinterpret_cast<const BF *>(w.mail);
        auto mailbox = [&](int slot) -> int64_t {
            return SlotMajor ? int64_t(slot % k) * io.capacity + slot / k : slot;
        };
        // TODO: Benchmark bulk TMA for local mailbox -> GIN send-buffer packing.
        // Keep dX aligned (the inline FP32 dGate shifts successive rows by 4 B)
        // and drain stores before the rail's inter-node gin.put.
        for (int index = warp; index < slots * w.nodes; index += gridDim.x * 4) {
            int peer = index / slots, pos = w.prefix[index];
            if (peer == w.node || pos == (index % slots ? w.prefix[index - 1] : 0))
                continue;
            auto *dst = w.buffer + w.send + peer * w.stride + int64_t(pos - 1) * bytes;
            const auto *src = reinterpret_cast<const uint32_t *>(mail + mailbox(index) * H);
            for (int c = lane; c < H / 2; c += 32)
                reinterpret_cast<uint32_t *>(dst)[c] = src[c];
            if (!lane)
                *reinterpret_cast<float *>(dst + H * 2) = w.gates[index];
        }
        comm.grid_sync();
        exchange_window(
            w, w.stride, [&](int peer) { return int64_t(w.prefix[(peer + 1) * slots - 1]) * bytes; }, false);
        comm.grid_sync();
        for (int job = warp; job < w.rows * (H / 64); job += gridDim.x * 4) {
            int row = job / (H / 64), col = job % (H / 64) * 64 + 2 * lane;
            float x = 0, y = 0;
            for (int j = 0; j < k; ++j) {
                int key = w.keys[row * k + j], owner = key / (bk * w.experts);
                int slot = SlotMajor ? j : key % bk;
                int local_slot = (w.node * w.cap + row) * k + slot;
                const BF *src = nullptr;
                const float *gate = nullptr;
                if (owner == w.node) {
                    src = mail + mailbox(local_slot) * H;
                    gate = w.gates + local_slot;
                } else if (owner < w.nodes) {
                    int pos = w.incoming[owner * w.rows * k + row * k + slot] - 1;
                    auto *p = w.buffer + w.recv + owner * w.stride + int64_t(pos) * bytes;
                    src = reinterpret_cast<const BF *>(p);
                    gate = reinterpret_cast<const float *>(p + H * 2);
                }
                if (src) {
                    auto v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src + col));
                    x += v.x;
                    y += v.y;
                }
                if (!col)
                    io.dg[(source_row + row) * k + key % bk] = gate ? *gate : 0.f;
            }
            *reinterpret_cast<__nv_bfloat162 *>(io.dx + int64_t(source_row + row) * H + col) =
                __floats2bfloat162_rn(x, y);
        }
        source_row += w.rows;
    }
}
#endif
} // namespace weftmoe::sm100
