#pragma once
#include "fused/layout/backward_rail.h"
#include "gin.cuh"

namespace weftmoe::sm100 {
template <class Size>
CUTLASS_DEVICE void exchange_window(const BackwardWindow &w, size_t stride, Size size, bool broadcast) {
    auto &link = *reinterpret_cast<const GinConnection *>(w.connection);
    int stripe = blockIdx.x * 4 + threadIdx.x / 32;
    if (!(threadIdx.x % 32) && stripe < link.contexts)
        exchange_stripe(link.comm, link.windows, broadcast ? 0 : w.send, broadcast ? 0 : w.recv, stride, size, broadcast,
                        link.contexts, stripe);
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
        exchange_window(
            w, stride, [&](int) { return w.rows * wire_row; }, true);
        comm.grid_sync();
        // The expert only pulls routed rows. The sender transmits live rows only.
        for (int64_t i = blockIdx.x * 128 + threadIdx.x; i < w.nodes * int64_t(stride / 4); i += SMs * 128)
            reinterpret_cast<uint32_t *>(w.dy_stage)[i] =
                reinterpret_cast<const uint32_t *>(w.buffer)[i];
    }
    comm.template sync<61>();
}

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
} // namespace weftmoe::sm100
