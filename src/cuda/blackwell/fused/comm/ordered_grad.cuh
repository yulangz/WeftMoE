#pragma once

namespace weftmoe::sm100 {
template <int H, bool Complete>
CUTLASS_DEVICE void ordered_reduce(const BackwardWindow &window, int row, int source, int capacity, int topk,
                                    int column, const float *start, void *destination) {
    using BF = cutlass::bfloat16_t;
    constexpr int width = 8;
    alignas(16) float sums[width] = {};
    if constexpr (Complete) {
        reinterpret_cast<float4 *>(sums)[0] = *reinterpret_cast<const float4 *>(start + column);
        reinterpret_cast<float4 *>(sums)[1] = *reinterpret_cast<const float4 *>(start + column + 4);
    }
    const int token = source * window.cap + row;
    const auto *prefix = window.prefix + source * window.cap * topk;
    const auto *mail = reinterpret_cast<const BF *>(window.mail);
    int previous = row ? prefix[row * topk - 1] : 0;
#pragma unroll 1
    for (int slot = 0; slot < topk; ++slot) {
        const int current = prefix[row * topk + slot];
        if (current != previous) {
            const int64_t offset = (int64_t(slot) * capacity + token) * H + column;
            alignas(16) BF values[width];
            *reinterpret_cast<uint4 *>(values) = *reinterpret_cast<const uint4 *>(mail + offset);
#pragma unroll
            for (int item = 0; item < width; ++item)
                sums[item] = __fadd_rn(sums[item], float(values[item]));
        }
        previous = current;
    }
    if constexpr (Complete) {
        alignas(16) BF result[width];
#pragma unroll
        for (int item = 0; item < width; ++item)
            result[item] = BF(sums[item]);
        *reinterpret_cast<uint4 *>(static_cast<BF *>(destination) + column) = *reinterpret_cast<uint4 *>(result);
    } else {
        auto *output = static_cast<float *>(destination) + column;
        *reinterpret_cast<float4 *>(output) = reinterpret_cast<float4 *>(sums)[0];
        *reinterpret_cast<float4 *>(output + 4) = reinterpret_cast<float4 *>(sums)[1];
    }
}

template <int H, class Comm>
CUTLASS_DEVICE void return_ordered_gradients(const BackwardRail &rail, Comm &comm) {
    using BF = cutlass::bfloat16_t;
    static_assert(H % 256 == 0);
    const int topk = comm.io.topk, capacity = comm.io.capacity;
    const int first = blockIdx.x * 128 + threadIdx.x % 128;
    const int step = gridDim.x * 128;
    comm.template sync<63>();
    for (const auto &window : rail.windows) {
        if (!window.connection) break;
        assert(window.nodes == 2 && window.ordered && (topk == 8 || topk == 10));
        const int peer = 1 - window.node;
        const int cap = window.cap, slots = cap * topk;
        const size_t slot_bytes = size_t(cap) * H * sizeof(BF);
        const size_t stride = slot_bytes * (topk - 1);
        const size_t header = (size_t(slots) * sizeof(float) + 127) & ~size_t(127);
        const int *layout = window.ordered;
        const int large = layout[cap - 1], small = layout[2 * cap - 1];
        const int split = cap - large / 2;
        const int *mask = window.prefix + peer * slots;
        auto *packet = window.buffer + window.send + 2 * slot_bytes + peer * stride;
        auto *received = window.buffer + window.recv + 2 * slot_bytes + peer * stride;
        auto *body = packet + header;
        auto *tail = window.buffer + window.send + peer * slot_bytes;
        for (int index = first; index < header / sizeof(float); index += step) {
            bool live = index < slots && mask[index] != (index ? mask[index - 1] : 0);
            reinterpret_cast<float *>(packet)[index] = live ? window.gates[peer * slots + index] : 0.f;
        }
        // Issue the preceding slice while the remaining CTAs pack the next.
        // Keep the original packet layout: node 0's extra dense prefixes follow
        // all ordinary prefixes, so only its last put may cover those bytes.
        constexpr int slices = WEFT_ORDERED_GRADIENT;
        const auto *link = reinterpret_cast<const GinConnection *>(window.connection);
        const int posting = (link->contexts + 3) / 4;
        assert(posting < gridDim.x);
        auto boundary = [&](int slice) {
            return window.node == 0 ? min(cap, (split + large) * slice / slices) : cap * slice / slices;
        };
        auto end_byte = [&](int slice) -> size_t {
            if (!slice) return 0;
            const int stop = boundary(slice);
            if (window.node == 0)
                return header + size_t(slice == slices ? split + large : min(split, stop)) * H * sizeof(float);
            const int count = slice == slices ? small : (stop ? layout[cap + stop - 1] : 0);
            return header + size_t(count) * H * sizeof(BF);
        };
#pragma unroll 1
        for (int slice = 0; slice <= slices; ++slice) {
            const int reserved = slice ? posting : 0;
            if (blockIdx.x < reserved) {
                const size_t offset = end_byte(slice - 1), bytes = end_byte(slice) - offset;
                exchange_window(window, stride, [&](int) { return bytes; }, false, 2 * slot_bytes + offset);
            } else if (slice < slices) {
                const int worker = first - reserved * 128, workers = step - reserved * 128;
                const int lo = boundary(slice), hi = boundary(slice + 1);
                if (window.node == 0) {
                    for (int64_t element = int64_t(lo) * H + int64_t(worker) * 8;
                         element < int64_t(hi) * H; element += workers * 8) {
                        const int row = element / H, column = element % H;
                        float *target = row < split ? reinterpret_cast<float *>(body) + int64_t(row) * H
                                                    : reinterpret_cast<float *>(tail) + int64_t(row - split) * H;
                        ordered_reduce<H, false>(window, row, 1, capacity, topk, column, nullptr, target);
                        const int index = layout[row];
                        if (index != (row ? layout[row - 1] : 0)) {
                            auto *prefix = reinterpret_cast<float *>(body) + int64_t(split + index - 1) * H;
                            ordered_reduce<H, false>(window, row, 0, capacity, topk, column, nullptr, prefix);
                        }
                    }
                } else {
                    const int warp = worker / 32;
                    const int lane = first % 32;
                    for (int slot = lo * topk + warp; slot < hi * topk; slot += workers / 32) {
                        const int row = slot / topk;
                        const int end = layout[cap + row];
                        if (end == (row ? layout[cap + row - 1] : 0)) continue;
                        const int pos = mask[slot];
                        if (pos == (slot ? mask[slot - 1] : 0)) continue;
                        const int dest = pos - mask[(row + 1) * topk - 1] + end - 1;
                        const int64_t source = int64_t(slot % topk) * capacity + row;
                        const auto *input = reinterpret_cast<const uint4 *>(window.mail + source * H);
                        auto *output = reinterpret_cast<uint4 *>(body) + int64_t(dest) * (H / 8);
                        for (int element = lane; element < H / 8; element += 32)
                            output[element] = input[element];
                    }
                }
            }
            comm.grid_sync();
        }
        if (window.node == 1) {
            for (int64_t element = int64_t(first) * 8; element < int64_t(cap) * H; element += step * 8) {
                const int row = element / H, column = element % H;
                const int index = layout[row];
                if (index == (row ? layout[row - 1] : 0)) continue;
                auto *prefix = reinterpret_cast<const float *>(received + header) + int64_t(split + index - 1) * H;
                auto *target = reinterpret_cast<BF *>(tail) + int64_t(index - 1) * H;
                ordered_reduce<H, true>(window, row, 0, capacity, topk, column, prefix, target);
            }
        }
        comm.grid_sync();
        const size_t tail_bytes = size_t(window.node == 0 ? 2 * (cap - split) : large) * H * sizeof(BF);
        exchange_window(window, slot_bytes, [&](int) { return tail_bytes; }, false);
        comm.grid_sync();
    }
}
}
