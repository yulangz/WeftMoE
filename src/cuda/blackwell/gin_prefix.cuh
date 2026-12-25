#pragma once

#include "gin_return.cuh"

namespace weftmoe::gin_return {

// Move rows next to the split between the two directions, using the same
// inclusive slot prefixes on both peers. No packet needs a host size read.
__global__ void flags(const int *prefix, int *out, int rows, int cap, int k) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= cap) return;
    const int count = row >= rows ? 0 :
        prefix[(row + 1) * k - 1] - (row ? prefix[row * k - 1] : 0);
    const int limit = k / 2;
    out[row] = count > limit;
    out[cap + row] = count > limit ? 0 : count;
    out[2 * cap + row] = count == limit;
    out[3 * cap + row] = count == limit + 1;
}

__global__ void match(const int *prefix, int *map, int cap, int limit) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= cap) return;
    const int dense = prefix[cap - 1], end = prefix[2 * cap - 1];
    const int slack = 2 * cap + dense - (end - dense);
    const int fewer = (max(slack, 0) + (limit + 2) / 2) / (limit + 2);
    const int more = (max(-slack, 0) + (limit + 1) / 2) / (limit + 1);
    const int out = min(fewer, prefix[3 * cap + i] - prefix[3 * cap - 1]);
    const int in = min(more, prefix[2 * cap + i] - end);
    map[i] = prefix[i] - out + in;
    map[cap + i] = prefix[cap + i] - dense + (limit + 1) * out - limit * in;
}

struct Prefix {
    const int *keys, *peer, *incoming, *map;
    const Row *mail;
    const char *rx, *tail;

    __device__ int split(Shape s) const { return s.cap - map[s.cap - 1] / 2; }
    __device__ bool dense(int row) const { return map[row] != (row ? map[row - 1] : 0); }
    __device__ Row term(Shape s, int n, int j, int key, int col) const {
        const int slot = s.bcap ? j * s.bcap + n : n * s.k + key % s.radix();
        return mail[slot * (s.h / 8) + col];
    }
    __device__ void add_local(Shape s, const int *order, int row, int src, int owner, int col, Sum &acc) const {
        for (int j = 0; j < s.k; ++j) {
            const int key = order[row * s.k + j];
            if (s.owner(key) == owner) acc.add(term(s, src * s.cap + row, j, key, col));
        }
    }
};

// Peer IDs are local and already sorted for NVFP4. FP8 uses the original
// slots. Its backward must supply the saved IDs of this particular tape.
__global__ void peer_keys(Shape s, const void *ids, int *out, const int *map, int64_t *sizes, int header) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.cap * s.k) return;
    const int slot = i % s.k;
    if (s.bcap) {
        out[i] = slot + (static_cast<const int64_t *>(ids)[i] < 0 ? s.local * s.radix() : 0);
    } else {
        const auto *row = static_cast<const int *>(ids) + i - slot;
        out[i - slot + ordinal(row, slot, s.k, s.local)] = key_for(row[slot], slot, s.local, s.radix());
    }
    if (i == 0) {
        const int64_t large = map[s.cap - 1], small = map[2 * s.cap - 1], split = s.cap - large / 2;
        if (!s.node) {
            sizes[1] = header + (large + split) * 4 * s.h;
            sizes[3] = (s.cap - split) * 4 * s.h;
        } else {
            sizes[0] = header + small * 2 * s.h;
            sizes[2] = large * 2 * s.h;
        }
    }
}

__global__ void send_gates(const float *gates, const int *prefix, float *tx, int slots, int words) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) tx[i] = i < slots && prefix[i] != (i ? prefix[i - 1] : 0) ? gates[i] : 0;
}

// Node 0 starts both sets of FP32 prefixes. For local rows with a short
// suffix, node 1 instead sends unmodified BF16 slots.
__global__ void partial(Shape s, Prefix p, Sum *first, Sum *tail) {
    const int row = blockIdx.x, col = blockIdx.y * blockDim.x + threadIdx.x;
    const int split = p.split(s), h = s.h / 8;
    Sum acc{};
    p.add_local(s, p.peer, row, 1, 0, col, acc);
    if (row < split) first[row * h + col] = acc;
    else tail[(row - split) * h + col] = acc;
    if (p.dense(row)) {
        Sum own{};
        p.add_local(s, p.keys, row, 0, 0, col, own);
        first[(split + p.map[row] - 1) * h + col] = own;
    }
}

__global__ void short_slots(Shape s, Prefix p, Row *tx) {
    const int slot = blockIdx.x, row = slot / s.k, h = s.h / 8;
    const int end = p.map[s.cap + row], pos = p.incoming[slot];
    if (end == (row ? p.map[s.cap + row - 1] : 0) || pos == (slot ? p.incoming[slot - 1] : 0)) return;
    const int dst = pos - p.incoming[(row + 1) * s.k - 1] + end - 1;
    const int src = s.bcap ? slot % s.k * s.bcap + row : slot;
    for (int c = threadIdx.x; c < h; c += blockDim.x) tx[dst * h + c] = p.mail[src * h + c];
}

__global__ void long_rows(Shape s, Prefix p, Row *tx) {
    const int row = blockIdx.x, col = blockIdx.y * blockDim.x + threadIdx.x;
    if (!p.dense(row)) return;
    const int dst = p.map[row] - 1, h = s.h / 8;
    Sum acc = reinterpret_cast<const Sum *>(p.rx)[(p.split(s) + dst) * h + col];
    p.add_local(s, p.peer, row, 0, 0, col, acc);
    tx[dst * h + col] = acc.rounded();
}

__global__ void merge(Shape s, Prefix p, Row *out) {
    const int row = blockIdx.x, col = blockIdx.y * blockDim.x + threadIdx.x, h = s.h / 8;
    Sum acc{};
    if (s.node) {
        const int split = p.split(s);
        acc = row < split ? reinterpret_cast<const Sum *>(p.rx)[row * h + col]
                          : reinterpret_cast<const Sum *>(p.tail)[(row - split) * h + col];
        p.add_local(s, p.keys, row, 1, 1, col, acc);
    } else if (p.dense(row)) {
        out[row * h + col] = reinterpret_cast<const Row *>(p.tail)[(p.map[row] - 1) * h + col];
        return;
    } else {
        const int offset = p.map[s.cap + row] - p.incoming[(row + 1) * s.k - 1];
        for (int j = 0; j < s.k; ++j) {
            const int key = p.keys[row * s.k + j], owner = s.owner(key);
            if (owner == 0) acc.add(p.term(s, row, j, key, col));
            if (owner == 1) {
                const int slot = s.bcap ? j : key % s.radix();
                const int pos = p.incoming[row * s.k + slot] + offset - 1;
                acc.add(reinterpret_cast<const Row *>(p.rx)[pos * h + col]);
            }
        }
    }
    out[row * h + col] = acc.rounded();
}

}  // namespace weftmoe::gin_return
