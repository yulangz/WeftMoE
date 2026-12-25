#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace weftmoe::gin_return {

struct Shape {
    int cap, bcap, rows, h, k, local, node;
    int64_t stride;
    __device__ int radix() const { return k == 8 ? 8 : 16; }
    __device__ int owner(int key) const { return key / (radix() * local); }
};

// A warp reads contiguous 16-byte groups. Accumulate slots in logical
// expert order with a separate FP32 rounding after every addition.
struct alignas(16) Row { __nv_bfloat162 v[4]; };
struct alignas(16) Sum {
    float2 v[4];
    __device__ void add(Row row) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 x = __bfloat1622float2(row.v[j]);
            v[j].x = __fadd_rn(v[j].x, x.x);
            v[j].y = __fadd_rn(v[j].y, x.y);
        }
    }
    __device__ Row rounded() const {
        Row out;
        #pragma unroll
        for (int j = 0; j < 4; ++j) out.v[j] = __float22bfloat162_rn(v[j]);
        return out;
    }
};

__device__ inline int key_for(int id, int i, int experts, int radix) {
    return ((unsigned(id) < unsigned(experts)) ? id : experts) * radix + i;
}

// FP8 keeps the original mailbox slots. Sort by (logical ID, original slot)
// before any additions, treating every invalid ID as a dropped last slot.
__device__ inline int ordinal(const int *ids, int i, int k, int experts) {
    const int key = key_for(ids[i], i, experts, 16);
    int rank = 0;
    for (int j = 0; j < k; ++j) rank += key_for(ids[j], j, experts, 16) < key;
    return rank;
}

__device__ inline int units(int first, int count, int k) {
    return first == 0 && count > 2 ? (count == k ? 1 : 2) : count;
}

__global__ void count_routes(Shape s, const char *packets, int payload, int *counts, int *bound, uint8_t *perm) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= 4 * s.cap) return;
    const int row = n % s.cap;
    const char *packet = packets + (n / s.cap) * s.stride;
    const auto *ids = reinterpret_cast<const int *>(packet + 16 + row * (payload + 8 * s.k) + payload);
    int packed = 0;
    if (row < *reinterpret_cast<const int *>(packet)) {
        for (int j = 0; j < s.k; ++j) {
            if (unsigned(ids[j]) < unsigned(4 * s.local)) packed += 1 << (4 * (ids[j] / s.local));
            if (perm) perm[n * s.k + ordinal(ids, j, s.k, 4 * s.local)] = j;
        }
    }
    counts[n] = packed;
    int first = 0;
    for (int p = 0; p < 4; ++p) {
        const int length = packed >> (4 * p) & 15;
        bound[p * 4 * s.cap + n] = units(first, length, s.k);
        first += length;
    }
}

// All rail peers have the same packets. Integer prices and first-wins
// ties determine the reducer without a control message.
__global__ void choose(Shape s, int *bound, const int *loads, int *candidate) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= 4 * s.cap) return;
    int volume = 0, mass = 0, length[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        length[p] = bound[p * 4 * s.cap + n];
        volume += length[p];
        mass += loads[p];
    }
    int best = INT_MIN, dest = 0, limit = 0;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        // At most 4 * 32768 * 10 units on this rail.
        int score = 16 * loads[p] * length[p] - 3 * (4 * loads[p] - mass) * (volume - length[p]);
        if (p == n / s.cap) score += 10 * mass;
        if (score > best) { best = score; dest = p; }
    }
    candidate[n] = dest;
    for (int p = 0; p < 4; ++p) if (p != dest) limit = max(limit, length[p]);
    for (int p = 0; p < 4; ++p) bound[p * 4 * s.cap + n] = p == dest ? limit : 0;
}

__global__ void lengths(Shape s, const int *counts, const int *candidate, const bool *fit,
                        int *dest, int *desc, int *length, int *tail) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= 4 * s.cap) return;
    const int src = n / s.cap, to = *fit ? candidate[n] : src;
    dest[n] = to;
    int first = 0, mine = 0;
    for (int p = 0; p < 4; ++p) {
        const int count = counts[n] >> (4 * p) & 15;
        const int size = units(first, count, s.k);
        if (p == s.node) {
            mine = size;
            desc[n] = first * 16 + count;
        }
        length[(4 + p) * 4 * s.cap + n] = to == s.node ? size : 0;
        first += count;
    }
    for (int p = 0; p < 4; ++p) {
        length[p * 4 * s.cap + n] = to == p && to != s.node ? mine : 0;
        if (src == s.node) tail[(4 + p) * s.cap + n % s.cap] = to == p && to != src;
    }
    tail[n] = to == s.node && to != src;
}

struct Relay {
    const int *counts, *dest, *desc;
    const uint8_t *perm;
    const int *end, *base, *tail, *tail_base;

    __device__ int begin(int peer, int n, int cap) const {
        const int index = peer * 4 * cap + n;
        return (index ? end[index - 1] : 0) - base[peer];
    }
    __device__ int slot(Shape s, int n, int j) const {
        return s.bcap ? j * s.bcap + n : n * s.k + perm[n * s.k + j];
    }
};

__global__ void pack_relay(Shape s, Relay map, const Row *mail, char *tx) {
    const int n = blockIdx.x, to = map.dest[n];
    if (to == s.node) return;
    const int count = map.desc[n] & 15, first = map.desc[n] >> 4;
    if (!count) return;
    const int h = s.h / 8, c = blockIdx.y * blockDim.x + threadIdx.x;
    auto *packet = tx + to * s.stride + int64_t(map.begin(to, n, s.cap)) * 2 * s.h;
    const bool prefix = first == 0 && count > 2;
    Sum acc{};
    for (int i = 0; i < count; ++i) {
        Row value = mail[map.slot(s, n, first + i) * h + c];
        if (prefix) acc.add(value);
        else reinterpret_cast<Row *>(packet)[i * h + c] = value;
    }
    if (prefix) {
        if (count == s.k) reinterpret_cast<Row *>(packet)[c] = acc.rounded();
        else reinterpret_cast<Sum *>(packet)[c] = acc;
    }
}

__global__ void reduce_relay(Shape s, Relay map, const Row *mail, const char *rx, Row *completed, Row *out) {
    const int n = blockIdx.x;
    if (map.dest[n] != s.node) return;
    const int src = n / s.cap, row = n % s.cap;
    const int h = s.h / 8, c = blockIdx.y * blockDim.x + threadIdx.x;
    Sum acc{};
    int first = 0;
    for (int p = 0; p < 4; ++p) {
        const int count = map.counts[n] >> (4 * p) & 15;
        if (count && p == s.node) {
            for (int i = 0; i < count; ++i) acc.add(mail[map.slot(s, n, first + i) * h + c]);
        } else if (count) {
            const char *packet = rx + p * s.stride + int64_t(map.begin(4 + p, n, s.cap)) * 2 * s.h;
            if (first == 0 && count > 2 && count < s.k)
                acc = reinterpret_cast<const Sum *>(packet)[c];
            else
                for (int i = 0; i < (count == s.k ? 1 : count); ++i)
                    acc.add(reinterpret_cast<const Row *>(packet)[i * h + c]);
        }
        first += count;
    }
    if (src == s.node) {
        if (row < s.rows) out[row * h + c] = acc.rounded();
    } else {
        const int pos = map.tail[n] - map.tail_base[src] - 1;
        completed[(src * s.cap + pos) * h + c] = acc.rounded();
    }
}

__global__ void collect(Shape s, Relay map, const Row *completed, Row *out) {
    const int row = blockIdx.x, peer = map.dest[s.node * s.cap + row];
    if (peer == s.node) return;
    const int pos = map.tail[(4 + peer) * s.cap + row] - map.tail_base[4 + peer] - 1;
    const int h = s.h / 8;
    for (int c = threadIdx.x; c < h; c += blockDim.x)
        out[row * h + c] = completed[(peer * s.cap + pos) * h + c];
}

// dGate never follows the elected dX reducer. Four peers use a compact
// trailer per sender. Two peers use a dense header in physical slot order.
__global__ void gates(Shape s, const int *keys, const float *local, const char *rx, float *out,
                      const int *incoming, const int *totals) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x, slots = s.rows * s.k;
    if (i >= slots) return;
    const int owner = s.owner(keys[i]), dst = i / s.k * s.k + keys[i] % s.radix();
    const int pos = s.bcap ? i : dst;
    float value = 0;
    if (owner == s.node) value = local[s.node * s.cap * s.k + pos];
    else if (totals && owner < 4) {
        const char *packet = rx + owner * s.stride + int64_t(totals[owner]) * 2 * s.h;
        value = reinterpret_cast<const float *>(packet)[incoming[owner * slots + pos] - 1];
    } else if (!totals && owner == 1 - s.node)
        value = reinterpret_cast<const float *>(rx)[pos];
    out[dst] = value;
}

}  // namespace weftmoe::gin_return
