#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>

namespace weftmoe::gin_balance {

constexpr int lanes = 8, rounds = 4;
constexpr int max_experts = lanes * 64;

// This is a local load hint. The logical expert IDs on the wire never change.
__global__ void histogram(const int *routes, int *hist, int n, int first, int count) {
    __shared__ int bins[max_experts];
    const int tid = threadIdx.x;
    for (int i = tid; i < count; i += blockDim.x) bins[i] = 0;
    __syncthreads();
    for (int i = blockIdx.x * blockDim.x + tid; i < n; i += gridDim.x * blockDim.x) {
        const unsigned id = unsigned(routes[i]) - unsigned(first);
        if (id < unsigned(count)) atomicAdd(&bins[id], 1);
    }
    __syncthreads();
    for (int i = tid; i < count; i += blockDim.x)
        if (bins[i]) atomicAdd(&hist[i], bins[i]);
}

// One CTA per GPU reads the same published histograms. Recompute the four
// disjoint heavy/light pairs after each round. Slots stay locked once moved.
__global__ void plan(const uintptr_t *peers, int offset, int local, int *placement, int *moved) {
    __shared__ int counts[max_experts], perm[max_experts], load[lanes], order[lanes];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    for (int i = tid; i < lanes * local; i += blockDim.x) {
        int sum = 0;
        for (int r = 0; r < lanes; ++r)
            sum += reinterpret_cast<const int *>(peers[r])[offset + i];
        counts[i] = sum;
        perm[i] = i;
    }
    __syncthreads();
    for (int round = 0; round < rounds; ++round) {
        int total = 0;
        for (int i = lane; i < local; i += 32)
            total += counts[perm[warp * local + i]];
        for (int d = 16; d; d >>= 1)
            total += __shfl_down_sync(0xffffffff, total, d);
        if (!lane) load[warp] = total;
        __syncthreads();
        if (tid < lanes) {
            int pos = 0;
            for (int r = 0; r < lanes; ++r)
                pos += load[r] > load[tid] || (load[r] == load[tid] && r < tid);
            order[pos] = tid;
        }
        __syncthreads();
        if (warp < lanes / 2) {
            const int a = order[warp], b = order[lanes - 1 - warp];
            const int delta = load[a] - load[b];
            // Break equal scores by the original slot pair.
            unsigned long long best = ~0ull;
            for (int key = lane; key < local * local; key += 32) {
                const int x = a * local + key / local, y = b * local + key % local;
                if (perm[x] == x && perm[y] == y) {
                    const int score = abs(delta - 2 * (counts[x] - counts[y]));
                    best = min(best, (static_cast<unsigned long long>(score) << 32) | unsigned(key));
                }
            }
            for (int d = 16; d; d >>= 1)
                best = min(best, __shfl_down_sync(0xffffffff, best, d));
            __syncwarp();  // All reads of this pair must precede the slot updates.
            if (!lane) {
                // A reduction in absolute imbalance of 256 saves 128 peak rows.
                const bool take = (best >> 32) + 256 <= unsigned(delta);
                const int key = take ? int(unsigned(best)) : 0;
                const int x = key / local, y = key % local;
                moved[a * rounds + round] = take ? x : -1;
                moved[b * rounds + round] = take ? y : -1;
                if (take) {
                    perm[a * local + x] = b * local + y;
                    perm[b * local + y] = a * local + x;
                }
            }
        }
        __syncthreads();
    }
    for (int i = tid; i < lanes * local; i += blockDim.x) placement[i] = perm[i];
}

__global__ void remap(int64_t *ids, int n, const int *placement, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const unsigned id = ids[i];
        ids[i] = id < unsigned(count) ? placement[id] : -1;
    }
}

// Each panel is expert-major. Preserve all W, WT, block scales and dense
// BF16 gradients as opaque bytes, including unequal WT halves.
struct Panels {
    uint4 *src[16], *dst[16];
    int width[16], total, count;
};

enum class Copy { Push, Install, Restore };

template<Copy op>
__global__ void copy(Panels p, const uintptr_t *peers, const int *placement,
                     const int *moved, int rank, int local) {
    const int index = blockIdx.y;
    const int *slots = moved + rank * rounds;
    int slot = index, round = -1;
    if constexpr (op == Copy::Install) {
        for (int j = 0; j < rounds; ++j)
            if (slots[j] == slot) round = j;
    } else {
        round = index;
        slot = slots[index];
        if (slot < 0) return;
    }
    const int peer = op == Copy::Push ? placement[rank * local + slot] / local : rank;
    auto *mail = reinterpret_cast<uint4 *>(peers[peer]);
    const int offset = blockIdx.x * blockDim.x + threadIdx.x;
    if (offset >= p.total) return;
    int j = 0, i = offset;
    while (i >= p.width[j]) i -= p.width[j++];
    const int cell = slot * p.width[j] + i;
    const int pos = round * p.total + offset;
    if constexpr (op == Copy::Push)
        mail[pos] = p.src[j][cell];
    else if constexpr (op == Copy::Restore)
        p.src[j][cell] = mail[pos];
    else
        p.dst[j][cell] = round < 0 ? p.src[j][cell] : mail[pos];
}

}  // namespace weftmoe::gin_balance
