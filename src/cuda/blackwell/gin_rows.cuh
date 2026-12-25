#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace weftmoe::gin_rows {

// The direct NVFP4 pipeline pads and interleaves each half independently.
// Reconstruct that order without changing the addresses used to fetch dY.
constexpr unsigned full = 0xffffffffu;
constexpr int tile = 128;
constexpr int groups = 16;  // two windows, eight source ranks each

struct Panels {
    uint4 *x, *ab;
    float *gates;
    int *origins, *ends;
};

__device__ inline int scan(int value) {
    for (int d = 1; d < 32; d *= 2) {
        const int prior = __shfl_up_sync(full, value, d);
        if (threadIdx.x % 32 >= d) value += prior;
    }
    return value;
}

// Save each row's ordinal within one warp and a histogram for the expert scan.
// Both the routing directory and the window split are in original token order.
__global__ void count(Panels in, int rows, int experts, int cap, int rank_stride, int k,
                      int *positions, int *hist) {
    const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
    const int lane = threadIdx.x % 32, warp = row / 32;
    if (row >= rows || warp * 32 >= in.ends[experts - 1]) return;
    const int origin = in.origins[row];
    const int token = max(0, origin) / k;
    const int second = token % rank_stride % cap >= (cap + 1) / 2;
    const int group = origin < 0 ? groups : second * 8 + token / rank_stride;
    const unsigned same = __match_any_sync(full, group);
    const int ordinal = __popc(same & ((1u << lane) - 1));
    positions[row] = group < groups ? ordinal * groups + group : -1;
    if (lane < groups) hist[lane * (rows / 32) + warp] = 0;
    __syncwarp();
    if (group < groups && !ordinal)
        hist[group * (rows / 32) + warp] = __popc(same);
}

// One warp per (expert, window, rank). Replace each count by its exclusive
// prefix within this expert. Empty experts contribute zero to all groups.
__global__ void prefixes(const int *ends, int warps, int *hist, int *sizes) {
    const int expert = blockIdx.x, group = threadIdx.x / 32, lane = threadIdx.x % 32;
    int total = 0;
    const int first = expert ? ends[expert - 1] / 32 : 0;
    const int last = ends[expert] / 32;
    for (int base = first; base < last; base += 32) {
        const int warp = base + lane, index = group * warps + warp;
        const int n = warp < last ? hist[index] : 0;
        const int through = scan(n);
        if (warp < last) hist[index] = total + through - n;
        total += __shfl_sync(full, through, 31);
    }
    if (!lane) sizes[expert * groups + group] = total;
}

// Both halves get at least one tile. Scan all window sizes in one CTA.
__global__ void offsets(const int *sizes, int experts, int *starts, int *ends) {
    __shared__ int sums[32];
    const int index = threadIdx.x, lane = index % 32, warp = index / 32;
    int n = 0;
    if (index < experts * 2) {
        for (int r = 0; r < 8; ++r) n += sizes[index * 8 + r];
        n = max(1, (n + tile - 1) / tile) * tile;
    }
    int through = scan(n);
    if (lane == 31) sums[warp] = through;
    __syncthreads();
    if (!warp) {
        const int partial = lane < blockDim.x / 32 ? sums[lane] : 0;
        sums[lane] = scan(partial);
    }
    __syncthreads();
    if (index < experts * 2) {
        if (warp) through += sums[warp - 1];
        starts[index] = through - n;
        if (index % 2) ends[index / 2] = through;
    }
}

__global__ void invert(const int *ends, int rows, int experts, const int *positions,
                       const int *hist, const int *sizes, const int *starts, int *source) {
    const int row = int(blockIdx.x * blockDim.x + threadIdx.x);
    // Input storage may have unused trailing tiles. Never look up an expert
    // or consume positions for a row outside the input expert directory.
    if (row >= rows || row >= ends[experts - 1]) return;
    const int pos = positions[row];
    if (pos < 0) return;
    int lo = 0, hi = experts - 1;
    while (lo < hi) {
        const int mid = (lo + hi) / 2;
        if (row < ends[mid]) hi = mid; else lo = mid + 1;
    }
    const int group = pos % groups, rank = group % 8, window = 2 * lo + group / 8;
    const int ordinal = pos / groups + hist[group * (rows / 32) + row / 32];
    int dst = starts[window];
    // PullCursor visits every still-active rank in ascending order each round.
    #pragma unroll
    for (int r = 0; r < 8; ++r) dst += min(sizes[window * 8 + r], ordinal + (r < rank));
    source[dst] = row;
}

__device__ inline void copy_row(uint4 *out, const uint4 *in, int dst, int src, int width) {
    for (int j = threadIdx.x % 32; j < width; j += 32)
        out[size_t(dst) * width + j] = src < 0 ? uint4{} : in[size_t(src) * width + j];
}

__global__ void gather(Panels in, Panels out, const int *source, int rows, int capacity, int h, int i) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= capacity) return;
    const int src = source[row];
    // X codes and scales are two consecutive panels, not interleaved rows.
    copy_row(out.x, in.x, row, src, h / 32);
    copy_row(out.x + size_t(capacity) * (h / 32), in.x + size_t(rows) * (h / 32), row, src, h / 256);
    copy_row(out.ab, in.ab, row, src, i / 4);
    if (threadIdx.x % 32 == 0) {
        out.gates[row] = src < 0 ? 0.0f : in.gates[src];
        out.origins[row] = src < 0 ? -1 : in.origins[src];
    }
}

} // namespace weftmoe::gin_rows
