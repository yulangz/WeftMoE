#pragma once
#include "nvfp4_encode.cuh"

namespace weft_nvfp4 {
template <bool Row, bool Col, bool ExactScale, bool Weight = false, int R = 64, int C = 128>
__global__ void quantize_blocks(const __nv_bfloat16 *__restrict__ x, const int *ends, uint8_t *__restrict__ d,
                                uint8_t *__restrict__ sf, uint8_t *__restrict__ dt, uint8_t *__restrict__ st,
                                int experts, int features, int regular, float layer, float inv_layer, uint8_t *high,
                                bool gate, uint8_t *dt_high, uint8_t *st_high, int left) {
    constexpr int G = R / 16, blocks = R * C / 16, threads = 256;
    __shared__ __align__(16) __nv_bfloat16 tile[R][C + 8];
    __shared__ uint64_t packed[C][G + 1];
    __shared__ __align__(4) uint8_t scales[C][G];
    __shared__ int start, extent;
    const int r0 = (Weight ? blockIdx.z * regular : 0) + blockIdx.y * R, c0 = blockIdx.x * C;
    if (!threadIdx.x) {
        if (regular) {
            extent = regular;
            start = r0 / regular * regular;
        } else {
            int lo = 0, hi = experts;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (ends[mid] <= r0)
                    lo = mid + 1;
                else
                    hi = mid;
            }
            start = lo ? ends[lo - 1] : 0;
            extent = ends[lo] - start;
        }
    }
#pragma unroll
    for (int j = threadIdx.x; j < blocks; j += threads) {
        int r = j / (C / 16), g = j % (C / 16);
        auto src = reinterpret_cast<const uint4 *>(x + int64_t(r0 + r) * features + c0 + g * 16);
        alignas(16) __nv_bfloat162 v[8];
        reinterpret_cast<uint4 *>(v)[0] = src[0];
        reinterpret_cast<uint4 *>(v)[1] = src[1];
        if constexpr (Col) {
            auto dst = reinterpret_cast<uint4 *>(&tile[r][g * 16]);
            dst[0] = reinterpret_cast<uint4 *>(v)[0];
            dst[1] = reinterpret_cast<uint4 *>(v)[1];
        }
        if constexpr (Row) {
            const int row = r0 + r, group = c0 / 16 + g;
            // Forward expert scales are K-major across N, including the FC1 gate/up permutation.
            auto out = encode_block<ExactScale, Weight>(v, layer, inv_layer);
            int64_t dest = row, scale_offset;
            auto *data = d;
            if constexpr (Weight) {
                const int local = blockIdx.y * R + r;
                const int sf_row =
                    gate ? (local % (regular / 2) / 8 * 2 + local / (regular / 2)) * 8 + local % 8 : local;
                const int swizzled = sf_row / 128 * 128 + sf_row % 32 * 4 + sf_row % 128 / 32;
                scale_offset =
                    ((int64_t(blockIdx.z) * (features / 64) + group / 4) * regular + swizzled) * 4 + group % 4;
                if (high) {
                    const int span = gate ? regular / 4 : regular / 2;
                    data = local / span % 2 ? high : d;
                    dest = int64_t(blockIdx.z) * (regular / 2) + local / (2 * span) * span + local % span;
                }
            } else {
                scale_offset = sf_offset(row, group, features);
            }
            reinterpret_cast<uint64_t *>(data)[dest * (features / 16) + group] = out.pairs;
            sf[scale_offset] = out.scale;
        }
    }
    if constexpr (Col) {
        __syncthreads();
#pragma unroll
        for (int j = threadIdx.x; j < blocks; j += threads) {
            int g = j / C, c = j % C;
            __nv_bfloat162 v[8];
#pragma unroll
            for (int p = 0; p < 8; ++p)
                v[p] = __halves2bfloat162(tile[g * 16 + 2 * p][c], tile[g * 16 + 2 * p + 1][c]);
            auto out = encode_block<ExactScale>(v, layer, inv_layer);
            packed[c][g] = out.pairs;
            scales[c][g] = out.scale;
        }
        __syncthreads();
        int col = c0;
        int64_t base = int64_t(start) * features;
        if constexpr (Weight) {
            const bool upper = c0 >= left;
            base = int64_t(start) * (upper ? features - left : left);
            if (upper) {
                dt = dt_high;
                st = st_high;
                col -= left;
            }
        }
#pragma unroll
        for (int j = threadIdx.x; j < blocks; j += threads) {
            int c = j / G, g = j % G;
            reinterpret_cast<uint64_t *>(dt + base / 2)[int64_t(col + c) * (extent / 16) + (r0 - start) / 16 + g] =
                packed[c][g];
        }
        for (int j = threadIdx.x; j < C * G / 4; j += threads) {
            int c = j / (G / 4), g = j % (G / 4) * 4;
            auto ptr = st + base / 16 + sf_offset(col + c, (r0 - start) / 16 + g, extent);
            *reinterpret_cast<uint32_t *>(ptr) = *reinterpret_cast<uint32_t *>(&scales[c][g]);
        }
    }
}

inline void quantize(uintptr_t x, uintptr_t ends, uintptr_t d, uintptr_t sf, uintptr_t dt, uintptr_t st, int rows,
                     int cols, int experts, int regular, float layer, bool row, uintptr_t stream) {
    int exponent;
    const bool power_of_two = std::frexp(layer, &exponent) == 0.5f;
    auto launch = row ? (power_of_two ? quantize_blocks<true, true, false> : quantize_blocks<true, true, true>)
                      : (power_of_two ? quantize_blocks<false, true, false> : quantize_blocks<false, true, true>);
    launch<<<dim3(cols / 128, rows / 64), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16 const *>(x), reinterpret_cast<int const *>(ends), reinterpret_cast<uint8_t *>(d),
        reinterpret_cast<uint8_t *>(sf), reinterpret_cast<uint8_t *>(dt), reinterpret_cast<uint8_t *>(st), experts,
        cols, regular, layer, 1.f / layer, nullptr, false, nullptr, nullptr, cols);
    if (auto error = cudaGetLastError(); error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
// Both orientations come from the same BF16 tile, with independent block-16 scales.
inline void quantize_weight(uintptr_t x, uintptr_t low, uintptr_t high, uintptr_t sf, uintptr_t dt, uintptr_t st,
                            uintptr_t dt_high, uintptr_t st_high, int left, int experts, int rows, int cols, float layer, bool gate, uintptr_t stream) {
    int exponent;
    auto kernel = std::frexp(layer, &exponent) == 0.5f ? quantize_blocks<true, true, false, true>
                                                       : quantize_blocks<true, true, true, true>;
    kernel<<<dim3(cols / 128, rows / 64, experts), 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16 *>(x), nullptr, reinterpret_cast<uint8_t *>(low),
        reinterpret_cast<uint8_t *>(sf), reinterpret_cast<uint8_t *>(dt), reinterpret_cast<uint8_t *>(st), experts,
        cols, rows, layer, 1.f / layer, reinterpret_cast<uint8_t *>(high), gate, reinterpret_cast<uint8_t *>(dt_high), reinterpret_cast<uint8_t *>(st_high), left);
    if (auto error = cudaGetLastError(); error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}
} // namespace weft_nvfp4
