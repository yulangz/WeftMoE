#pragma once
#include <cstdint>

namespace weftmoe::sm100::block_fp8 {
// The Python launch packs device addresses in the order of Arguments.
// Public FP8 tensors keep FP32 scales. Only internal panels store UTCCP words.
struct Panel {
    uint8_t *data;
    uint32_t *scale;
#if defined(__CUDACC__)
    __device__ static int sf_row(int r) { return (r % 32) * 4 + r / 32; }
    __device__ static uint32_t pack(float sf) { return (__float_as_uint(sf) >> 23) * 0x01010101u; }
    __device__ void store(int64_t base, int row, float v) const { scale[base + sf_row(row)] = pack(v); }
    __device__ float load(int64_t base, int row) const {
        return __uint_as_float((scale[base + sf_row(row)] & 255u) << 23);
    }
#endif
};
template <class BFloat> struct Arguments {
    Panel x;
    uint8_t *w1, *hi1;
    float *sw1;
    uint8_t *w2, *hi2;
    float *sw2;
    float *gate;
    BFloat *ab;
    Panel mid;
    int *orig, *ordinals;
    uint8_t **peer;
    int *ready;
    uint8_t *domains;
    Panel dy, xt, dyt, ut, dat;
    float *partial;
    int *ends;
    void *dw1, *dw2;
    int *routes;
    BFloat *y;
    float *dg;
    int *bounds;
    uint32_t *checkpoint_sf;
};
struct Sizes {
    int64_t cap, out, dg, sf, gate, local_return, tokens, blocks, rank, directory, tile_m, sf_blocks,
        dw_float;
};
template <class Map> struct TensorMaps {
    Map first, second, w1[2], w2[2], xt, dyt, ut, dat;
    Map first_sf, second_sf, xt_sf, dyt_sf, ut_sf, dat_sf, dw1, dw2;
};
} // namespace weftmoe::sm100::block_fp8
