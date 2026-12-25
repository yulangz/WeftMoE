// Single-thread CPU harness for the actual wire codec. Supply the warp
// collectives from scalar reductions and verify all lane contributions.
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "fused/layout/backward_rail.h"

#define WEFT_USE_GIN 1
#define CUTLASS_DEVICE inline

struct { unsigned x; } blockIdx;
struct uint2 { unsigned x, y; };
uint2 make_uint2(unsigned a, unsigned b) { return {a, b}; }
unsigned min(unsigned a, unsigned b) { return a < b ? a : b; }
unsigned max(unsigned a, unsigned b) { return a > b ? a : b; }
struct GinConnection { int contexts; };
struct Comm {
    struct { const uint16_t *dy; int64_t dy_stride, dy_inner; } io;
    int tid;

    void grid_sync() {}
    template <int Tag> void sync() { static_assert(Tag == 61); }
};
unsigned high, observed, shuffled;
bool fallback, voted;
unsigned __reduce_max_sync(unsigned, unsigned n) {
    observed = max(n, observed);
    return high;
}
bool __any_sync(unsigned, bool n) {
    voted |= n;
    return fallback;
}
unsigned atomicAdd(uint32_t *dst, unsigned n) {
    shuffled = *dst;
    *dst += n;
    return shuffled;
}
unsigned __shfl_sync(unsigned, unsigned, int source) {
    assert(source == 0);
    return shuffled;
}
template <class Size>
void exchange_window(const weftmoe::sm100::BackwardWindow &w, size_t span, Size length,
                     bool broadcast, size_t offset = 0, int hop = 0) {
    assert(broadcast && !offset && span * 4 == size_t(w.send));
    assert(length(w.node) == 16 && hop >= 1 && hop <= 3);
}

#include "fused/comm/exact_dy.cuh"
using namespace weftmoe::sm100;

template <int H> void run(int cap) {
    constexpr unsigned sms = 148;
    assert(cap > 0 && unsigned(cap) * H <= 4 * sms * 128);
    BackwardWindow w{};
    w.cap = cap;
    w.nodes = 4;
    const auto span = exact_dy::stride<H>(w);
    const size_t raw = size_t(cap) * H * 2;
    auto *wire = new uint8_t[4 * span + 128];
    auto *stage = new uint8_t[4 * raw + 128];
    std::memset(wire, 0xa5, 4 * span + 128);
    std::memset(stage, 0x5a, 4 * raw + 128);
    w.buffer = wire + 64;
    w.dy_stage = stage + 64;
    for (int peer = 0; peer < 4; ++peer) {
        uint32_t rows;
        assert(std::fread(&rows, 4, 1, stdin) == 1 && rows <= unsigned(cap));
        auto *input = new uint16_t[cap * H];
        auto *storage = new uint16_t[3 * cap * H + 1]();
        assert(std::fread(input, 2, rows * H, stdin) == rows * H);
        // Contiguous, misaligned, padded/nonunit inner stride, transposed.
        Comm comm{{storage + (peer == 1), peer == 3 ? 1 : peer == 2 ? H * 3 : H,
                   peer == 3 ? cap : peer == 2 ? 3 : 1}, 0};
        for (unsigned r = 0; r < rows; ++r)
            for (int c = 0; c < H; ++c)
                storage[(peer == 1) + r * comm.io.dy_stride + c * comm.io.dy_inner] = input[r * H + c];
        w.node = peer;
        w.rows = rows;
        exact_dy::init<H>(w);
        // Reverse issue order so raw tickets need not be in block order.
        for (int b = int(rows * H / 128) - 1; b >= 0; --b) {
            unsigned low = 255;
            high = observed = 0;
            voted = false;
            for (int j = 0; j < 128; ++j) {
                unsigned magnitude = input[b * 128 + j] % 32768;
                if (magnitude) low = min(low, magnitude / 128);
                high = max(high, magnitude / 128);
            }
            fallback = high > low + 14;
            blockIdx.x = b / 4;
            for (int lane = 0; lane < 32; ++lane) {
                comm.tid = b % 4 * 32 + lane;
                exact_dy::pack<H, sms>(w, comm);
            }
            assert(high == observed && fallback == voted);
        }
        const auto *packet = w.buffer + peer * span;
        const auto *header = reinterpret_cast<const uint32_t *>(packet);
        const size_t used = exact_dy::body_offset(header[2]) + size_t(header[2]) * 192 + size_t(header[3]) * 64;
        assert(used <= span);
        for (size_t i = used; i < span; ++i) assert(packet[i] == 0xa5);
        auto *dst = w.dy_stage + peer * raw;
        for (int reserved = 0; reserved <= 8; reserved += 8) {
            std::memset(dst, 0x5a, raw);
            // Fewer CTAs than the producer exercises multiple grid strides
            // and a partial final batch, including when eight CTAs send.
            constexpr unsigned decoders = 13;
            for (blockIdx.x = 0; blockIdx.x < decoders; ++blockIdx.x)
                for (int tid = 0; tid < 128; ++tid)
                    exact_dy::unpack<H, decoders>(w, peer, tid, reserved);
            assert(std::memcmp(input, dst, size_t(rows) * H * 2) == 0);
            for (size_t i = size_t(rows) * H * 2; i < raw; ++i) assert(dst[i] == 0x5a);
        }
        delete[] input;
        delete[] storage;
    }
    for (int i = 0; i < 64; ++i) {
        assert(wire[i] == 0xa5 && w.buffer[4 * span + i] == 0xa5);
        assert(stage[i] == 0x5a && w.dy_stage[4 * raw + i] == 0x5a);
    }
    assert(std::fwrite(w.buffer, 1, span * 4, stdout) == span * 4);
    // Exercise staged dispatch with a zero-row source and the
    // three earlier packets already visible, including uneven peer counts.
    // Communication and synchronization themselves are device-only checks.
    GinConnection link{8};
    w.connection = reinterpret_cast<uintptr_t>(&link);
    w.send = 4 * span;
    w.rows = 0;
    exact_dy::init<H>(w);
    auto *reference = new uint8_t[4 * raw];
    std::memcpy(reference, w.dy_stage, 3 * raw);
    std::memset(reference + 3 * raw, 0x5a, raw);
    Comm comm{};
    BackwardRail rail{};
    {
        std::memset(w.dy_stage, 0x5a, 4 * raw);
        rail.windows[0] = w;
        for (blockIdx.x = 0; blockIdx.x < sms; ++blockIdx.x)
            for (comm.tid = 0; comm.tid < 128; ++comm.tid)
                exact_dy::dispatch<H, sms>(rail, comm);
        assert(std::memcmp(reference, w.dy_stage, 4 * raw) == 0);
    }
    delete[] reference;
    delete[] wire;
    delete[] stage;
}

int main(int argc, char **argv) {
    assert(argc == 3);
    const int cap = std::atoi(argv[2]);
    switch (std::atoi(argv[1])) {
    case 128: run<128>(cap); break;
    case 256: run<256>(cap); break;
    case 4096: run<4096>(cap); break;
    default: std::abort();
    }
}
