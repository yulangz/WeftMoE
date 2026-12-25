#pragma once
#include <cstdint>

namespace weftmoe::sm100 {
// Passed by value to the kernel. All addresses refer to allocations owned by the runtime or the live tape.
struct BackwardWindow {
    uintptr_t connection;
    uint8_t *buffer, *dy_stage;
    uint16_t *mail;
    float *gates;
    const int *keys, *prefix, *incoming;
    int64_t send, recv, stride, cap, rows, node, nodes, experts;
    const uint8_t *saved_x;
    const uint16_t *saved_ab;
    const float *saved_gates;
    const int *saved_origins, *ends;
    int64_t saved_rows;
    const int *dest, *end, *base;
    const uint8_t *perm;
    const int *desc;
    const int *live;
    int64_t live_stride;
    const int *ordered;
};
struct BackwardRail {
    BackwardWindow windows[2];
};
} // namespace weftmoe::sm100
