#pragma once
#include <cstdint>

namespace weftmoe::sm100::layout {

// Local (not symmetric) storage. Input is already staged before dispatch.
// TMA descriptors use the same canonical [gate; up] layout as routed weights.
template <class Descriptor>
struct SharedExpert {
    Descriptor x, w1, mid_store, mid_load, w2;
    uint16_t* gate_up;
    void* output;
    uint64_t* trace;
};

// Block FP8 already transposes the accumulator tile in shared memory.
// Its BF16 shared branch writes the intermediate directly in canonical order.
template <class Descriptor>
struct BlockShared {
    Descriptor x, w1, mid_load, w2;
    uint16_t *gate_up, *mid, *output;
    uint64_t *trace;
};

} // namespace weftmoe::sm100::layout
