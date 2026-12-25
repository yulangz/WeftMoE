// Run the production prefix and relay kernels one logical thread at a time.
// They have no shared memory, warp operations or inter-thread synchronization.
// This adapter exercises their address arithmetic, not CUDA or NIC ordering.
#include <algorithm>
#include <array>
#include <climits>
#include <cstdint>
#include <c10/util/BFloat16.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace {
using std::min;
using std::max;
struct Index { int x, y; };
Index blockIdx{}, threadIdx{}, blockDim{1, 1};
struct float2 { float x, y; };
struct __nv_bfloat162 { c10::BFloat16 x, y; };
float2 __bfloat1622float2(__nv_bfloat162 a) { return {a.x, a.y}; }
__nv_bfloat162 __float22bfloat162_rn(float2 a) { return {a.x, a.y}; }
float __fadd_rn(float a, float b) { return a + b; }

#define __device__
#define __global__
#include "gin_prefix.cuh"
#undef __device__
#undef __global__

using namespace weftmoe::gin_return;
static_assert(sizeof(Row) == 16 && sizeof(Sum) == 32);
using Ptr = std::uintptr_t;
using Geometry = std::array<int64_t, 8>;
Shape shape(Geometry g) {
    return {int(g[0]), int(g[1]), int(g[2]), int(g[3]), int(g[4]), int(g[5]), int(g[6]), g[7]};
}
using PrefixArgs = std::array<Ptr, 7>;
Prefix prefix(PrefixArgs p) {
    return {(int*)p[0], (int*)p[1], (int*)p[2], (int*)p[3], (Row*)p[4], (char*)p[5], (char*)p[6]};
}
using RelayArgs = std::array<Ptr, 8>;
Relay relay(RelayArgs p) {
    return {(int*)p[0], (int*)p[1], (int*)p[2], (uint8_t*)p[3],
            (int*)p[4], (int*)p[5], (int*)p[6], (int*)p[7]};
}

// The two strided loops in short_slots and collect walk the entire row
// when blockDim.x == 1. Other matrix kernels need one block per Row.
template<class F, class... Args>
void run(int rows, int cols, F kernel, Args... args) {
    for (blockIdx.x = 0; blockIdx.x < rows; ++blockIdx.x)
        for (blockIdx.y = 0; blockIdx.y < cols; ++blockIdx.y)
            kernel(args...);
}
}  // namespace

PYBIND11_MODULE(_gin_return_host, m) {
    m.def("prefix_flags", [](Ptr before, Ptr out, int n, int cap, int k, Ptr) {
        run(cap, 1, flags, (int*)before, (int*)out, n, cap, k);
    });
    m.def("prefix_match", [](Ptr scan, Ptr out, int cap, int k, Ptr) {
        run(cap, 1, match, (int*)scan, (int*)out, cap, k / 2);
    });
    m.def("prefix_keys", [](Geometry g, Ptr ids, Ptr keys, Ptr map, Ptr sizes, int header,
                            Ptr gates, Ptr scan, Ptr tx, Ptr) {
        Shape s = shape(g);
        run(s.cap * s.k, 1, peer_keys, s, (void*)ids, (int*)keys, (int*)map, (int64_t*)sizes, header);
        if (header)
            run(header / 4, 1, send_gates, (float*)gates, (int*)scan, (float*)tx, s.cap * s.k, header / 4);
    });
    m.def("prefix_send", [](Geometry g, PrefixArgs p, Ptr first, Ptr tail, Ptr) {
        Shape s = shape(g);
        if (s.node == 0)
            run(s.cap, s.h / 8, partial, s, prefix(p), (Sum*)first, (Sum*)tail);
        else
            run(s.cap * s.k, 1, short_slots, s, prefix(p), (Row*)first);
    });
    m.def("prefix_complete", [](Geometry g, PrefixArgs p, Ptr tail, Ptr) {
        Shape s = shape(g);
        run(s.cap, s.h / 8, long_rows, s, prefix(p), (Row*)tail);
    });
    m.def("prefix_merge", [](Geometry g, PrefixArgs p, Ptr out, Ptr) {
        Shape s = shape(g);
        run(s.rows, s.h / 8, merge, s, prefix(p), (Row*)out);
    });
    m.def("relay_count", [](Geometry g, Ptr data, int bytes, Ptr counts, Ptr bound, Ptr perm, Ptr) {
        Shape s = shape(g);
        run(4 * s.cap, 1, count_routes, s, (char*)data, bytes, (int*)counts, (int*)bound, (uint8_t*)perm);
    });
    m.def("relay_choose", [](Geometry g, Ptr bound, Ptr load, Ptr dest, Ptr) {
        Shape s = shape(g);
        run(4 * s.cap, 1, choose, s, (int*)bound, (int*)load, (int*)dest);
    });
    m.def("relay_lengths", [](Geometry g, Ptr counts, Ptr dest, Ptr fit, Ptr to, Ptr desc,
                              Ptr sizes, Ptr tail, Ptr) {
        Shape s = shape(g);
        run(4 * s.cap, 1, lengths, s, (int*)counts, (int*)dest, (bool*)fit,
            (int*)to, (int*)desc, (int*)sizes, (int*)tail);
    });
    m.def("relay_pack", [](Geometry g, RelayArgs p, Ptr mail, Ptr tx, Ptr) {
        Shape s = shape(g);
        run(4 * s.cap, s.h / 8, pack_relay, s, relay(p), (Row*)mail, (char*)tx);
    });
    m.def("relay_reduce", [](Geometry g, RelayArgs p, Ptr mail, Ptr rx, Ptr tail, Ptr out, Ptr) {
        Shape s = shape(g);
        run(4 * s.cap, s.h / 8, reduce_relay, s, relay(p), (Row*)mail, (char*)rx, (Row*)tail, (Row*)out);
    });
    m.def("relay_collect", [](Geometry g, RelayArgs p, Ptr tail, Ptr out, Ptr) {
        Shape s = shape(g);
        run(s.rows, 1, collect, s, relay(p), (Row*)tail, (Row*)out);
    });
    m.def("return_gates", [](Geometry g, Ptr keys, Ptr local, Ptr rx, Ptr out, Ptr incoming, Ptr totals, Ptr) {
        Shape s = shape(g);
        run(s.rows * s.k, 1, gates, s, (int*)keys, (float*)local, (char*)rx,
            (float*)out, (int*)incoming, (int*)totals);
    });
}
