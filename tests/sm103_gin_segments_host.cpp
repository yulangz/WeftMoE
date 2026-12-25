// Run the device posting loop on the host. Record the remote actions so
// completion can be checked independently of the order in which puts land.
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
using std::max;
using std::min;
using std::size_t;

#define __device__
using ncclWindow_t = size_t;
struct ncclCoopThread {};
struct ncclGin_SignalInc { unsigned signal; };
struct ncclGin_SignalAdd { unsigned signal; uint64_t value; };
struct ncclTeam_t { int rank, nRanks; };
struct Fragment {
    size_t src, dst, length;
    uint64_t weight;
};
struct Trace {
    std::vector<Fragment> sent[4];
    uint64_t expected[4] = {};
};
struct ncclDevComm_t { ncclTeam_t team; Trace *trace; };
ncclTeam_t ncclTeamRail(ncclDevComm_t comm) { return comm.team; }

struct ncclGin {
    Trace &trace;
    ncclGin(ncclDevComm_t comm, int) : trace(*comm.trace) {}
    void signal(ncclTeam_t t, int, ncclGin_SignalInc op) {
        assert(op.signal == 2u * t.rank);
    }
    void signal(ncclTeam_t t, int peer, ncclGin_SignalAdd op) {
        assert(op.signal == 2u * t.rank + 1);
        trace.sent[peer].push_back({0, 0, 0, op.value});
    }
    void put(ncclTeam_t t, int peer, size_t rx, size_t dst, size_t tx, size_t src, size_t len,
             ncclGin_SignalAdd op) {
        assert(op.signal == 2u * t.rank + 1);
        assert(len && src + len <= (1ull << 31) && dst + len <= (1ull << 31));
        trace.sent[peer].push_back({tx + src, rx + dst, len, op.value});
    }
    void increaseSignalShadow(unsigned index, uint64_t delta) {
        if (index % 2) trace.expected[index / 2] += delta;
        else assert(delta == 1);
    }
    void waitSignalMeetShadow(ncclCoopThread, unsigned) {}
    void flush(ncclCoopThread) {}
};

#include "fused/comm/gin.cuh"

int main() {
    constexpr size_t seg = size_t(1) << 31;
    size_t windows[32];
    for (size_t i = 0; i < 32; ++i) windows[i] = i * seg;
    size_t most = 0;
    for (int nodes : {2, 4})
    for (int hop = 0; hop < (nodes == 4 ? 4 : 1); ++hop)
    for (bool broadcast : {false, true})
    for (size_t stride : {size_t(4096), seg, 2 * seg + 768})
    for (int stripes : {1, 16})
    for (int stripe = 0; stripe < stripes; ++stripe) {
        Trace ranks[4];
        auto size = [=](int rank, int slot) {
            return (rank + slot) % 3 == 0 ? size_t(0) : stride - 4 * rank;
        };
        const size_t tx = seg - 128, rx = 12 * seg - 256;
        for (int r = 0; r < nodes; ++r)
            weftmoe::sm100::exchange_stripe({{r, nodes}, &ranks[r]}, windows, tx, rx, stride,
                [&](int slot) { return size(r, slot); }, broadcast, stripes, stripe, false, hop);

        for (int r = 0; r < nodes; ++r)
        for (int p = 0; p < nodes; ++p) {
            const auto &parts = ranks[r].sent[p];
            uint64_t pending = ranks[p].expected[r];
            if (r == p || (hop && (r + hop) % nodes != p)) {
                assert(parts.empty() && !pending);
                continue;
            }
            int slot = broadcast ? r : p;
            size_t bytes = size(r, slot);
            size_t chunk = ((bytes + stripes - 1) / stripes + 127) & ~size_t(127);
            size_t first = stripe * chunk;
            size_t end = max(first, min(bytes, first + chunk));
            most = max(most, parts.size());
            assert(!parts.empty());
            // Complete the last fragment first. A positive weight on every
            // fragment also rules out early completion in any permutation.
            for (auto it = parts.rbegin(); it != parts.rend(); ++it) {
                assert(it->weight && it->weight <= pending);
                pending -= it->weight;
                assert((pending == 0) == (&*it == &parts.front()));
                end -= it->length;
                if (it->length) {
                    assert(it->src == tx + slot * stride + end);
                    assert(it->dst == rx + r * stride + end);
                } else assert(parts.size() == 1 && end == first);
            }
            assert(end == first && !pending);
        }
    }
    assert(most >= 5);
}
