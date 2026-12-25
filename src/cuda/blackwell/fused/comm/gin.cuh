#pragma once
#include <cassert>
#include <nccl_device.h>

namespace weftmoe::sm100 {
constexpr size_t kGinSegmentBytes = size_t(1) << 31;

struct GinConnection {
    ncclDevComm_t comm;
    const ncclWindow_t *windows;
    int contexts;
    bool drain;
};

template <class Size>
__device__ inline void exchange_stripe(ncclDevComm_t comm, const ncclWindow_t *windows, size_t source, size_t dest,
                                       size_t stride, Size size, bool broadcast, int stripes, int stripe,
                                       bool drain = false, int hop = 0) {
    ncclGin gin(comm, stripe);
    const ncclTeam_t team = ncclTeamRail(comm);
    // In staged mode the same warp/context advances one peer at a time.
    // Keep all source slices live through the last hop.
    assert(hop == 0 || (team.nRanks == 4 && hop >= 1 && hop <= 3));
    const int last = hop ? hop : team.nRanks - 1;
    for (int step = hop ? hop : 1; step <= last; ++step) {
        const int to = (team.rank + step) % team.nRanks;
        const int from = (team.rank + team.nRanks - step) % team.nRanks;
        // A receiver returns credit only after its preceding stream work has
        // finished reading the slice. Distinct signals survive graph replay.
        gin.signal(team, from, ncclGin_SignalInc{2u * team.rank});
        gin.increaseSignalShadow(2 * to, 1);
        gin.waitSignalMeetShadow(ncclCoopThread{}, 2 * to);
        size_t bytes = size(broadcast ? team.rank : to);
        assert(bytes <= stride);
        size_t chunk = ((bytes + stripes - 1) / stripes + 127) & ~size_t(127);
        size_t first = stripe * chunk;
        if (first < bytes) {
            size_t remaining = min(chunk, bytes - first);
            size_t src = source + (broadcast ? team.rank : to) * stride + first;
            size_t dst = dest + team.rank * stride + first;
            while (remaining) {
                const auto tx = windows[src / kGinSegmentBytes], rx = windows[dst / kGinSegmentBytes];
                const size_t from_offset = src % kGinSegmentBytes, to_offset = dst % kGinSegmentBytes;
                const size_t length = min(remaining, kGinSegmentBytes - max(from_offset, to_offset));
                if (length == remaining)
                    gin.put(team, to, rx, to_offset, tx, from_offset, length, ncclGin_SignalInc{2u * team.rank + 1});
                else
                    gin.put(team, to, rx, to_offset, tx, from_offset, length);
                remaining -= length;
                src += length;
                dst += length;
            }
        } else {
            gin.signal(team, to, ncclGin_SignalInc{2u * team.rank + 1});
        }
        gin.increaseSignalShadow(2 * from + 1, 1);
        gin.waitSignalMeetShadow(ncclCoopThread{}, 2 * from + 1);
        if (drain || step == team.nRanks - 1)
            gin.flush(ncclCoopThread{});
    }
}
} // namespace weftmoe::sm100
