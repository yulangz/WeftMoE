#pragma once
#include <cassert>
#include <nccl_device.h>

namespace weftmoe::sm100 {
struct GinConnection {
    ncclDevComm_t comm;
    ncclWindow_t window;
    int contexts;
};

template <class Size>
__device__ inline void exchange_stripe(ncclDevComm_t comm, ncclWindow_t window, size_t source, size_t dest,
                                       size_t stride, Size size, bool broadcast, int stripes, int stripe) {
    ncclGin gin(comm, stripe);
    const ncclTeam_t team = ncclTeamRail(comm);
    for (int step = 1; step < team.nRanks; ++step) {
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
            size_t length = min(chunk, bytes - first);
            gin.put(team, to, window, dest + team.rank * stride + first, window,
                    source + (broadcast ? team.rank : to) * stride + first, length,
                    ncclGin_SignalInc{2u * team.rank + 1});
        } else {
            gin.signal(team, to, ncclGin_SignalInc{2u * team.rank + 1});
        }
        gin.increaseSignalShadow(2 * from + 1, 1);
        gin.waitSignalMeetShadow(ncclCoopThread{}, 2 * from + 1);
    }
    gin.flush(ncclCoopThread{});
}
} // namespace weftmoe::sm100
