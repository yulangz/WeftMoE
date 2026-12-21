// Adapted from DeepSeek MegaMoE (MIT), see LICENSE-DeepSeek.
#pragma once

#include <cutlass/arch/barrier.h>
#include "fused/ptx/ld_st.cuh"
#include "fused/ptx/utils.cuh"

#if defined(WEFT_IN_CUDA_COMPILATION)
namespace weftmoe::sm100::sched {

struct DomainTicket {
    uint32_t domain, index;
};

template <int Domains>
CUTLASS_DEVICE bool claim_domain_tile(const uint32_t* counters, uint32_t home,
                                     uint32_t left, uint32_t right, uint32_t clusters,
                                     DomainTicket& tile, uint32_t steal_begin = 0) {
    // Small phases must stay on their home die. Larger ones can steal once
    // the local queue has no unclaimed tiles, including tiles still in flight.
    constexpr uint32_t min_steal_waves = 2;
    #pragma unroll
    for (int attempt = 0; attempt < Domains; ++attempt) {
        if (attempt && left + right < min_steal_waves * clusters) break;
        const uint32_t domain = home ^ attempt;
        // All lanes must agree before electing the lane that claims a ticket.
        if (attempt && steal_begin && ptx::exchange(ptx::ld_volatile(counters + domain), 0) < steal_begin)
            break;
        uint32_t index = 0;
        if (cute::elect_one_sync()) index = ptx::atomic_add(counters + domain, 1u);
        index = ptx::exchange(index, 0);
        if (index < (domain ? right : left)) {
            tile = {domain, index};
            return true;
        }
    }
    return false;
}

template <class Task>
CUTLASS_DEVICE void publish_cluster_tile(Task* dest, const Task& task,
                                        cutlass::arch::ClusterTransactionBarrier& full) {
    const uint32_t lane = ptx::get_lane_idx();
    if (lane < 2) {
        full.arrive_and_expect_tx(sizeof(Task), lane);
        ptx::st_async_cluster(dest, task, lane, full);
    }
    __syncwarp();
}

} // namespace weftmoe::sm100::sched
#endif
