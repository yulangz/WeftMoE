// Adapted from DeepSeek MegaMoE (MIT), see LICENSE-DeepSeek.
#pragma once

#include <cutlass/arch/barrier.h>
#include "fused/common/cute_tie.cuh"
#include "fused/common/math.cuh"
#include "fused/common/types.cuh"
#include "fused/common/exception.cuh"
#include "fused/layout/mega_moe.cuh"
#include "fused/ptx/ld_st.cuh"
#include "fused/scheduler/domain_queue.cuh"

// TODO: add MegaMoE namespace
namespace weftmoe::sm100::sched {

// Get minimal L1 warmup waves to ensure no L1 -> L2 deadlock
// constexpr func, no runtime overhead in kernel
CUTLASS_HOST_DEVICE constexpr
int get_num_l1_warmup_waves(
    const int& num_total_m_blocks,
    const int& num_clusters,
    const int& num_l1_n_clusters,
    const int& num_l2_n_clusters) {
    // The first L2 wave may touch multiple M blocks; all their L1 N tasks must be issued first.
    const int num_first_l2_wave_m_blocks = math::constexpr_ceil_div(num_clusters, num_l2_n_clusters);
    const int num_l1_warmup_clusters_for_first_l2_wave = math::constexpr_ceil_div(
        num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters);

    // When each M block has more L1 tasks than L2 tasks, the interleaved schedule
    // leaves `(num_l1_pair_n_blocks - num_l2_pair_n_blocks)` extra L1 tasks behind
    // per M block. To avoid deadlock, no L2 task for an M block should be scheduled
    // before that block's L1 tasks have been issued. The last M block is the
    // bottleneck: it needs its own `num_l1_pair_n_blocks` L1 tasks, and the preceding
    // `num_total_m_blocks - 1` M blocks accumulate
    // `(num_total_m_blocks - 1) * (num_l1_pair_n_blocks - num_l2_pair_n_blocks)`
    // pending L1 tasks, so we issue them during the warmup phase. Add one extra
    // CTA-pair wave to cover partial-wave rounding.
    const int num_interleave_cluster_diff_per_m_block =
        num_l1_n_clusters > num_l2_n_clusters ? num_l1_n_clusters - num_l2_n_clusters : 0;
    const int num_warmup_waves_for_interleave_schedule = math::constexpr_ceil_div(
        num_l1_n_clusters + (num_total_m_blocks - 1) * num_interleave_cluster_diff_per_m_block,
        num_clusters) + 1;

    // TODO: may delay combine NVLink
    return cute::max(num_l1_warmup_clusters_for_first_l2_wave, num_warmup_waves_for_interleave_schedule);
}

// Both queues have the same ticket stride. A cluster covers 256 columns.
struct ScheduleColumns {
    int first, second, domains;

    CUTLASS_HOST_DEVICE constexpr ScheduleColumns(int a, int b, bool affinity) :
        first(padded(a, a, b, affinity)), second(padded(b, a, b, affinity)),
        domains(first % 512 == 0 && second % 512 == 0 ? 2 : 1) {}

private:
    CUTLASS_HOST_DEVICE static constexpr int padded(int n, int a, int b, bool affinity) {
        const int span = affinity && a > 256 && b > 256 ? 512 : 256;
        return (n + span - 1) / span * span;
    }
};

// Host-side ring capacity helper for the MegaMoE schedule.
CUTLASS_HOST_DEVICE constexpr int get_num_max_live_pool_blocks(
    const int& num_total_m_blocks,
    const int& num_sms,
    const int& hidden,
    const int& intermediate_hidden, bool affinity = false) {
    const ScheduleColumns columns(2 * intermediate_hidden, hidden, affinity);
    const int num_clusters = num_sms / 2;
    const int num_l1_n_clusters = columns.first / 256;
    const int num_l2_n_clusters = columns.second / 256;
    const int num_l1_clusters = num_total_m_blocks * num_l1_n_clusters;
    const int num_l1_waves = math::constexpr_ceil_div(num_l1_clusters, num_clusters);
    const int num_min_l1_warmup_waves = get_num_l1_warmup_waves(
        num_total_m_blocks, num_clusters, num_l1_n_clusters, num_l2_n_clusters);
    const int num_l1_warmup_waves = cute::min(num_min_l1_warmup_waves, num_l1_waves);
    const int num_l1_warmup_clusters = cute::min(num_l1_warmup_waves * num_clusters, num_l1_clusters);
    const int num_live_blocks_after_warmup = math::constexpr_ceil_div(num_l1_warmup_clusters, num_l1_n_clusters);

    // Conservative closed-form bound for the L2/L1 alternating tail. If L1 advances faster in
    // M-block space (B1 < B2), live blocks can grow by about total_m_blocks * (B2 - B1) / B2.
    // Add one global-wave margin to cover partial waves / pipeline lag.
    // This is slightly larger than the tight bound, but cheaper and simpler.
    // TODO: refactor here
    const int frontier_growth = num_l2_n_clusters > num_l1_n_clusters ?
        math::constexpr_ceil_div(
            num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters), num_l2_n_clusters) : 0;
    const int wave_margin = math::constexpr_ceil_div(
        num_clusters, cute::min(num_l1_n_clusters, num_l2_n_clusters));
    return cute::min(num_total_m_blocks, num_live_blocks_after_warmup + frontier_growth + wave_margin);
}

// BOUNDED_INTERLEAVED. Each domain advances one monotonically increasing
// ticket stream. Fill L FC1 blocks, issue FC1(i+L) and FC2(i) together,
// then drain the last L FC2 blocks. At most L+1 M blocks have been
// issued to FC1 and not yet fully issued to FC2 in each stream.
// Claims are not completion events: the ordinary slot credits and panel
// dependencies still protect readers across CTAs and across domains.
struct InterleavedTile {
    bool first;
    uint32_t block, column;
};

template <uint32_t A, uint32_t B>
CUTLASS_HOST_DEVICE constexpr InterleavedTile interleaved_tile(uint32_t ticket, uint32_t blocks, uint32_t lead) {
    if (ticket < lead * A)
        return {true, ticket / A, ticket % A};
    ticket -= lead * A;
    const uint32_t body = (blocks - lead) * (A + B);
    if (ticket >= body)
        return {false, blocks - lead + (ticket - body) / B, (ticket - body) % B};
    const uint32_t i = ticket / (A + B), col = ticket % (A + B);
    return col < A ? InterleavedTile{true, i + lead, col} : InterleavedTile{false, i, col - A};
}

// The last producer precedes the final L+1 blocks of FC2 tickets. The
// interleaved stream is used only when blocks > ring > lead.
template <uint32_t A, uint32_t B>
CUTLASS_HOST_DEVICE constexpr uint32_t interleaved_drain(uint32_t blocks, uint32_t lead) {
    return blocks * A + (blocks - lead - 1) * B;
}

enum class BlockPhase : uint32_t {
    None = 0,
    Linear1 = 1,
    Linear2 = 2,
    Weight2,
    Weight1
};

struct alignas(16) TaskInfo {
    BlockPhase block_phase;
    uint32_t local_expert_idx;
    uint32_t m_block_idx;
    uint32_t n_cluster_idx;
    uint32_t pool_block_idx;
    uint32_t valid_m;
    uint32_t shape_n;
    uint32_t shape_k;

    CUTLASS_HOST_DEVICE
    TaskInfo(): TaskInfo(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0) {}

    CUTLASS_HOST_DEVICE
    TaskInfo(const BlockPhase& block_phase,
             const uint32_t& local_expert_idx,
             const uint32_t& m_block_idx,
             const uint32_t& pair_n_block_idx,
             const uint32_t& pool_block_idx,
             const uint32_t& valid_m,
             const uint32_t& shape_n,
             const uint32_t& shape_k):
        block_phase(block_phase),
        local_expert_idx(local_expert_idx),
        m_block_idx(m_block_idx),
        n_cluster_idx(pair_n_block_idx),
        pool_block_idx(pool_block_idx),
        valid_m(valid_m), shape_n(shape_n), shape_k(shape_k) {}

    CUTLASS_DEVICE
    bool is_wgrad() const {
        return block_phase == BlockPhase::Weight2 || block_phase == BlockPhase::Weight1;
    }

    CUTLASS_DEVICE
    uint32_t is_valid() const {
        return (block_phase != BlockPhase::None);
    }

    CUTLASS_DEVICE
    uint32_t get_umma_aligned_valid_m() const {
        return math::align(valid_m, 16u);
    }

};

struct L2MaskAccess;
#if defined(__CUDACC__) or defined(__CLION_IDE__)
struct L2MaskAccess {
    CUTLASS_DEVICE static void toggle(const uint64_t* ptr, uint64_t bits) { ptx::red_xor_rel(ptr, bits); }
    CUTLASS_DEVICE static uint64_t load(const uint64_t* ptr) { return ptx::ld_acq_gpu(ptr); }
};
#endif

// Each FC1 N tile toggles its bit after publication. Slot retirement protects
// the alternating expected parity from reuse two generations later.
template <uint32_t L1_SHAPE_N, uint32_t BLOCK_N, uint32_t BLOCK_K, class Access = L2MaskAccess>
struct L2KBlockDependency {
    static constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
    static constexpr uint32_t kNumL1BlockNsPerL2KBlock = BLOCK_K / (BLOCK_N / 2);
    static constexpr uint32_t kWords = layout::l2_mask_words(kNumL1BlockNs);
    static_assert(kWords && L1_SHAPE_N % BLOCK_N == 0);
    static_assert(BLOCK_K % (BLOCK_N / 2) == 0 && kNumL1BlockNsPerL2KBlock <= 64);
    static_assert(kNumL1BlockNs % kNumL1BlockNsPerL2KBlock == 0);

    // Counts are in [1, 64]. No shift by the width of the operand.
    CUTLASS_HOST_DEVICE static constexpr uint64_t low_bits(uint32_t count) {
        return ~uint64_t(0) >> (64 - count);
    }
    static constexpr uint64_t kTail = low_bits(1 + (kNumL1BlockNs - 1) % 64);

    // No K group extends past the real N tiles. Unused high bits in the last
    // word remain zero and never participate in a wait, including on odd laps.
    static constexpr uint64_t kFirst = kWords == 1 ? kTail : ~uint64_t(0);
    const uint64_t* mask_ptr;
    uint64_t expected_mask, pending_mask = kFirst;
    uint32_t cached_word = 0;

    CUTLASS_DEVICE L2KBlockDependency(const uint64_t* ptr, uint32_t generation):
        mask_ptr(ptr), expected_mask(generation & 1 ? 0ull : kFirst) {}

    CUTLASS_DEVICE static void clear(uint64_t* ptr) {
        for (uint32_t w = 0; w < kWords; ++w) ptr[w] = 0;
    }

    CUTLASS_DEVICE static void arrive(const uint64_t* ptr, uint32_t n_block_idx) {
        // The scheduler removes padded clusters before issuing a real N tile.
        if constexpr (kWords == 1)
            Access::toggle(ptr, 1ull << n_block_idx);
        else
            Access::toggle(ptr + n_block_idx / 64, 1ull << (n_block_idx % 64));
    }

    // Keep only one pending word in registers. Changing words must force an
    // acquire even on odd generations, where the expected bits are zero.
    CUTLASS_DEVICE void wait_word(uint32_t word, uint64_t bits) {
        if constexpr (kWords > 1) {
            if (word != cached_word) {
                cached_word = word;
                pending_mask = ~uint64_t(0);
            }
        }
        while (pending_mask & bits)
            pending_mask = Access::load(mask_ptr + word) ^ expected_mask;
    }

    CUTLASS_DEVICE void wait(uint32_t k_block_idx) {
        constexpr auto count = kNumL1BlockNsPerL2KBlock;
        const uint32_t first = k_block_idx * count;
        const uint32_t word = kWords == 1 ? 0 : first / 64;
        const uint32_t bit = kWords == 1 ? first : first % 64;
        // BF16 K64 and NVFP4 K128/K256 are aligned groups of 1, 2 or 4 bits.
        if constexpr (64 % count != 0) {
            if (bit + count > 64) {
                wait_word(word, ~uint64_t(0) << bit);
                wait_word(word + 1, low_bits(bit + count - 64));
                return;
            }
        }
        wait_word(word, low_bits(count) << bit);
    }
};

#if defined(__CUDACC__) or defined(__CLION_IDE__)

template <uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
          uint32_t L1_SHAPE_N, uint32_t L1_SHAPE_K,
          uint32_t L2_SHAPE_N, uint32_t L2_SHAPE_K,
          uint32_t kNumExpertsPerRank,
          uint32_t kNumSMs, uint32_t kNumRanks,
          uint32_t kNumRingBlocks, uint32_t kNumLocalityDomains, bool kDecode, bool kStaticRaster, uint32_t kForwardWaveBlocks,
          bool kBounded = false, bool kGuardSteals = false,
          uint32_t kNumExpertsPerLane = math::constexpr_ceil_div(kNumExpertsPerRank, 32u),
          uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N,
          uint32_t kNumL2BlockNs = L2_SHAPE_N / BLOCK_N,
          uint32_t kNumL1Clusters = kNumL1BlockNs / 2,
          uint32_t kNumL2Clusters = kNumL2BlockNs / 2>
struct MegaMoEScheduler {
    using task_info_t = TaskInfo;

    WEFT_STATIC_ASSERT(L1_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    WEFT_STATIC_ASSERT(L2_SHAPE_N % (BLOCK_N * 2) == 0, "Invalid shape");
    WEFT_STATIC_ASSERT(L1_SHAPE_K % BLOCK_K == 0, "Invalid shape");
    WEFT_STATIC_ASSERT(L2_SHAPE_K % BLOCK_K == 0, "Invalid shape");

    // NOTES: N block counts must be even so that 2 adjacent CTAs in a cluster
    // always land on the same m_block_idx with n_block_idx differing by 1
    WEFT_STATIC_ASSERT(kNumSMs % 2 == 0, "Number of SMs must be even for 2-CTA cluster");
    WEFT_STATIC_ASSERT(kNumRingBlocks > 0, "Invalid ring buffer config");

    // Workspace
    const layout::Workspace& workspace;

    // Scheduler configs
    static constexpr uint32_t kNumScheduleStages = 2;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    uint32_t sched_stage_idx = 0;
    uint32_t sched_phase = 0;
    Barrier* task_info_full_barriers = nullptr;
    Barrier* task_info_empty_barriers = nullptr;
    task_info_t* task_infos = nullptr;

    // Pre-cached per-expert token counts.
    // Layout: `stored_num_tokens_per_expert[i]` holds expert (i * 32 + lane_idx)'s count.
    uint32_t stored_num_tokens_per_expert[kNumExpertsPerLane] = {};
    uint32_t num_total_m_blocks = 0;

    // Per-scheduler warmup waves; all CTA-pair schedulers together form one global wave.
    static constexpr uint32_t kNumSchedL1WavesDone = 0xffffffffu;
    uint32_t num_sched_l1_waves = 0;

    WEFT_STATIC_ASSERT(kNumLocalityDomains == 1 or kNumLocalityDomains == kNumDeviceLocalityDomains, "Invalid locality domain count");
    WEFT_STATIC_ASSERT(kNumL1Clusters % kNumLocalityDomains == 0 and kNumL2Clusters % kNumLocalityDomains == 0, "Each domain must take whole clusters");
    uint32_t sm_locality_domain_idx = 0;

    CUTLASS_DEVICE explicit MegaMoEScheduler(const layout::Workspace& workspace):
        workspace(workspace) {}

    CUTLASS_DEVICE MegaMoEScheduler(const layout::Workspace& workspace,
                                    Barrier* task_info_full_barriers,
                                    Barrier* task_info_empty_barriers,
                                    task_info_t* task_infos):
        workspace(workspace),
        task_info_full_barriers(task_info_full_barriers),
        task_info_empty_barriers(task_info_empty_barriers),
        task_infos(task_infos) {}

    CUTLASS_DEVICE void advance_sched_pipeline() {
        WEFT_STATIC_ASSERT(kNumScheduleStages == 2, "Invalid stages");
        sched_stage_idx ^= 1;
        sched_phase ^= sched_stage_idx == 0;
    }

    const uint32_t* decode_counts = nullptr;
    uint32_t raster_idx = 0;
    uint32_t raster_block_end = 0;

    CUTLASS_DEVICE void init_raster() {
        raster_idx = blockIdx.x / 2;
        if constexpr (kNumExpertsPerLane == 1)
            raster_block_end = math::warp_inclusive_sum(
                math::ceil_div(stored_num_tokens_per_expert[0], BLOCK_M), ptx::get_lane_idx());
    }

    CUTLASS_DEVICE task_info_t next_raster_task() {
        constexpr uint32_t columns = kNumL1Clusters + kNumL2Clusters;
        const uint32_t ordinal = raster_idx;
        if (ordinal >= num_total_m_blocks * columns)
            return {};
        raster_idx += kNumSMs / 2;

        // Cluster c owns ordinals c, c + grid_clusters, ... . In each bounded
        // window all FC1 tiles precede FC2. Thus a reused ring slot's previous
        // FC2 consumers also precede the next generation's FC1 writers.
        uint32_t begin = 0, blocks = num_total_m_blocks, offset = ordinal;
        if constexpr (kForwardWaveBlocks) {
            constexpr uint32_t wave = cute::min(kForwardWaveBlocks, kNumRingBlocks);
            begin = ordinal / (wave * columns) * wave;
            blocks = cute::min(wave, num_total_m_blocks - begin);
            offset = ordinal % (wave * columns);
        }
        const uint32_t fc1 = blocks * kNumL1Clusters;
        const bool first = offset < fc1;
        const uint32_t index = first ? offset : offset - fc1;
        const uint32_t block = begin + (first ? index / kNumL1Clusters : index / kNumL2Clusters);
        const uint32_t column = first ? index % kNumL1Clusters : index % kNumL2Clusters;
        const auto phase = first ? BlockPhase::Linear1 : BlockPhase::Linear2;
        const uint32_t n = first ? L1_SHAPE_N : L2_SHAPE_N;
        const uint32_t k = first ? L1_SHAPE_K : L2_SHAPE_K;
        if constexpr (kNumExpertsPerLane == 1) {
            const uint32_t expert = __ffs(__ballot_sync(0xffffffff, raster_block_end > block)) - 1;
            const uint32_t rows = stored_num_tokens_per_expert[0];
            const uint32_t begin = raster_block_end - math::ceil_div(rows, BLOCK_M);
            const uint32_t local = block - ptx::exchange(begin, expert);
            const uint32_t valid = cute::min(BLOCK_M, ptx::exchange(rows, expert) - local * BLOCK_M);
            return task_info_t(phase, expert, local, column, block, valid, n, k);
        } else {
            return create_task(phase, block, column, n, k);
        }
    }

    CUTLASS_DEVICE bool get_next_task(task_info_t& task_info) {
        if constexpr (kStaticRaster) {
            task_info = next_raster_task();
            return task_info.is_valid();
        }
        task_info_full_barriers[sched_stage_idx].wait(sched_phase);
        task_info = task_infos[sched_stage_idx];
        advance_sched_pipeline();
        return task_info.is_valid();
    }

    CUTLASS_DEVICE void release_task_info() const {
        if constexpr (kStaticRaster) return;
        // Complete metadata reads before the scheduler can overwrite this slot.
        ptx::fence_acq_rel_cta();
        task_info_empty_barriers[sched_stage_idx ^ 1].arrive(0u);
    }

    CUTLASS_DEVICE uint32_t get_num_tokens(const uint32_t& expert_idx) const {
        uint32_t valid_value = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            valid_value = (expert_idx == i * 32 + ptx::get_lane_idx()) ?
                stored_num_tokens_per_expert[i] : valid_value;
        }
        return ptx::exchange(valid_value, expert_idx % 32);
    }

    // Get pool block offset for a given expert index from a per-lane token count array.
    CUTLASS_DEVICE uint32_t get_pool_block_offset(const uint32_t& expert_idx) const {
        uint32_t num_blocks = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            if (i * 32 + ptx::get_lane_idx() < expert_idx)
                num_blocks += math::ceil_div(stored_num_tokens_per_expert[i], BLOCK_M);
        }
        return __reduce_add_sync(0xffffffff, num_blocks);
    }

    CUTLASS_DEVICE uint32_t get_num_total_pool_blocks() const {
        return get_pool_block_offset(kNumExpertsPerRank);
    }

    CUTLASS_DEVICE void fetch_expert_recv_count() {
        // NOTES: each lane caches experts at indices (i * 32 + lane_idx)
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            const auto expert_idx = i * 32 + ptx::get_lane_idx();
            uint64_t value = 0;
            if (expert_idx < kNumExpertsPerRank) {
                if constexpr (kDecode) {
                    value = decode_counts[expert_idx];
                } else {
                    do {
                        value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));
                    } while (static_cast<uint32_t>(value >> 32) != kNumSMs * kNumRanks);
                }
            }
            stored_num_tokens_per_expert[i] = static_cast<uint32_t>(value);
        }
        __syncwarp();

        num_total_m_blocks = get_num_total_pool_blocks();
        init_warmup();
    }

    CUTLASS_DEVICE void init_warmup() {
        const uint32_t num_total_l1_tasks = num_total_m_blocks * kNumL1Clusters;
        const uint32_t num_total_l1_waves = math::ceil_div(num_total_l1_tasks, kNumSMs / 2);
        const uint32_t min_l1_warmup_waves = get_num_l1_warmup_waves(
            num_total_m_blocks, kNumSMs / 2, kNumL1Clusters, kNumL2Clusters);
        num_sched_l1_waves = cute::min(min_l1_warmup_waves, num_total_l1_waves);
    }

    CUTLASS_DEVICE task_info_t create_task(const BlockPhase& block_phase,
                                        const uint32_t& m_block_idx,
                                        const uint32_t& n_cluster_idx,
                                        const uint32_t& shape_n,
                                        const uint32_t& shape_k) const {
        const uint32_t lane_idx = ptx::get_lane_idx();

        task_info_t result(block_phase, 0, 0, n_cluster_idx, m_block_idx, 0, shape_n, shape_k);
        uint32_t block_offset = 0;
        #pragma unroll
        for (uint32_t i = 0; i < kNumExpertsPerLane; ++ i) {
            // Reduce whether task fall in the expert
            const uint32_t expert_idx = i * 32 + lane_idx;
            const uint32_t num_tokens = stored_num_tokens_per_expert[i];
            const uint32_t num_m_blocks = math::ceil_div(num_tokens, BLOCK_M);
            const uint32_t inclusive_num_m_blocks = math::warp_inclusive_sum(num_m_blocks, lane_idx);
            const uint32_t lane_pool_block_offset = block_offset + inclusive_num_m_blocks - num_m_blocks;
            const bool is_owner = expert_idx < kNumExpertsPerRank and
                m_block_idx >= lane_pool_block_offset and m_block_idx < lane_pool_block_offset + num_m_blocks;
            const uint32_t owner_mask = __ballot_sync(0xffffffff, is_owner);

            // Exchange the expert info
            if (owner_mask) {
                const uint32_t owner_lane_idx = static_cast<uint32_t>(__ffs(owner_mask) - 1);
                const uint32_t owner_m_block_idx = m_block_idx - lane_pool_block_offset;
                const uint32_t owner_valid_m = cute::min(num_tokens - owner_m_block_idx * BLOCK_M, BLOCK_M);
                result.local_expert_idx = ptx::exchange(expert_idx, owner_lane_idx);
                result.m_block_idx = ptx::exchange(owner_m_block_idx, owner_lane_idx);
                result.valid_m = ptx::exchange(owner_valid_m, owner_lane_idx);
            }
            block_offset += ptx::exchange(inclusive_num_m_blocks, 31);
        }
        return result;
    }

    template <uint32_t kNumClusters>
    CUTLASS_DEVICE bool get_next_task_idx(const uint32_t* counters, uint32_t blocks,
                                          uint32_t& m_block_idx, uint32_t& n_cluster_idx,
                                          uint32_t steal_begin = 0) const {
        constexpr uint32_t width = kNumClusters / kNumLocalityDomains;
        const uint32_t count = blocks * width;
        DomainTicket tile;
        if (!claim_domain_tile<kNumLocalityDomains>(counters, sm_locality_domain_idx, count,
                kNumLocalityDomains == 2 ? count : 0, kNumSMs / 2, tile, steal_begin))
            return false;
        m_block_idx = tile.index / width;
        n_cluster_idx = tile.domain * width + tile.index % width;
        return true;
    }

    CUTLASS_DEVICE task_info_t next_bounded_task(const uint32_t* counters) {
        constexpr uint32_t a = kNumL1Clusters / kNumLocalityDomains, b = kNumL2Clusters / kNumLocalityDomains;
        // Keep several waves of FC1 in flight, but never issue FC1(i+R)
        // before FC2(i) has a lower ticket. Even R=1 is a valid schedule.
        constexpr uint32_t waves = math::constexpr_ceil_div(4u * (kNumSMs / 2), cute::min(kNumL1Clusters, kNumL2Clusters));
        constexpr uint32_t lead = cute::min(kNumRingBlocks / 2, waves);
        // A cluster can have two outstanding tasks. Stealing a remote FC1
        // behind a local FC2 that waits for it creates a cycle. Only steal
        // from the FC2-only suffix, after both domains have claimed all FC1s.
        const uint32_t steal_begin = kGuardSteals ? interleaved_drain<a, b>(num_total_m_blocks, lead) : 0;
        uint32_t ticket, domain;
        if (!get_next_task_idx<kNumLocalityDomains>(counters, num_total_m_blocks * (a + b), ticket, domain, steal_begin))
            return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
        const auto tile = interleaved_tile<a, b>(ticket, num_total_m_blocks, lead);
        if (tile.first)
            return create_task(BlockPhase::Linear1, tile.block, domain * a + tile.column, L1_SHAPE_N, L1_SHAPE_K);
        return create_task(BlockPhase::Linear2, tile.block, domain * b + tile.column, L2_SHAPE_N, L2_SHAPE_K);
    }

    CUTLASS_DEVICE task_info_t get_next_task(const uint32_t* first, const uint32_t* second) {
        if constexpr (kBounded)
            if (num_total_m_blocks > kNumRingBlocks)
                return next_bounded_task(first);
        uint32_t m_block_idx, n_cluster_idx;
        while (true) {
            if (num_sched_l1_waves != kNumSchedL1WavesDone and num_sched_l1_waves) {
                // One local L1 task per scheduler; globally this is one CTA-pair wave.
                -- num_sched_l1_waves;

                // No more L1 tasks
                if (not get_next_task_idx<kNumL1Clusters>(first, num_total_m_blocks, m_block_idx, n_cluster_idx)) {
                    num_sched_l1_waves = kNumSchedL1WavesDone;
                    continue;
                }

                // Create task
                return create_task(BlockPhase::Linear1, m_block_idx, n_cluster_idx, L1_SHAPE_N, L1_SHAPE_K);
            } else {
                if (not get_next_task_idx<kNumL2Clusters>(second, num_total_m_blocks, m_block_idx, n_cluster_idx))
                    break;

                // The next task should be L1
                if (num_sched_l1_waves != kNumSchedL1WavesDone)
                    num_sched_l1_waves = 1;

                // Create task
                auto task_info = create_task(BlockPhase::Linear2, m_block_idx, n_cluster_idx, L2_SHAPE_N, L2_SHAPE_K);

                // Wait until all required L1 tasks are fetched from all scheduling queues
                const auto num_required_l1_tasks = (task_info.pool_block_idx + 1) * (kNumL1Clusters / kNumLocalityDomains);
                #pragma unroll
                for (uint32_t i = 0; i < kNumLocalityDomains; ++ i)
                    while (ptx::ld_volatile(first + i) < num_required_l1_tasks) {}
                return task_info;
            }
        }
        return task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0);
    }

    CUTLASS_DEVICE void publish_task(const task_info_t& task_info) {
        publish_cluster_tile(task_infos + sched_stage_idx, task_info, task_info_full_barriers[sched_stage_idx]);
        advance_sched_pipeline();
    }

    // One deterministic stripe per two-CTA cluster. The out-of-range local
    // expert id never enters the routed queues, ring credits or token directory.
    template <BlockPhase Phase, uint32_t Width, uint32_t Depth>
    CUTLASS_DEVICE void shared_tiles(uint32_t rows) {
        static_assert(Width % (2 * BLOCK_N) == 0);
        constexpr uint32_t cols = Width / (2 * BLOCK_N);
        const uint32_t count = math::ceil_div(rows, BLOCK_M) * cols;
        for (uint32_t t = blockIdx.x / 2; t < count; t += kNumSMs / 2) {
            const uint32_t m = t / cols;
            if constexpr (Phase == BlockPhase::Linear1)
                task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            publish_task(task_info_t(Phase, kNumExpertsPerRank, m, t % cols, m,
                                     cute::min(BLOCK_M, rows - m * BLOCK_M), Width, Depth));
            if constexpr (Phase == BlockPhase::Linear2)
                task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
        }
    }

    template <uint32_t FirstN = L1_SHAPE_N, uint32_t SecondN = L2_SHAPE_N, bool Shared = false,
              uint32_t SharedJ = L2_SHAPE_K, class Tail = decltype(nullptr)>
    CUTLASS_DEVICE void mainloop(const uint8_t* sm_locality_domains, const int* row_ends = nullptr,
                                 const uint32_t* counters = nullptr, Tail tail = nullptr, uint32_t rows = 0) {
        if constexpr (Shared)
            shared_tiles<BlockPhase::Linear1, 2 * SharedJ, L1_SHAPE_K>(rows);
        if constexpr (kNumLocalityDomains == 2) {
            const auto sm = ptx::get_sm_idx();
            sm_locality_domain_idx = sm_locality_domains ? sm_locality_domains[sm] : (sm / 2) % 2;
        }

        constexpr bool backward = !std::is_same_v<Tail, decltype(nullptr)>;
        if constexpr (backward) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumExpertsPerLane; ++i) {
                const auto e = i * 32 + ptx::get_lane_idx();
                if (e < kNumExpertsPerRank)
                    stored_num_tokens_per_expert[i] = row_ends[e] - (e ? row_ends[e - 1] : 0);
            }
            num_total_m_blocks = get_num_total_pool_blocks();
            init_warmup();
        } else {
            fetch_expert_recv_count();
        }

        if constexpr (kForwardWaveBlocks) init_raster();

        // Generate routed tasks. Keep the original wait -> claim -> publish ordering:
        // `get_next_task()` advances global task counters and must not run before the
        // schedule slot is released by consumers.
        task_info_t task_info;
        do {
            task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            if constexpr (kForwardWaveBlocks)
                task_info = next_raster_task();
            else {
                // Equal queue strides keep the FC2->FC1 reservation dependency
                // unchanged. Discard a padding ticket before publishing to either CTA.
                do {
                    if constexpr (backward) task_info = get_next_task(counters, counters + 2);
                    else task_info = get_next_task(workspace.get_l1_task_count_ptr(), workspace.get_l2_task_count_ptr());
                    if constexpr (math::constexpr_ceil_div(FirstN, 2 * BLOCK_N) == kNumL1Clusters &&
                                  math::constexpr_ceil_div(SecondN, 2 * BLOCK_N) == kNumL2Clusters)
                        break;
                } while (task_info.is_valid() && task_info.n_cluster_idx * (2 * BLOCK_N) >=
                         (task_info.block_phase == BlockPhase::Linear1 ? FirstN : SecondN));
            }
            if (task_info.is_valid()) {
                if constexpr (FirstN != L1_SHAPE_N || SecondN != L2_SHAPE_N)
                    task_info.shape_n = task_info.block_phase == BlockPhase::Linear1 ? FirstN : SecondN;
                publish_task(task_info);
            }
        } while (task_info.is_valid());

        if constexpr (backward) {
            // A small two-domain grid can exhaust its home queue before the other
            // domain. Wait for reservations only; its epilogues can remain in flight.
            for (int d = 0; d < kNumLocalityDomains; ++d) {
                while (ptx::ld_volatile(counters + d) < num_total_m_blocks * (kNumL1Clusters / kNumLocalityDomains) ||
                       ptx::ld_volatile(counters + 2 + d) < num_total_m_blocks * (kNumL2Clusters / kNumLocalityDomains)) {}
            }
            while ((task_info = tail()).is_valid()) {
                publish_task(task_info);
                task_info_empty_barriers[sched_stage_idx].wait(sched_phase ^ 1);
            }
        }
        // The final unsuccessful claim already owns an empty slot.
        if constexpr (Shared)
            shared_tiles<BlockPhase::Linear2, SecondN, SharedJ>(rows);
        publish_task(task_info_t(BlockPhase::None, 0, 0, 0, 0, 0, 0, 0));
    }
};

#endif

} // namespace weftmoe::sm100::sched
