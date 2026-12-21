// Adapted from DeepSeek MegaMoE (MIT), see LICENSE-DeepSeek.
#pragma once

#include <cuda_fp4.h>

#include <cstdint>
#include <cutlass/arch/barrier.h>
#include <cutlass/arch/reg_reconfig.h>

#include "swiglu.cuh"
#include "fused/common/math.cuh"
#include "fused/common/tma_copy.cuh"
#include "fused/common/utils.cuh"
#include "fused/comm/barrier.cuh"
#include "fused/layout/sym_buffer.cuh"
#include "fused/layout/shared_expert.h"
#include "fused/layout/mega_moe.cuh"
#include "fused/mma/expert_gemm.cuh"
#include "fused/scheduler/mega_moe.cuh"
#include "fused/scheduler/decode.cuh"
#include "fused/ptx/tcgen05.cuh"
#include "fused/ptx/tma.cuh"
#include "fused/ptx/utils.cuh"

namespace weftmoe::sm100 {

template <
    uint32_t kNumMaxTokensPerRank,
    uint32_t kHidden, uint32_t kIntermediateHidden,
    uint32_t kNumExperts,
    uint32_t kNumTopk,
    uint32_t BLOCK_M, uint32_t BLOCK_N, uint32_t BLOCK_K,
    uint32_t STORE_BLOCK_M_L1, uint32_t STORE_BLOCK_M_L2,
    uint32_t SF_BLOCK_M, uint32_t SF_BLOCK_N,
    uint32_t kNumRingTokens,
    uint32_t kNumSFRingTokens,
    uint32_t kNumStages,
    uint32_t kNumBytesPerPull,
    uint32_t kNumDispatchThreads, uint32_t kNumNonEpilogueThreads,
    uint32_t kNumEpilogueThreads,
    uint32_t kNumSMs, uint32_t kNumRanks,
    float kActivationClamp,
    bool kFastMath,
    bool kSave, bool kExactHiddenScale,
    uint32_t kDecodeCapacity = 0, bool kSingleDispatchCTA = false, bool kStaticRaster = false, uint32_t kForwardWaveBlocks = 0, bool kDieAffinity = false,
    uint32_t kCombineGroups = 0, bool kBounded = false, uint32_t kActiveRingTokens = kNumRingTokens,
    uint32_t kSharedMode = 0,  // BF16 shared expert, matching routed_bf16 modes
    uint32_t L1_SHAPE_N = kIntermediateHidden * 2,
    uint32_t L1_SHAPE_K = kHidden,
    uint32_t L2_SHAPE_N = kHidden,
    uint32_t L2_SHAPE_K = kIntermediateHidden,
    uint32_t kNumDispatchWarps = kNumDispatchThreads / 32,
    uint32_t kNumMMANonEpilogueWarps = kNumNonEpilogueThreads / 32,
    uint32_t kNumEpilogueWarps = kNumEpilogueThreads / 32,
    uint32_t kNumEpilogueWarpgroups = kNumEpilogueWarps / 4,
    uint32_t kNumThreads = kNumDispatchThreads + kNumNonEpilogueThreads + kNumEpilogueThreads,
    uint32_t kNumExpertsPerRank = kNumExperts / kNumRanks,
    uint32_t kNumRingBlocks = kActiveRingTokens / BLOCK_M,
    typename task_info_t = sched::TaskInfo
>
CUTLASS_GLOBAL __launch_bounds__(kNumThreads, 1) void
routed_nvfp4(void* y,

                            const uint32_t num_tokens,
                            const __grid_constant__ layout::SymBuffer<kNumRanks> sym_buffer,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_weights_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l1_output,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_acts_sf,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights,
                            const __grid_constant__ cute::TmaDescriptor tensor_map_l2_weights_sf,

                            const __grid_constant__ cute::TmaDescriptor high_w1,
                            const __grid_constant__ cute::TmaDescriptor high_w2,
                            const uint8_t* sm_locality_domains, float fc1_scale, float hidden_scale, float hidden_inv_scale, float fc2_scale,
                            const __grid_constant__ layout::BF16Checkpoint checkpoint,
                            const __grid_constant__ std::conditional_t<kSharedMode != 0,
                                layout::SharedExpert<cute::TmaDescriptor>, uint32_t> local) {
#if (defined(__CUDA_ARCH__) and (__CUDA_ARCH__ >= 1000)) or defined(__CLION_IDE__)
    using weight_dtype_t = cutlass::detail::float_e2m1_unpacksmem_t;
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;

    static_assert(BLOCK_N == 128);
    constexpr bool kShared = kSharedMode != 0, kTrace = kSharedMode == 2 || kSharedMode == 6;
    static_assert(!kShared || (!kDecodeCapacity && !kStaticRaster && !kCombineGroups && kHidden % 256 == 0));
    auto is_shared = [](const task_info_t& task) {
        return kShared && task.local_expert_idx == kNumExpertsPerRank;
    };
    auto stamp = [&](uint32_t index) {
        if constexpr (kTrace) {
            uint64_t t;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
            local.trace[index] = t;
        }
    };
    static_assert(!kShared || (BLOCK_K == 256 && kIntermediateHidden % 256 == 0));
    constexpr sched::ScheduleColumns columns(L1_SHAPE_N, L2_SHAPE_N, kDieAffinity);

    // Template checks
    WEFT_STATIC_ASSERT(kNumDispatchThreads % 128 == 0, "Invalid number of dispatch threads");
    WEFT_STATIC_ASSERT(kNumNonEpilogueThreads == 128, "Invalid number of MMA non-epilogue threads");
    WEFT_STATIC_ASSERT(kNumEpilogueThreads % 128 == 0, "Invalid number of MMA epilogue and combine threads");
    WEFT_STATIC_ASSERT(kNumExperts % kNumRanks == 0, "Invalid number of experts or ranks");

    // Thread indices
    const bool is_leader_cta = cute::block_rank_in_cluster() == 0;
    const uint32_t sm_idx = blockIdx.x;
    const uint32_t thread_idx = threadIdx.x;
    const uint32_t warp_idx = cutlass::canonical_warp_idx_sync();
    const uint32_t lane_idx = ptx::get_lane_idx();

    // Prefetch TMA descriptors at the very beginning
    if (warp_idx == 0) {
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l1_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l1_weights_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l1_output);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts);
        cute::prefetch_tma_descriptor(&tensor_map_l2_acts_sf);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights);
        cute::prefetch_tma_descriptor(&tensor_map_l2_weights_sf);
        if constexpr (kShared) {
            cute::prefetch_tma_descriptor(&local.x);
            cute::prefetch_tma_descriptor(&local.w1);
            cute::prefetch_tma_descriptor(&local.mid_store);
            cute::prefetch_tma_descriptor(&local.mid_load);
            cute::prefetch_tma_descriptor(&local.w2);
        }
    }

    // Workspaces and Buffer
    const auto buffer = layout::MegaMoEBuffer(
        sym_buffer.get_base_ptr(),
        kHidden, kIntermediateHidden,
        kNumRanks, kNumExperts,
        kNumMaxTokensPerRank, kNumTopk,
        kNumRingTokens, kNumSFRingTokens,
        /*nvfp4=*/ true
    );
    const auto workspace = buffer.workspace;

    static_assert(kActiveRingTokens <= kNumRingTokens && kActiveRingTokens % BLOCK_M == 0);
    using Pool = layout::RowPool<(kDecodeCapacity != 0), BLOCK_M, kActiveRingTokens>;
    using L2KBlockDependency = sched::L2KBlockDependency<L1_SHAPE_N, BLOCK_N, BLOCK_K>;

    // SF and its buffer configs
    constexpr uint32_t kGranK = 16;
    constexpr uint32_t kPack = 2;
    constexpr uint32_t kSFGroupK = 4 * kGranK;
    constexpr uint32_t kNumUTCCPAlignedElems = 128;
    WEFT_STATIC_ASSERT(SF_BLOCK_M == math::constexpr_align(BLOCK_M, kNumUTCCPAlignedElems), "Invalid SF_BLOCK_M");
    WEFT_STATIC_ASSERT(SF_BLOCK_N == BLOCK_N, "No padding is needed for SFB");

    // UTCCP 4x32 transpose index mapping within each 128-element group
    const auto transform_sf_token_idx = [](const uint32_t& token_idx_in_expert) {
        const uint32_t idx = token_idx_in_expert % BLOCK_M;
        return token_idx_in_expert / BLOCK_M * SF_BLOCK_M +
               (idx & ~127u) + (idx & 31u) * 4 + ((idx >> 5) & 3u);
    };

    // Data types
    // Activation storage is byte-addressed; each byte holds two E2M1 values.
    using a_dtype_t = cutlass::float_e4m3_t;

    // MMA configs
    // NOTES: always swap A/B, 2-CTA MMA, and matrices are K-major
    constexpr uint32_t LAYOUT_AD_M = 128;
    constexpr uint32_t UMMA_N = BLOCK_M;  // Swap AB
    constexpr uint32_t LOAD_BLOCK_M = BLOCK_M / 2;  // Multicast on A
    constexpr uint32_t LOAD_BLOCK_N = BLOCK_N;
    WEFT_STATIC_ASSERT(BLOCK_M % 16 == 0, "Invalid block M");
    WEFT_STATIC_ASSERT(BLOCK_N == LAYOUT_AD_M, "Invalid block N");

    // Swizzle configs
    constexpr uint32_t kSwizzleAMode = BLOCK_K / kPack;
    constexpr uint32_t kSwizzleBMode = BLOCK_K / kPack;
    constexpr uint32_t kSwizzleCDMode = 128;
    WEFT_STATIC_ASSERT(BLOCK_N % kSwizzleCDMode == 0, "Invalid block N");

    // Epilogue configs
    constexpr uint32_t kNumEpilogueStages = 2;
    constexpr uint32_t kNumTMAStoreStages = 2;
    // Prefetch so the TMEM stage is released earlier, keeping the epilogue off the critical path
    constexpr uint32_t kNumEpiPrefetchStages = BLOCK_M == 240 ? 1 : 0;
    constexpr uint32_t ATOM_M = 8;

    // Shared memory
    constexpr uint32_t kSharedMemoryAlignment = 1024;
    extern __shared__ __align__(kSharedMemoryAlignment) uint8_t smem_buffer[];

    // Scheduler configs
    constexpr uint32_t kNumScheduleStages = 2;
    constexpr uint32_t kNumScheduleConsumerThreads = 2 * kNumEpilogueThreads;

    // Shared memory sizes
    // NOTES: FP8 CD output for L1 (2 TMA stages, BLOCK_N/2 post-SwiGLU), BF16 output for L2 (no TMA, a single stage)
    constexpr uint32_t L1_OUT_BLOCK_N = BLOCK_N / 2;
    constexpr uint32_t AMAX_REDUCTION_WARP_BUFFER_SIZE = STORE_BLOCK_M_L1 / 2; // float2

    constexpr uint32_t kATileBytes = LOAD_BLOCK_M * BLOCK_K / kPack * sizeof(a_dtype_t);
    struct SharedStorage {
        alignas(kSharedMemoryAlignment) uint32_t expert_token_count[kNumExperts];
        alignas(kSharedMemoryAlignment) uint8_t dispatch_send_buffer[kNumDispatchWarps][kNumBytesPerPull];
        union {
            alignas(kSharedMemoryAlignment) cutlass::float_e4m3_t l1[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M_L1 * L1_OUT_BLOCK_N];
            alignas(kSharedMemoryAlignment) nv_bfloat16 l2[kNumEpilogueWarpgroups][STORE_BLOCK_M_L2 * BLOCK_N];
            // Two BF16 half-width store stages fit exactly in the FC2 scratch.
            alignas(kSharedMemoryAlignment) nv_bfloat16 mid[kNumEpilogueWarpgroups][kNumTMAStoreStages][STORE_BLOCK_M_L2 * L1_OUT_BLOCK_N];
        } smem_d;
        alignas(kSharedMemoryAlignment) a_dtype_t smem_a[kNumStages][math::constexpr_align<uint32_t>(kATileBytes, kSharedMemoryAlignment) / sizeof(a_dtype_t)];
        alignas(kSharedMemoryAlignment) weight_dtype_t smem_b[kNumStages][LOAD_BLOCK_N * BLOCK_K / kPack];
        uint32_t smem_sfa[kNumStages][SF_BLOCK_M * (BLOCK_K / kSFGroupK)];
        uint32_t smem_sfb[kNumStages][SF_BLOCK_N * (BLOCK_K / kSFGroupK)];
        float2 amax_reduction[kNumEpilogueWarps][AMAX_REDUCTION_WARP_BUFFER_SIZE];
        task_info_t task_infos[kNumScheduleStages];
        Barrier dispatch_barriers[kNumDispatchWarps];
        Barrier full_barriers[kNumStages];
        Barrier empty_barriers[kNumStages];
        Barrier tmem_full_barriers[kNumEpilogueStages];
        Barrier tmem_empty_barriers[kNumEpilogueStages];
        Barrier combine_barriers[kNumEpilogueWarps * 2];
        Barrier task_info_full_barriers[kNumScheduleStages];
        Barrier task_info_empty_barriers[kNumScheduleStages];
        uint32_t tmem_ptr_in_smem;
    };
    constexpr uint32_t kNumReusableSmemBytes = offsetof(SharedStorage, dispatch_barriers);
    SharedStorage &shared_storage = *reinterpret_cast<SharedStorage*>(smem_buffer);

    // Send buffers
    constexpr auto pull_layout = layout::Data(kNumBytesPerPull);
    const auto smem_send_buffers = layout::Buffer(
        pull_layout, kNumDispatchWarps, 1,
        static_cast<void*>(shared_storage.dispatch_send_buffer));

    // Tensor memory size
    constexpr uint32_t kNumTmemCols = ExpertTile<true, BLOCK_M, BLOCK_K>::tmem_cols;
    WEFT_STATIC_ASSERT(32 <= kNumTmemCols and kNumTmemCols <= 512, "Invalid tensor memory columns");

    // A cluster sync is essential for 2CTA tensor memory allocation
    comm::cluster_sync_with_relaxed_arrive();

    // Initialization
    if (warp_idx == 0) {
        // Clean shared memory
        if (cute::elect_one_sync()) {
            // The bytes must be 8 bytes aligned
            ptx::st_shared_bulk(
                shared_storage.expert_token_count,
                math::constexpr_align<uint32_t>(kNumExperts * sizeof(uint32_t), kSharedMemoryAlignment)
            );
        }
    } else if (warp_idx == 1) {
        // Init m-barriers for dispatch
        #pragma unroll
        for (uint32_t i = lane_idx; i < kNumDispatchWarps; i += 32)
            shared_storage.dispatch_barriers[i].init(1);
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 2) {
        // Init GEMM barriers
        if (cute::elect_one_sync()) {
            #pragma unroll
            for (uint32_t i = 0; i < kNumStages; ++ i) {
                // Arrive at 2 CTAs, A + B
                shared_storage.full_barriers[i].init(2 * 2);
                shared_storage.empty_barriers[i].init(1);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueStages; ++ i) {
                // Arrive at all CTAs
                shared_storage.tmem_full_barriers[i].init(1);
                // Arrive only at the leader CTA
                shared_storage.tmem_empty_barriers[i].init(2 * kNumEpilogueThreads);
            }
            #pragma unroll
            for (uint32_t i = 0; i < kNumEpilogueWarps * 2; ++ i)
                shared_storage.combine_barriers[i].init(1);
            #pragma unroll
            for (uint32_t i = 0; i < kNumScheduleStages; ++ i) {
                shared_storage.task_info_full_barriers[i].init(1);
                shared_storage.task_info_empty_barriers[i].init(kNumScheduleConsumerThreads);
            }
        }
        cutlass::arch::fence_barrier_init();
    } else if (warp_idx == 3) {
        // Allocate tensor memory
        Allocator().allocate(kNumTmemCols, &shared_storage.tmem_ptr_in_smem);
    }
    cute::cluster_sync();

    // Wait for primary kernel completion
    cudaGridDependencySynchronize();

    // Task scheduler
    static_assert(!kDecodeCapacity || kNumRingBlocks >= layout::worst_case_blocks(
        int64_t(kDecodeCapacity) * kNumRanks * kNumTopk, kNumExpertsPerRank, BLOCK_M));
    auto scheduler = sched::MegaMoEScheduler<
        BLOCK_M, BLOCK_N, BLOCK_K,
        columns.first, L1_SHAPE_K,
        columns.second, L2_SHAPE_K,
        kNumExpertsPerRank,
        kNumSMs, kNumRanks,
        kNumRingBlocks, kBounded && !kDieAffinity ? 1 : columns.domains, (kDecodeCapacity != 0),
        kStaticRaster, kForwardWaveBlocks, kBounded>(
            workspace,
            shared_storage.task_info_full_barriers,
            shared_storage.task_info_empty_barriers,
            shared_storage.task_infos
    );

    // MMA pipeline and TMA phases
    uint32_t stage_idx = 0, phase = 0;
    auto advance_pipeline = [&](uint32_t& k_block_idx) {
        ++ k_block_idx;

        // Flip phases only if reach the next first stage
        stage_idx = stage_idx == kNumStages - 1 ? 0 : stage_idx + 1;
        phase ^= stage_idx == 0;
    };

    // Intra-SM Barrier indices
    constexpr uint32_t kDispatchBarrierIdx = 0;
    constexpr uint32_t kDispatchWithEpilogueBarrierIdx = 1;
    constexpr uint32_t kEpilogueFullBarrierIdx = 2;
    constexpr uint32_t kEpilogueWGBarrierStartIdx = 3;

    // NVLink barrier tags
    constexpr uint32_t kBeforeDispatchPullBarrierTag = 1;
    constexpr uint32_t kAfterWorkspaceCleanBarrierTag = 2;

    // Adjust registers
    // NOTES: more experts per rank will cost more schedulers' registers
    constexpr bool kUseMoreEpilogueRegisters = kNumExpertsPerRank <= 64;
    constexpr uint32_t kNumDispatchRegisters = kUseMoreEpilogueRegisters ? (kShared ? 64 : 48) : 96;
    constexpr uint32_t kNumNonEpilogueRegisters = kUseMoreEpilogueRegisters ? 40 : 72;
    constexpr uint32_t kNumEpilogueRegisters = kUseMoreEpilogueRegisters ? (kShared ? 200 : 208) : 168;
    WEFT_STATIC_ASSERT(kNumDispatchRegisters * kNumDispatchThreads +
                     kNumNonEpilogueRegisters * kNumNonEpilogueThreads +
                     kNumEpilogueRegisters * kNumEpilogueThreads <= 64512,
                     "Too many registers");

    // Grid sync index assignments (dispatch and epilogue use separate counters to avoid conflicts)
    constexpr uint32_t kDispatchGridSyncIndex = 0;
    constexpr uint32_t kEpilogueGridSyncIndex = 1;

    // A captured CUDA Graph reuses its grid ID. Read the workspace generation
    // before the CTA joins dispatch; all CTAs pass this point before FC2 retires.
    const uint32_t epoch = ptx::ld_acq(workspace.get_launch_epoch_ptr()) + 1u;
    if constexpr (kDecodeCapacity) {
        if (warp_idx < kNumDispatchWarps)
            decode::dispatch<kSingleDispatchCTA, kNumExperts, kNumTopk, kNumRanks, kNumSMs,
                         kNumDispatchThreads, kDispatchBarrierIdx, kDispatchGridSyncIndex>(
                workspace, buffer.input_topk_idx_buffer.get_base_ptr<int64_t>(), sym_buffer, num_tokens,
                shared_storage.expert_token_count, epoch);
        // Compute warps can already be waiting here while dispatch uses barrier 0.
        __barrier_sync(15);
        scheduler.decode_counts = shared_storage.expert_token_count;
        if constexpr (kStaticRaster) {
            scheduler.fetch_expert_recv_count();
            scheduler.init_raster();
        }
    }

    // The initial dispatch barrier has a different participant count.
    // Use a separate named barrier to allow early-arriving token loaders.
    auto join_tail = [&] {
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads + (kShared ? 32 : 0),
                            kShared ? 5 : kDispatchWithEpilogueBarrierIdx);
    };
    auto finish_routed = [&](uint32_t epilogue_thread_idx) {
        // All local L2 writes are done after this grid sync
        comm::grid_sync<kNumSMs, kEpilogueGridSyncIndex>(
            workspace, sm_idx, epilogue_thread_idx,
            [&]() { ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx); }
        );

        // All CTAs consumed their inputs and computed FC2. The next local
        // launch reads the incremented counter after this kernel completes.
        if (sm_idx == 0 && epilogue_thread_idx == 0)
            *workspace.get_launch_epoch_ptr() = epoch;
        if (sm_idx == 0 and epilogue_thread_idx < kNumRanks)
            ptx::st_rel_sys(sym_buffer.map(workspace.get_combine_ready_grid_idx_ptr(sym_buffer.rank_idx), epilogue_thread_idx), epoch);

        // The shared FC2 input loader joins this rendezvous too. At this
        // point every shared FC1 TMA store is complete across the grid.
        join_tail();
    };

    // Let the four dispatch warps make progress during shared FC2, then
    // bring back all eight epilogue warps with their two-stage TMA reduction.
    // Give the register path whole CTA waves to keep the split balanced.
    const uint32_t early_rows = kShared ? cute::min(num_tokens,
        math::ceil_div(num_tokens, 4 * kNumSMs) * kNumSMs) : 0;
    auto trace_reduction = [&](uint32_t token, bool done) {
        if constexpr (kTrace) {
            constexpr uint32_t cols = (L1_SHAPE_N + L2_SHAPE_N) / 256;
            if (!lane_idx)
                stamp(8 * kNumSMs + 2 * (math::ceil_div(num_tokens, BLOCK_M) * cols + token) + done);
        }
    };

    // Different warp roles
    if (warp_idx < kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();

        // Dispatch warps
        if constexpr (kTrace)
            if (!thread_idx) stamp(8 * sm_idx);
        if constexpr (!kDecodeCapacity) {
            comm::dispatch_training<kNumExperts, kNumTopk, kNumRanks, kNumSMs, kNumDispatchThreads,
                              kDispatchBarrierIdx, kDispatchGridSyncIndex, kSave>(
                buffer, sym_buffer, num_tokens, shared_storage.expert_token_count, checkpoint);
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                                 kDispatchGridSyncIndex, kBeforeDispatchPullBarrierTag>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); }, false, true);
        }

        // In shared mode cache counts before joining the epilogue. Its grid rendezvous
        // then protects every reader from cleanup, even on zero-recv ranks.
        if constexpr (kShared)
            scheduler.fetch_expert_recv_count();
        if constexpr (kTrace)
            if (!thread_idx) stamp(8 * sm_idx + 1);
        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Pull token data and SF from remote ranks into local L1 buffer
        uint32_t pull_mbarrier_phase = 0;
        const auto pull_buffer = smem_send_buffers.get_rank_buffer(warp_idx).get_data_buffer(0);
        const auto pull_mbarrier = &shared_storage.dispatch_barriers[warp_idx];

        comm::PullCursor<kNumRanks> cursor;
        if constexpr (!kShared)
            scheduler.fetch_expert_recv_count();

        constexpr uint32_t kNumGlobalWarps = kNumSMs * kNumDispatchWarps;
        for (uint32_t token_idx = sm_idx * kNumDispatchWarps + warp_idx; ; token_idx += kNumGlobalWarps) {
            if constexpr (kDecodeCapacity && kNumExpertsPerRank <= 32 && kNumRanks <= 32) {
                if (!decode::locate(scheduler, token_idx, cursor)) break;
            } else {
                if (!cursor.template locate_round_robin<BLOCK_M, kNumExpertsPerRank>(scheduler, token_idx)) break;
            }
            // Read source token-topk index (written by remote dispatch via NVLink)
            const uint32_t src_token_topk_idx = *workspace.get_src_token_topk_idx_ptr(
                cursor.current_expert_idx, cursor.current_rank_in_expert_idx, cursor.token_idx_in_rank);
            const uint32_t src_token_idx = src_token_topk_idx / kNumTopk;
            const uint32_t src_topk_idx = src_token_topk_idx % kNumTopk;

            // Hidden bytes are divided into chunks
            constexpr uint32_t kNumChunks = kHidden / kPack / kNumBytesPerPull;
            WEFT_STATIC_ASSERT(kNumChunks * kNumBytesPerPull == kHidden / kPack, "kNumBytesPerPull must divide hidden");

            // TMA load token from remote rank and store into local
            const uint32_t pool_token_idx = cursor.expert_pool_block_offset * BLOCK_M + cursor.token_idx_in_expert;
            const uint32_t pool_block_idx = pool_token_idx / BLOCK_M;

            // Wait for ring buffer slot to be available (previous consumer must have finished all N blocks)
            constexpr uint32_t kNumL1BlockNs = L1_SHAPE_N / BLOCK_N;
            const auto l1_empty_count_target = Pool::generation(pool_block_idx) * kNumL1BlockNs;
            if (!kDecodeCapacity && l1_empty_count_target > 0) {
                const auto empty_ptr = workspace.get_l1_empty_count_ptr(Pool::block(pool_block_idx));
                while (ptx::ld_acq(empty_ptr) < l1_empty_count_target);
            }

            const auto src_base_ptr = sym_buffer.map(
                buffer.input_token_buffer.get_data_buffer(src_token_idx).get_base_ptr(), cursor.current_rank_in_expert_idx);
            const auto checkpoint_row = kSave ? checkpoint.expert_starts[cursor.current_expert_idx] + cursor.token_idx_in_expert : 0;
            auto *dst_base_ptr = kSave ? reinterpret_cast<uint8_t *>(checkpoint.x) + size_t(checkpoint_row) * (kHidden / 2)
                                       : reinterpret_cast<uint8_t *>(buffer.l1_token_buffer.get_data_buffer(Pool::row(pool_token_idx)).get_base_ptr());
            const auto issue_and_wait_pull_store = [&](const uint32_t& i) {
                const auto dst = math::advance_ptr(dst_base_ptr, i * kNumBytesPerPull);
                auto scratch = pull_buffer.get_base_ptr();
                ptx::mbarrier_wait_and_flip_phase(pull_mbarrier, pull_mbarrier_phase);
                ptx::tma_store_1d(dst, scratch, kNumBytesPerPull);
                cute::tma_store_arrive();
                ptx::tma_store_wait<0>();
            };
            if (cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumChunks; ++i) {
                    comm::begin_pull<kNumBytesPerPull>(pull_buffer.get_base_ptr(),
                        math::advance_ptr(src_base_ptr, i * kNumBytesPerPull), pull_mbarrier);
                    if (i + 1 < kNumChunks)
                        issue_and_wait_pull_store(i);
                }
            }
            __syncwarp();

            if constexpr (kTrace)
                if (!thread_idx && token_idx == sm_idx * kNumDispatchWarps) stamp(8 * sm_idx + 2);
            // Load the weight first, so that its remote latency overlaps with the SF copy below
            const auto weight = *sym_buffer.map(
                buffer.input_topk_weights_buffer.get_base_ptr<float>() + src_token_topk_idx,
                cursor.current_rank_in_expert_idx);

            // Load and store SF (overlaps with last chunk's TMA load from remote)
            constexpr uint32_t kNumSFUint32 = kHidden / kSFGroupK;
            WEFT_STATIC_ASSERT(kNumSFUint32 > 0 and kHidden % 128 == 0, "Invalid SF");
            const auto remote_sf_ptr = sym_buffer.map(
                buffer.input_sf_buffer.get_data_buffer(src_token_idx).get_base_ptr<uint32_t>(),
                cursor.current_rank_in_expert_idx);
            const auto local_sf_ptr = buffer.l1_sf_buffer.get_base_ptr<uint32_t>();
            const uint32_t ring_block_idx = Pool::block(pool_block_idx);
            const uint32_t token_idx_in_block = cursor.token_idx_in_expert % BLOCK_M;
            const auto sf_ring_token_idx = ring_block_idx * SF_BLOCK_M +
                transform_sf_token_idx(token_idx_in_block);
            #pragma unroll
            for (uint32_t i = 0; i < math::constexpr_ceil_div(kNumSFUint32, 32u); ++ i) {
                const uint32_t j = i * 32 + lane_idx;
                if (j < kNumSFUint32) {
                    const uint32_t sf = remote_sf_ptr[j];
                    local_sf_ptr[j * kNumSFRingTokens + sf_ring_token_idx] = sf;
                    if constexpr (kSave)
                        reinterpret_cast<uint32_t *>(checkpoint.x_sf)[size_t(checkpoint_row) * kNumSFUint32 + j] = sf;
                }
            }
            __syncwarp();

            // Store weights and metadata
            if (cute::elect_one_sync()) {
                *buffer.l1_topk_weights_buffer.get_data_buffer(Pool::row(pool_token_idx)).template get_base_ptr<float>() = weight;

                if constexpr (kSave) {
                    checkpoint.weights[checkpoint_row] = weight;
                    checkpoint.origins[checkpoint_row] =
                        cursor.current_rank_in_expert_idx * kNumMaxTokensPerRank * kNumTopk + src_token_topk_idx;
                }

                // Write source metadata for combine write-back (logical pool token)
                *workspace.get_token_src_metadata_ptr(pool_token_idx) =
                    {cursor.current_rank_in_expert_idx, src_token_idx, src_topk_idx};

                issue_and_wait_pull_store(kNumChunks - 1);
                const bool is_last_token = (token_idx == cursor.expert_end_idx - 1);
                ptx::red_add_rel(
                    workspace.get_l1_full_count_ptr(Pool::block(pool_block_idx)),
                    is_last_token ? BLOCK_M - (cursor.token_idx_in_expert % BLOCK_M) : 1u
                );
            }
            __syncwarp();
            if constexpr (kTrace)
                if (!thread_idx && token_idx == sm_idx * kNumDispatchWarps) stamp(8 * sm_idx + 7);
        }

        if constexpr (kTrace)
            if (!thread_idx) stamp(8 * sm_idx + 3);
        join_tail();
        if constexpr (kShared) {
            // Use vector loads, not the epilogue's still-live TMA staging
            // area. The ordinary release/acquire peer epoch protects reads.
            decode::combine<kHidden, kNumTopk, kNumExpertsPerRank, kNumSMs, kNumDispatchWarps, 1>(
                buffer, y, early_rows, warp_idx, epoch, trace_reduction);
            ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);
        }

        // Clean workspace for the next usage.

        WEFT_STATIC_ASSERT(kNumSMs > 1, "Invalid SM count");
        if (sm_idx == 0) {
            // SM 0: clear expert send count and schedule task counters
            #pragma unroll
            for (uint32_t i = thread_idx; i < kNumExperts; i += kNumDispatchThreads)
                *workspace.get_expert_send_count_ptr(i) = 0;
            if (warp_idx == 0 and cute::elect_one_sync()) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumDeviceLocalityDomains; ++ i) {
                    workspace.get_l1_task_count_ptr()[i] = workspace.get_l2_task_count_ptr()[i] = 0;
                }
            }
            __syncwarp();
        } else {
            // Other SMs: clean blocks
            for (uint32_t i = sm_idx - 1; i < kNumExpertsPerRank; i += kNumSMs - 1) {
                // Read expert token count before clearing
                const auto num_recv_tokens = kDecodeCapacity ? scheduler.decode_counts[i] :
                    static_cast<uint32_t>(*workspace.get_expert_recv_count_sum_ptr(i));
                const auto num_recv_m_blocks = math::ceil_div(num_recv_tokens, BLOCK_M);

                // Compute expert pool block offset
                const auto expert_pool_block_offset = scheduler.get_pool_block_offset(i);

                if constexpr (!kDecodeCapacity) {
                    // Wait read count ready
                    ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx);

                    // Clear the expert token count
                    WEFT_STATIC_ASSERT(kNumDispatchWarps >= 2, "Not enough dispatch warps");
                    if (warp_idx == 0) {
                        *workspace.get_expert_recv_count_sum_ptr(i) = 0;
                    }

                    // Clean per-rank token count
                    for (uint32_t j = thread_idx; j < kNumRanks; j += kNumDispatchThreads)
                        *workspace.get_expert_recv_count_ptr(j, i) = 0;
                    __syncwarp();
                }

                // Clean L1 and L2 full stuffs and ring buffer counts
                for (uint32_t j = thread_idx; j < num_recv_m_blocks; j += kNumDispatchThreads) {
                    const auto block = Pool::block(expert_pool_block_offset + j);
                    *workspace.get_l1_full_count_ptr(block) = 0;
                    *workspace.get_l2_full_mask_ptr(block) = 0;
                    if constexpr (!kDecodeCapacity) {
                        *workspace.get_l1_empty_count_ptr(block) = 0;
                        *workspace.get_l2_empty_count_ptr(block) = 0;
                    }
                }
                __syncwarp();
            }
        }

        if constexpr (kDecodeCapacity) {
            // A peer may reuse its input/directory after all owners finish FC2
            // and acknowledge this epoch. The remaining cleanup writes are local.
            if (sm_idx == 0 && warp_idx == 0)
                decode::wait_for_owners<kNumRanks>(workspace, epoch);
        } else {
            // Wait for all ranks to finish cleaning
            comm::nvlink_barrier<kNumRanks, kNumSMs, kNumDispatchThreads,
                                 kDispatchGridSyncIndex, kAfterWorkspaceCleanBarrierTag>(
                workspace, sym_buffer, sm_idx, thread_idx,
                [=]() { ptx::sync_aligned(kNumDispatchThreads, kDispatchBarrierIdx); },
                /* Before the NVLink barrier, there is a grid sync */ true,
                /* At the end of kernel does not need to sync */ false
            );
        }
    } else if (warp_idx == kNumDispatchWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for tokens with SFA
        task_info_t task_info;
        bool joined = false;
        while (scheduler.get_next_task(task_info)) {
            if constexpr (kShared) {
                if (is_shared(task_info)) {
                    const bool first = task_info.block_phase == sched::BlockPhase::Linear1;
                    if (!first && !joined) {
                        join_tail();
                        ptx::fence_async_global();
                        joined = true;
                    }
                    const auto *map = first ? &local.x : &local.mid_load;
                    const uint32_t row = task_info.m_block_idx * BLOCK_M +
                        (is_leader_cta ? 0 : task_info.get_umma_aligned_valid_m() / 2);
                    for (uint32_t k = 0; k < task_info.shape_k / 64; advance_pipeline(k)) {
                        shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                        if (cute::elect_one_sync()) {
                            auto *dst = reinterpret_cast<nv_bfloat16 *>(shared_storage.smem_a[stage_idx]);
                            auto &full = shared_storage.full_barriers[stage_idx];
                            tma::copy<64, LOAD_BLOCK_M, 128, nv_bfloat16>(map, &full, dst, k * 64, row, 2);
                            if (is_leader_cta) full.arrive_and_expect_tx(kATileBytes * 2);
                            else full.arrive(0u);
                        }
                        __syncwarp();
                    }
                    continue;
                }
            }
            const auto tensor_map_a_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts :
                                          &tensor_map_l2_acts;
            const auto tensor_map_sfa_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_acts_sf :
                                            &tensor_map_l2_acts_sf;
            const auto num_k_blocks = math::ceil_div(task_info.shape_k, BLOCK_K);

            // Compute pool block offset for this expert
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = Pool::block(pool_block_idx);

            // Wait the entire token arrival
            if (task_info.block_phase == sched::BlockPhase::Linear1) {
                const auto ptr = workspace.get_l1_full_count_ptr(ring_block_idx);
                const auto num_expected_tokens = BLOCK_M * (Pool::generation(pool_block_idx) + 1);
                while (ptx::ld_acq(ptr) != num_expected_tokens);
                ptx::fence_async_global();  // Dispatch wrote L1 scales through the generic proxy.
            }

            if constexpr (kBounded) {
                // A fast domain can reach FC2 before the other domain has
                // retired the previous generation. Its old mask may alias
                // the expected parity two wraps later.
                const auto generation = Pool::generation(pool_block_idx);
                if (task_info.block_phase == sched::BlockPhase::Linear2 && generation > 0)
                    while (ptx::ld_acq(workspace.get_l2_empty_count_ptr(ring_block_idx)) <
                           generation * (L2_SHAPE_N / BLOCK_N)) {}
            }
            L2KBlockDependency l2_k_block_dependency(workspace.get_l2_full_mask_ptr(ring_block_idx), Pool::generation(pool_block_idx));
            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                if (task_info.block_phase == sched::BlockPhase::Linear2) {
                    l2_k_block_dependency.wait(k_block_idx);
                    ptx::fence_async_global();  // This K tile may have just published new scales.
                }

                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute token offsets from block index
                uint32_t m_idx = ring_block_idx * BLOCK_M;
                if constexpr (kSave)
                    if (task_info.block_phase == sched::BlockPhase::Linear1)
                        m_idx = checkpoint.expert_starts[task_info.local_expert_idx] + task_info.m_block_idx * BLOCK_M;
                uint32_t k_idx = k_block_idx * BLOCK_K;
                const uint32_t sfa_m_idx = ring_block_idx * SF_BLOCK_M;
                uint32_t sfa_k_idx = k_block_idx * (BLOCK_K / kSFGroupK);

                // Add 2 CTA offsets for non-leader CTA
                if (not is_leader_cta)
                    m_idx += task_info.get_umma_aligned_valid_m() / 2;

                // TMA copy tokens and SFA, then arrive at full barrier
                if (cute::elect_one_sync()) {
                    tma::copy<BLOCK_K / kPack, LOAD_BLOCK_M, kSwizzleAMode, a_dtype_t>(
                        tensor_map_a_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_a[stage_idx], k_idx / kPack, m_idx, 2);
                    tma::copy<SF_BLOCK_M, 1, 0>(
                        tensor_map_sfa_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfa[stage_idx], sfa_m_idx, sfa_k_idx, 2);
                    if (is_leader_cta) {
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(kATileBytes * 2 + sizeof(SharedStorage::smem_sfa[0]) * 2);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
        // Even ranks with no tokens and clusters with no FC2 tile join once.
        if constexpr (kShared)
            if (!joined) join_tail();
    } else if (warp_idx == kNumDispatchWarps + 1) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // GEMM TMA load warp for weights with SF
        task_info_t task_info;
        while (scheduler.get_next_task(task_info)) {
            if constexpr (kShared) {
                if (is_shared(task_info)) {
                    const auto col = (2 * task_info.n_cluster_idx + !is_leader_cta) * BLOCK_N;
                    for (uint32_t k = 0; k < task_info.shape_k / 64; advance_pipeline(k)) {
                        shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);
                        if (cute::elect_one_sync()) {
                            auto *dst = reinterpret_cast<nv_bfloat16 *>(shared_storage.smem_b[stage_idx]);
                            auto &full = shared_storage.full_barriers[stage_idx];
                            if (task_info.block_phase == sched::BlockPhase::Linear1)
                                tma::copy_nd<64, LOAD_BLOCK_N, 128, nv_bfloat16, 5>(
                                    &local.w1, &full, dst, 2, k * 64, 0, 0, col / 16, 0);
                            else
                                tma::copy_nd<64, LOAD_BLOCK_N, 128, nv_bfloat16, 3>(
                                    &local.w2, &full, dst, 2, k * 64, col, 0);
                            if (is_leader_cta) full.arrive_and_expect_tx(sizeof(SharedStorage::smem_b[0]) * 2);
                            else full.arrive(0u);
                        }
                        __syncwarp();
                    }
                    continue;
                }
            }
            auto tensor_map_b_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights :
                                          &tensor_map_l2_weights;
            const auto tensor_map_sfb_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &tensor_map_l1_weights_sf :
                                            &tensor_map_l2_weights_sf;

            const auto shape_k = task_info.shape_k;
            const auto shape_n = task_info.shape_n;
            const auto shape_sfb_k = math::ceil_div(shape_k, kGranK * 4u);
            const auto n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            const auto num_k_blocks = math::ceil_div(shape_k, BLOCK_K);

            const uint32_t n_idx = n_block_idx * BLOCK_N;
            const bool high = kDieAffinity && n_idx >= shape_n / 2;
            const uint32_t local_n = high ? n_idx - shape_n / 2 : n_idx;
            const uint32_t expert_idx = task_info.local_expert_idx;
            if (high)
                tensor_map_b_ptr = task_info.block_phase == sched::BlockPhase::Linear1 ? &high_w1 : &high_w2;

            for (uint32_t k_block_idx = 0; k_block_idx < num_k_blocks; advance_pipeline(k_block_idx)) {
                // Wait consumer release
                shared_storage.empty_barriers[stage_idx].wait(phase ^ 1);

                // Compute weight offset
                uint32_t k_idx = k_block_idx * BLOCK_K;
                uint32_t sfb_n_idx = n_block_idx * BLOCK_N;
                uint32_t sfb_k_idx = task_info.local_expert_idx * shape_sfb_k + k_block_idx * (BLOCK_K / kSFGroupK);

                // TMA copy weights with SF
                if (cute::elect_one_sync()) {
                    if (task_info.block_phase == sched::BlockPhase::Linear1) {
                        tma::copy_nd<BLOCK_K / kPack, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, 5>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx],
                            2, k_idx / kPack, 0, 0, local_n / 16, expert_idx);
                    } else {
                        tma::copy_nd<BLOCK_K / kPack, LOAD_BLOCK_N, kSwizzleBMode, weight_dtype_t, 3>(
                            tensor_map_b_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_b[stage_idx],
                            2, k_idx / kPack, local_n, expert_idx);
                    }
                    tma::copy<BLOCK_N, 1, 0>(
                        tensor_map_sfb_ptr, &shared_storage.full_barriers[stage_idx], shared_storage.smem_sfb[stage_idx], sfb_n_idx, sfb_k_idx, 2);
                    if (is_leader_cta) {
                        constexpr uint32_t kNumWeightBytes = sizeof(SharedStorage::smem_b[0]) * 2;
                        shared_storage.full_barriers[stage_idx].arrive_and_expect_tx(kNumWeightBytes + sizeof(SharedStorage::smem_sfb[0]) * 2);
                    } else {
                        shared_storage.full_barriers[stage_idx].arrive(0u);
                    }
                }
                __syncwarp();
            }
        }
    } else if (warp_idx == kNumDispatchWarps + 2) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        if (is_leader_cta) {
            if constexpr (kTrace) {
                // First and last K-panel issue per shared two-CTA tile.
                auto observe = [&](const auto& task, bool first) {
                    if (is_shared(task) && lane_idx == 0) {
                        constexpr uint32_t a = L1_SHAPE_N / 256, b = L2_SHAPE_N / 256;
                        const uint32_t tile = task.m_block_idx * (a + b) + task.n_cluster_idx +
                            (task.block_phase == sched::BlockPhase::Linear1 ? 0 : a);
                        stamp(8 * kNumSMs + 2 * tile + !first);
                    }
                };
                expert_gemm<ExpertFormat::NVFP4, BLOCK_M, BLOCK_K, kNumStages, false, kShared ? kNumExpertsPerRank : 0>(
                    scheduler, shared_storage, shared_storage, observe);
            } else
                expert_gemm<ExpertFormat::NVFP4, BLOCK_M, BLOCK_K, kNumStages, false, kShared ? kNumExpertsPerRank : 0>(
                    scheduler, shared_storage, shared_storage);
        }
    } else if (warp_idx == kNumDispatchWarps + 3) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_dealloc<kNumNonEpilogueRegisters>();

        // Do mainloop by the leader CTA
        if (!kStaticRaster && is_leader_cta)
            scheduler.template mainloop<L1_SHAPE_N, L2_SHAPE_N, kShared>(
                sm_locality_domains, nullptr, nullptr, nullptr, num_tokens);
    } else if (warp_idx >= kNumDispatchWarps + kNumMMANonEpilogueWarps) {
        // Adjust registers
        cutlass::arch::warpgroup_reg_alloc<kNumEpilogueRegisters>();

        // NOTES: tensor memory addresses are simplified, as the hardware will ignore the warp index bits,
        // i.e., no need for `tmem_ptr |= (epilogue_warp_idx * 32) << 16`.
        // NOTES: we also forbid two CTAs to share the same SM and its tensor memory
        WEFT_TRAP_ONLY_DEVICE_ASSERT(ptx::ld_shared(&shared_storage.tmem_ptr_in_smem) == 0);

        // GEMM epilogue warps
        const auto epilogue_warp_idx = warp_idx - (kNumDispatchWarps + kNumMMANonEpilogueWarps);
        const auto epilogue_wg_idx = epilogue_warp_idx / 4;
        const auto epilogue_thread_idx = epilogue_warp_idx * 32 + lane_idx;
        const auto warp_idx_in_wg = epilogue_warp_idx % 4;
        WEFT_STATIC_ASSERT((kNumDispatchWarps + kNumMMANonEpilogueWarps) % 4 == 0 and
                         kNumEpilogueWarps % 4 == 0, "Invalid epilogue warps");

        // TODO: support effective block M
        // NOTES:
        //  - 2 warpgroups divide the whole BM into BM / 2
        //  - 4 warps divide the whole BN into BN / 4
        //  - BM / 2 is further divided into stored blocks, i.e. with `STORE_BLOCK_M_L1` / `STORE_BLOCK_M_L2` size
        //  - Store blocks are further divided into `ATOM_M`
        constexpr uint32_t WG_BLOCK_M = BLOCK_M / kNumEpilogueWarpgroups;
        constexpr uint32_t kNumBankGroupBytes = 16u;
        WEFT_STATIC_ASSERT(BLOCK_M % kNumEpilogueWarpgroups == 0, "Invalid block M");
        WEFT_STATIC_ASSERT(WG_BLOCK_M % STORE_BLOCK_M_L1 == 0 and WG_BLOCK_M % STORE_BLOCK_M_L2 == 0, "Invalid warpgroup block M");
        WEFT_STATIC_ASSERT(STORE_BLOCK_M_L1 % ATOM_M == 0 and STORE_BLOCK_M_L2 % ATOM_M == 0, "Invalid store block M");
        WEFT_STATIC_ASSERT(BLOCK_N == 128, "Invalid block N");

        // Ensure the epilogue barrier cannot run with the pull barrier
        ptx::sync_unaligned(kNumDispatchThreads + kNumEpilogueThreads, kDispatchWithEpilogueBarrierIdx);

        // Persistently schedule over blocks
        uint32_t current_iter_idx = 0;
        task_info_t task_info;
        bool joined = false;
        while (scheduler.get_next_task(task_info)) {
            const bool shared = is_shared(task_info);
            // Join before waiting for the first shared FC2 accumulator.
            // Its TMA producer is waiting for this same rendezvous.
            if constexpr (kShared) {
                if (shared && task_info.block_phase == sched::BlockPhase::Linear2 && !joined) {
                    finish_routed(epilogue_thread_idx);
                    joined = true;
                }
            }
            // Wait UMMA arrival
            const auto accum_stage_idx = current_iter_idx % kNumEpilogueStages;
            const auto accum_phase = (current_iter_idx ++ / kNumEpilogueStages) & 1;
            shared_storage.tmem_full_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // Now we can release the task
            scheduler.release_task_info();

            // Compute offsets
            // NOTES: use shuffle here to let NVCC know warp divergence won't happen
            const uint32_t valid_m = ptx::exchange(task_info.valid_m, 0);
            const uint32_t wg_start_m = epilogue_wg_idx * WG_BLOCK_M;
            const uint32_t num_valid_wg_rows = valid_m <= wg_start_m ? 0u : cute::min(valid_m - wg_start_m, WG_BLOCK_M);
            const uint32_t pool_block_idx = task_info.pool_block_idx;
            const uint32_t ring_block_idx = Pool::block(pool_block_idx);
            const uint32_t ring_m_idx = ring_block_idx * BLOCK_M;  // Ring-buffer offset for reusable data buffers
            const uint32_t pool_m_idx = pool_block_idx * BLOCK_M;  // Full-pool offset for non-ring metadata
            const uint32_t n_block_idx = task_info.n_cluster_idx * 2 + (is_leader_cta ? 0u : 1u);
            uint32_t n_idx = n_block_idx * BLOCK_N;

            const auto release_tmem = [&]() {
                ptx::tcgen05_before_thread_sync();
                shared_storage.tmem_empty_barriers[accum_stage_idx].arrive(0u);
            };
            // Store blocks are loaded from TMEM into a ring of registers ahead of use
            const auto load_epi_block = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                    const uint32_t& s, uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
                #pragma unroll
                for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                    auto& values = raw_values[s % kNumBuffers][i];
                    const uint32_t tmem_addr = accum_stage_idx * UMMA_N + epilogue_wg_idx * WG_BLOCK_M + (s * kNumAtomsPerStore + i) * ATOM_M;
                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr,
                                                           values[0], values[1], values[2], values[3]);
                    cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr | 0x00100000,
                                                           values[4], values[5], values[6], values[7]);
                }
            };
            // Issue the loads of store block `s` if it holds valid tokens; the last valid block is waited for right away and
            // the TMEM stage is released, as nothing else will be read from it
            const auto load_epi_block_if_valid = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                    const uint32_t& s, const uint32_t& num_valid_store_blocks,
                    uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
                if (s < num_valid_store_blocks) {
                    load_epi_block(s, raw_values);
                    if (s + 1 == num_valid_store_blocks) {
                        cutlass::arch::fence_view_async_tmem_load();
                        release_tmem();
                    }
                }
            };
            // Prefetch the first `kNumPrefetchStages` store blocks (no wait); a warpgroup without valid tokens releases the stage right away
            const auto prefetch_prologue = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                    const uint32_t& num_valid_store_blocks, uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
                #pragma unroll
                for (uint32_t s = 0; s + 1 < kNumBuffers; ++ s)
                    load_epi_block_if_valid(s, num_valid_store_blocks, raw_values);
                if (num_valid_store_blocks == 0)
                    release_tmem();
            };
            // Before computing store block `s`: wait for its loads (issued `kNumPrefetchStages` iterations earlier, or right
            // here without prefetch), then issue block `s + kNumPrefetchStages` so that it lands while block `s` is processed
            const auto wait_and_prefetch_next = [&]<uint32_t kNumBuffers, uint32_t kNumAtomsPerStore>(
                    const uint32_t& s, const uint32_t& num_valid_store_blocks,
                    uint32_t (&raw_values)[kNumBuffers][kNumAtomsPerStore][ATOM_M]) {
                constexpr uint32_t kNumPrefetchStages = kNumBuffers - 1;
                if constexpr (kNumPrefetchStages == 0)
                    load_epi_block_if_valid(s, num_valid_store_blocks, raw_values);
                cutlass::arch::fence_view_async_tmem_load();
                if constexpr (kNumPrefetchStages > 0)
                    load_epi_block_if_valid(s + kNumPrefetchStages, num_valid_store_blocks, raw_values);
            };

            if constexpr (kShared) {
                if (shared && task_info.block_phase == sched::BlockPhase::Linear1) {
                    // Local gate/up bypasses the routed scale, token weight and ring.
                    // Use the FC2 scratch extent (8 rows per store at M240).
                    constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M_L2 / ATOM_M;
                    const uint32_t blocks = math::ceil_div(num_valid_wg_rows, STORE_BLOCK_M_L2);
                    if (!blocks) release_tmem();
                    for (uint32_t s = 0; s < blocks; ++s) {
                        uint32_t raw[1][kNumAtomsPerStore][ATOM_M];
                        load_epi_block(s, raw);
                        cutlass::arch::fence_view_async_tmem_load();
                        if (s + 1 == blocks) release_tmem();
                        nv_bfloat162 bf16x2_output[kNumAtomsPerStore * 2];
                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++i) {
                            const auto j = s * kNumAtomsPerStore + i;
                            auto &values = raw[0][i];
                            // Apply SwiGLU: silu(gate) * up
                            // Gate/up pairs: (0, 2), (1, 3), (4, 6), (5, 7)
                            auto fp32_values = reinterpret_cast<float*>(values);
                            #pragma unroll
                            for (uint32_t k = 0; k < 2; ++ k) {
                                auto bf16_gate = __float22bfloat162_rn(make_float2(fp32_values[k * 4], fp32_values[k * 4 + 1]));
                                auto bf16_up = __float22bfloat162_rn(make_float2(fp32_values[k * 4 + 2], fp32_values[k * 4 + 3]));

                                if constexpr (kSave) {
                                    const uint32_t row = epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + 2 * (lane_idx % 4);
                                    const uint32_t col = n_idx / 2 + 16 * warp_idx_in_wg + k * 8 + lane_idx / 4;
                                    auto *saved = reinterpret_cast<nv_bfloat16 *>(local.gate_up);
                                    const size_t first = size_t(pool_m_idx) + row;
                                    if (row < valid_m) {
                                        saved[first * L1_SHAPE_N + col] = bf16_gate.x;
                                        saved[first * L1_SHAPE_N + kIntermediateHidden + col] = bf16_up.x;
                                    }
                                    if (row + 1 < valid_m) {
                                        saved[(first + 1) * L1_SHAPE_N + col] = bf16_gate.y;
                                        saved[(first + 1) * L1_SHAPE_N + kIntermediateHidden + col] = bf16_up.y;
                                    }
                                }
                                // Keep FP32 through SiLU and multiply (one
                                // BF16 rounding). Use div.full for Inductor, div.rn for TE.
                                if constexpr (kSharedMode >= 3) {
                                    const auto gate = __bfloat1622float2(bf16_gate);
                                    const auto up = __bfloat1622float2(bf16_up);
                                    const auto activated = [](float a) {
                                        float result;
                                        const auto denominator = 1.f + expf(-a);
                                        if constexpr (kSharedMode >= 5)
                                            return __fdiv_rn(a, denominator);
                                        asm("div.full.f32 %0, %1, %2;" : "=f"(result) : "f"(a), "f"(denominator));
                                        return result;
                                    };
                                    const float2 silu = {activated(gate.x), activated(gate.y)};
                                    bf16x2_output[i * 2 + k] = __float22bfloat162_rn(__fmul2_rn(silu, up));
                                } else {
                                    const auto u = swiglu<kFastMath, kActivationClamp>(
                                        bf16_gate, bf16_up, make_float2(1.f, 1.f));
                                    bf16x2_output[i * 2 + k] = __hmul2(__float22bfloat162_rn(u.silu), bf16_up);
                                }
                            }
                        }
                        // Wait shared memory release from previous TMA store
                        const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                        ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        #pragma unroll
                        for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                            // STSM
                            uint32_t row = lane_idx % 8;
                            uint32_t col = warp_idx_in_wg * 2 + lane_idx / 8;
                            const auto smem_ptr = shared_storage.smem_d.mid[epilogue_wg_idx][tma_stage_idx]
                                                + (i * ATOM_M + row) * L1_OUT_BLOCK_N
                                                + (col ^ row) * (kNumBankGroupBytes / sizeof(nv_bfloat16));
                            ptx::SM90_U32x2_STSM_T<__nv_bfloat162>::copy(
                                bf16x2_output[i * 2 + 0],
                                bf16x2_output[i * 2 + 1],
                                smem_ptr
                            );
                        }
                        ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Issue TMA store after all atoms in this store block
                        if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                            uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N;
                            cute::tma_store_fence();
                            cute::SM90_TMA_STORE_2D::copy(
                                &local.mid_store,
                                shared_storage.smem_d.mid[epilogue_wg_idx][tma_stage_idx],
                                out_n_idx,
                                pool_m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2);
                            cute::tma_store_arrive();
                        }
                        __syncwarp();
                    }
                    ptx::tma_store_wait<0>();
                    ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                    continue;
                }
            }

            if (task_info.block_phase == sched::BlockPhase::Linear1) {
                // Wait L2 block empty
                const auto l2_empty_ptr = workspace.get_l2_empty_count_ptr(ring_block_idx);
                const auto num_expected_blocks = (L2_SHAPE_N / BLOCK_N) * Pool::generation(pool_block_idx);
                while (!kDecodeCapacity && ptx::ld_acq(l2_empty_ptr) != num_expected_blocks);

                // Unified L1 epilogue: SwiGLU in-place using granularity 8 interleaved weights
                // With `SM100_TMEM_LOAD_16dp256b1x`, gate/up pairs are:
                float stored_cached_weight = 1.0f;

                constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M_L1 / ATOM_M;
                constexpr uint32_t kNumStoreBlocks = WG_BLOCK_M / STORE_BLOCK_M_L1;
                constexpr uint32_t kNumPrefetchStages = math::constexpr_min(kNumEpiPrefetchStages, kNumStoreBlocks - 1);
                uint32_t raw_values[kNumPrefetchStages + 1][kNumAtomsPerStore][ATOM_M];

                // Store blocks with at least one valid row (the last one may be partial); `<= kNumStoreBlocks` by construction
                const uint32_t num_valid_store_blocks = math::ceil_div(num_valid_wg_rows, STORE_BLOCK_M_L1);
                prefetch_prologue(num_valid_store_blocks, raw_values);

                #pragma unroll
                for (uint32_t s = 0; s < kNumStoreBlocks; ++ s) {
                    if (s >= num_valid_store_blocks)
                        break;
                    wait_and_prefetch_next(s, num_valid_store_blocks, raw_values);
                    auto& store_block_raw_values = raw_values[s % (kNumPrefetchStages + 1)];

                    // Iterate all atoms in the store block
                    float2 activation_values[kNumAtomsPerStore][2];
                    float2 amax_values[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        const uint32_t j = s * kNumAtomsPerStore + i;

                        // Load weights from global into register cache per 32 tokens
                        WEFT_STATIC_ASSERT(32 % ATOM_M == 0, "Invalid block size");
                        if ((j * ATOM_M) % 32 == 0 and
                            (WG_BLOCK_M % 32 == 0 or j * ATOM_M + lane_idx < WG_BLOCK_M)) {
                            stored_cached_weight = *buffer.l1_topk_weights_buffer
                                .get_data_buffer(ring_m_idx + epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + lane_idx)
                                .template get_base_ptr<float>();
                        }

                        // Load weights from register cache
                        const float2 weights = {
                            ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 0),
                            ptx::exchange(stored_cached_weight, (j * ATOM_M) % 32 + (lane_idx % 4) * 2 + 1)
                        };

                        // Apply SwiGLU: silu(gate) * up
                        auto fp32_values = reinterpret_cast<float2*>(store_block_raw_values[i]);
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            for (uint32_t pair = 0; pair < 2; ++pair)
                                fp32_values[k * 2 + pair] = __fmul2_rn(fp32_values[k * 2 + pair], {fc1_scale, fc1_scale});
                            auto bf16_gate = __float22bfloat162_rn(fp32_values[k * 2 + 0]);
                            auto bf16_up =   __float22bfloat162_rn(fp32_values[k * 2 + 1]);

                            if constexpr (kSave) {
                                const uint32_t row = epilogue_wg_idx * WG_BLOCK_M + j * ATOM_M + 2 * (lane_idx % 4);
                                const uint32_t col = n_idx / 2 + 16 * warp_idx_in_wg + k * 8 + lane_idx / 4;
                                auto saved = reinterpret_cast<nv_bfloat16*>(checkpoint.gate_up);
                                const size_t first = checkpoint.expert_starts[task_info.local_expert_idx]
                                                   + task_info.m_block_idx * BLOCK_M + row;
                                if (row < valid_m) {
                                    saved[first * L1_SHAPE_N + col] = bf16_gate.x;
                                    saved[first * L1_SHAPE_N + kIntermediateHidden + col] = bf16_up.x;
                                }
                                if (row + 1 < valid_m) {
                                    saved[(first + 1) * L1_SHAPE_N + col] = bf16_gate.y;
                                    saved[(first + 1) * L1_SHAPE_N + kIntermediateHidden + col] = bf16_up.y;
                                }
                            }
                            const auto u = swiglu<kFastMath, kActivationClamp>(bf16_gate, bf16_up, weights).weighted;
                            activation_values[i][k] = u;
                        }

                        // Amax reduction (thread-level)
                        float2 thread_local_amax = {0.f, 0.f};
                        #pragma unroll
                        for (uint32_t k = 0; k < 2; ++ k) {
                            thread_local_amax.x = fmaxf(thread_local_amax.x, fabsf(activation_values[i][k].x));
                            thread_local_amax.y = fmaxf(thread_local_amax.y, fabsf(activation_values[i][k].y));
                        }

                        // Amax reduction (warp-level)
                        amax_values[i].x = math::warp_reduce<4, true>(
                            thread_local_amax.x, math::ReduceMax<float>());
                        amax_values[i].y = math::warp_reduce<4, true>(
                            thread_local_amax.y, math::ReduceMax<float>());

                        // Reduce amax (warp-pair-level)
                        if (lane_idx < 4)
                            shared_storage.amax_reduction[epilogue_warp_idx][i * (ATOM_M / 2) + lane_idx] = amax_values[i];
                        __syncwarp();
                    }

                    // Wait shared memory release from previous TMA store
                    // And fence `shared_storage.amax_reduction`
                    const uint32_t tma_stage_idx = s % kNumTMAStoreStages;
                    ptx::tma_store_wait<kNumTMAStoreStages - 1>();
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Quantize the intermediate to E2M1 and store its block scales.
                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // One warp covers 16 features for each of eight rows.
                        // Lanes separated by four contribute adjacent FP4 nibbles.
                        const uint32_t row = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L1
                                           + i * ATOM_M + (lane_idx % 4) * 2;
                        const uint32_t feature = n_block_idx * L1_OUT_BLOCK_N + warp_idx_in_wg * 16;
                        const auto sf_row = ring_block_idx * SF_BLOCK_M + transform_sf_token_idx(row);
                        const auto sf_group = feature / 16;
                        auto* scales = buffer.l2_sf_buffer.get_base_ptr<uint8_t>();
                        const float factor = hidden_inv_scale * (1.f / 6.f);
                        float2 scale_values;
                        if constexpr (kExactHiddenScale) {
                            const float denominator = 6.f * hidden_scale;
                            scale_values = {__fdiv_rn(amax_values[i].x, denominator), __fdiv_rn(amax_values[i].y, denominator)};
                        } else {
                            scale_values = __fmul2_rn(amax_values[i], {factor, factor});
                        }
                        const auto sf = __nv_fp8x2_e4m3(scale_values);
                        const float2 decoded = static_cast<float2>(sf);
                        const float2 inv = {math::fast_rcp(fmaxf(decoded.x, 0x1p-9f)),
                                            math::fast_rcp(fmaxf(decoded.y, 0x1p-9f))};
                        if (lane_idx < 4) {
                            const uint32_t offset = ((sf_group / 4) * kNumSFRingTokens + sf_row) * 4 + sf_group % 4;
                            scales[offset] = static_cast<uint8_t>(sf.__x);
                            scales[offset + 16] = static_cast<uint8_t>(sf.__x >> 8);
                        }
                        auto* out = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx]);
                        for (uint32_t k = 0; k < 2; ++k) {
                            float2 normalized;
                            if constexpr (kExactHiddenScale) {
                                const auto v = activation_values[i][k];
                                const auto d = __fmul2_rn(decoded, {hidden_scale, hidden_scale});
                                normalized = {d.x > 0.f ? __fdiv_rn(v.x, d.x) : 0.f,
                                              d.y > 0.f ? __fdiv_rn(v.y, d.y) : 0.f};
                            } else {
                                const auto v = __fmul2_rn(activation_values[i][k], {hidden_inv_scale, hidden_inv_scale});
                                const auto approx = __fmul2_rn(v, inv);
                                const auto residual = __ffma2_rn({-decoded.x, -decoded.y}, approx, v);
                                normalized = __ffma2_rn(residual, inv, approx);
                            }
                            // Pack the two rows in one instruction, then exchange the adjacent column.
                            const uint32_t bits = __nv_fp4x2_e2m1(normalized).__x;
                            const uint32_t adjacent = __shfl_xor_sync(0xffffffff, bits, 4);
                            if ((lane_idx & 4) == 0) {
                                const uint32_t byte = (i * ATOM_M + (lane_idx % 4) * 2) * 32
                                                    + (warp_idx_in_wg * 16 + k * 8 + lane_idx / 4) / 2;
                                const uint32_t offset = byte ^ ((byte >> 3) & 16u);
                                out[offset] = (bits & 15) | (adjacent << 4);
                                out[offset + 32] = (bits >> 4) | (adjacent & 0xf0);
                            }
                        }

                    }
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Issue TMA store after all atoms in this store block
                    if (warp_idx_in_wg == 0 and cute::elect_one_sync()) {
                        uint32_t out_n_idx = n_block_idx * L1_OUT_BLOCK_N / kPack;
                        const auto tensor_map_l1_output_ptr = &tensor_map_l1_output;
                        cute::tma_store_fence();
                        cute::SM90_TMA_STORE_2D::copy(
                            tensor_map_l1_output_ptr,
                            shared_storage.smem_d.l1[epilogue_wg_idx][tma_stage_idx],
                            out_n_idx,
                            ring_m_idx + epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L1);
                        cute::tma_store_arrive();
                    }
                    __syncwarp();
                }

                // Notify L2 and increment L1 empty count
                // TODO: less epilogue sync scope
                ptx::tma_store_wait<0>();
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
                if (epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    L2KBlockDependency::arrive(workspace.get_l2_full_mask_ptr(ring_block_idx), n_block_idx);

                    // Increment L1 empty count for this physical slot (one per N block)
                    if constexpr (!kDecodeCapacity)
                        ptx::red_add(workspace.get_l1_empty_count_ptr(ring_block_idx), 1u);
                }
                __syncwarp();
            } else {
                // Increment L2 empty count for this physical slot (one per N block)
                if (!shared && !kDecodeCapacity && epilogue_warp_idx == 0 and cute::elect_one_sync()) {
                    ptx::red_add(
                        workspace.get_l2_empty_count_ptr(ring_block_idx), 1u);
                }
                __syncwarp();

                constexpr uint32_t kNumAtomsPerStore = STORE_BLOCK_M_L2 / ATOM_M;
                constexpr uint32_t kNumStoreBlocks = WG_BLOCK_M / STORE_BLOCK_M_L2;
                constexpr uint32_t kNumPrefetchStages = math::constexpr_min(kNumEpiPrefetchStages, kNumStoreBlocks - 1);
                uint32_t raw_values[kNumPrefetchStages + 1][kNumAtomsPerStore][ATOM_M];

                // Store blocks with at least one valid row (the last one may be partial); `<= kNumStoreBlocks` by construction
                const uint32_t num_valid_store_blocks = math::ceil_div(num_valid_wg_rows, STORE_BLOCK_M_L2);
                prefetch_prologue(num_valid_store_blocks, raw_values);

                // L2 BF16 epilogue: write GEMM output to remote combine buffer via NVLink
                #pragma unroll
                for (uint32_t s = 0; s < kNumStoreBlocks; ++ s) {
                    if (s >= num_valid_store_blocks)
                        break;
                    wait_and_prefetch_next(s, num_valid_store_blocks, raw_values);
                    auto& store_block_raw_values = raw_values[s % (kNumPrefetchStages + 1)];

                    // Read the source metadata of this warp's rows (2 per atom) before the shared memory stores to overlap the latency
                    layout::TokenSrcMetadata cached_src_metadata[kNumAtomsPerStore];
                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j) {
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 + j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        if (!shared && m_idx_in_block < valid_m)
                            cached_src_metadata[j] = *workspace.get_token_src_metadata_ptr(pool_m_idx + m_idx_in_block);
                    }
                    __syncwarp();

                    #pragma unroll
                    for (uint32_t i = 0; i < kNumAtomsPerStore; ++ i) {
                        // Wait shared memory release from previous NVLink store
                        // NOTES: skip for the first store block since the prior full barrier already ensures completion
                        if (i == 0 and s > 0)
                            ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                        // Store into shared memory
                        // NOTES: each lane provides its own address for stmatrix; 2 warps share a BF16 swizzle atom
                        auto& values = store_block_raw_values[i];
                        auto* fp = reinterpret_cast<float*>(values);
                        if (!shared)
                            for (uint32_t c = 0; c < ATOM_M; ++c) fp[c] *= fc2_scale;
                        store_expert_atom<STORE_BLOCK_M_L2>(shared_storage.smem_d.l2[epilogue_wg_idx],
                            i * ATOM_M, warp_idx_in_wg, lane_idx, values);
                    }

                    // Wait shared memory ready
                    ptx::sync_aligned(128, kEpilogueWGBarrierStartIdx + epilogue_wg_idx);

                    // Write into remote buffers
                    // Each warp writes 2 rows (lane_idx/16 splits the warp into two halves, one per row)
                    const uint32_t row_in_atom = (warp_idx_in_wg * 2 + lane_idx / 16) % ATOM_M;
                    const uint32_t bank_group_idx = lane_idx % 8;

                    #pragma unroll
                    for (uint32_t j = 0; j < kNumAtomsPerStore; ++ j) {
                        const uint32_t row_in_store = j * ATOM_M + warp_idx_in_wg * 2 + lane_idx / 16;
                        const uint32_t m_idx_in_block = epilogue_wg_idx * WG_BLOCK_M + s * STORE_BLOCK_M_L2 + row_in_store;

                        // Skip padding rows beyond the actual token count for this expert
                        if (m_idx_in_block >= valid_m)
                            break;

                        // Read from shared memory
                        const auto smem_ptr = reinterpret_cast<uint8_t*>(shared_storage.smem_d.l2[epilogue_wg_idx]) +
                            (lane_idx % 16 / 8) * STORE_BLOCK_M_L2 * kSwizzleCDMode +
                            row_in_store * kSwizzleCDMode +
                            (bank_group_idx ^ row_in_atom) * kNumBankGroupBytes;
                        const auto packed = ptx::ld_shared(reinterpret_cast<float4*>(smem_ptr));

                        if constexpr (kShared) {
                            if (shared) {
                                const size_t element = size_t(pool_m_idx + m_idx_in_block) * kHidden + n_idx;
                                static_cast<float4*>(local.output)[element / 8 + lane_idx % 16] = packed;
                                continue;
                            }
                        }
                        const auto& [dst_rank_idx, dst_token_idx, dst_topk_idx] = cached_src_metadata[j];
                        // Write into remote
                        const auto dst_token = buffer.combine_token_buffer.get_rank_buffer(dst_topk_idx)
                                               .get_data_buffer(dst_token_idx);
                        const auto dst_ptr = math::advance_ptr<float4>(
                            dst_token.get_base_ptr(),
                            n_idx * static_cast<uint32_t>(sizeof(nv_bfloat16)) + (lane_idx % 16) * static_cast<uint32_t>(sizeof(float4)));
                        *sym_buffer.map(dst_ptr, dst_rank_idx) = packed;
                    }
                }

                // Ensure the next epilogue safe to use shared memory
                ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
            }
        }

        if constexpr (kShared)
            if (!joined) finish_routed(epilogue_thread_idx);

        // Deallocate tensor memory
        // NOTES: must be called by the same logical warp ID on both CTAs
        if (epilogue_warp_idx == 0)
            Allocator().free(0, kNumTmemCols);

        // Combine: reduce top-k results and write back
        // NOTES: reuse shared memory from start up to the barriers
        constexpr uint32_t kNumHiddenBytes = kHidden * sizeof(nv_bfloat16);
        constexpr uint32_t kNumElemsPerUint4 = sizeof(uint4) / sizeof(nv_bfloat162);

        // 3 slots of chunk is needed: 2 load stages and 1 store
        constexpr uint32_t kNumChunkSlots = 3;
        constexpr uint32_t kNumMaxRegistersForBuffer = 128;

        // NOTES: either 1 or 2 chunks for simplicity
        // NOTES: Restrict on both smem and register
        constexpr uint32_t kNumChunks =
            kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes <= kNumReusableSmemBytes and kHidden <= 32 * kNumMaxRegistersForBuffer ? 1 : 2;
        if constexpr (kTrace) {
            if (!sm_idx && !epilogue_thread_idx) {
                local.trace[4] = early_rows;
                local.trace[5] = kNumChunks;
            }
        }
        constexpr uint32_t kNumChunkBytes = kNumHiddenBytes / kNumChunks;
        constexpr uint32_t kNumChunkUint4 = kNumChunkBytes / sizeof(uint4);
        constexpr uint32_t kNumUint4PerLane = kNumChunkUint4 / 32;
        WEFT_STATIC_ASSERT(kHidden % kNumChunks == 0, "Hidden must be divisible by number of chunks");
        WEFT_STATIC_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumHiddenBytes / kNumChunks <= kNumReusableSmemBytes, "Hidden is too large");
        WEFT_STATIC_ASSERT(kNumChunkBytes % 16 == 0, "Combine chunk must be TMA-aligned (16 bytes)");
        WEFT_STATIC_ASSERT(kNumChunkBytes % sizeof(uint4) == 0, "Combine chunk must be divisible by 16 bytes");
        WEFT_STATIC_ASSERT(kNumChunkUint4 % 32 == 0, "Combine chunk must be a multiple of 32 16-byte elements (one per lane)");
        WEFT_STATIC_ASSERT(kNumTopk <= 32u, "Top-k must fit in a single warp");

        // Verify combined shared memory budget at runtime
        WEFT_DEVICE_ASSERT(kNumChunkSlots * kNumEpilogueWarps * kNumChunkBytes <= kNumReusableSmemBytes);

        // Per-warp buffer: 2 stage load buffers + 1 store buffer
        const auto combine_load_buffer = utils::PatternVisitor([&](const uint32_t& i) {
            return math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + i * kNumEpilogueWarps) * kNumChunkBytes);
        });
        const auto combine_store_buffer  = math::advance_ptr<uint4>(smem_buffer, (epilogue_warp_idx + kNumEpilogueWarps * 2) * kNumChunkBytes);

        // Per-warp barriers
        auto combine_load_barriers = utils::PatternVisitor([&](const uint32_t& i) {
            return &shared_storage.combine_barriers[i + epilogue_warp_idx * 2];
        });

        uint32_t combine_phase = 0;
        uint32_t load_stage_idx = 0;

        WEFT_STATIC_ASSERT(kNumRanks <= kNumEpilogueThreads, "Insufficient threads for combine readiness");

        if constexpr (kShared)
            ptx::sync_aligned(kNumEpilogueThreads, kEpilogueFullBarrierIdx);
        else
            finish_routed(epilogue_thread_idx);

        if constexpr (kCombineGroups) {
            decode::combine<kHidden, kNumTopk, kNumExpertsPerRank, kNumSMs, kNumEpilogueWarps, kCombineGroups>(
                buffer, y, num_tokens, epilogue_warp_idx, epoch);
        } else for (uint32_t token_chunk_idx = early_rows * kNumChunks + epilogue_warp_idx * kNumSMs + sm_idx;
                    token_chunk_idx < num_tokens * kNumChunks; token_chunk_idx += kNumSMs * kNumEpilogueWarps) {
            const uint32_t token_idx = token_chunk_idx / kNumChunks;
            const uint32_t chunk_idx = token_chunk_idx % kNumChunks;

            // Read top-k slot indices: each lane reads one slot, then broadcast via exchange
            const int stored_topk_slot_idx = lane_idx < kNumTopk ?
                static_cast<int>(buffer.input_topk_idx_buffer.get_base_ptr<int64_t>()[token_idx * kNumTopk + lane_idx]) :
                -1;
            const uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);

            // Wait for the ranks of the selected experts to finish their L2 writes
            const bool is_routed = lane_idx < kNumTopk and stored_topk_slot_idx >= 0;
            const auto peer_ready_ptr = workspace.get_combine_ready_grid_idx_ptr(
                is_routed ? static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank : 0);
            comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or ptx::ld_acq_sys(peer_ready_ptr) == epoch); },
                             [&]() { printf("WeftMoE combine peers timeout: rank=%u, token=%u\n", sym_buffer.rank_idx, token_idx); });
            // Each lane acquires its peer. Order those stores before the elected TMA reader.
            __syncwarp();
            ptx::fence_async_global();

            if constexpr (kTrace)
                if (!chunk_idx) trace_reduction(token_idx, false);
            const uint32_t chunk_byte_offset = chunk_idx * kNumChunkBytes;

            // Move mask and load
            uint32_t mask = total_mask;
            const auto move_mask_and_load = [&](const uint32_t& i) {
                if (mask) {
                    // Reduce routed slots in ascending order.
                    const uint32_t slot_idx = __ffs(mask) - 1;
                    mask &= mask - 1;

                    // Load
                    if (cute::elect_one_sync()) {
                        const auto src_ptr = math::advance_ptr<uint8_t>(
                            buffer.combine_token_buffer.get_rank_buffer(slot_idx)
                                                .get_data_buffer(token_idx).get_base_ptr(),
                            chunk_byte_offset);
                        ptx::tma_load_1d(combine_load_buffer[i], src_ptr, combine_load_barriers[i], kNumChunkBytes);
                        ptx::mbarrier_arrive_and_set_tx(combine_load_barriers[i], kNumChunkBytes);
                    }
                    __syncwarp();
                    return true;
                }
                return false;
            };

            // Load the first selection
            bool do_reduce = move_mask_and_load(load_stage_idx);

            // Accumulate all top-k contributions for this chunk in float registers
            float2 reduced[kNumUint4PerLane * kNumElemsPerUint4] = {};
            while (do_reduce) {
                // Prefetch next top-k into the buffer while current is being accumulated
                do_reduce = move_mask_and_load(load_stage_idx ^ 1);

                // Accumulate
                combine_load_barriers[load_stage_idx]->wait(combine_phase);
                #pragma unroll
                for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                    const auto uint4_values = combine_load_buffer[load_stage_idx][j * 32 + lane_idx];
                    const auto bf16_values = reinterpret_cast<const nv_bfloat162*>(&uint4_values);
                    #pragma unroll
                    for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                        ptx::accumulate(reduced[j * kNumElemsPerUint4 + l], bf16_values[l]);
                }
                cutlass::arch::fence_view_async_shared();
                combine_phase ^= load_stage_idx;
                load_stage_idx ^= 1;
            }

            // Cast
            #pragma unroll
            for (uint32_t j = 0; j < kNumUint4PerLane; ++ j) {
                uint4 casted;
                auto casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                #pragma unroll
                for (uint32_t l = 0; l < kNumElemsPerUint4; ++ l)
                    casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumElemsPerUint4 + l]);

                // Wait share memory release and write
                if (j == 0) {
                    ptx::tma_store_wait<0>();
                    __syncwarp();
                }
                ptx::st_shared(combine_store_buffer + j * 32 + lane_idx,
                               casted.x, casted.y, casted.z, casted.w);
            }
            __syncwarp();

            // TMA store the token chunk
            if (cute::elect_one_sync()) {
                cute::tma_store_fence();
                ptx::tma_store_1d(
                    math::advance_ptr(y, static_cast<uint64_t>(token_idx) * kNumHiddenBytes + chunk_byte_offset),
                    combine_store_buffer, kNumChunkBytes);
                cute::tma_store_arrive();
            }
            __syncwarp();
            if constexpr (kTrace)
                if (!chunk_idx) trace_reduction(token_idx, true);
        }
    }
#else
    if (blockIdx.x == 0 and threadIdx.x == 0)
        WEFT_DEVICE_ASSERT(false and "This kernel only support sm_100f");
#endif
}

} // namespace weftmoe::sm100
