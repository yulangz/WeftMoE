#pragma once
#include "fused/mma/expert_gemm.cuh"
#include "fused/ptx/tma.cuh"

#include "backward_comm.cuh"
#include "backward_quant.cuh"
#include "backward_wgrad.cuh"

namespace weftmoe::sm100 {
struct DgradMaps {
    cute::TmaDescriptor dy, w, sdy, sw, dx;
};
struct UpperWeights {
    cute::TmaDescriptor w2, sf2, w1, sf1;
};
template <bool FP4, int N, int I, int Experts, int SMs, int M, int K, int Stages, int Ranks, bool Affinity,
          int FC2Left, int FC1Left>
CUTLASS_GLOBAL
__launch_bounds__(512, 1) void backward(const int *ends, uint32_t *counters, const __grid_constant__ DgradMaps first,
                                        const __grid_constant__ DgradMaps second, const __grid_constant__ DgradState g,
                                        const __grid_constant__ BackwardIO io, const __grid_constant__ DgradMaps dw2,
                                        const __grid_constant__ DgradMaps dw1,
                                        const __grid_constant__ BackwardQuant quant,
                                        const __grid_constant__ UpperWeights upper, const uint8_t *sm_domains) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    using Element = std::conditional_t<FP4, uint8_t, cutlass::bfloat16_t>;
    constexpr uint32_t bytes_k = FP4 ? K / 2 : K;
    // For odd cluster counts the scheduler skips the unused tail ticket.
    constexpr int unit = Affinity && I > 256 && N > 256 ? 512 : 256;
    constexpr uint32_t padded_n = (N + unit - 1) / unit * unit;
    constexpr uint32_t first_n = (I + unit - 1) / unit * unit;
    constexpr int domains = padded_n % 512 == 0 && first_n % 512 == 0 ? 2 : 1;
    constexpr int fc2_ready_count = (I + 255) / 256 * 2;
    constexpr int tmem_cols = ExpertTile<FP4, M, K>::tmem_cols;
    static_assert(!FP4 || M == 128);
    constexpr int groups = 2, compute_warp = 4, epi_warp = compute_warp + 4;
    constexpr int epilogue_threads = 128 * groups;
    struct Pipes {
        Barrier full_barriers[Stages], empty_barriers[Stages], tmem_full_barriers[2], tmem_empty_barriers[2];
        CUTLASS_DEVICE void init() {
            if (threadIdx.x < Stages) {
                full_barriers[threadIdx.x].init(4);
                empty_barriers[threadIdx.x].init(1);
            }
            if (threadIdx.x < 2) {
                tmem_full_barriers[threadIdx.x].init(1);
                tmem_empty_barriers[threadIdx.x].init(2 * epilogue_threads);
            }
        }
    };
    struct Storage {
        alignas(1024) Element smem_a[Stages][M / 2 * bytes_k];
        alignas(1024) Element smem_b[Stages][128 * bytes_k];
        uint32_t smem_sfa[Stages][FP4 ? 128 * K / 64 : 1], smem_sfb[Stages][FP4 ? 128 * K / 64 : 1];
        alignas(1024) cutlass::bfloat16_t output[M * 128];
        Pipes pipe;
        alignas(16) uint8_t transpose[FP4 ? groups * sizeof(ActivationStripe) : 1];
        alignas(128) uint8_t gather_scratch[FP4 ? 24 * 1024 : 8 * (N % 1024 == 0 ? 1024 : N % 512 == 0 ? 512 : 256)];
        Barrier gather_barriers[8], returned;
        Barrier task_full[2], task_empty[2];
        sched::TaskInfo tasks[2];
        uint32_t tmem;
    };
    extern __shared__ __align__(1024) uint8_t memory[];
    auto &s = *reinterpret_cast<Storage *>(memory);
    const int warp = cutlass::canonical_warp_idx_sync(), lane = ptx::get_lane_idx();
    const int peer = cute::block_rank_in_cluster();
    s.pipe.init();

    if (threadIdx.x < 8)
        s.gather_barriers[threadIdx.x].init(1);
    if (threadIdx.x == 0)
        s.returned.init(epilogue_threads);

    if (threadIdx.x < 2) {
        s.task_full[threadIdx.x].init(1);
        s.task_empty[threadIdx.x].init(2 * epilogue_threads);
    }
    cutlass::arch::fence_barrier_init();
    __syncthreads();
    cute::cluster_sync();
    if (warp == epi_warp)
        Allocator().allocate(tmem_cols, &s.tmem);
    cute::cluster_sync();
    // Four scheduler counters, followed by per-row readiness, a dW ticket,
    // and (NVFP4 only) the two grid-wide quantization completion counters.
    const int blocks = io.rows / 128;
    auto *activation_ready = counters + 4;
    auto *dy_ready = activation_ready + blocks;
    auto *dw_ticket = dy_ready + blocks;

    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < 5 + 2 * blocks + (FP4 ? 2 : 0); j += gridDim.x * blockDim.x)
        counters[j] = 0;
    layout::Workspace workspace{};
    workspace.signals = reinterpret_cast<layout::MegaMoESignals *>(io.peers[io.rank]);
    comm::grid_sync<SMs, 1>(workspace, blockIdx.x, threadIdx.x, [] { __syncthreads(); });
    if (warp < compute_warp) {
        BackwardComm<Ranks, SMs> comm(io);
        comm.template stage_dy<N>();
        if constexpr (FP4) {
            pack_backward_input<N>(
                reinterpret_cast<void *>(io.dy_peers[io.rank] + io.x_offset), quant.dy_t, io.rows, quant.sdy,
                s.gather_scratch, quant.dy, [&](int row) { return comm.template dy_source<N>(row); }, s.gather_barriers,
                dy_ready);
            ptx::fence_async_global();
            ptx::sync_aligned(128, 3);
            if (!threadIdx.x)
                ptx::red_add_rel(dw_ticket + 2, 1u);
        } else {
            comm.template gather_bf16<N>(dy_ready, s.gather_scratch, s.gather_barriers);
        }
    } else if constexpr (FP4) {
        if (warp >= epi_warp) {
            pack_backward_input<N>(io.x, quant.x_t, io.rows, quant.sx, s.output);
            ptx::fence_async_global();
            ptx::sync_aligned(256, 4);
            if (threadIdx.x == epi_warp * 32)
                ptx::red_add_rel(dw_ticket + 1, 1u);
        }
    }
    ptx::fence_async_global();

    layout::Workspace unused{};
    sched::MegaMoEScheduler<M, 128, K, first_n, N, padded_n, 2 * I, Experts, SMs, 1, 1, domains, false, false, 0>
        scheduler(unused, s.task_full, s.task_empty, s.tasks);
    sched::TaskInfo task;
    const int loader = warp - compute_warp;
    if (loader >= 0 && loader < 2) {
        uint32_t stage = 0, phase = 0;
        while (scheduler.get_next_task(task)) {
            const uint32_t expert = task.local_expert_idx;
            const uint32_t row = (expert ? ends[expert - 1] : 0) + task.m_block_idx * M;
            const uint32_t channel = (task.n_cluster_idx * 2 + peer) * 128;
            const bool fc2 = task.block_phase == sched::BlockPhase::Linear1;
            const bool dw = task.is_wgrad();
            const bool dw_fc2 = task.block_phase == sched::BlockPhase::Weight2;
            const auto &map = dw ? (dw_fc2 ? dw2 : dw1) : (fc2 ? first : second);
            constexpr int dy_count = FP4 ? 2 * (N / 128) : 16;
            auto wait_ready = [](const uint32_t *ptr, unsigned target) {
                while (ptx::ld_acq(ptr) < target) {
                }
                ptx::fence_async_global();
            };

            if (fc2 && loader == 0)
                for (unsigned r = row; r < row + task.valid_m; r += 128)
                    wait_ready(dy_ready + r / 128, dy_count);
            if constexpr (FP4)
                if (dw && !dw_fc2 && loader == 1)
                    wait_ready(dw_ticket + 1, SMs);

            if (!fc2 && !dw && loader == 0)
                wait_ready(activation_ready + row / 128, fc2_ready_count);
            bool all_activation_ready = false, all_dy_ready = false;

            if (dw && loader == int(dw_fc2)) {
                bool ready = true;
                for (int k = lane * 128; k < task.shape_k; k += 32 * 128)
                    ready &= ptx::ld_acq(activation_ready + (task.pool_block_idx + k) / 128) >= fc2_ready_count;
                all_activation_ready = __all_sync(0xffffffff, ready);
                if (all_activation_ready)
                    ptx::fence_async_global();
            }
            if constexpr (FP4)
                if (dw_fc2 && loader == 0) {
                    all_dy_ready = ptx::ld_acq(dw_ticket + 2) == SMs;
                    if (all_dy_ready)
                        ptx::fence_async_global();
                }

            for (int k = 0; k < task.shape_k; k += K) {

                if (k % 128 == 0) {
                    auto block = (task.pool_block_idx + k) / 128;
                    if (dw_fc2 && loader == 0 && !all_dy_ready)
                        wait_ready(dy_ready + block, dy_count);
                    if (dw && loader == int(dw_fc2) && !all_activation_ready)
                        wait_ready(activation_ready + block, fc2_ready_count);
                }

                s.pipe.empty_barriers[stage].wait(phase ^ 1);
                if (cute::elect_one_sync()) {
                    auto *barrier = &s.pipe.full_barriers[stage];
                    if (dw) {
                        load_wgrad<FP4, N, I, M, K>(task, s, map, barrier, loader, peer, stage,
                                                    task.pool_block_idx + k);
                    } else if (loader == 0) {
                        const auto start = row + peer * task.get_umma_aligned_valid_m() / 2;
                        tma::copy<bytes_k, M / 2, FP4 ? K / 2 : 128>(&map.dy, barrier, s.smem_a[stage], FP4 ? k / 2 : k,
                                                                     start, 2);
                        if constexpr (FP4)
                            tma::copy_nd<128, 1, 0, uint32_t, 3>(&map.sdy, barrier, s.smem_sfa[stage], 2, 0, k / 64,
                                                                 row / 128);
                    } else if constexpr (FP4) {
                        const int width = fc2 ? I : N;
                        const int left = fc2 ? FC2Left : FC1Left;
                        const bool high = Affinity && left < width && channel >= left;
                        const int col = high ? channel - left : channel;
                        const int local_width = high ? width - left : left;
                        auto *w = high ? (fc2 ? &upper.w2 : &upper.w1) : &map.w;
                        auto *sf = high ? (fc2 ? &upper.sf2 : &upper.sf1) : &map.sw;
                        tma::copy_nd<bytes_k, 128, K / 2, Element, 3>(w, barrier, s.smem_b[stage], 2, k / 2, col,
                                                                      expert);
                        tma::copy_nd<128, 1, 0, uint32_t, 3>(sf, barrier, s.smem_sfb[stage], 2, 0, k / 64,
                                                             expert * (local_width / 128) + col / 128);
                    } else {
                        // W2 has two K segments. W1 has four (gate-low,
                        // gate-high, up-low, up-high), visited in original K order.
                        const int span = fc2 ? N / 2 : I / 2;
                        const bool high = Affinity && (k / span) % 2;
                        const int local_k = Affinity ? k / (2 * span) * span + k % span : k;
                        auto *w = high ? (fc2 ? &upper.w2 : &upper.w1) : &map.w;
                        tma::copy_nd<128, K, 128, Element, 3>(w, barrier, s.smem_b[stage], 2, channel, local_k, expert);
                    }
                    const auto bytes = loader == 0 ? sizeof(s.smem_a[0]) : sizeof(s.smem_b[0]);
                    if (!peer)
                        barrier->arrive_and_expect_tx(2 * (bytes + (FP4 ? sizeof(s.smem_sfa[0]) : 0)));
                    else
                        barrier->arrive(0u);
                }
                __syncwarp();
                if (++stage == Stages) {
                    stage = 0;
                    phase ^= 1;
                }
            }
        }
    } else if (loader == 2 && !peer) {
        expert_gemm<FP4, M, K, Stages, !FP4, true>(scheduler, s, s.pipe);
    } else if (loader == 3 && !peer) {
        scheduler.template mainloop<I, N>(sm_domains, ends, counters,
                                                [&] { return claim_wgrad<N, I, Experts, M>(ends, dw_ticket); });
    } else if (warp >= epi_warp) {
        unsigned iteration = 0;
        bool returned = false;
        while (scheduler.get_next_task(task)) {
            const bool dw = task.is_wgrad();
            const bool dw_fc2 = task.block_phase == sched::BlockPhase::Weight2;

            if (dw && !returned) {
                s.returned.arrive();
                returned = true;
            }

            const auto acc = iteration % 2;
            s.pipe.tmem_full_barriers[acc].wait((iteration++ / 2) & 1);
            ptx::tcgen05_after_thread_sync();
            scheduler.release_task_info();
            const int expert = task.local_expert_idx;
            const auto row = (expert ? ends[expert - 1] : 0) + task.m_block_idx * M;
            const uint32_t channel = (2 * task.n_cluster_idx + peer) * 128;
            const uint32_t epi = warp - epi_warp, group = epi / 4;
            const int first_row = group * (M / groups);
            const int rows = max(0, min(int(task.valid_m) - first_row, M / groups));
            auto *segment = s.output + first_row * 64;
            const int local_tid = (epi % 4) * 32 + lane;
            if (!epi)
                ptx::tma_store_wait<0>();
            ptx::sync_aligned(epilogue_threads, 1);
            read_gradient_tile<FP4, M>(
                s.output, acc, rows, epi % 4, lane,
                dw ? (dw_fc2 ? quant.sdy * quant.su : quant.sdab * quant.sx)
                   : (task.block_phase == sched::BlockPhase::Linear1 ? quant.sdy * quant.sw2 : quant.sdab * quant.sw1),
                first_row);
            ptx::tcgen05_before_thread_sync();
            s.pipe.tmem_empty_barriers[acc].arrive(0u);
            ptx::sync_aligned(epilogue_threads, 1);

            if (dw) {
                if (!epi && cute::elect_one_sync()) {
                    auto *desc = dw_fc2 ? &dw2.dx : &dw1.dx;
                    unsigned dest = expert * (dw_fc2 ? N : 2 * I) + task.m_block_idx * M;
                    store_gradient_rows<M>(desc, s.output, channel, dest, task.valid_m);
                }
                continue;
            }

            if (task.block_phase == sched::BlockPhase::Linear1) {
                if (channel < I)
                    backward_activation<FP4, M, I>(g, segment, row + first_row, channel, rows, local_tid, quant,
                                                   reinterpret_cast<ActivationStripe *>(s.transpose) +
                                                       (FP4 ? group : 0));
                ptx::fence_async_global();
                ptx::sync_aligned(epilogue_threads, 1);
                if (!epi && !lane)
                    for (unsigned r = 0; r < task.valid_m; r += 128)
                        ptx::red_add_rel(activation_ready + (row + r) / 128, 1u);
                continue;
            }

            if (channel < N)
                BackwardComm<Ranks, SMs>::template return_tile<N, I, M>(io, g, segment, row + first_row, channel, rows,
                                                                        local_tid);
            ptx::sync_aligned(epilogue_threads, 1);
        }

        if (!returned)
            s.returned.arrive();

    } else if (warp < compute_warp) {
        s.returned.wait(0);
        BackwardComm<Ranks, SMs> comm(io);
        if (io.tokens >= 0)
            comm.template combine<N, Experts * Ranks>();
        else
            comm.template sync<63>(); // GIN consumes the returned slots.
    }
    if (warp == epi_warp)
        ptx::tma_store_wait<0>();
    cute::cluster_sync();
    if (warp == epi_warp)
        Allocator().free(0, tmem_cols);
#endif
}
} // namespace weftmoe::sm100
