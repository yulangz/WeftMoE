#pragma once
#include "fused/mma/expert_gemm.cuh"
#include "fused/ptx/tma.cuh"

#include "backward_comm.cuh"
#ifdef WEFT_ORDERED_GRADIENT
#include "fused/comm/ordered_grad.cuh"
#endif
#include "backward_quant.cuh"
#include "backward_wgrad.cuh"

namespace weftmoe::sm100 {
struct DgradMaps {
    cute::TmaDescriptor dy, w, sdy, sw, dx;
};
struct UpperWeights {
    cute::TmaDescriptor w2, sf2, w1, sf1;
};
#ifdef WEFT_USE_GIN
// Both windows contribute to one expert K reduction. Copy aligned panels before the scheduler reads them.
template <bool FP4, int H, int I, int E, int Ranks>
CUTLASS_DEVICE void merge_windows(const BackwardRail &rail, const BackwardIO &io, const DgradState &g, int *ends) {
    if (!rail.windows[1].connection) return;
    const int warp = blockIdx.x * 16 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int stride = gridDim.x * 16;
    for (int e = warp; e < E; e += stride)
        if (!lane) ends[e] = rail.windows[0].ends[e] + rail.windows[1].ends[e];
    for (int win = 0; win < 2; ++win) {
        const auto &w = rail.windows[win];
        const auto *other = rail.windows[1 - win].ends;
        for (int r = warp; r < w.saved_rows; r += stride) {
            int lo = 0, hi = E - 1;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (r < w.ends[mid]) hi = mid; else lo = mid + 1;
            }
            int d = r + (win ? other[lo] : (lo ? other[lo - 1] : 0));
            auto copy = [&](void *dst, const void *src, int width) {
                auto *out = static_cast<uint4 *>(dst) + int64_t(d) * (width / 16);
                auto *in = static_cast<const uint4 *>(src) + int64_t(r) * (width / 16);
                for (int c = lane; c < width / 16; c += 32) out[c] = in[c];
            };
            auto *x = reinterpret_cast<uint8_t *>(const_cast<cutlass::bfloat16_t *>(io.x));
            copy(x, w.saved_x, FP4 ? H / 2 : H * 2);
            if constexpr (FP4)
                copy(x + int64_t(io.rows) * (H / 2), w.saved_x + w.saved_rows * (H / 2), H / 16);
            copy(const_cast<cutlass::bfloat16_t *>(g.ab), w.saved_ab, I * 4);
            if (!lane) {
                const_cast<float *>(g.gate)[d] = w.saved_gates[r];
                int orig = w.saved_origins[r];
                const_cast<int *>(io.origins)[d] = orig < 0 ? -1 : orig + win * io.capacity * io.topk * Ranks;
            }
        }
    }
}
#endif
template <bool FP4, int N, int I, int Experts, int SMs, int M, int K, int Stages, int Ranks, bool Affinity,
          int FC2Left, int FC1Left, int GradBytes = 0>
CUTLASS_GLOBAL
__launch_bounds__(512, 1) void backward(int *ends, uint32_t *counters, const __grid_constant__ DgradMaps first,
                                        const __grid_constant__ DgradMaps second, const __grid_constant__ DgradState g,
                                        const __grid_constant__ BackwardIO io, const __grid_constant__ DgradMaps dw2,
                                        const __grid_constant__ DgradMaps dw1,
                                        const __grid_constant__ BackwardQuant quant,
                                        const __grid_constant__ UpperWeights upper, const uint8_t *sm_domains,
                                        const __grid_constant__ BackwardRail rail,
                                        const __grid_constant__ GradientTargets<GradBytes ? 2 * Experts : 0> targets) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    using Barrier = cutlass::arch::ClusterTransactionBarrier;
    using Allocator = cute::TMEM::Allocator2Sm;
    using Element = std::conditional_t<FP4, uint8_t, cutlass::bfloat16_t>;
    constexpr uint32_t bytes_k = FP4 ? K / 2 : K;
    // For odd cluster counts the scheduler skips the unused tail ticket.
    constexpr sched::ScheduleColumns columns(I, N, Affinity);
    constexpr int fc2_ready_count = (I + 255) / 256 * 2;
    constexpr int tmem_cols = ExpertTile<FP4, M, K>::tmem_cols;
    static_assert(!FP4 || M == 128);
    constexpr int groups = 2, compute_warp = 4, epi_warp = compute_warp + 4;
    constexpr int epilogue_threads = 128 * groups;
    // NVFP4 reuses the activation transpose buffer. BF16 stages 64 rows (16 KiB)
    // at a time so the M256 tile still fits with four operand stages.
    constexpr int return_rows = FP4 ? M : 64;
    constexpr int return_bytes = return_rows * 128 * sizeof(cutlass::bfloat16_t);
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
    struct MainTile {
        alignas(1024) Element smem_a[Stages][M / 2 * bytes_k];
        alignas(1024) Element smem_b[Stages][128 * bytes_k];
        uint32_t smem_sfa[Stages][FP4 ? 128 * K / 64 : 1], smem_sfb[Stages][FP4 ? 128 * K / 64 : 1];
        alignas(1024) cutlass::bfloat16_t output[M * 128];
        alignas(16) uint8_t transpose[FP4 ? groups * sizeof(ActivationStripe) : return_bytes];
#ifdef WEFT_GIN_DY_PIPE
        static_assert(FP4 && Stages == 9);
        alignas(128) uint8_t gather_scratch[2 * sizeof(DyPipePanel)];
#else
        alignas(128) uint8_t gather_scratch[FP4 ? 24 * 1024 : 8 * (N % 1024 == 0 ? 1024 : N % 512 == 0 ? 512 : 256)];
#endif
    };
    // After the last dGrad tile, both the dY gather and the dX return
    // buffers can be recycled for a fifth BF16 operand stage.
    constexpr int dw_stages = 5;
    struct WeightTile {
        alignas(1024) Element smem_a[dw_stages][M / 2 * bytes_k];
        alignas(1024) Element smem_b[dw_stages][128 * bytes_k];
        alignas(1024) cutlass::bfloat16_t output[M * 128];
    };
    struct WeightPipe {
        Barrier full_barriers[dw_stages], empty_barriers[dw_stages], gathered;
    };
    struct Empty {};
    struct Storage {
        union {
            MainTile main;
            std::conditional_t<FP4, Empty, WeightTile> dw;
        };
        Pipes pipe;
        std::conditional_t<FP4, Empty, WeightPipe> dw_pipe;
        Barrier gather_barriers[8], returned;
#ifdef WEFT_GIN_FUSED_RETURN
        Barrier pack_barriers[4];
#endif
        Barrier task_full[2], task_empty[2];
        sched::TaskInfo tasks[2];
        uint32_t tmem;
    };
    static_assert(sizeof(Storage) <= 232448);
    extern __shared__ __align__(1024) uint8_t memory[];
    auto &s = *reinterpret_cast<Storage *>(memory);
    const int warp = cutlass::canonical_warp_idx_sync(), lane = ptx::get_lane_idx();
    const int peer = cute::block_rank_in_cluster();
    auto &tile = s.main;
    s.pipe.init();
    if constexpr (!FP4) {
        if (threadIdx.x < dw_stages) {
            s.dw_pipe.full_barriers[threadIdx.x].init(4);
            s.dw_pipe.empty_barriers[threadIdx.x].init(1);
        }
        if (!threadIdx.x)
            s.dw_pipe.gathered.init(128);
    }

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
    // Publish row dY as soon as dGrad can read it. dW waits for the column operands separately.
    const int blocks = io.rows / 128;
    auto *activation_ready = counters + 4;
    auto *dy_ready = activation_ready + blocks;
    auto *dw_ticket = dy_ready + blocks;

    auto *dyt_ready = FP4 ? dw_ticket + 1 : nullptr;
    auto *x_ready = FP4 ? dyt_ready + blocks : nullptr;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < 5 + (FP4 ? 4 : 2) * blocks; j += gridDim.x * blockDim.x)
        counters[j] = 0;
    layout::Workspace workspace{};
    workspace.signals = reinterpret_cast<layout::MegaMoESignals *>(io.peers[io.rank]);
#ifdef WEFT_GIN_DY_EXACT
    static_assert(FP4);
    if (!blockIdx.x && !threadIdx.x)
        exact_dy::init<N>(rail.windows[0]);
#endif
#ifdef WEFT_USE_GIN
    merge_windows<FP4, N, I, Experts, Ranks>(rail, io, g, ends);
#endif
    comm::grid_sync<SMs, 1>(workspace, blockIdx.x, threadIdx.x, [] { __syncthreads(); });
    if (warp < compute_warp) {
        BackwardComm<Ranks, SMs> comm(io);
        comm.template dispatch_dy<N>(rail);
        if constexpr (FP4) {
            pack_backward_input<N>(
                reinterpret_cast<void *>(io.dy_peers[io.rank] + io.x_offset), quant.dy_t, io.rows, quant.sdy,
                tile.gather_scratch, quant.dy, [&](int row) { return comm.template dy_source<N>(row); }, s.gather_barriers,
                dy_ready, dyt_ready);
            if constexpr (2 * I >= N)
                prepare_fp4_x<N, 128, 3>(io, quant.x_t, reinterpret_cast<FP4XRow *>(tile.gather_scratch), x_ready);
        } else {
            comm.template gather_bf16<N>(dy_ready, tile.gather_scratch, s.gather_barriers);
            cutlass::arch::fence_view_async_shared();
            s.dw_pipe.gathered.arrive();
        }
    } else if constexpr (FP4 && 2 * I < N) {
        if (warp >= epi_warp)
            prepare_fp4_x<N, epilogue_threads, 4>(io, quant.x_t, reinterpret_cast<FP4XRow *>(tile.output), x_ready);
    }
    ptx::fence_async_global();

    layout::Workspace unused{};
    sched::MegaMoEScheduler<M, 128, K, columns.first, N, columns.second, 2 * I, Experts, SMs, 1, 1, columns.domains, false, false, 0>
        scheduler(unused, s.task_full, s.task_empty, s.tasks);
    bool entered_wgrad = false;
    const int loader = warp - compute_warp;
    auto load = [&](const sched::TaskInfo &task, unsigned &stage, unsigned &phase) {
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
        if (!fc2 && !dw && loader == 0)
            wait_ready(activation_ready + row / 128, fc2_ready_count);
        if (dw) {
            if (loader == int(dw_fc2))
                acquire_wgrad_panels(activation_ready, task, fc2_ready_count);
            else if (dw_fc2)
                acquire_wgrad_panels(FP4 ? dyt_ready : dy_ready, task, dy_count);
            else if constexpr (FP4)
                acquire_wgrad_panels(x_ready, task, dy_count);
        }

        if constexpr (!FP4) {
            if (dw) {
                if (!entered_wgrad) {
                    // Both CTA-local producers must finish before TMA overwrites
                    // their scratch. Neither one waits on the dW loaders.
                    s.returned.wait(0);
                    s.dw_pipe.gathered.wait(0);
                    cutlass::arch::fence_view_async_shared();
                    stage = phase = 0;
                    entered_wgrad = true;
                }
                for (int k = 0; k < task.shape_k; k += K) {
                    s.dw_pipe.empty_barriers[stage].wait(phase ^ 1);
                    if (cute::elect_one_sync()) {
                        auto *barrier = &s.dw_pipe.full_barriers[stage];
                        load_wgrad<false, N, I, M, K>(task, s.dw, map, barrier, loader, peer, stage,
                                                       task.pool_block_idx + k);
                        const auto bytes = loader ? sizeof(s.dw.smem_b[0]) : sizeof(s.dw.smem_a[0]);
                        if (!peer)
                            barrier->arrive_and_expect_tx(2 * bytes);
                        else
                            barrier->arrive(0u);
                    }
                    __syncwarp();
                    if (++stage == dw_stages) {
                        stage = 0;
                        phase ^= 1;
                    }
                }
                return;
            }
        }
        for (int k = 0; k < task.shape_k; k += K) {
            s.pipe.empty_barriers[stage].wait(phase ^ 1);
            if (cute::elect_one_sync()) {
                auto *barrier = &s.pipe.full_barriers[stage];
                if (FP4 && dw) {
                    load_wgrad<FP4, N, I, M, K>(task, tile, map, barrier, loader, peer, stage,
                                                task.pool_block_idx + k);
                } else if (loader == 0) {
                    const auto start = row + peer * task.get_umma_aligned_valid_m() / 2;
                    tma::copy<bytes_k, M / 2, FP4 ? K / 2 : 128>(&map.dy, barrier, tile.smem_a[stage], FP4 ? k / 2 : k,
                                                                 start, 2);
                    if constexpr (FP4)
                        tma::copy_nd<128, 1, 0, uint32_t, 3>(&map.sdy, barrier, tile.smem_sfa[stage], 2, 0, k / 64,
                                                             row / 128);
                } else if constexpr (FP4) {
                    const int width = fc2 ? I : N;
                    const int left = fc2 ? FC2Left : FC1Left;
                    const bool high = Affinity && left < width && channel >= left;
                    const int col = high ? channel - left : channel;
                    const int local_width = high ? width - left : left;
                    auto *w = high ? (fc2 ? &upper.w2 : &upper.w1) : &map.w;
                    auto *sf = high ? (fc2 ? &upper.sf2 : &upper.sf1) : &map.sw;
                    tma::copy_nd<bytes_k, 128, K / 2, Element, 3>(w, barrier, tile.smem_b[stage], 2, k / 2, col,
                                                                  expert);
                    tma::copy_nd<128, 1, 0, uint32_t, 3>(sf, barrier, tile.smem_sfb[stage], 2, 0, k / 64,
                                                         expert * (local_width / 128) + col / 128);
                } else {
                    // W2 has two K segments. W1 has four (gate-low,
                    // gate-high, up-low, up-high), visited in original K order.
                    const int span = fc2 ? N / 2 : I / 2;
                    const bool high = Affinity && (k / span) % 2;
                    const int local_k = Affinity ? k / (2 * span) * span + k % span : k;
                    auto *w = high ? (fc2 ? &upper.w2 : &upper.w1) : &map.w;
                    tma::copy_nd<128, K, 128, Element, 3>(w, barrier, tile.smem_b[stage], 2, channel, local_k, expert);
                }
                const auto bytes = loader == 0 ? sizeof(tile.smem_a[0]) : sizeof(tile.smem_b[0]);
                if (!peer)
                    barrier->arrive_and_expect_tx(2 * (bytes + (FP4 ? sizeof(tile.smem_sfa[0]) : 0)));
                else
                    barrier->arrive(0u);
            }
            __syncwarp();
            if (++stage == Stages) {
                stage = 0;
                phase ^= 1;
            }
        }
    };
    auto reserve = [&]() {
        schedule_backward<N, I, Experts, M>(scheduler, sm_domains, ends, counters, dw_ticket);
    };
    unsigned iteration = 0;
    auto epilogue = [&](const sched::TaskInfo &task) {
        const bool dw = task.is_wgrad();
        const bool dw_fc2 = task.block_phase == sched::BlockPhase::Weight2;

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
        auto *output = tile.output;
        if constexpr (!FP4) {
            if (dw)
                output = s.dw.output;
        }
        auto *segment = output + first_row * 64;
        const int local_tid = (epi % 4) * 32 + lane;
        if (!epi)
            ptx::tma_store_wait<0>();
        ptx::sync_aligned(epilogue_threads, 1);
        read_gradient_tile<FP4, M>(
            output, acc, rows, epi % 4, lane,
            dw ? (dw_fc2 ? quant.sdy * quant.su : quant.sdab * quant.sx)
               : (task.block_phase == sched::BlockPhase::Linear1 ? quant.sdy * quant.sw2 : quant.sdab * quant.sw1),
            first_row);
        ptx::tcgen05_before_thread_sync();
        s.pipe.tmem_empty_barriers[acc].arrive(0u);
        ptx::sync_aligned(epilogue_threads, 1);

        if (dw) {
            if constexpr (GradBytes != 0) {
                static_assert(GradBytes == 2 || GradBytes == 4);
                using Grad = std::conditional_t<GradBytes == 4, float, cutlass::bfloat16_t>;
                const auto addr = targets.words[1 + (dw_fc2 ? Experts : 0) + expert];
                const unsigned width = dw_fc2 ? I : N;
                const auto remote = io.remote_dw ? io.remote_dw[expert] : 0;
                const auto offset = task.m_block_idx * M * width;
                if (remote) {
                    // This expert belongs to the other rank. Send only this
                    // microbatch's rounded contribution to its exchange slot.
                    auto *mailbox = reinterpret_cast<cutlass::bfloat16_t *>(remote) + (dw_fc2 ? 2 * I * N : 0);
                    add_gradient_rows<M, epilogue_threads>(mailbox + offset, output, width, channel, task.valid_m,
                                                           epi * 32 + lane, true);
                } else {
                    auto *dest = reinterpret_cast<Grad *>(addr) + offset;
                    add_gradient_rows<M, epilogue_threads>(dest, output, width, channel, task.valid_m,
                                                           epi * 32 + lane, targets.words[0] != 0);
                }
                // The next epilogue rendezvous protects reuse of s.dw.output.
            } else if (!epi && cute::elect_one_sync()) {
                auto *desc = dw_fc2 ? &dw2.dx : &dw1.dx;
                unsigned dest = expert * (dw_fc2 ? N : 2 * I) + task.m_block_idx * M;
                store_gradient_rows<M>(desc, output, channel, dest, task.valid_m);
            }
            return;
        }

        if (task.block_phase == sched::BlockPhase::Linear1) {
            if (channel < I)
                backward_activation<FP4, M, I>(g, segment, row + first_row, channel, rows, local_tid, quant,
                                               reinterpret_cast<ActivationStripe *>(tile.transpose) +
                                                   (FP4 ? group : 0));
            ptx::fence_async_global();
            ptx::sync_aligned(epilogue_threads, 1);
            if (!epi && !lane)
                for (unsigned r = 0; r < task.valid_m; r += 128)
                    ptx::red_add_rel(activation_ready + (row + r) / 128, 1u);
            return;
        }

        if (channel < N) {
            static_assert(sizeof(tile.transpose) >= return_bytes);
            auto return_chunk = [&](int first, int count) {
                BackwardComm<Ranks, SMs>::template return_tile_bulk<N, I>(
                    io, g.partial, row + first, channel, count, epi * 32 + lane,
                    reinterpret_cast<uint4 *>(tile.transpose), true, [&](int r, int col) {
                        return *reinterpret_cast<const uint4 *>(tile.output + expert_output_offset<M>(first + r, col));
                    });
            };
            if constexpr (FP4) {
                return_chunk(0, task.valid_m);
            } else {
                for (int first = 0; first < M && first < task.valid_m; first += return_rows) {
                    // Every issuer must finish its bulk group before any warp refills scratch.
                    if (first)
                        ptx::sync_aligned(epilogue_threads, 1);
                    return_chunk(first, min(return_rows, int(task.valid_m) - first));
                }
            }
        }
        ptx::sync_aligned(epilogue_threads, 1);
    };
    auto combine = [&]() {
        BackwardComm<Ranks, SMs> comm(io);
#if defined(WEFT_ORDERED_GRADIENT)
        return_ordered_gradients<N>(rail, comm);
#elif defined(WEFT_GIN_FUSED_RETURN)
        static_assert(FP4 && 4 * 8192 <= sizeof(tile.gather_scratch));
        return_gradients<N, true, 8192>(rail, comm, tile.gather_scratch, s.pack_barriers);
#elif defined(WEFT_USE_GIN)
        return_gradients<N, true>(rail, comm);
#else
        comm.template combine<N, Experts * Ranks>();
#endif
    };
    constexpr auto format = FP4 ? ExpertFormat::NVFP4 : ExpertFormat::BF16;
    run_expert_pipeline<format, M, K, Stages, true>(scheduler, s, s.pipe, load, reserve, epilogue, combine, s.returned);
    if (warp == epi_warp)
        ptx::tma_store_wait<0>();
    cute::cluster_sync();
    if (warp == epi_warp)
        Allocator().free(0, tmem_cols);
#endif
}
} // namespace weftmoe::sm100
