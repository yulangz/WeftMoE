#pragma once
#include "dgrad_swiglu.cuh"
#include "fused/layout/backward_rail.h"
#ifdef WEFT_USE_GIN
#include "fused/comm/backward_rail.cuh"
#ifdef WEFT_GIN_DY_EXACT
#include "fused/comm/exact_dy.cuh"
#endif
#endif
#include "fused/comm/barrier.cuh"

namespace weftmoe::sm100 {
struct BackwardIO {
    using BF = cutlass::bfloat16_t;
    const int64_t *peers, *dy_peers;
    const BF *dy, *x;
    BF *recv, *dx;
    float *dg;
    const int32_t *origins;
    const int64_t *routes64;
    const int32_t *routes32;
    int64_t x_offset, dx_offset, dg_offset;
    int rank, rows, tokens, capacity, topk;
    int64_t dy_stride, dy_inner;
    const int32_t *placement;
    const uintptr_t *remote_dw;
};

template <int Ranks, int SMs> struct BackwardComm {
    const BackwardIO &io;
    layout::Workspace workspace{};
    layout::SymBuffer<Ranks> sym{};
    int tid;
    CUTLASS_DEVICE BackwardComm(const BackwardIO &io, int64_t signal_offset = 0) : io(io), tid(threadIdx.x % 128) {
        sym.rank_idx = io.rank;
        sym.base = io.peers[io.rank];
        for (int r = 0; r < Ranks; ++r)
            sym.offsets[r] = io.peers[r] - sym.base;
        workspace.signals = reinterpret_cast<layout::MegaMoESignals *>(sym.base + signal_offset);
    }
    template <int Tag> CUTLASS_DEVICE void sync() {
        comm::nvlink_barrier<Ranks, SMs, 128, 0, Tag>(workspace, sym, blockIdx.x, tid,
                                                      [] { ptx::sync_aligned(128, 3); });
    }
    CUTLASS_DEVICE void grid_sync() {
        comm::grid_sync<SMs, 0>(workspace, blockIdx.x, tid, [] { ptx::sync_aligned(128, 3); });
    }
    template <int H> CUTLASS_DEVICE void copy_dy(uint4 *staging, int rows, int offset) {
        for (int64_t j = blockIdx.x * 128 + tid; j < int64_t(rows) * H / 8; j += SMs * 128) {
            int row = j / (H / 8), col = j % (H / 8);
            auto *src = io.dy + int64_t(row + offset) * io.dy_stride + col * 8 * io.dy_inner;
            if (io.dy_inner == 1 && (reinterpret_cast<uintptr_t>(src) % 16) == 0)
                staging[j] = *reinterpret_cast<const uint4 *>(src);
            else {
                alignas(16) cutlass::bfloat16_t v[8];
                for (int i = 0; i < 8; ++i)
                    v[i] = src[i * io.dy_inner];
                staging[j] = *reinterpret_cast<uint4 *>(v);
            }
        }
    }
    // Do not quantize dY on the source rank. dGrad and dW2 require independent
    // row and column scales computed from the same original BF16 values.
    template <int H> CUTLASS_DEVICE void dispatch_dy(const BackwardRail &rail) {
#ifdef WEFT_GIN_DY_EXACT
        exact_dy::dispatch<H, SMs>(rail, *this);
#elif defined(WEFT_USE_GIN)
        dispatch_gradient<SMs>(rail, H * sizeof(BackwardIO::BF), *this, [&](const BackwardWindow &w, uint8_t *dst, int offset) {
            copy_dy<H>(reinterpret_cast<uint4 *>(dst), w.rows, offset);
        });
#else
        copy_dy<H>(reinterpret_cast<uint4 *>(io.dy_peers[io.rank] + io.x_offset), io.tokens, 0);
        sync<61>();
#endif
    }
    template <int H> CUTLASS_DEVICE const __nv_bfloat16 *dy_source(int row) const {
        const int orig = io.origins[row], span = io.capacity * io.topk;
        if (orig < 0)
            return nullptr;
        return reinterpret_cast<const __nv_bfloat16 *>(io.dy_peers[orig / span] + io.x_offset) +
               int64_t(orig % span / io.topk) * H;
    }
    template <int H>
    CUTLASS_DEVICE void gather_bf16(uint32_t *ready, uint8_t *scratch,
                                    cutlass::arch::ClusterTransactionBarrier *barriers) {
        const int lane = tid % 32, warp = tid / 32;
        constexpr int bytes = H % 1024 == 0 ? 1024 : (H % 512 == 0 ? 512 : 256);
        const int slot = warp * 2 + lane;
        uint32_t phase = 0;
        constexpr int batch = 8;
        for (int start = blockIdx.x * batch; start < io.rows; start += SMs * batch) {
            for (int r = warp; r < batch; r += 4) {
                const int row = start + r, orig = io.origins[row];
                auto *dst = reinterpret_cast<uint8_t *>(io.recv + int64_t(row) * H);
                if (orig < 0) {
                    for (int j = lane; j < H / 8; j += 32)
                        reinterpret_cast<uint4 *>(dst)[j] = {};
                } else if (lane < 2) {
                    auto *src = reinterpret_cast<const uint8_t *>(dy_source<H>(row));
                    auto *buffer = scratch + slot * bytes;
                    for (int c = lane * bytes; c < H * 2; c += 2 * bytes) {
                        ptx::tma_load_1d(buffer, src + c, barriers + slot, bytes);
                        barriers[slot].arrive_and_expect_tx(bytes);
                        barriers[slot].wait(phase);
                        phase ^= 1;
                        ptx::tma_store_1d(dst + c, buffer, bytes);
                        cute::tma_store_arrive();
                        ptx::tma_store_wait<0>();
                    }
                }
            }
            ptx::fence_async_global();
            ptx::sync_aligned(128, 3);
            if (!tid)
                ptx::red_add_rel(ready + start / 128, 1u);
        }
    }
    template <int I>
    CUTLASS_DEVICE static void return_partial(const BackwardIO &io, const float *partial, int row,
                                              int slot, uint8_t *peer) {
        float sum = 0;
        for (int j = 0; j < I / 128; ++j)
            sum += partial[int64_t(row) * (I / 128) + j];
        reinterpret_cast<float *>(peer + io.dg_offset)[slot] = sum;
    }
    template <int H, int I, bool ReturnGate, int Threads, class Read>
    CUTLASS_DEVICE static void return_tile(const BackwardIO &io, const float *partial, int row, int channel,
                                           int rows, int tid, bool slot_major, Read read) {
        const int span = io.capacity * io.topk;
        for (int r = tid / 16; r < rows; r += Threads / 16) {
            const int orig = io.origins[row + r];
            if (orig < 0)
                continue;
            const int slot = orig % span, col = (tid % 16) * 8;
            const auto base = io.peers[orig / span];
            int64_t mailbox = slot_major ? int64_t(slot % io.topk) * io.capacity + slot / io.topk : slot;
            auto *dst = reinterpret_cast<cutlass::bfloat16_t *>(base + io.dx_offset) + mailbox * H + channel + col;
            *reinterpret_cast<uint4 *>(dst) = read(r, col);
            if constexpr (ReturnGate)
                if (!channel && !col)
                    return_partial<I>(io, partial, row + r, slot, reinterpret_cast<uint8_t *>(base));
        }
    }
    // FP8 backward only. A warp resolves a batch of row destinations, then
    // each half warp writes a single 256-byte row with sixteen vector stores.
    template <int H, int I, class Read>
    CUTLASS_DEVICE static void return_tile_vector(const BackwardIO &io, const float *partial, int row, int channel,
                                                  int rows, int tid, bool slot_major, Read read) {
        const int span = io.capacity * io.topk;
        constexpr int active_warps = 2, group_rows = 16;
        const int lane = tid % 32, warp = tid / 32;
        if (warp >= active_warps)
            return;
#pragma unroll 1
        for (int first = warp * group_rows; first < rows; first += active_warps * group_rows) {
            const int r = first + lane;
            const int origin = lane < group_rows && r < rows ? io.origins[row + r] : -1;
            const int slot = max(0, origin) % span;
            auto *peer = reinterpret_cast<uint8_t *>(io.peers[max(0, origin) / span]);
            const int64_t mailbox = slot_major ? int64_t(slot % io.topk) * io.capacity + slot / io.topk : slot;
            auto *dst = reinterpret_cast<BackwardIO::BF *>(peer + io.dx_offset) + mailbox * H + channel;
            const uint64_t ptr = origin >= 0 ? reinterpret_cast<uint64_t>(dst) : 0;
#pragma unroll
            for (int j = 0; j < group_rows; j += 2) {
                const int idx = j + lane / 16;
                auto *out = reinterpret_cast<uint4 *>(__shfl_sync(0xffffffff, ptr, idx));
                if (out)
                    out[lane % 16] = read(first + idx, (lane % 16) * 8);
            }
            if (!channel && origin >= 0)
                return_partial<I>(io, partial, row + r, slot, peer);
        }
    }
    template <int H, int I, class Read>
    CUTLASS_DEVICE static void return_tile_bulk(const BackwardIO &io, const float *partial, int row, int channel,
                                                int rows, int worker, uint4 *scratch, bool slot_major, Read read) {
        constexpr int vectors_per_row = 128 / 8;
        for (int j = worker; j < rows * vectors_per_row; j += 256)
            scratch[j] = read(j / vectors_per_row, (j % vectors_per_row) * 8);
        cutlass::arch::fence_view_async_shared();
        ptx::sync_aligned(256, 1);
        if (worker < rows) {
            const int span = io.capacity * io.topk;
            const int origin = io.origins[row + worker];
            if (origin >= 0) {
                const int slot = origin % span;
                const auto mailbox = slot_major ? int64_t(slot % io.topk) * io.capacity + slot / io.topk : slot;
                auto *const peer = reinterpret_cast<uint8_t *>(io.peers[origin / span]);
                auto *const dst = reinterpret_cast<BackwardIO::BF *>(peer + io.dx_offset) + mailbox * H + channel;
                ptx::tma_store_1d(dst, scratch + worker * vectors_per_row, vectors_per_row * sizeof(uint4));
                cute::tma_store_arrive();
                if (!channel)
                    return_partial<I>(io, partial, row + worker, slot, peer);
                // PTX ISA, Async Proxy: bulk completion includes a generic-async proxy fence.
                // Each issuer waits for the write before s.returned publishes the mailbox.
                // A .read wait alone would only allow reuse of the shared scratch.
                ptx::tma_store_wait<0>();
            }
        }
    }
    template <int H, int Experts, bool ReturnGate = true, int Groups = 1, class Observe = decltype(nullptr)>
    CUTLASS_DEVICE void combine(Observe observe = nullptr) {
        static_assert(Groups > 0 && (Groups == 1 || (!ReturnGate && H % 256 == 0)));
        // Publish all of this rank's return stores before any peer reads its slots.
        const uint32_t epoch = ptx::ld_acq(workspace.get_launch_epoch_ptr()) + 1u;
        comm::grid_sync<SMs, 0>(workspace, blockIdx.x, tid, [] { ptx::sync_aligned(128, 3); });
        if (!blockIdx.x && !tid)
            *workspace.get_launch_epoch_ptr() = epoch;
        if (!blockIdx.x && tid < Ranks)
            ptx::st_rel_sys(sym.map(workspace.get_combine_ready_grid_idx_ptr(io.rank), tid), epoch);
        // Mailboxes use sorted slot order. dGate is returned in caller slot order.
        auto base = io.peers[io.rank];
        auto *mailbox = reinterpret_cast<const cutlass::bfloat16_t *>(base + io.dx_offset);
        auto *gate = reinterpret_cast<const float *>(base + io.dg_offset);
        for (int task = blockIdx.x * 4 + tid / 32; task < io.tokens * Groups; task += SMs * 4) {
            const int row = task / Groups;
            const int lane = tid % 32;
            int e = Experts;
            if (lane < io.topk) {
                int id = io.routes32 ? io.routes32[row * io.topk + lane] : int(io.routes64[row * io.topk + lane]);
                if (id >= 0 && id < Experts)
                    e = id;
            }
            const int live = __popc(__ballot_sync(0xffffffff, e < Experts));
            // Wait on the physical worker. The dGate ordering below still
            // follows the logical id used to sort the forward mailboxes.
            int worker = (io.placement && e < Experts) ? io.placement[e] : e;
            const auto *ready = workspace.get_combine_ready_grid_idx_ptr(e < Experts ? worker / (Experts / Ranks) : 0);
            comm::wait_until(
                [&] { return __all_sync(0xffffffff, e == Experts || ptx::ld_acq_sys(ready) == epoch); },
                [&] { printf("WeftMoE backward combine timeout: rank=%d row=%d epoch=%u\n", io.rank, row, epoch); });
            __syncwarp();
            if constexpr (ReturnGate) {
                int pos = 0;
                for (int j = 0; j < io.topk; ++j) {
                    int other = __shfl_sync(0xffffffff, e, j);
                    pos += other < e || (other == e && j < lane);
                }
                if (lane < io.topk)
                    io.dg[row * io.topk + lane] = e < Experts ? gate[row * io.topk + pos] : 0;
            }
            if constexpr (!std::is_same_v<Observe, decltype(nullptr)>)
                if (!lane && !(task % Groups)) observe(row, false);
            for (int c = (task % Groups) * 256 + lane * 8; c < H; c += Groups * 256) {
                float sums[8] = {};
                for (int s = 0; s < live; ++s) {
                    alignas(16) cutlass::bfloat16_t vals[8];
                    *reinterpret_cast<uint4 *>(vals) =
                        *reinterpret_cast<const uint4 *>(mailbox + (int64_t(s) * io.capacity + row) * H + c);
#pragma unroll
                    for (int j = 0; j < 8; ++j)
                        sums[j] += float(vals[j]);
                }
                alignas(16) cutlass::bfloat16_t vals[8];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    vals[j] = cutlass::bfloat16_t(sums[j]);
                *reinterpret_cast<uint4 *>(io.dx + int64_t(row) * H + c) = *reinterpret_cast<uint4 *>(vals);
            }
            if constexpr (!std::is_same_v<Observe, decltype(nullptr)>)
                if (!lane && !(task % Groups)) observe(row, true);
        }
        sync<63>();
    }
};
} // namespace weftmoe::sm100
