// Host ABI for the routed CUTLASS/CuTe kernel. Requires the CUDA driver only.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include "fused/layout/block_fp8.h"
#include "fused/layout/backward_rail.h"
#include "fused/layout/shared_expert.h"
#include <cuda.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <numeric>
#include <stdexcept>
#include <vector>

#define WEFT_HOST_ASSERT(condition)                                                                               \
    do {                                                                                                          \
        if (!(condition))                                                                                         \
            throw std::invalid_argument(#condition);                                                              \
    } while (0)
#include "fused/scheduler/mega_moe.cuh"

namespace py = pybind11;
namespace weftmoe::sm100 {
using Ptr = uintptr_t;

static void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char *msg = nullptr;
        cuGetErrorString(status, &msg);
        throw std::runtime_error(msg ? msg : "CUDA driver error");
    }
}

using WindowWords = std::array<Ptr, sizeof(BackwardWindow) / sizeof(Ptr)>;
static BackwardRail backward_rail(const std::vector<WindowWords> &windows) {
    WEFT_HOST_ASSERT(windows.size() <= 2);
    BackwardRail rail{};
    for (size_t i = 0; i < windows.size(); ++i)
        std::memcpy(&rail.windows[i], windows[i].data(), sizeof(BackwardWindow));
    return rail;
}

static int align_up(int n, int a) { return (n + a - 1) / a * a; }

// Per rank, both circular activation buffers including their scales and any
// ring-resident routing weights. Mailboxes, directories and tapes are separate.
// Only the low-level layout bindings accept a smaller budget for wraparound tests.
constexpr int64_t kRingBytes = 3LL << 30;

// The default keeps standalone short inference runtimes automatic. Framework
// integrations pass a separate, collective bound (zero for training).
static int decode_rows(int cap, int requested) {
    WEFT_HOST_ASSERT(requested >= -1 && requested <= cap);
    return requested < 0 ? (cap <= 512 ? cap : 0) : requested;
}

// Reserve enough room for the short path, without lengthening the active
// reuse distance of a streaming workload whose natural live set is smaller.
struct RingBlocks {
    int64_t live, target;
};

static RingBlocks target_blocks(int ranks, int experts, int cap, int topk, int h, int i, int sms, bool affinity, int m, int decode) {
    WEFT_HOST_ASSERT(ranks > 0 && experts > 0 && cap > 0 && topk > 0 && m > 0 && sms >= 2 && h > 0 && i > 0);
    const auto routes = int64_t(cap) * ranks * topk;
    const auto blocks = math::ceil_div(routes, int64_t(m)) + experts / ranks;
    WEFT_HOST_ASSERT(blocks * m < (1LL << 31));
    const auto live = sched::get_num_max_live_pool_blocks(int(blocks), sms, h, i, affinity);
    const auto floor = layout::worst_case_blocks(int64_t(decode) * ranks * topk, experts / ranks, m);
    return {live, std::max<int64_t>(live, floor)};
}

static auto fp8_ring(int ranks, int experts, int cap, int topk, int h, int i, int sms, bool affinity, int m,
                     int requested = -1, int64_t budget = kRingBytes) {
    WEFT_HOST_ASSERT(budget > 0 && budget <= kRingBytes);
    const int decode = decode_rows(cap, requested);
    const auto [live, target] = target_blocks(ranks, experts, cap, topk, h, i, sms, affinity, m, decode);
    // Block FP8 uses a distinct allocation per M. Gate and origins use logical indices.
    const auto limit = budget / (int64_t(h + i) * (m + align_up(m, 128) / 32));
    WEFT_HOST_ASSERT(limit > 0);
    const int blocks = std::min<int64_t>(target, limit);
    const auto worst = layout::worst_case_blocks(int64_t(cap) * ranks * topk, experts / ranks, m);
    return std::make_tuple(blocks, live > limit, decode == cap && worst <= blocks,
                           int(std::min<int64_t>(live, limit)));
}

struct Workspace {
    int ranks, experts, capacity, topk, h, i, ring = 0, sf_ring = 0, active_ring = 0;
    bool fp4, bounded = false, full = false;
    int64_t bytes;
    std::array<Ptr, 8> offsets;
    Workspace(int ranks, int experts, int cap, int topk, int h, int i, int sms, bool fp4, int decode_m, bool affinity = false,
              int requested = -1, int64_t budget = kRingBytes)
        : ranks(ranks), experts(experts), capacity(align_up(cap, decode_m ? 16 : layout::kLCMCandidateBlockM)), topk(topk), h(h),
          i(i), fp4(fp4) {
        WEFT_HOST_ASSERT(budget > 0 && budget <= kRingBytes);
        if (i > 4096) {
            // The warmup planner uses signed 32-bit products. Bound the
            // padded FC1/FC2 ticket counts before evaluating any M variant.
            WEFT_HOST_ASSERT(ranks > 0 && cap > 0 && topk > 0);
            const sched::ScheduleColumns columns(2 * i, h, affinity);
            const int64_t blocks = math::ceil_div(int64_t(cap) * ranks * topk, int64_t(layout::kMinCandidateBlockM))
                                   + experts / ranks;
            const int64_t tickets = blocks * (columns.first / 256 + columns.second / 256);
            WEFT_HOST_ASSERT(tickets + 2LL * sms < (1LL << 31));
        }
        if (decode_m) {
            // Every source slot can land on this owner, including duplicates.
            // Account for per-expert tail padding and every smaller tile the
            // owner may select when fewer tokens are submitted on replay.
            int alignment = 1;
            for (int m : layout::kCandidateBlockM)
                if (m <= decode_m)
                    alignment = std::lcm(alignment, m);
            const int64_t rows = int64_t(cap) * ranks * topk + experts / ranks * (decode_m - 1);
            const int64_t aligned = math::ceil_div(rows, int64_t(alignment)) * alignment;
            WEFT_HOST_ASSERT(aligned <= int64_t(layout::MegaMoESignals::kNumMaxRingBlocks) * layout::kMinCandidateBlockM);
            active_ring = ring = static_cast<int>(aligned);
        } else {
            // Physical input/mailbox stride remains aligned. Use the logical
            // collective capacity to size the ring, including on tiny batches.
            constexpr int align = layout::kLCMCandidateBlockM;
            constexpr int signals = layout::MegaMoESignals::kNumMaxRingBlocks * layout::kMinCandidateBlockM;
            // NVFP4 reserves up to 128 scale rows per 16 data rows at M16.
            const int64_t row_bytes = int64_t(h + i) * (fp4 ? 1 : 2) + sizeof(float);
            const auto limit = std::min<int64_t>(signals, budget / row_bytes) / align * align;
            WEFT_HOST_ASSERT(limit > 0);
            const int decode = decode_rows(cap, requested);
            int64_t target = 0, live = 0;
            for (int m : layout::kCandidateBlockM) {
                const auto plan = target_blocks(ranks, experts, cap, topk, h, i, sms, affinity, m, decode);
                target = std::max(target, m * plan.target);
                live = std::max(live, m * plan.live);
            }
            bounded = live > limit;
            active_ring = align_up(int(std::min(live, limit)), align);
            ring = align_up(int(std::min(target, limit)), align);
            full = decode == cap;
            for (int m : layout::kCandidateBlockM)
                full &= layout::worst_case_blocks(int64_t(cap) * ranks * topk, experts / ranks, m) <= ring / m;
        }
        if (fp4) {
            for (int m : layout::kCandidateBlockM)
                if (!decode_m || m <= decode_m)
                    sf_ring = std::max(sf_ring, layout::get_num_sf_ring_tokens(ring, m));
        }
        layout::MegaMoEBuffer b(nullptr, h, i, ranks, experts, capacity, topk, ring, sf_ring, fp4);
        WEFT_HOST_ASSERT(Ptr(b.combine_token_buffer.base) - Ptr(b.l1_token_buffer.base) <= budget);
        bytes = b.get_num_bytes();
        offsets = {(Ptr)b.input_token_buffer.base,    (Ptr)b.input_sf_buffer.base,
                   (Ptr)b.input_topk_idx_buffer.base, (Ptr)b.input_topk_weights_buffer.base,
                   (Ptr)b.l1_token_buffer.base,       (Ptr)b.l1_sf_buffer.base,
                   (Ptr)b.l2_token_buffer.base,       (Ptr)b.l2_sf_buffer.base};
    }
};

static CUtensorMap tensor_map(Ptr ptr, CUtensorMapDataType type, std::vector<cuuint64_t> dims,
                              std::vector<cuuint64_t> strides, std::vector<cuuint32_t> box, int swizzle) {
    CUtensorMap map;
    cuuint32_t steps[] = {1, 1, 1, 1, 1};
    auto mode = swizzle == 128  ? CU_TENSOR_MAP_SWIZZLE_128B
                : swizzle == 64 ? CU_TENSOR_MAP_SWIZZLE_64B
                : swizzle == 32 ? CU_TENSOR_MAP_SWIZZLE_32B
                                : CU_TENSOR_MAP_SWIZZLE_NONE;
    check(cuTensorMapEncodeTiled(&map, type, dims.size(), (void *)ptr, dims.data(), strides.data(), box.data(),
                                 steps, CU_TENSOR_MAP_INTERLEAVE_NONE, mode, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                 CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE));
    return map;
}

// Load 8 gate then 8 up rows from the canonical [gate; up] FC1 matrix.
static CUtensorMap gate_up_map(Ptr ptr, CUtensorMapDataType type, cuuint64_t width, cuuint64_t rows,
                               cuuint64_t experts, cuuint64_t stride, cuuint32_t tile, int swizzle) {
    return tensor_map(ptr, type, {width, 8, 2, rows / 16, experts},
                      {stride, rows / 2 * stride, 8 * stride, rows * stride}, {tile, 8, 2, 8, 1}, swizzle);
}

// CUDA driver launches and tensor maps are context-bound. Autograd can enter
// from a worker thread with no current context, including on device zero.
struct ModuleContext {
    CUdevice device;
    CUcontext value;
    bool retained = false;
    explicit ModuleContext(int ordinal) {
        check(cuCtxGetCurrent(&value));
        if (value) {
            check(cuCtxGetDevice(&device));
            if (device == ordinal) return;
        }
        check(cuDeviceGet(&device, ordinal));
        check(cuDevicePrimaryCtxRetain(&value, device));
        retained = true;
    }
    ~ModuleContext() { if (retained) cuDevicePrimaryCtxRelease(device); }
};

struct ScopedContext {
    bool pushed;
    explicit ScopedContext(CUcontext target) {
        CUcontext current;
        check(cuCtxGetCurrent(&current));
        pushed = current != target;
        if (pushed) check(cuCtxPushCurrent(target));
    }
    ~ScopedContext() {
        if (pushed) {
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }
};

struct Kernel {
    ModuleContext context;
    CUmodule module;
    CUfunction fn;
    int smem, sms;
    mutable std::vector<size_t> parameter_bytes;
    Kernel(const std::string &path, int smem, int sms, int device)
        : context(device), smem(smem), sms(sms) {
        ScopedContext guard(context.value);
        check(cuModuleLoad(&module, path.c_str()));
        try {
            unsigned count;
            check(cuModuleGetFunctionCount(&count, module));
            if (count != 1)
                throw std::runtime_error("Expected one routed kernel per specialization");
            check(cuModuleEnumerateFunctions(&fn, 1, module));
            if (smem == 0) {
                // Read the compiled scratch size once, when loading the specialization.
                CUdeviceptr symbol;
                size_t bytes;
                check(cuModuleGetGlobal(&symbol, &bytes, module, "weft_shared_bytes"));
                WEFT_HOST_ASSERT(bytes == sizeof(this->smem));
                check(cuMemcpyDtoH(&this->smem, symbol, bytes));
            }
            check(cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, this->smem));
        } catch (...) {
            cuModuleUnload(module);
            throw;
        }
    }
    ~Kernel() {
        // The driver may already be deinitialized during interpreter shutdown.
        if (cuCtxPushCurrent(context.value) == CUDA_SUCCESS) {
            cuModuleUnload(module);
            CUcontext popped;
            cuCtxPopCurrent(&popped);
        }
    }

    py::dict resources() const {
        ScopedContext guard(context.value);
        auto attribute = [&](CUfunction_attribute attr) {
            int value;
            check(cuFuncGetAttribute(&value, attr, fn));
            return value;
        };
        py::dict result;
        result["registers_per_thread"] = attribute(CU_FUNC_ATTRIBUTE_NUM_REGS);
        result["local_bytes_per_thread"] = attribute(CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES);
        result["static_smem_bytes"] = attribute(CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES);
        result["dynamic_smem_bytes"] = smem;
        result["grid_ctas"] = sms;
        return result;
    }

    // CUDA copies by-value arguments using the cubin's sizes. Never let a
    // mismatched specialization read past a scalar or a gradient address list.
    // Python holds the GIL while a specialization caches its sizes on first use.
    void check_parameter(size_t index, size_t bytes) const {
        if (index >= parameter_bytes.size())
            parameter_bytes.resize(index + 1);
        if (!parameter_bytes[index]) {
            size_t offset;
            check(cuFuncGetParamInfo(fn, index, &offset, &parameter_bytes[index]));
        }
        WEFT_HOST_ASSERT(parameter_bytes[index] == bytes);
    }

    void run(const Workspace &b, const std::vector<int64_t> &peers, int rank, int rows, int m, int k, int store_m,
             Ptr output, std::array<Ptr, 4> weights, std::array<Ptr, 2> high, std::array<Ptr, 2> sf_strides, std::array<Ptr, 8> saved,
             Ptr domains, std::array<float, 3> scales, Ptr stream, int saved_rows, const std::vector<Ptr>& shared) const {
        ScopedContext guard(context.value);
        using U = cuuint64_t;
        using B = cuuint32_t;
        const U h = b.h, i = b.i, e = b.experts / b.ranks;
        const bool fp4 = b.fp4;
        const U pack = fp4 ? 2 : 1, size = fp4 ? 1 : 2;
        const auto type = fp4 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        const B tile = k / pack, sm = store_m, load = m / 2;
        const int swizzle = tile * size;
        const Ptr base = peers.at(rank);
        auto acts = [&](int idx, U cols, B inner, B outer, int sw) {
            return tensor_map(base + b.offsets[idx], type, {cols / pack, U(b.ring)}, {cols / pack * size},
                              {inner, outer}, sw);
        };
        auto weight = [&](Ptr ptr, U n, U cols, bool gate) {
            const U width = cols / pack, stride = width * size;
            if (gate)
                return gate_up_map(ptr, type, width, n, e, stride, tile, swizzle);
            return tensor_map(ptr, type, {width, n, e}, {stride, n * stride}, {tile, 128, 1}, swizzle);
        };
        auto sf = [&](Ptr ptr, U n, U cols, U groups, B block, U stride) {
            return tensor_map(ptr, CU_TENSOR_MAP_DATA_TYPE_INT32, {n, cols / 64 * groups}, {stride * 4},
                              {block, B(k / 64)}, 0);
        };
        const U n1 = high[0] ? i : 2 * i, n2 = high[1] ? h / 2 : h;
        auto a1 = fp4 && saved_rows ? tensor_map(saved[3], type, {h / 2, U(saved_rows)}, {h / 2}, {tile, load}, swizzle)
                                    : acts(4, h, tile, load, swizzle);
        auto w1 = weight(weights[0], n1, h, true);
        auto mid = acts(6, i, B(64 / pack), sm, int(64 / pack * size));
        auto a2 = acts(6, i, tile, load, swizzle);
        auto w2 = weight(weights[2], n2, i, false);
        CUtensorMap sa1{}, sw1{}, sa2{}, sw2{};
        std::vector<void *> maps;
        if (fp4) {
            auto sf_block = B(align_up(m, 128));
            sa1 = sf(base + b.offsets[5], b.sf_ring, h, 1, sf_block, b.sf_ring);
            sa2 = sf(base + b.offsets[7], b.sf_ring, i, 1, sf_block, b.sf_ring);
            sw1 = sf(weights[1], 2 * i, h, e, 128, sf_strides[0]);
            sw2 = sf(weights[3], h, i, e, 128, sf_strides[1]);
            maps = {&a1, &sa1, &w1, &sw1, &mid, &a2, &sa2, &w2, &sw2};
        } else {
            maps = {&a1, &w1, &mid, &a2, &w2};
        }
        layout::SymBuffer<> sym(peers, rank);
        layout::BF16Checkpoint checkpoint{(int *)saved[0], (int *)saved[1], (int *)saved[2],
                                          (uint16_t *)saved[3], (uint16_t *)saved[4], (float *)saved[5], (int *)saved[6],
                                          (uint8_t *)saved[7]};
        std::vector<void *> args{&output, &rows, &sym};
        args.insert(args.end(), maps.begin(), maps.end());
        CUtensorMap high1 = high[0] ? weight(high[0], n1, h, true) : w1;
        CUtensorMap high2 = high[1] ? weight(high[1], n2, i, false) : w2;
        args.insert(args.end(), {&high1, &high2, &domains});
        float inverse = 1.f / scales[1];
        if (fp4)
            args.insert(args.end(), {&scales[0], &scales[1], &inverse, &scales[2]});
        args.push_back(&checkpoint);
        if (shared.empty()) {
            args.push_back(&rows);  // unused scalar in the routed-only specialization
            return launch(args, stream, sizeof(rows));
        }
        const bool tp8 = shared.size() == 8;
        if (tp8) {
            WEFT_HOST_ASSERT(!fp4 && shared[7] == 128 && rows >= 0 && rows <= 0x1fffffff &&
                             (!rows || shared[6]));
        } else {
            WEFT_HOST_ASSERT(shared.size() == (fp4 ? 7 : 6) && (!fp4 || k == 256));
        }
        const U j = tp8 ? shared[7] : i;
        const U tokens = rows ? U(rows) * (tp8 ? 8 : 1) : 1;
        // Shared operands are always BF16. Zero-token ranks issue no local tiles.
        const Ptr x = (tp8 || fp4) && rows ? shared[6] : base + b.offsets[0];
        constexpr auto bf = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        const B shared_store = fp4 && m == 240 ? 8 : sm;
        layout::SharedExpert<CUtensorMap> local{
            tensor_map(x, bf, {h, tokens}, {h * 2}, {64, load}, 128),
            gate_up_map(shared[0], bf, h, 2 * j, 1, h * 2, 64, 128),
            tensor_map(shared[2], bf, {j, tokens}, {j * 2}, {64, shared_store}, 128),
            tensor_map(shared[2], bf, {j, tokens}, {j * 2}, {64, load}, 128),
            tensor_map(shared[1], bf, {j, h, 1}, {j * 2, h * j * 2}, {64, 128, 1}, 128),
            (uint16_t*)shared[3], (void*)shared[4], (uint64_t*)shared[5]};
        args.push_back(&local);
        launch(args, stream, sizeof(local));
    }

    struct Maps {
        CUtensorMap a, b, sa, sb, dx;
    };
    struct Activation {
        Ptr ab, gate, u, dab, partial, packed, sf;
        float scale;
    };
    struct BackwardIO {
        Ptr peers, dy_peers, dy, x, recv, dx, dg, origins, routes64, routes32;
        int64_t x_offset, dx_offset, dg_offset;
        int rank, rows, tokens, capacity, topk;
        int64_t dy_stride, dy_inner;
        Ptr placement, remote_dw;
    };
    struct Quant {
        std::array<Ptr, 8> inputs{};
        std::array<Ptr, 2> xt{};
        std::array<float, 6> scales{};
    };
    static CUtensorMap gradient_output(Ptr ptr, int width, uint64_t rows) {
        return tensor_map(ptr, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, {uint64_t(width), rows}, {uint64_t(width) * 2},
                          {64, 128}, 128);
    }
    static Maps wgrad_maps(bool fp4, int rows, int e, int outer, int n, int m, int k, const std::array<Ptr, 5> &ptr) {
        using U = cuuint64_t;
        auto operand = [&](Ptr p, int width, int tile) {
            if (fp4)
                return tensor_map(p, CU_TENSOR_MAP_DATA_TYPE_UINT8, {64, U(width), U(rows / 128)}, {64, U(width) * 64},
                                  {64, unsigned(tile), 1}, 64);
            return tensor_map(p, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, {U(width), U(rows)}, {U(width) * 2},
                              {64, unsigned(k)}, 128);
        };
        auto sf = [&](Ptr p, int width) {
            return tensor_map(p, CU_TENSOR_MAP_DATA_TYPE_INT32, {128, 2, U(rows / 128) * width / 128}, {512, 1024},
                              {128, 2, 1}, 0);
        };
        Maps map{
            operand(ptr[0], outer, m / 2),
            operand(ptr[1], n, 128),
            {},
            {},
            ptr[4] ? gradient_output(ptr[4], n, U(e) * outer) : CUtensorMap{}};
        if (fp4) {
            map.sa = sf(ptr[2], outer);
            map.sb = sf(ptr[3], n);
        }
        return map;
    }
    struct UpperWeights {
        CUtensorMap w2, sf2, w1, sf1;
    };
    static Maps dgrad_maps(bool fp4, bool affinity, int rows, int experts, int outer, int n, int m, int k,
                           const std::array<Ptr, 4> &ptr, Ptr high, Ptr high_sf, CUtensorMap &upper,
                           CUtensorMap &upper_sf, int left) {
        using U = cuuint64_t;
        using B = cuuint32_t;
        const U width = fp4 ? outer / 2 : outer, size = fp4 ? 1 : 2;
        const B tile = fp4 ? k / 2 : k;
        const auto type = fp4 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        Maps map{};
        map.a = tensor_map(ptr[0], type, {width, U(rows)}, {width * size}, {tile, B(m / 2)}, tile * size);
        if (fp4) {
            auto weight = [&](Ptr p, U cols) {
                return tensor_map(p, type, {width, cols, U(experts)}, {width, width * cols}, {tile, 128, 1}, tile);
            };
            auto sf = [&](Ptr p, U count) {
                return tensor_map(p, CU_TENSOR_MAP_DATA_TYPE_INT32, {128, U(outer / 64), count},
                                  {512, U(outer / 64) * 512}, {128, B(k / 64), 1}, 0);
            };
            map.b = weight(ptr[1], left);
            map.sa = sf(ptr[2], rows / 128);
            map.sb = sf(ptr[3], U(experts) * (left / 128));
            if (high) {
                upper = weight(high, n - left);
                upper_sf = sf(high_sf, U(experts) * ((n - left) / 128));
            }
        } else {
            U extent = affinity ? outer / 2 : outer;
            auto weight = [&](Ptr p) {
                return tensor_map(p, type, {U(n), extent, U(experts)}, {U(n) * 2, U(n) * extent * 2}, {64, B(k), 1},
                                  128);
            };
            map.b = weight(ptr[1]);
            if (high)
                upper = weight(high);
        }
        return map;
    }

    void backward(bool fp4, int rows, int experts, int h, int i, int m, int k, const std::array<Ptr, 4> &fc2,
                  const std::array<Ptr, 4> &fc1, const std::array<Ptr, 7> &state, Ptr ends, Ptr counters, Ptr stream,
                  int source_tokens, const std::array<Ptr, 20> &io_args, const std::array<Ptr, 5> &grad2,
                  const std::array<Ptr, 5> &grad1, const std::array<Ptr, 8> &operands,
                  const std::array<float, 6> &scales, const std::array<Ptr, 4> &high, const std::array<int, 2> &left,
                  Ptr domains, const std::vector<WindowWords> &windows, std::vector<Ptr> targets) const {
        ScopedContext guard(context.value);
        const auto placement = io_args[18], remote_dw = io_args[19];
        WEFT_HOST_ASSERT(!placement || (windows.empty() && !(placement % alignof(int32_t))));
        if (targets.size() == 1) {
            WEFT_HOST_ASSERT(!remote_dw && grad1[4] && grad2[4]);
        } else {
            WEFT_HOST_ASSERT(windows.empty() && !grad1[4] && !grad2[4]);
            WEFT_HOST_ASSERT(experts > 0 && targets.size() == 1 + 2 * size_t(experts) && targets[0] <= 1);
            WEFT_HOST_ASSERT(!remote_dw || !(remote_dw % alignof(Ptr)));
            for (size_t j = 1; j < targets.size(); ++j)
                WEFT_HOST_ASSERT(targets[j] && !(targets[j] % 16));
        }
        Quant q{operands, {grad1[1], grad1[3]}, scales};
        UpperWeights upper{};
        auto first = dgrad_maps(fp4, domains != 0, rows, experts, h, i, m, k, fc2, high[0], high[1], upper.w2,
                                upper.sf2, left[0]);
        auto second = dgrad_maps(fp4, domains != 0, rows, experts, 2 * i, h, m, k, fc1, high[2], high[3], upper.w1,
                                 upper.sf1, left[1]);
        Activation g{state[0], state[1], state[2], state[3], state[4], state[5], state[6], scales[5]};
        BackwardIO io{io_args[0],           io_args[1],           io_args[2],
                      io_args[3],           io_args[4],           io_args[5],
                      io_args[6],           io_args[7],           io_args[8],
                      io_args[9],           int64_t(io_args[10]), int64_t(io_args[11]),
                      int64_t(io_args[12]), int(io_args[13]),     rows,
                      source_tokens,        int(io_args[14]),     int(io_args[15]),
                      int64_t(io_args[16]), int64_t(io_args[17]), io_args[18], io_args[19]};
        auto dw2 = wgrad_maps(fp4, rows, experts, h, i, m, k, grad2);
        auto dw1 = wgrad_maps(fp4, rows, experts, 2 * i, h, m, k, grad1);
        auto rail = backward_rail(windows);
        std::vector<void *> args{&ends, &counters, &first, &second, &g, &io, &dw2, &dw1, &q, &upper, &domains, &rail, targets.data()};
        launch(args, stream, targets.size() * sizeof(Ptr));
    }

    void block_fp8(const std::array<Ptr, 37> &pointers, const std::array<int64_t, 15> &sizes, int h, int i, int e,
                   int rows, bool back, Ptr stream, const std::vector<WindowWords> &windows,
                   std::vector<Ptr> targets, Ptr remote_dw, Ptr placement, const std::vector<Ptr>& shared) const {
        ScopedContext guard(context.value);
        block_fp8::Sizes z;
        std::memcpy(&z, sizes.data(), sizeof(z));
        auto map = [](Ptr base, int width, uint64_t rows, unsigned box_rows = 64) -> CUtensorMap {
            if (!base || !rows)
                return {};
            return tensor_map(base, CU_TENSOR_MAP_DATA_TYPE_UINT8, {uint64_t(width), rows}, {uint64_t(width)},
                              {128, box_rows}, 128);
        };
        block_fp8::Arguments<uint16_t> p;
        static_assert(sizeof(p) == sizeof(pointers));
        static_assert(sizeof(block_fp8::Sizes) == sizeof(sizes));
        std::memcpy(&p, pointers.data(), sizeof(p));
        WEFT_HOST_ASSERT(!placement || (back && z.local_return && windows.empty() && !(placement % alignof(int32_t))));
        const bool direct = targets.size() != 1;
        if (direct) {
            WEFT_HOST_ASSERT(back && windows.empty() && !p.dw1 && !p.dw2);
            WEFT_HOST_ASSERT(e > 0 && targets.size() == 1 + 2 * size_t(e) && targets[0] <= 1);
            WEFT_HOST_ASSERT(!remote_dw || (!z.dw_float && !(remote_dw % alignof(Ptr))));
            for (size_t j = 1; j < targets.size(); ++j)
                WEFT_HOST_ASSERT(targets[j] && !(targets[j] % 16));
        } else {
            WEFT_HOST_ASSERT(!remote_dw && (!back || (p.dw1 && p.dw2)));
        }
        const size_t panels = rows / 128;
        const uint64_t r1 = uint64_t(e) * (2 * i) / (p.hi1 ? 2 : 1);
        const uint64_t r2 = uint64_t(e) * h / (p.hi2 ? 2 : 1);
        auto sf = [](block_fp8::Panel panel, int width, uint64_t blocks, unsigned sf_rows = 128) -> CUtensorMap {
            if (!panel.scale || !blocks)
                return {};
            return tensor_map(Ptr(panel.scale), CU_TENSOR_MAP_DATA_TYPE_UINT32, {sf_rows, blocks * (width / 128)},
                              {4u * sf_rows}, {sf_rows, 1}, 0);
        };
        auto w1map = [&](Ptr ptr) -> CUtensorMap {
            if (!ptr || back)
                return map(ptr, h, r1, p.hi1 && i / 2 % 128 ? 64 : 128);
            return gate_up_map(ptr, CU_TENSOR_MAP_DATA_TYPE_UINT8, h, r1 / e, e, h, 128, 128);
        };
        const unsigned m = z.tile_m, sf_rows = (m + 127) / 128 * 128;
        const unsigned w2_rows = p.hi2 && h / 2 % 128 ? 64 : 128;
        auto first = back ? p.dy : p.x;
        int second_width = back ? 2 * i : i;
        block_fp8::TensorMaps<CUtensorMap> maps{map(Ptr(first.data), h, rows, m / 2),
                                                map(Ptr(p.mid.data), second_width, rows, m / 2),
                                                {w1map(Ptr(p.w1)), w1map(Ptr(p.hi1))},
                                                {map(Ptr(p.w2), i, r2, w2_rows), map(Ptr(p.hi2), i, r2, w2_rows)},
                                                map(Ptr(p.xt.data), 128, panels * h, 128),
                                                map(Ptr(p.dyt.data), 128, panels * h),
                                                map(Ptr(p.ut.data), 128, panels * i, 128),
                                                map(Ptr(p.dat.data), 128, panels * 2 * i),
                                                sf(first, h, z.sf_blocks, sf_rows),
                                                sf(p.mid, second_width, z.sf_blocks, sf_rows),
                                                sf(p.xt, h, panels),
                                                sf(p.dyt, h, panels),
                                                sf(p.ut, i, panels),
                                                sf(p.dat, 2 * i, panels)};
        // A 2-CTA UTCCP consumes 32 lane vectors. Broadcast the resident
        // exponent words with zero-stride dimensions in the TMA descriptor.
        auto weight_sf = [&](Ptr ptr, bool gate) -> CUtensorMap {
            if (!ptr) return {};
            cuuint64_t tiles = uint64_t(e) * (h / 128) * (i / 128) * (gate ? 2 : 1);
            if (gate && !back)
                return tensor_map(ptr, CU_TENSOR_MAP_DATA_TYPE_UINT32, {4, 8, 2, 2, tiles},
                                  {0, 16, 0, 32}, {4, 8, 2, 2, 1}, 0);
            return tensor_map(ptr, CU_TENSOR_MAP_DATA_TYPE_UINT32, {4, 32, tiles},
                              {0, 16}, {4, 32, 1}, 0);
        };
        maps.w1_sf = weight_sf(Ptr(p.sw1), true);
        maps.w2_sf = weight_sf(Ptr(p.sw2), false);
        if (back && !z.dw_float && !direct) {
            maps.dw1 = gradient_output(Ptr(p.dw1), h, uint64_t(e) * 2 * i);
            maps.dw2 = gradient_output(Ptr(p.dw2), i, uint64_t(e) * h);
        }
        auto rail = backward_rail(windows);
        std::vector<void *> args{&p, const_cast<int64_t *>(sizes.data()), &maps, &rail, targets.data(), &remote_dw,
                                 &placement};
        check_parameter(4, targets.size() * sizeof(Ptr));
        if (shared.empty()) {
            args.push_back(&rows);
            return launch(args, stream, sizeof(rows));
        }
        const bool tp8 = shared.size() == 8;
        WEFT_HOST_ASSERT(!back && windows.empty() && z.local_return && (tp8 || shared.size() == 7));
        if (tp8) {
            WEFT_HOST_ASSERT(shared[7] == 128 && z.tokens >= 0 && z.tokens <= 0x1fffffff &&
                             (!z.tokens || shared[6]));
        }
        using U = cuuint64_t;
        const auto bf = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
        // rows is the routed panel capacity. Only z.tokens counts local SP rows.
        const U tokens = z.tokens ? U(z.tokens) * (tp8 ? 8 : 1) : 1;
        const U hidden = h, inner = tp8 ? shared[7] : U(i);
        const auto load = cuuint32_t(z.tile_m / 2);
        layout::BlockShared<CUtensorMap> local{
            tensor_map(z.tokens ? shared[6] : shared[0], bf, {hidden, tokens}, {hidden*2}, {64, load}, 128),
            gate_up_map(shared[0], bf, hidden, 2*inner, 1, hidden*2, 64, 128),
            tensor_map(shared[2], bf, {inner, tokens}, {inner*2}, {64, load}, 128),
            tensor_map(shared[1], bf, {inner, hidden, 1}, {inner*2, hidden*inner*2}, {64, 128, 1}, 128),
            (uint16_t*)shared[3], (uint16_t*)shared[2], (uint16_t*)shared[4], (uint64_t*)shared[5]};
        args.push_back(&local);
        launch(args, stream, sizeof(local));
    }

    void launch(std::vector<void *> &args, Ptr stream, size_t last_bytes) const {
        check_parameter(args.size() - 1, last_bytes);
        CUlaunchAttribute attrs[1]{};
        attrs[0].id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION;
        attrs[0].value.clusterDim = {2, 1, 1};
        CUlaunchConfig cfg{};
        cfg.gridDimX = sms;
        cfg.gridDimY = cfg.gridDimZ = 1;
        cfg.blockDimX = 512;
        cfg.blockDimY = cfg.blockDimZ = 1;
        cfg.sharedMemBytes = smem;
        cfg.hStream = (CUstream)stream;
        cfg.attrs = attrs;
        cfg.numAttrs = 1;
        check(cuLaunchKernelEx(&cfg, fn, args.data(), nullptr));
    }
};
} // namespace weftmoe::sm100

PYBIND11_MODULE(TORCH_EXTENSION_NAME, mod) {
    using namespace weftmoe::sm100;

    mod.def("fp8_ring", &fp8_ring, py::arg("ranks"), py::arg("experts"), py::arg("cap"), py::arg("topk"),
            py::arg("h"), py::arg("i"), py::arg("sms"), py::arg("affinity"), py::arg("m"),
            py::arg("decode_max_tokens") = -1, py::kw_only(), py::arg("_test_ring_bytes") = kRingBytes);
    mod.def("live_pool_blocks", &sched::get_num_max_live_pool_blocks, py::arg("blocks"), py::arg("sms"),
            py::arg("hidden"), py::arg("intermediate"), py::arg("affinity") = false);
    mod.attr("dispatch_signal_bytes") = offsetof(layout::MegaMoESignals, l1_full_count);
    mod.attr("signal_bytes") = sizeof(layout::MegaMoESignals);
    py::class_<Workspace>(mod, "Workspace")
        .def(py::init<int, int, int, int, int, int, int, bool, int, bool, int, int64_t>(),
             py::arg("ranks"), py::arg("experts"), py::arg("cap"), py::arg("topk"), py::arg("h"), py::arg("i"),
             py::arg("sms"), py::arg("fp4"), py::arg("decode_m"), py::arg("affinity") = false,
             py::arg("decode_max_tokens") = -1, py::kw_only(), py::arg("_test_ring_bytes") = kRingBytes)
        .def_readonly("capacity", &Workspace::capacity)
        .def_readonly("ring", &Workspace::ring)
        .def_readonly("active_ring", &Workspace::active_ring)
        .def_readonly("bounded", &Workspace::bounded)
        .def_readonly("full", &Workspace::full)
        .def_readonly("sf_ring", &Workspace::sf_ring)
        .def_readonly("bytes", &Workspace::bytes)
        .def_readonly("offsets", &Workspace::offsets);
    mod.attr("task_bytes") = sizeof(sched::TaskInfo);
    py::class_<Kernel>(mod, "Kernel")
        .def(py::init<const std::string &, int, int, int>(), py::arg("path"), py::arg("smem"),
             py::arg("sms"), py::arg("device"))
        .def("resources", &Kernel::resources)
        .def("run", &Kernel::run)
        .def("backward", &Kernel::backward)
        .def("block_fp8", &Kernel::block_fp8);
}
