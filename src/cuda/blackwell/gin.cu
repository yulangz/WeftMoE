// Each NVLink lane exchanges registered, rank-local slices with the same
// lane of every other node. Each stripe advances its own GIN signal sequence.
#include <cuda_runtime.h>
#include <cuda.h>
#include "fused/comm/gin.cuh"
#include "gin_rows.cuh"
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <array>
#include "gin_balance.cuh"
#include "gin_prefix.cuh"
#include <algorithm>
#include <cstdint>
#include <cassert>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

static void check(ncclResult_t rc, const char* call) {
    if (rc != ncclSuccess)
        throw std::runtime_error(std::string(call) + ": " + ncclGetErrorString(rc));
}

static void driver(CUresult status, const char* call) {
    if (status == CUDA_SUCCESS) return;
    const char* reason = nullptr;
    cuGetErrorString(status, &reason);
    throw std::runtime_error(std::string(call) + ": " + (reason ? reason : "CUDA driver error"));
}

static void runtime(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

static weftmoe::gin_rows::Panels panels(py::tuple values) {
    if (values.size() != 5) throw std::invalid_argument("Expected five NVFP4 panel pointers");
    return {reinterpret_cast<uint4 *>(values[0].cast<uintptr_t>()),
            reinterpret_cast<uint4 *>(values[1].cast<uintptr_t>()),
            reinterpret_cast<float *>(values[2].cast<uintptr_t>()),
            reinterpret_cast<int *>(values[3].cast<uintptr_t>()),
            reinterpret_cast<int *>(values[4].cast<uintptr_t>())};
}

static void pipeline_rows(py::tuple saved, py::tuple reordered, uintptr_t scratch, size_t words,
                          int rows, int experts, int cap, int rank_stride, int k, int h, int i, uintptr_t raw_stream) {
    namespace gr = weftmoe::gin_rows;
    const auto in = panels(saved), out = panels(reordered);
    if (rows <= 0 || rows % gr::tile || rows > (1 << 27) || experts <= 0 || experts > 512 ||
        cap <= 0 || cap > 32768 || rank_stride < cap || k <= 0 || h <= 0 || h % 256 || i <= 0 || i % 128)
        throw std::invalid_argument("Invalid NVFP4 reduction shape");
    const int capacity = rows + experts * gr::tile;
    const int warps = rows / 32;
    if (words < size_t(rows + gr::groups * (warps + experts) + 2 * experts + capacity))
        throw std::invalid_argument("Insufficient NVFP4 row workspace");
    auto stream = reinterpret_cast<cudaStream_t>(raw_stream);
    auto *positions = reinterpret_cast<int *>(scratch);
    auto *hist = positions + rows;
    auto *sizes = hist + gr::groups * warps;
    auto *starts = sizes + gr::groups * experts;
    auto *source = starts + 2 * experts;
    gr::count<<<rows / gr::tile, gr::tile, 0, stream>>>(in, rows, experts, cap, rank_stride, k, positions, hist);
    runtime(cudaGetLastError());
    gr::prefixes<<<experts, gr::groups * 32, 0, stream>>>(in.ends, warps, hist, sizes);
    runtime(cudaGetLastError());
    gr::offsets<<<1, (2 * experts + 31) / 32 * 32, 0, stream>>>(sizes, experts, starts, out.ends);
    runtime(cudaGetLastError());
    runtime(cudaMemsetAsync(source, 0xff, capacity * sizeof(int), stream));
    gr::invert<<<rows / gr::tile, gr::tile, 0, stream>>>(in.ends, rows, experts, positions, hist, sizes, starts, source);
    runtime(cudaGetLastError());
    gr::gather<<<capacity / 4, 128, 0, stream>>>(in, out, source, rows, capacity, h, i);
    runtime(cudaGetLastError());
}

static int rail_backend(uintptr_t ptr, int nodes) {
    auto host = reinterpret_cast<ncclComm_t>(ptr);
    ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
    check(ncclCommQueryProperties(host, &properties), "ncclCommQueryProperties");
    if (!properties.deviceApiSupport || ncclTeamRail(host).nRanks != nodes)
        return NCCL_GIN_TYPE_NONE;
    return properties.railedGinType;
}

__global__ __launch_bounds__(512) void exchange_slices(ncclDevComm_t comm, const ncclWindow_t* windows,
                                size_t source, size_t dest, size_t stride,
                                const int64_t* sizes, bool broadcast, int stripes, bool drain) {
    if (threadIdx.x % 32 != 0) return;
    const int stripe = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (stripe >= stripes) return;
    weftmoe::sm100::exchange_stripe(comm, windows, source, dest, stride,
                                   [&](int peer) { return sizes[peer]; }, broadcast, stripes, stripe, drain);
}

class RailWindow {
    ncclComm_t host;
    ncclDevComm_t dev{};
    static constexpr size_t segment = weftmoe::sm100::kGinSegmentBytes;
    std::vector<ncclWindow_t> windows;
    std::vector<void*> allocations;
    ncclWindow_t* table = nullptr;
    CUdeviceptr alias = 0;
    size_t reserved = 0, mapped = 0;
    bool created = false;
    size_t extent;
    int nodes;
    int contexts;
    bool drain;
    weftmoe::sm100::GinConnection *connection = nullptr;

public:
    RailWindow(uintptr_t ptr, size_t bytes, int expected_nodes, int stripes, int drain_mask)
        : host(reinterpret_cast<ncclComm_t>(ptr)), extent(bytes), nodes(expected_nodes), drain(drain_mask & 1) {
        if (drain_mask && (nodes != 4 || drain_mask < 0 || drain_mask > 3))
            throw std::invalid_argument("Invalid GIN drain policy");
        ncclDevCommRequirements_t req = NCCL_DEV_COMM_REQUIREMENTS_INITIALIZER;
        req.ginConnectionType = NCCL_GIN_CONNECTION_RAIL;
        req.ginContextCount = stripes;
        req.ginExclusiveContexts = false;
        req.ginSignalCount = 2 * nodes;
        try {
            check(ncclDevCommCreate(host, &req, &dev), "ncclDevCommCreate(RAIL)");
            created = true;
            contexts = std::min(stripes, static_cast<int>(dev.ginContextCount));
            if (contexts < 1) throw std::runtime_error("NCCL created zero GIN contexts");
            const size_t count = (bytes + segment - 1) / segment;
            if (!count) throw std::invalid_argument("A rail window must be nonempty");
            allocations.resize(count);
            windows.resize(count);
            for (size_t index = 0; index < count; ++index) {
                const size_t size = std::min(segment, bytes - index * segment);
                check(ncclMemAlloc(&allocations[index], size), "ncclMemAlloc");
                check(ncclCommWindowRegister(host, allocations[index], size, &windows[index],
                                             NCCL_WIN_STRICT_ORDERING), "ncclCommWindowRegister");
            }
            if (count > 1) {
                std::vector<size_t> sizes(count);
                for (size_t index = 0; index < count; ++index) {
                    CUdeviceptr base;
                    driver(cuMemGetAddressRange(&base, &sizes[index], CUdeviceptr(allocations[index])), "cuMemGetAddressRange");
                    if (base != CUdeviceptr(allocations[index]) || sizes[index] > segment ||
                        (index + 1 < count && sizes[index] != segment))
                        throw std::runtime_error("Unexpected physical GIN allocation extent");
                    reserved += sizes[index];
                }
                driver(cuMemAddressReserve(&alias, reserved, 0, 0, 0), "cuMemAddressReserve");
                for (size_t index = 0; index < count; ++index) {
                    CUmemGenericAllocationHandle handle;
                    driver(cuMemRetainAllocationHandle(&handle, allocations[index]), "cuMemRetainAllocationHandle");
                    const CUresult status = cuMemMap(alias + mapped, sizes[index], 0, handle, 0);
                    cuMemRelease(handle);
                    driver(status, "cuMemMap");
                    mapped += sizes[index];
                }
                CUmemAccessDesc access{};
                access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                runtime(cudaGetDevice(&access.location.id));
                access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                driver(cuMemSetAccess(alias, reserved, &access, 1), "cuMemSetAccess");
            }
            runtime(cudaMalloc(&table, count * sizeof(ncclWindow_t)));
            runtime(cudaMemcpy(table, windows.data(), count * sizeof(ncclWindow_t), cudaMemcpyHostToDevice));
            weftmoe::sm100::GinConnection descriptor{dev, table, contexts, (drain_mask & 2) != 0};
            runtime(cudaMalloc(&connection, sizeof(descriptor)));
            runtime(cudaMemcpy(connection, &descriptor, sizeof(descriptor), cudaMemcpyHostToDevice));
        } catch (...) {
            close();
            throw;
        }
    }
    uintptr_t data() const { return alias ? alias : reinterpret_cast<uintptr_t>(allocations.front()); }
    size_t segments() const { return windows.size(); }
    uintptr_t device_connection() const { return reinterpret_cast<uintptr_t>(connection); }
    int stripes() const { return contexts; }
    void exchange(size_t src, size_t dst, size_t stride, uintptr_t sizes,
                  bool broadcast, uintptr_t raw_stream, bool compact) {
        if (!table || stride > extent / nodes || src > extent - stride * nodes ||
            dst > extent - stride * nodes)
            throw std::out_of_range("GIN window slice exceeds allocation");
        const int warps = compact ? std::min(contexts, 16) : 1;
        exchange_slices<<<(contexts + warps - 1) / warps, warps * 32, 0, reinterpret_cast<cudaStream_t>(raw_stream)>>>(
            dev, table, src, dst, stride, reinterpret_cast<const int64_t*>(sizes), broadcast, contexts, drain);
        auto rc = cudaGetLastError();
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    void close() {
        if (connection) { cudaFree(connection); connection = nullptr; }
        if (table) { cudaFree(table); table = nullptr; }
        if (mapped) { driver(cuMemUnmap(alias, mapped), "cuMemUnmap"); mapped = 0; }
        if (alias) { driver(cuMemAddressFree(alias, reserved), "cuMemAddressFree"); alias = 0; }
        for (auto& window : windows) {
            if (window) check(ncclCommWindowDeregister(host, window), "ncclCommWindowDeregister");
            window = nullptr;
        }
        for (auto& allocation : allocations) {
            if (allocation) check(ncclMemFree(allocation), "ncclMemFree");
            allocation = nullptr;
        }
        if (created) { check(ncclDevCommDestroy(host, &dev), "ncclDevCommDestroy"); created = false; }
    }
};

namespace gr = weftmoe::gin_return;
using Addr = uintptr_t;
using Geometry = std::array<int64_t, 8>;
using RelayMap = std::array<Addr, 8>;
using PrefixMap = std::array<Addr, 7>;

static gr::Shape geometry(const Geometry &g) {
    auto [cap, bcap, rows, h, k, local, node, stride] = g;
    if (cap <= 0 || cap > 32768 || rows < 0 || rows > cap || h < 1024 || h > 4096 ||
        h % 1024 || (k != 8 && k != 10) || local < 1 || local > 2048 || node < 0 || node > 3)
        throw std::invalid_argument("Invalid ordered GIN geometry");
    return {int(cap), int(bcap), int(rows), int(h), int(k), int(local), int(node), stride};
}

static gr::Relay relay_map(const RelayMap &m) {
    return {(int *)m[0], (int *)m[1], (int *)m[2], (uint8_t *)m[3],
            (int *)m[4], (int *)m[5], (int *)m[6], (int *)m[7]};
}

static gr::Prefix prefix_map(const PrefixMap &m) {
    return {(int *)m[0], (int *)m[1], (int *)m[2], (int *)m[3], (gr::Row *)m[4],
            (char *)m[5], (char *)m[6]};
}

static void bind_returns(py::module_ &m) {
    m.def("relay_count", [](Geometry g, Addr data, int payload, Addr counts, Addr bound, Addr perm, Addr stream) {
        auto s = geometry(g);
        gr::count_routes<<<(4 * s.cap + 255) / 256, 256, 0, cudaStream_t(stream)>>>(
            s, (char *)data, payload, (int *)counts, (int *)bound, (uint8_t *)perm);
        runtime(cudaGetLastError());
    });
    m.def("relay_choose", [](Geometry g, Addr bound, Addr load, Addr candidate, Addr stream) {
        auto s = geometry(g);
        gr::choose<<<(4 * s.cap + 255) / 256, 256, 0, cudaStream_t(stream)>>>(
            s, (int *)bound, (int *)load, (int *)candidate);
        runtime(cudaGetLastError());
    });
    m.def("relay_lengths", [](Geometry g, Addr counts, Addr candidate, Addr fit, Addr dest, Addr desc,
                              Addr length, Addr tail, Addr stream) {
        auto s = geometry(g);
        gr::lengths<<<(4 * s.cap + 255) / 256, 256, 0, cudaStream_t(stream)>>>(
            s, (int *)counts, (int *)candidate, (bool *)fit, (int *)dest, (int *)desc, (int *)length, (int *)tail);
        runtime(cudaGetLastError());
    });
    m.def("relay_pack", [](Geometry g, RelayMap map, Addr mail, Addr tx, Addr stream) {
        auto s = geometry(g);
        gr::pack_relay<<<dim3(4 * s.cap, s.h / 1024), 128, 0, cudaStream_t(stream)>>>(
            s, relay_map(map), (gr::Row *)mail, (char *)tx);
        runtime(cudaGetLastError());
    });
    m.def("relay_reduce", [](Geometry g, RelayMap map, Addr mail, Addr rx, Addr tx_tail, Addr out, Addr stream) {
        auto s = geometry(g);
        gr::reduce_relay<<<dim3(4 * s.cap, s.h / 1024), 128, 0, cudaStream_t(stream)>>>(
            s, relay_map(map), (gr::Row *)mail, (char *)rx, (gr::Row *)tx_tail, (gr::Row *)out);
        runtime(cudaGetLastError());
    });
    m.def("relay_collect", [](Geometry g, RelayMap map, Addr rx_tail, Addr out, Addr stream) {
        auto s = geometry(g);
        gr::collect<<<s.rows, 256, 0, cudaStream_t(stream)>>>(s, relay_map(map), (gr::Row *)rx_tail, (gr::Row *)out);
        runtime(cudaGetLastError());
    });
    m.def("return_gates", [](Geometry g, Addr keys, Addr gates, Addr rx, Addr dg, Addr incoming, Addr totals, Addr stream) {
        auto s = geometry(g);
        gr::gates<<<(s.rows * s.k + 255) / 256, 256, 0, cudaStream_t(stream)>>>(
            s, (int *)keys, (float *)gates, (char *)rx, (float *)dg, (int *)incoming, (int *)totals);
        runtime(cudaGetLastError());
    });
    m.def("prefix_flags", [](Addr prefix, Addr flags, int rows, int cap, int k, Addr stream) {
        gr::flags<<<(cap + 255) / 256, 256, 0, cudaStream_t(stream)>>>((int *)prefix, (int *)flags, rows, cap, k);
        runtime(cudaGetLastError());
    });
    m.def("prefix_match", [](Addr prefix, Addr map, int cap, int k, Addr stream) {
        gr::match<<<(cap + 255) / 256, 256, 0, cudaStream_t(stream)>>>((int *)prefix, (int *)map, cap, k / 2);
        runtime(cudaGetLastError());
    });
    m.def("prefix_keys", [](Geometry g, Addr ids, Addr keys, Addr map, Addr sizes, int header,
                            Addr gates, Addr prefix, Addr tx, Addr stream) {
        auto s = geometry(g);
        gr::peer_keys<<<(s.cap * s.k + 255) / 256, 256, 0, cudaStream_t(stream)>>>(
            s, (void *)ids, (int *)keys, (int *)map, (int64_t *)sizes, header);
        if (header) gr::send_gates<<<(header / 4 + 255) / 256, 256, 0, cudaStream_t(stream)>>>(
            (float *)gates, (int *)prefix, (float *)tx, s.cap * s.k, header / 4);
        runtime(cudaGetLastError());
    });
    m.def("prefix_send", [](Geometry g, PrefixMap map, Addr first, Addr tail, Addr stream) {
        auto s = geometry(g);
        if (s.node == 0)
            gr::partial<<<dim3(s.cap, s.h / 1024), 128, 0, cudaStream_t(stream)>>>(
                s, prefix_map(map), (gr::Sum *)first, (gr::Sum *)tail);
        else
            gr::short_slots<<<s.cap * s.k, 256, 0, cudaStream_t(stream)>>>(s, prefix_map(map), (gr::Row *)first);
        runtime(cudaGetLastError());
    });
    m.def("prefix_complete", [](Geometry g, PrefixMap map, Addr tail, Addr stream) {
        auto s = geometry(g);
        gr::long_rows<<<dim3(s.cap, s.h / 1024), 128, 0, cudaStream_t(stream)>>>(s, prefix_map(map), (gr::Row *)tail);
        runtime(cudaGetLastError());
    });
    m.def("prefix_merge", [](Geometry g, PrefixMap map, Addr out, Addr stream) {
        auto s = geometry(g);
        gr::merge<<<dim3(s.rows, s.h / 1024), 128, 0, cudaStream_t(stream)>>>(s, prefix_map(map), (gr::Row *)out);
        runtime(cudaGetLastError());
    });
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    namespace gb = weftmoe::gin_balance;
    m.def("gin_histogram", [](uintptr_t ids, uintptr_t hist, int n, int first, int count, uintptr_t stream) {
        if (count <= 0 || count > gb::max_experts || n <= 0)
            throw std::invalid_argument("Invalid expert histogram shape");
        gb::histogram<<<std::min(256, (n + 255) / 256), 256, 0, cudaStream_t(stream)>>>(
            (const int *)ids, (int *)hist, n, first, count);
        runtime(cudaGetLastError());
    });
    m.def("gin_plan", [](uintptr_t peers, int offset, int local, uintptr_t perm, uintptr_t moved, uintptr_t stream) {
        if (local < 8 || local > gb::max_experts / 8 || offset < 0)
            throw std::invalid_argument("Invalid expert plan shape");
        gb::plan<<<1, 256, 0, cudaStream_t(stream)>>>((const uintptr_t *)peers, offset, local, (int *)perm, (int *)moved);
        runtime(cudaGetLastError());
    });
    m.def("gin_remap", [](uintptr_t ids, int n, uintptr_t perm, int count, uintptr_t stream) {
        if (n > 0) gb::remap<<<(n + 255) / 256, 256, 0, cudaStream_t(stream)>>>((int64_t *)ids, n, (const int *)perm, count);
        runtime(cudaGetLastError());
    });
    m.def("gin_copy", [](py::tuple panels, uintptr_t peers, uintptr_t perm, uintptr_t moved,
                         int rank, int local, int capacity, bool push, uintptr_t stream) {
        gb::Panels p{};
        if (!panels.size() || panels.size() > 16 || rank < 0 || rank >= 8 || local < 1 || local > 64)
            throw std::invalid_argument("Invalid GIN exchange dimensions");
        for (auto item : panels) {
            auto [src, dst, width] = item.cast<std::tuple<uintptr_t, uintptr_t, int>>();
            if (width <= 0 || width > capacity - p.total || !src || (src | dst) % 16 ||
                (p.count && bool(dst) != bool(p.dst[0])))
                throw std::invalid_argument("Invalid GIN exchange panel");
            p.src[p.count] = reinterpret_cast<uint4 *>(src);
            p.dst[p.count] = reinterpret_cast<uint4 *>(dst);
            p.width[p.count++] = width;
            p.total += width;
        }
        auto launch = [&](auto op) {
            const dim3 grid((p.total + 255) / 256, op == gb::Copy::Install ? local : gb::rounds);
            gb::copy<decltype(op)::value><<<grid, 256, 0, cudaStream_t(stream)>>>(
                p, (const uintptr_t *)peers, (const int *)perm, (const int *)moved, rank, local);
        };
        if (push) launch(std::integral_constant<gb::Copy, gb::Copy::Push>{});
        else if (p.dst[0]) launch(std::integral_constant<gb::Copy, gb::Copy::Install>{});
        else launch(std::integral_constant<gb::Copy, gb::Copy::Restore>{});
        runtime(cudaGetLastError());
    });
    bind_returns(m);
    m.def("rail_backend", &rail_backend);
    m.def("pipeline_rows", &pipeline_rows);
    py::class_<RailWindow>(m, "RailWindow")
        .def(py::init<uintptr_t, size_t, int, int, int>(), py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("address", &RailWindow::data)
        .def_property_readonly("connection", &RailWindow::device_connection)
        .def_property_readonly("contexts", &RailWindow::stripes)
        .def_property_readonly("segments", &RailWindow::segments)
        .def("exchange", &RailWindow::exchange)
        .def("close", &RailWindow::close, py::call_guard<py::gil_scoped_release>());
}
