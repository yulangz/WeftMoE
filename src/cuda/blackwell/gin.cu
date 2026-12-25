// Each NVLink lane exchanges registered, rank-local slices with the same
// lane of every other node. Each stripe advances its own GIN signal sequence.
#include <cuda_runtime.h>
#include <cuda.h>
#include "fused/comm/gin.cuh"
#include "gin_rows.cuh"
#include <pybind11/pybind11.h>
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

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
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
