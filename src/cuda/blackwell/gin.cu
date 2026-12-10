// Each NVLink lane exchanges registered, rank-local slices with the same
// lane of every other node. Each stripe advances its own GIN signal sequence.
#include <cuda_runtime.h>
#include "fused/comm/gin.cuh"
#include <pybind11/pybind11.h>
#include <algorithm>
#include <cstdint>
#include <cassert>
#include <stdexcept>
#include <string>

namespace py = pybind11;

static void check(ncclResult_t rc, const char* call) {
    if (rc != ncclSuccess)
        throw std::runtime_error(std::string(call) + ": " + ncclGetErrorString(rc));
}

static int rail_backend(uintptr_t ptr, int nodes) {
    auto host = reinterpret_cast<ncclComm_t>(ptr);
    ncclCommProperties_t properties = NCCL_COMM_PROPERTIES_INITIALIZER;
    check(ncclCommQueryProperties(host, &properties), "ncclCommQueryProperties");
    if (!properties.deviceApiSupport || ncclTeamRail(host).nRanks != nodes)
        return NCCL_GIN_TYPE_NONE;
    return properties.railedGinType;
}

__global__ __launch_bounds__(512) void exchange_slices(ncclDevComm_t comm, ncclWindow_t window,
                                size_t source, size_t dest, size_t stride,
                                const int64_t* sizes, bool broadcast, int stripes) {
    if (threadIdx.x % 32 != 0) return;
    const int stripe = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (stripe >= stripes) return;
    weftmoe::sm100::exchange_stripe(comm, window, source, dest, stride,
                                   [&](int peer) { return sizes[peer]; }, broadcast, stripes, stripe);
}

class RailWindow {
    ncclComm_t host;
    ncclDevComm_t dev{};
    ncclWindow_t window = nullptr;
    void* allocation = nullptr;
    bool created = false;
    size_t extent;
    int nodes;
    int contexts;
    weftmoe::sm100::GinConnection *connection = nullptr;

public:
    RailWindow(uintptr_t ptr, size_t bytes, int expected_nodes, int stripes)
        : host(reinterpret_cast<ncclComm_t>(ptr)), extent(bytes), nodes(expected_nodes) {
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
            check(ncclMemAlloc(&allocation, bytes), "ncclMemAlloc");
            check(ncclCommWindowRegister(host, allocation, bytes, &window,
                                         NCCL_WIN_STRICT_ORDERING), "ncclCommWindowRegister");
            weftmoe::sm100::GinConnection descriptor{dev, window, contexts};
            auto rc = cudaMalloc(&connection, sizeof(descriptor));
            if (rc == cudaSuccess)
                rc = cudaMemcpy(connection, &descriptor, sizeof(descriptor), cudaMemcpyHostToDevice);
            if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
        } catch (...) {
            close();
            throw;
        }
    }
    uintptr_t data() const { return reinterpret_cast<uintptr_t>(allocation); }
    uintptr_t device_connection() const { return reinterpret_cast<uintptr_t>(connection); }
    int stripes() const { return contexts; }
    void exchange(size_t src, size_t dst, size_t stride, uintptr_t sizes,
                  bool broadcast, uintptr_t raw_stream, bool compact) {
        if (!window || stride > extent / nodes || src > extent - stride * nodes ||
            dst > extent - stride * nodes)
            throw std::out_of_range("GIN window slice exceeds allocation");
        const int warps = compact ? std::min(contexts, 16) : 1;
        exchange_slices<<<(contexts + warps - 1) / warps, warps * 32, 0, reinterpret_cast<cudaStream_t>(raw_stream)>>>(
            dev, window, src, dst, stride, reinterpret_cast<const int64_t*>(sizes), broadcast, contexts);
        auto rc = cudaGetLastError();
        if (rc != cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));
    }
    void close() {
        if (connection) { cudaFree(connection); connection = nullptr; }
        if (window) { check(ncclCommWindowDeregister(host, window), "ncclCommWindowDeregister"); window = nullptr; }
        if (allocation) { check(ncclMemFree(allocation), "ncclMemFree"); allocation = nullptr; }
        if (created) { check(ncclDevCommDestroy(host, &dev), "ncclDevCommDestroy"); created = false; }
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rail_backend", &rail_backend);
    py::class_<RailWindow>(m, "RailWindow")
        .def(py::init<uintptr_t, size_t, int, int>(), py::call_guard<py::gil_scoped_release>())
        .def_property_readonly("address", &RailWindow::data)
        .def_property_readonly("connection", &RailWindow::device_connection)
        .def_property_readonly("contexts", &RailWindow::stripes)
        .def("exchange", &RailWindow::exchange)
        .def("close", &RailWindow::close, py::call_guard<py::gil_scoped_release>());
}
