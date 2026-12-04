// Optional CUDA 13.4 backend. Domain pools are used by PyTorch's caching allocator.
#include <array>
#include <cuda.h>
#include <cuda_runtime.h>
#include <map>
#include <mutex>
#include <pybind11/pybind11.h>
#include <stdexcept>

namespace {
void check(CUresult rc) {
    if (rc != CUDA_SUCCESS) {
        const char *msg = nullptr;
        cuGetErrorString(rc, &msg);
        throw std::runtime_error(msg ? msg : "CUDA locality operation failed");
    }
}
std::mutex mutex;
std::map<int, std::array<CUmemoryPool, 2>> pools;

CUdeviceptr allocate(size_t bytes, int device, int domain, CUstream stream) {
    std::lock_guard<std::mutex> lock(mutex);
    auto &pool = pools[device][domain];
    if (!pool) {
        CUmemPoolProps p{};
        p.allocType = CU_MEM_ALLOCATION_TYPE_PINNED;
        p.location.type = CU_MEM_LOCATION_TYPE_DEVICE_LOCALITY_DOMAIN;
        p.location.localized.deviceId = device;
        p.location.localized.localityDomainId = domain;
        check(cuMemPoolCreate(&pool, &p));
    }
    CUdeviceptr ptr{};
    check(cuMemAllocFromPoolAsync(&ptr, bytes, pool, stream));
    return ptr;
}


__global__ void chase(const unsigned *chains, unsigned *samples, int sms) {
    if (threadIdx.x)
        return;
    unsigned sm;
    asm("mov.u32 %0, %%smid;" : "=r"(sm));
    if (sm >= sms)
        return;
    for (int c = 0; c < 8; ++c) {
        auto p = chains + (sm * 8 + c) * 1024;
        unsigned idx = 0;
        auto begin = clock64();
#pragma unroll
        for (int i = 0; i < 32; ++i)
            asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(idx) : "l"(p + idx));
        auto end = clock64();
        samples[sm * 8 + c] = idx == 0 ? unsigned(end - begin) : 0;
    }
}
void probe(uintptr_t chains, uintptr_t samples, int sms, uintptr_t stream) {
    int shared;
    int device;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
    auto rc = cudaFuncSetAttribute(chase, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    if (rc == cudaSuccess) {
        chase<<<sms, 32, shared, reinterpret_cast<cudaStream_t>(stream)>>>(
            reinterpret_cast<unsigned *>(chains), reinterpret_cast<unsigned *>(samples), sms);
        rc = cudaGetLastError();
    }
    if (rc != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(rc));
}
} // namespace
extern "C" void *weft_alloc0(size_t bytes, int device, CUstream s) {
    return (void *)allocate(bytes, device, 0, s);
}
extern "C" void *weft_alloc1(size_t bytes, int device, CUstream s) {
    return (void *)allocate(bytes, device, 1, s);
}
extern "C" void weft_free(void *p, size_t, int, CUstream s) { check(cuMemFreeAsync((CUdeviceptr)p, s)); }
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe", &probe);
    m.def("ordinal", [](uintptr_t ptr) {
        int d;
        check(cuPointerGetAttribute(&d, CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL, ptr));
        return d;
    });
}
