#include <pybind11/pybind11.h>
#include <cuda_runtime.h>
#include <stdexcept>
#include "nvfp4_quantize.cuh"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("quantize_with_layer_scale", &weft_nvfp4::quantize);
    m.def("quantize_weight", &weft_nvfp4::quantize_weight);
}
