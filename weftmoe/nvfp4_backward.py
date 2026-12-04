"""Block-16 row and column quantization for Blackwell."""

import torch

from .blackwell_cutlass import quantize_extension


def quantize(value, ends, scale, *, row=False, regular=0):
    rows, features = value.shape

    def allocate(enabled):
        if enabled:
            shapes = [(rows, features // div) for div in (2, 16)]
            return tuple(torch.empty(shape, device=value.device, dtype=torch.uint8) for shape in shapes)
        return value, value

    d, s = allocate(row)
    dt, st = allocate(True)
    ext = quantize_extension(*torch.cuda.get_device_capability(value.device))
    ext.quantize_with_layer_scale(
        value.data_ptr(), ends.data_ptr() if ends is not None else 0,
        *(v.data_ptr() for v in (d, s, dt, st)),
        rows,
        features,
        rows // regular if regular else len(ends),
        regular,
        scale,
        row,
        torch.cuda.current_stream(value.device).cuda_stream,
    )
    return (d, s), (dt, st)
