"""Block-wise E4M3 compute and explicitly prepared expert weights.

Scales always multiply FP8 values to recover the represented value. Weight
preparation belongs outside forward/backward; activations use current amax.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import weakref

import torch

from .runtime import _extension


@lru_cache(None)
def _check_arch(device: torch.device):
    if torch.cuda.get_device_capability(device) not in ((9, 0), (10, 3)):
        raise ValueError("WeftMoE block-wise FP8 requires SM90 or SM103")


def _check_tensor(tensor, *, dtypes, ndim=(2, 3)):
    if (not isinstance(tensor, torch.Tensor) or not tensor.is_cuda
            or tensor.dtype not in dtypes or tensor.ndim not in ndim
            or not tensor.is_contiguous()):
        raise ValueError(f"Expected a contiguous CUDA tensor of rank {ndim}, dtype {dtypes}")
    _check_arch(tensor.device)


@dataclass(frozen=True)
class FP8Tensor:
    """K-contiguous E4M3 tensor with an explicit logical (unpadded) shape.

    The last dimension of data is padded to 128. scales is contiguous FP32,
    with one value per [block_rows, block_cols] block in each logical matrix.
    """
    data: torch.Tensor
    scales: torch.Tensor
    shape: tuple[int, ...]
    block_rows: int = 1

    @property
    def block_cols(self):
        if self.block_rows != 1:
            return self.block_rows
        if (torch.cuda.get_device_capability(self.data.device) == (10, 3)
                and self.scales.shape[-1] == (self.shape[-1] + 31) // 32):
            return 32
        return 128

    def __post_init__(self):
        _check_tensor(self.data, dtypes=(torch.float8_e4m3fn,))
        _check_tensor(self.scales, dtypes=(torch.float32,))
        if (self.block_rows not in (1, 32, 128) or len(self.shape) not in (2, 3)
                or any(not isinstance(n, int) or n < 0 for n in self.shape)):
            raise ValueError("Invalid FP8 logical shape or block_rows")
        m, k = self.shape[-2:]
        prefix = self.shape[:-2]
        if (self.data.shape != (*prefix, m, (k + 127) // 128 * 128)
                or self.scales.shape != (*prefix, (m + self.block_rows - 1) // self.block_rows,
                                         (k + self.block_cols - 1) // self.block_cols)
                or (self.block_cols == 32 and torch.cuda.get_device_capability(self.data.device) != (10, 3))
                or self.scales.device != self.data.device):
            raise ValueError("FP8 storage/scales do not match the logical matrix")

    def tensors(self):
        return self.data, self.scales

    def matrix(self, expert: int) -> FP8Tensor:
        if len(self.shape) != 3:
            raise ValueError("Only batched FP8 tensors have expert matrices")
        return FP8Tensor(self.data[expert], self.scales[expert], self.shape[1:], self.block_rows)

    def dequantize(self) -> torch.Tensor:
        """Diagnostic/reference operation; compute kernels never call this."""
        scale = self.scales.repeat_interleave(self.block_rows, -2).repeat_interleave(self.block_cols, -1)
        return self.data[..., :self.shape[-1]].float() * scale[..., :self.shape[-2], :self.shape[-1]]


def _storage(shape, block_rows, device):
    m, k = shape[-2:]
    q = torch.empty((*shape[:-2], m, (k + 127) // 128 * 128),
                    dtype=torch.float8_e4m3fn, device=device)
    cols = block_rows if block_rows != 1 else (32 if torch.cuda.get_device_capability(device) == (10, 3) else 128)
    s = torch.empty((*shape[:-2], (m + block_rows - 1) // block_rows, (k + cols - 1) // cols),
                    dtype=torch.float32, device=device)
    return FP8Tensor(q, s, tuple(shape), block_rows)


def quantize_fp8(tensor: torch.Tensor, *, block_rows: int = 1,
                 transpose: bool = False) -> FP8Tensor:
    """Quantize directly from BF16/FP32, optionally along original columns.

    transpose=True computes amax along original rows per channel, then
    writes K-contiguous transposed data. It never requantizes a rowwise FP8
    tensor. Batch boundaries (experts) are independent quantization domains.
    """
    _check_tensor(tensor, dtypes=(torch.bfloat16, torch.float32))
    if block_rows not in (1, 32, 128):
        raise ValueError("block_rows must be 1, 32 or 128")
    shape = tuple(tensor.shape)
    if transpose:
        shape = (*shape[:-2], shape[-1], shape[-2])
    with torch.cuda.device(tensor.device):
        result = _storage(shape, block_rows, tensor.device)
        stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability(tensor.device) == (10, 3):
            from .blackwell_fp8 import quantize_into
            quantize_into(tensor, result, transpose)
        else:
            _extension().fp8_quantize(tensor, result.data, result.scales,
                                      block_rows, transpose, stream.cuda_stream)
        tensor.record_stream(stream)
    return result


def _quantize_fp8_weight_pair(tensor: torch.Tensor) -> tuple[FP8Tensor, FP8Tensor]:
    """Explicitly produce both orientations. The SM90 training path fuses these writes."""
    _check_tensor(tensor, dtypes=(torch.bfloat16, torch.float32))
    if torch.cuda.get_device_capability(tensor.device) == (10, 3):
        row = quantize_fp8(tensor, block_rows=32)
        return row, transpose_fp8_weight(row)
    shape = tuple(tensor.shape)
    with torch.cuda.device(tensor.device):
        row = _storage(shape, 128, tensor.device)
        column = _storage((*shape[:-2], shape[-1], shape[-2]), 128, tensor.device)
        stream = torch.cuda.current_stream()
        _extension().fp8_quantize_weight(tensor, row.data, row.scales,
                                         column.data, column.scales, stream.cuda_stream)
        tensor.record_stream(stream)
    return row, column


def transpose_fp8_weight(weight: FP8Tensor) -> FP8Tensor:
    """Transpose square weight blocks and their scales, preserving bits."""
    if weight.block_rows not in (32, 128):
        raise ValueError("Rowwise activations require a new columnwise quantization")
    shape = (*weight.shape[:-2], weight.shape[-1], weight.shape[-2])
    with torch.cuda.device(weight.data.device):
        result = _storage(shape, weight.block_rows, weight.data.device)
        stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability(weight.data.device) == (10, 3):
            result.data.zero_()
            result.data[..., :shape[-1]].copy_(weight.data[..., :weight.shape[-1]].mT)
            result.scales.copy_(weight.scales.mT)
            return result
        _extension().fp8_transpose_weight(weight.data, weight.scales,
            result.data, result.scales, weight.shape[-1], stream.cuda_stream)
        weight.data.record_stream(stream)
        weight.scales.record_stream(stream)
    return result


def fp8_gemm(a: FP8Tensor, b: FP8Tensor | LocalFP8Weight, *, dtype=torch.bfloat16,
             out: torch.Tensor | None = None, accumulate: bool = False) -> torch.Tensor:
    """Reference/diagnostic A @ B.T using FP8 Tensor Cores and block-scaled FP32 sums.

    This standalone kernel is not pipelined; use training/decode for production MoE.
    """
    if isinstance(b, LocalFP8Weight):
        b = b.canonical()
    if (len(a.shape) != 2 or len(b.shape) != 2 or a.shape[1] != b.shape[1]
            or a.data.device != b.data.device):
        raise ValueError("FP8 GEMM requires [M,K], [N,K] on the same device")
    if dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("FP8 GEMM output dtype must be BF16 or FP32")
    if accumulate and (out is None or out.dtype != torch.float32):
        raise ValueError("FP8 accumulation requires an existing FP32 output")
    with torch.cuda.device(a.data.device):
        if out is None:
            out = torch.empty((a.shape[0], b.shape[0]), dtype=dtype, device=a.data.device)
        elif (out.dtype != dtype or out.device != a.data.device
              or out.shape != (a.shape[0], b.shape[0]) or not out.is_contiguous()):
            raise ValueError("FP8 output shape, dtype, device or layout mismatch")
        stream = torch.cuda.current_stream()
        if torch.cuda.get_device_capability(a.data.device) == (10, 3):
            from .blackwell_fp8 import diagnostic_gemm
            diagnostic_gemm(a, b, out, accumulate)
            return out
        _extension().fp8_gemm(a.data, a.scales, b.data, b.scales, out,
            a.shape[1], a.block_rows, b.block_rows, accumulate, stream.cuda_stream)
        for tensor in (a.data, a.scales, b.data, b.scales, out):
            tensor.record_stream(stream)
    return out


@dataclass(frozen=True)
class LocalFP8Weight:
    """Canonical block scales and two complementary row ranges of one FP8 matrix."""
    halves: tuple[torch.Tensor, torch.Tensor]
    scales: torch.Tensor
    shape: tuple[int, ...]
    gate: bool
    block_rows: int = 32

    @property
    def block_cols(self):
        return self.block_rows

    @classmethod
    def allocate(cls, shape, gate, device):
        from .blackwell_locality import LocalRows
        halves = LocalRows.allocate(shape, torch.float8_e4m3fn, device).halves
        e, n, k = shape
        scales = torch.empty((e, n // 32, k // 32), device=device, dtype=torch.float32)
        return cls(halves, scales, shape, gate)

    def tensors(self):
        return (*self.halves, self.scales)

    def matrix(self, expert):
        return LocalFP8Weight(tuple(t[expert] for t in self.halves),
                              self.scales[expert], self.shape[1:], self.gate)

    def canonical(self):
        groups = 2 if self.gate else 1
        parts = [v.unflatten(-2, (groups, -1)) for v in self.halves]
        data = torch.cat(parts, dim=-2).reshape(self.shape)
        return FP8Tensor(data, self.scales, self.shape, self.block_rows)

    def dequantize(self):
        return self.canonical().dequantize()

    def copy_bytes(self, data):
        parts = data.unflatten(-2, (2 if self.gate else 1, -1)).chunk(2, dim=-2)
        for src, dst in zip(parts, self.halves):
            dst.unflatten(-2, (2 if self.gate else 1, -1)).copy_(src)


@dataclass(frozen=True)
class PreparedFP8Weights:
    """One immutable weight version. SM103 dGrad reads the forward layout.

    Refresh by constructing another object after optimizer.step(). Existing
    tapes retain the old object. Mutating any data/scale tensor is an error.
    The FP32-master adapter explicitly invalidates old versions before reusing
    their storage; those objects and tapes can no longer be used for compute.
    """
    w1: FP8Tensor | LocalFP8Weight
    w2: FP8Tensor | LocalFP8Weight
    w1_t: FP8Tensor | None
    w2_t: FP8Tensor | None
    version: int
    _ready: torch.cuda.Event = field(repr=False, compare=False)
    _tensor_versions: tuple[int, ...] = field(repr=False)
    _sources: tuple = field(default=(), repr=False, compare=False)
    _cache_key: int = field(default=0, repr=False, compare=False)
    _mma_scales: tuple = field(default=(), repr=False, compare=False)

    def _tensors(self):
        return tuple(t for w in (self.w1, self.w2, self.w1_t, self.w2_t)
                     if w is not None for t in w.tensors()) + self._mma_scales

    def _validate_version(self, *, training: bool = False):
        if tuple(t._version for t in self._tensors()) != self._tensor_versions:
            raise RuntimeError("Prepared FP8 weights were modified; prepare a new weight version")
        if training and torch.cuda.get_device_capability(self.w1.scales.device) == (9, 0) and (self.w1_t is None or self.w2_t is None):
            raise ValueError("Backward requires weights prepared with training=True")

    def wait(self, *, training: bool = False):
        self._validate_version(training=training)
        with torch.cuda.device(self.w1.scales.device):
            stream = torch.cuda.current_stream()
            stream.wait_event(self._ready)
            for tensor in self._tensors():
                tensor.record_stream(stream)

    def check_masters(self, x, w1, w2):
        if (w1.shape != self.w1.shape or w2.shape != self.w2.shape
                or w1.dtype not in (torch.bfloat16, torch.float32)
                or w2.dtype not in (torch.bfloat16, torch.float32)
                or w1.device != x.device or w2.device != x.device):
            raise ValueError("FP8 autograd requires matching BF16/FP32 parameter tensors")
        self.validate_parameters(w1, w2)

    def validate_parameters(self, w1, w2):
        """Reject a stale cache when prepared from these trainable parameters.

        Imported FP8 checkpoints have no master-parameter provenance; their
        caller explicitly chooses the associated high-precision parameters.
        """
        for parameter, source in zip((w1, w2), self._sources):
            if source is None:
                continue
            reference, version = source
            if reference() is not parameter:
                raise ValueError("FP8 cache was prepared from different parameters")
            if version is not None and parameter._version != version:
                raise RuntimeError("FP8 cache is stale after a parameter update; prepare new weights")


@torch.inference_mode(False)
@torch.no_grad()
def _seal_weights(weights, version, sources=(), *, cache_key=0):
    """Publish the weight version and its device-specific scale descriptors."""
    with torch.cuda.device(weights[0].scales.device):
        mma_scales = ()
        if torch.cuda.get_device_capability(weights[0].scales.device) == (10, 3):
            from .blackwell_fp8 import pack_weight_scales
            w1, w2 = weights[:2]
            mma_scales = (pack_weight_scales(w1.scales, gate=True), pack_weight_scales(w2.scales),
                          pack_weight_scales(w1.scales.mT), pack_weight_scales(w2.scales.mT))
        event = torch.cuda.Event()
        event.record()
    tensors = tuple(t for w in weights if w is not None for t in w.tensors()) + mma_scales
    return PreparedFP8Weights(*weights, version, event,
                              tuple(t._version for t in tensors), tuple(sources), cache_key, mma_scales)


@torch.inference_mode(False)
@torch.no_grad()
def prepare_fp8_weights(w1: torch.Tensor | FP8Tensor,
                        w2: torch.Tensor | FP8Tensor, *, training: bool = True,
                        version: int = 0, die_local: bool | None = None) -> PreparedFP8Weights:
    """Prepare outside the MoE call, from BF16/FP32 or prequantized weights.

    On SM103 training and inference share W and its block scales.
    Pass the negotiated runtime placement when preparing weights for an EP group.
    On SM90 training quantization emits W and W.T together, using the same FP8 bytes
    and block scales. SM103 converts imported non-power-of-two block scales
    and their FP8 bytes once during preparation.
    BF16/FP32 inputs stay asynchronous: nonfinite source blocks produce NaN
    scales. Imported FP8 bytes/scales are validated with one host synchronization.
    W1 uses canonical [gate, up] rows; internal packing must preserve their
    separate logical block scales.
    """
    if not isinstance(version, int) or not 0 <= version < 2**64:
        raise ValueError("weight version must be an unsigned 64-bit integer")
    if not all(isinstance(w, (torch.Tensor, FP8Tensor)) for w in (w1, w2)):
        raise ValueError("Expected BF16/FP32 tensors or block-quantized FP8 tensors")
    device = w1.scales.device if isinstance(w1, FP8Tensor) else w1.device
    second_device = w2.scales.device if isinstance(w2, FP8Tensor) else w2.device
    if (len(w1.shape) != 3 or len(w2.shape) != 3 or w1.shape[0] != w2.shape[0]
            or w1.shape[1] != 2 * w2.shape[2] or w1.shape[2] != w2.shape[1]
            or device != second_device or min(*w1.shape, *w2.shape) == 0
            or w1.shape[2] % 128 or w2.shape[2] % 128):
        raise ValueError("Expected W1 [E,2I,H], W2 [E,H,I], H/I multiples of 128")
    blackwell = device.type == "cuda" and torch.cuda.get_device_capability(device) == (10, 3)
    block_size = 32 if blackwell else 128
    localized = False
    if blackwell:
        from .blackwell_locality import enabled
        localized = enabled(device) if die_local is None else die_local
    sources, prepared, transposed, valid = [], [], [], []
    with torch.cuda.device(device):
        for kind, w in enumerate((w1, w2)):
            imported = isinstance(w, FP8Tensor)
            wt = None
            if imported:
                if w.block_rows not in (block_size, 128):
                    raise ValueError("Expert weights require supported square quantization blocks")
                valid.extend(((torch.isfinite(w.scales) & (w.scales > 0)).all(),
                              ((w.data.view(torch.uint8) & 0x7f) != 0x7f).all()))
                scales = w.scales
                if w.block_rows != block_size:
                    repeat = w.block_rows // block_size
                    scales = scales.repeat_interleave(repeat, -2).repeat_interleave(repeat, -1)
            else:
                _check_tensor(w, dtypes=(torch.bfloat16, torch.float32), ndim=(3,))
            if localized:
                from .blackwell_fp8 import quantize_into
                row = LocalFP8Weight.allocate(tuple(w.shape), kind == 0, device)
                if imported:
                    row.copy_bytes(w.data)
                    row.scales.copy_(scales)
                else:
                    quantize_into(w, row)
            elif imported:
                row = FP8Tensor(w.data.clone(), scales.clone(), w.shape, block_size)
                if training and not blackwell:
                    wt = transpose_fp8_weight(row)
            elif training and not blackwell:
                row, wt = _quantize_fp8_weight_pair(w)
            else:
                row = quantize_fp8(w, block_rows=block_size)
            if imported and blackwell:
                from .blackwell_fp8 import normalize_imported_weight
                normalize_imported_weight(row)
            sources.append(None if imported else (weakref.ref(w), None if w.is_inference() else w._version))
            prepared.append(row)
            transposed.append(wt)
        if valid and not torch.stack(valid).all().item():
            raise ValueError("FP8 weights must be finite and scales finite and positive")
    return _seal_weights((*prepared, *transposed), version, sources)
