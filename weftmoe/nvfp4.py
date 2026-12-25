"""B300 NVFP4 block-16 E2M1 operands with E4M3 block scales."""

from dataclasses import dataclass, field
import math
from typing import NamedTuple

import torch
import triton
import triton.language as tl

from . import blackwell_locality as locality
from .blackwell import BlackwellRuntime, _stage_routes, _validate_expert_weights


@triton.jit
def _encode_row(x, tensor_scale, COLS: tl.constexpr):
    values = x.to(tl.float32).reshape(COLS // 16, 16)
    # The instruction consumes pairs of adjacent elements and returns one byte per pair.
    maxval = tl.max(tl.abs(values), 1)
    sf = tl.minimum(tl.div_rn(maxval, 6.0 * tensor_scale), 448.0)
    sf = sf.to(tl.float8e4nv)
    divisor = sf.to(tl.float32) * tensor_scale
    normalized = tl.where(divisor[:, None] > 0, tl.div_rn(values, divisor[:, None]), 0.0)
    normalized = normalized.reshape(COLS)
    lo, hi = tl.split(normalized.reshape(COLS // 2, 2))
    packed = tl.inline_asm_elementwise(
        asm="{ .reg .b8 pair; cvt.rn.satfinite.e2m1x2.f32 pair, $2, $1; cvt.u16.u8 $0, pair; }",
        constraints="=h,f,f",
        args=[lo, hi],
        dtype=tl.uint16,
        is_pure=True,
        pack=1,
    )
    return packed.to(tl.uint8), sf.to(tl.uint8, bitcast=True)


@triton.jit
def _pack_rows(
    X,
    Data,
    Scale,
    tensor_scale,
    N: tl.constexpr,
    K: tl.constexpr,
    COLS: tl.constexpr,
    WEIGHT: tl.constexpr,
    GATE: tl.constexpr,
    High=None,
    WIRE: tl.constexpr = False,
):
    row = tl.program_id(0)
    start = tl.program_id(1) * COLS
    group = tl.arange(0, COLS // 16)
    x = tl.load(X + row.to(tl.int64) * K + start + tl.arange(0, COLS), start + tl.arange(0, COLS) < K, 0)
    packed, sf = _encode_row(x, tensor_scale, COLS)
    dest = row
    if WEIGHT:
        e, local = row // N, row % N
        sf_row = local
        if GATE:
            half = N // 2
            sf_row = ((local % half) // 8 * 2 + local // half) * 8 + local % 8
        if WIRE:
            dest = e * N + sf_row
        sf_m = sf_row // 128 * 128 + sf_row % 32 * 4 + (sf_row % 128) // 32
        sg = start // 16 + group
        sf_dest = ((e.to(tl.int64) * (K // 64) + sg // 4) * N + sf_m) * 4 + sg % 4
    else:
        sf_dest = row.to(tl.int64) * (K // 16) + start // 16 + group
    tl.store(Scale + sf_dest, sf, start // 16 + group < K // 16)
    col = start // 2 + tl.arange(0, COLS // 2)
    if High is not None:
        span: tl.constexpr = N // 4 if GATE else N // 2
        if local // span % 2:
            Data = High
        dest = e * (N // 2) + local // (2 * span) * span + local % span
    offset = dest.to(tl.int64) * (K // 2) + col
    tl.store(Data + offset, packed, col < K // 2)


@triton.jit
def _stage_nvfp4(X, Data, Scale, R, G, SR, SG, tensor_scale, H: tl.constexpr,
                 E: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, COLS: tl.constexpr):
    _pack_rows(X, Data, Scale, tensor_scale, 1, H, COLS, False, False)
    if tl.program_id(1) == 0:
        _stage_routes(R, G, SR, SG, E, K, BK)


class NVFP4Scales(NamedTuple):
    """Layer-wide dequantization factors, independent of the token batch."""

    x: float = 1 / 32
    w1: float = 1 / 64
    intermediate: float = 1 / 512
    w2: float = 1 / 64
    dy: float = 1 / 32
    dgate_up: float = 1 / 512


@dataclass(frozen=True)
class NVFP4Weights:
    fc1: tuple
    fc2: tuple
    tensor_scales: tuple
    canonical_rows: bool = field(default=False, kw_only=True, repr=False)

    def __post_init__(self):
        # Older three-argument wire payloads stored FC1 as alternating groups
        # of eight gate/up rows. Normalize once when importing those bytes.
        if not self.canonical_rows:
            data, scales = self.fc1
            if data.ndim != 3:
                raise ValueError("Expected packed NVFP4 expert rows [E,N,K/2]; regenerate with prepare_nvfp4_weights")
            e, n, k = data.shape
            rows = data.view(e, n // 16, 2, 8, k).transpose(1, 2).reshape_as(data)
            object.__setattr__(self, "fc1", (rows, scales))
            object.__setattr__(self, "canonical_rows", True)

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.__post_init__()


def _validate_scales(scales):
    if any(not math.isfinite(s) or s <= 0 for s in scales):
        raise ValueError("NVFP4 tensor scales must be finite and positive")


def nvfp4_block_stats(tensor, scale, *, operand="dy"):
    """Count finite-input block-16 scale range events along the last (reduction) axis.

    Scalar counts stay on the input device. Inspect representative activations or
    gradients outside the timed path, transposing to the GEMM orientation first.
    """
    _validate_scales((scale,))
    if not tensor.is_floating_point() or tensor.ndim == 0 or tensor.shape[-1] % 16:
        raise ValueError("Expected floating-point data with a last dimension divisible by 16")
    amax = tensor.detach().unflatten(-1, (-1, 16)).abs().amax(dim=-1).float()
    unrounded = amax / (6.0 * scale)
    if operand not in NVFP4Scales._fields:
        raise ValueError(f"Unknown NVFP4 operand {operand!r}")
    encoded = unrounded.clamp(max=448).to(torch.float8_e4m3fn).float()
    return {
        "blocks": amax.numel(),
        "nonzero_to_zero": ((amax > 0) & (encoded == 0)).sum(),
        "subnormal_scale": ((encoded > 0) & (encoded < 2**-6)).sum(),
        "above_range": (unrounded > 448).sum(),
    }


def _matrix_storage(w, die_local):
    e, n, k = w.shape
    shape = (e, n, k // 2)
    data = (locality.LocalRows.allocate(shape, torch.int8, w.device.index) if die_local
            else torch.empty(shape, dtype=torch.int8, device=w.device))
    sf = torch.empty((e, k // 64, n), dtype=torch.int32, device=w.device).transpose(1, 2)
    return data, sf


def _pack_matrix(w, scale, fc1, die_local, wire=False, out=None):
    e, n, k = w.shape
    data, sf = _matrix_storage(w, die_local) if out is None else out
    if not w.is_meta:
        low, high = data.halves if die_local else (data, None)
        _pack_rows[(e * n, triton.cdiv(k, 512))](
            w, low, sf.transpose(1, 2).view(torch.uint8), scale, n, k, 512, True, fc1, high, wire
        )
    return data, sf


def pack_expert_matrix(w, scale, *, fc1):
    """Export one canonical BF16 projection in the existing AWEX wire layout."""
    if w.ndim != 3 or w.dtype != torch.bfloat16 or not (w.is_cuda or w.is_meta) or not w.is_contiguous():
        raise ValueError("Expected contiguous BF16 expert matrices")
    if min(w.shape) <= 0 or w.shape[1] % (256 if fc1 else 128) or w.shape[2] % 128:
        raise ValueError("Unsupported NVFP4 expert matrix dimensions")
    _validate_scales((scale,))
    return _pack_matrix(w, scale, fc1, False, wire=True)


def prepare_nvfp4_weights(w1, w2, *, weight_scales=(1 / 64, 1 / 64), die_local=None, out=None):
    """Quantize canonical BF16 experts directly into their serving allocations."""
    _validate_expert_weights(w1, w2)
    if len(weight_scales) != 2:
        raise ValueError("Expected two weight scales")
    _validate_scales(weight_scales)
    if out is not None:
        # Reuse the layout and addresses captured by the serving graph.
        if tuple(weight_scales) != out.tensor_scales:
            raise ValueError("Cannot change the scales of captured NVFP4 weights")
        local = isinstance(out.fc1[0], locality.LocalRows)
        if isinstance(out.fc2[0], locality.LocalRows) != local or (die_local is not None and die_local != local):
            raise ValueError("Cannot change the placement of captured NVFP4 weights")
        die_local = local
    elif die_local is None:
        die_local = locality.enabled(w1.device)
    fc1 = _pack_matrix(w1, weight_scales[0], True, die_local, out=out.fc1 if out else None)
    fc2 = _pack_matrix(w2, weight_scales[1], False, die_local, out=out.fc2 if out else None)
    return NVFP4Weights(fc1, fc2, tuple(weight_scales), canonical_rows=True)


@dataclass(frozen=True)
class NVFP4TrainingMatrix:
    shape: tuple
    scale: float
    forward: tuple
    transposed: tuple
    transposed_high: tuple = (None, None)

    @property
    def device(self):
        return self.forward[0].device

    def local_panels(self, backward=True):
        # Expose contiguous physical storage. The forward scale tensor is an
        # MN-major view. Its underlying bytes already include the FC1 swizzle.
        data, sf = self.forward
        panels = (*data.halves, sf.transpose(1, 2))
        if backward:
            panels += self.transposed
            if self.transposed_high[0] is not None:
                panels += self.transposed_high
        return panels

    def record_stream(self, stream):
        for tensor in (*self.forward, *self.transposed, *self.transposed_high):
            if tensor is not None:
                tensor.record_stream(stream)


def _training_storage(w, scale, die_local):
    """Allocate the same two orientations for preparation and GIN compute images."""
    e, n, k = w.shape
    forward = _matrix_storage(w, die_local)
    # Each dGrad cluster computes 256 adjacent output channels.
    left = min(k, (k + 511) // 512 * 256) if die_local else k

    def transpose_storage(width, domain):
        if not width:
            return (None, None)
        shapes = [(e * width, n // div) for div in (2, 16)]
        if die_local:
            return tuple(locality.empty(shape, torch.uint8, w.device.index, domain) for shape in shapes)
        return tuple(torch.empty(shape, dtype=torch.uint8, device=w.device) for shape in shapes)

    return NVFP4TrainingMatrix(tuple(w.shape), scale, forward, transpose_storage(left, 0),
                               transpose_storage(k - left, 1))


def prepare_training_weights(w1, w2, *, weight_scales=(1 / 64, 1 / 64), die_local=None):
    """Quantize W and WT from one BF16 read per projection and optimizer version."""
    from .blackwell_cutlass import quantize_extension

    _validate_expert_weights(w1, w2)
    if len(weight_scales) != 2:
        raise ValueError("Expected two weight scales")
    _validate_scales(weight_scales)
    if die_local is None:
        die_local = locality.enabled(w1.device)
    result = []
    with torch.cuda.device(w1.device):
        ext = quantize_extension(*torch.cuda.get_device_capability(w1.device))
        stream = torch.cuda.current_stream().cuda_stream
        for index, (w, scale) in enumerate(zip((w1, w2), weight_scales)):
            e, n, k = w.shape
            matrix = _training_storage(w, scale, die_local)
            data, sf = matrix.forward
            low, high = data.halves if die_local else (data, None)
            ext.quantize_weight(
                w.data_ptr(),
                low.data_ptr(),
                high.data_ptr() if high is not None else 0,
                sf.data_ptr(),
                *(t.data_ptr() if t is not None else 0 for t in (*matrix.transposed, *matrix.transposed_high)),
                matrix.transposed[0].shape[0] // e,
                e,
                n,
                k,
                scale,
                index == 0,
                stream,
            )
            result.append(matrix)
    return tuple(result)


def forward_weights(w1, w2, scales, affinity, save):
    if save and not isinstance(w1, NVFP4TrainingMatrix):
        w1, w2 = prepare_training_weights(w1, w2, weight_scales=scales, die_local=affinity)
    if isinstance(w1, NVFP4TrainingMatrix):
        if (w1.scale, w2.scale) != scales:
            raise ValueError("Prepared NVFP4 training scales differ from the runtime")
        weights = NVFP4Weights(w1.forward, w2.forward, scales, canonical_rows=True)
    else:
        weights = prepare_nvfp4_weights(w1, w2, weight_scales=scales, die_local=affinity)
    return weights, w1, w2


def framework_scales():
    import json
    import os
    return NVFP4Scales(**json.loads(os.environ.get("WEFTMOE_NVFP4_SCALES", "{}")))


def stage_nvfp4(buffer, x, routes, gates, scale):
    n, k = x.shape
    if n:
        _stage_nvfp4[(n, triton.cdiv(k, 2048))](
            x, buffer.x, buffer.x_sf.view(torch.uint8), routes, gates,
            buffer.topk_idx, buffer.topk_weights, scale, k, buffer.num_experts,
            buffer.num_topk, triton.next_power_of_2(buffer.num_topk), 2048, num_warps=16,
        )


def validate_prepared(b, device, x, routes, gates, weights, x_scale, intermediate_scale):
    _validate_scales((x_scale, intermediate_scale))
    if not isinstance(weights, NVFP4Weights):
        raise TypeError("Expected prepared NVFP4 expert weights")
    e = b.num_experts // b.group.size()
    matrices = ((weights.fc1, 2 * b.intermediate_hidden, b.hidden // 2),
                (weights.fc2, b.hidden, b.intermediate_hidden // 2))
    for (data, scales), cols, packed in matrices:
        shape = (e, cols, packed)
        if isinstance(data, locality.LocalRows) != getattr(b, "die_affinity", False):
            raise ValueError("NVFP4 weight residency must match the runtime die affinity")
        if data.shape != shape:
            raise ValueError("NVFP4 weights do not match the prepared experts")
        if data.dtype != torch.int8 or not data.is_contiguous():
            raise ValueError("Expected contiguous packed E2M1 expert weights")
        if (scales.dtype != torch.int32 or scales.shape != (e, cols, packed // 32)
                or scales.stride(1) != 1 or scales.stride(2) < cols or scales.stride(2) % 4
                or scales.stride(0) != scales.size(2) * scales.stride(2)):
            raise ValueError("Expected MN-major packed block-16 expert scales")
    if len(weights.tensor_scales) != 2:
        raise ValueError("Expected one layer scale for each expert matrix")
    _validate_scales(weights.tensor_scales)
    if any(t.device != device for t in (x, routes, gates, *weights.fc1, *weights.fc2)):
        raise ValueError("NVFP4 inputs and weights must share the workspace device")
    if x.ndim != 2 or x.shape[1] != b.hidden or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("Expected contiguous [tokens, H] BF16 input")
    for t, dtype in ((routes, torch.int32), (gates, torch.float32)):
        if t.shape != (x.shape[0], b.num_topk) or t.dtype != dtype or not t.is_contiguous():
            raise ValueError("Invalid NVFP4 routing shape, dtype or layout")


def saved_x_panels(storage, hidden):
    """Split the routed row-major X codes and block scales saved by dispatch."""
    rows = len(storage)
    data, scales = storage.view(-1).split([rows * (hidden // 2), rows * (hidden // 16)])
    return data.view(rows, hidden // 2), scales.view(rows, hidden // 16)


class NVFP4Runtime(BlackwellRuntime):
    """Persistent NVLink expert kernel on one Blackwell node."""

    def __init__(
        self, group, experts, top_k, hidden, intermediate, capacity, stream, training=False, max_saved=1, *, compute_sms=None,
        decode_max_tokens=None,
    ):
        super().__init__(
            group, experts, top_k, hidden, intermediate, capacity, stream, training, max_saved, fp4=True, compute_sms=compute_sms,
            decode_max_tokens=decode_max_tokens,
        )
        self.scales = NVFP4Scales()
        if training:
            import torch.distributed._symmetric_memory as symm
            allocator = torch if group.size() == 1 else symm
            self.dy_buffer = allocator.empty(
                (self.buffer.num_max_tokens_per_rank, hidden), dtype=torch.bfloat16, device=stream.device
            )
            self.dy_handle = None if group.size() == 1 else symm.rendezvous(self.dy_buffer, group=group)
            pointers = self.dy_handle.buffer_ptrs if self.dy_handle else [self.dy_buffer.data_ptr()]
            self.dy_peers = torch.tensor(pointers, device=stream.device, dtype=torch.int64)

    def _run(self, x, routes, gates, w1, w2, *, save=False, shared=None, placement=None):
        from .blackwell_backward import Tape, checkpoint

        if placement is not None:
            raise ValueError("NVFP4 does not support expert placement")
        b = self.buffer
        if shared is not None and (
            not self.training or torch.cuda.current_stream() != self.stream
            or b.intermediate_hidden % 256 or b.hidden % 256
            or x.device != self.stream.device or x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16
            or shared.w1.shape != (2 * b.intermediate_hidden, b.hidden)
            or shared.w2.shape != (b.hidden, b.intermediate_hidden)
        ):
            raise ValueError("Shared NVFP4 requires aligned BF16 input on the training stream and H/I multiples of 256")
        sx, s1, sm, s2 = self.scales[:4]
        weights, w1, w2 = forward_weights(w1, w2, (s1, s2), self.buffer.die_affinity, save)
        if not save and shared is None:
            return self.inference(x, routes, gates, weights, sx, sm)
        if save and len(self.tapes) >= self.max_saved:
            raise RuntimeError("Blackwell training tape capacity exhausted")
        if not save:
            validate_prepared(b, self.stream.device, x, routes, gates, weights, sx, sm)
        stage_nvfp4(b, x, routes, gates, sx)
        buffers, ends = checkpoint(b, len(x), x.device, self.alignment) if save else ((), None)
        y = torch.empty_like(x)
        self.launch(
            y, weights.fc1, weights.fc2, b, tensor_scales=(sx * s1, sm, sm * s2), saved=buffers,
            shared=shared, shared_x=x,
        )
        if not save:
            return y
        saved_x, ab, expert_gates, origins = buffers[-4:]
        tape = Tape(y, (routes.clone(), w1, w2, saved_x, ab, expert_gates, origins, ends))
        self.tapes.add(tape)
        return tape

    def inference(self, x, routes, gates, weights, x_scale, intermediate_scale):
        b = self.buffer
        validate_prepared(b, self.stream.device, x, routes, gates, weights, x_scale, intermediate_scale)
        caller = torch.cuda.current_stream(x.device)
        if caller != self.stream:
            self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            stage_nvfp4(b, x, routes, gates, x_scale)
            out = torch.empty_like(x)
            self.launch(
                out,
                weights.fc1,
                weights.fc2,
                b,
                tensor_scales=(
                    x_scale * weights.tensor_scales[0],
                    intermediate_scale,
                    intermediate_scale * weights.tensor_scales[1],
                ),
            )
            if caller != self.stream:
                for t in (x, routes, gates, *weights.fc1, *weights.fc2):
                    t.record_stream(self.stream)
                out.record_stream(caller)
        if caller != self.stream:
            caller.wait_stream(self.stream)
        return out

    def usage(self):
        result = super().usage()
        if self.training:
            result["symmetric_bytes"] += self.dy_buffer.nbytes
        return result

    def retire_peer_mappings(self):
        super().retire_peer_mappings()
        if self.training:
            self.dy_handle = self.dy_buffer = None
