"""Local BF16 shared expert, with a routed-only fallback at the call site."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from . import _shared_tp


def validate(x, weights, gate):
    """Reject malformed parameters before a dense fallback can broadcast them."""
    if (x.ndim != 2 or not isinstance(weights, (list, tuple)) or len(weights) != 2
            or any(not isinstance(w, torch.Tensor) or w.ndim != 2 for w in weights)
            or weights[0].size(0) == 0 or weights[0].size(0) % 2 or weights[0].size(1) != x.size(1)
            or weights[1].shape != (x.size(1), weights[0].size(0) // 2)):
        raise ValueError("Expected shared weights [2J,H] and [H,J] with J > 0")
    if gate is not None and (not isinstance(gate, torch.Tensor) or gate.shape != (1, x.size(1))):
        raise ValueError("Expected a shared output gate of shape [1,H]")
    if any(t is not None and (t.dtype != x.dtype or t.device != x.device) for t in (*weights, gate)):
        raise ValueError("Shared weights and gate must match input dtype and device")


def training_backend(runtime, x):
    """Choose the collective sequence independently of each rank's local layout."""
    if not isinstance(x, torch.Tensor) or not x.is_cuda:
        return False
    from .gradient_add import supported
    return supported(runtime)


def supported(runtime, x, weights):
    """Validate physical launch weights. Standalone callers require full width."""
    if not training_backend(runtime, x):
        return False
    widths = (runtime.intermediate,)
    if runtime.precision in ("bf16", "fp8") and runtime.intermediate in (512, 1024):
        widths += (_shared_tp.STORAGE_WIDTH,)
    return (
        x.ndim == 2 and x.dtype == torch.bfloat16
        and runtime.hidden % 256 == 0 and runtime.intermediate % (256 if runtime.precision == "nvfp4" else 128) == 0
        and (runtime.precision == "bf16" or (x.is_contiguous() and x.data_ptr() % 16 == 0))
        and len(weights) == 2
        and all(isinstance(w, torch.Tensor) and w.device == x.device and w.dtype == x.dtype
                and w.is_contiguous() and w.data_ptr() % 16 == 0 for w in weights)
        and any(weights[0].shape == (2 * width, runtime.hidden)
                and weights[1].shape == (runtime.hidden, width) for width in widths)
    )


def canonical(runtime, x, weights):
    return supported(runtime, x, weights) and weights[1].size(1) == runtime.intermediate


def dense(x, w1, w2):
    """Standalone bias-free SwiGLU, prior to the optional output gate."""
    a, b = F.linear(x, w1).chunk(2, dim=-1)
    return F.linear(F.silu(a) * b, w2)


def invariant_dense(hidden, first, second, gate_weight=None):
    """BF16 TP1 shared path with the same reduction tree for training and decode."""
    from ._shared_pointwise import InvariantLinear

    validate(hidden, (first, second), gate_weight)
    if (not hidden.is_cuda or hidden.dtype != torch.bfloat16 or hidden.size(1) % 128 or second.size(1) % 128
            or not hidden.size(1) or any(not part.is_contiguous() for part in (hidden, first, second))):
        raise ValueError('Expected contiguous CUDA BF16 shared projections with widths divisible by 128')
    if gate_weight is not None:
        hidden = hidden.view_as(hidden)
    gate, up = InvariantLinear.apply(hidden, first).chunk(2, dim=-1)
    output = InvariantLinear.apply(F.silu(gate) * up, second)
    if gate_weight is not None:
        output = output * InvariantLinear.apply(hidden, gate_weight.contiguous()).sigmoid()
    return output


def concurrent_invariant(stream, shared_call, routed_call):
    """Schedule the independent shared branch and rejoin before using either result."""
    caller = torch.cuda.current_stream(stream.device)
    stream.wait_stream(caller)
    try:
        with torch.cuda.stream(stream):
            shared = shared_call()
        routed = routed_call()
    finally:
        caller.wait_stream(stream)
    for part in (shared if isinstance(shared, tuple) else (shared,)):
        part.record_stream(caller)
    return routed, shared


def merge(x, routed, shared, gate_weight, *, fused=False):
    """Preserve BF16 rounding at both the gate multiply and the final add."""
    if gate_weight is not None:
        if gate_weight.shape != (1, x.shape[-1]):
            raise ValueError("Expected a shared output gate of shape [1,H]")
        score = F.linear(x, gate_weight).sigmoid()
        if fused and len(x) and x.is_cuda and x.dtype == torch.bfloat16:
            from ._shared_pointwise import GatedMerge
            return GatedMerge.apply(routed, shared, score)
        shared = shared * score
    return routed + shared


class SharedBuffers:
    """Private per-invocation tensors. No intermediate aliases the routed ring."""

    def __init__(self, runtime, x, weights, retain, trace=None, *, fused_activation=False, sp_group=None):
        self.sp_group = sp_group
        self.local_rows = len(x)
        self.rows = self.local_rows
        width = runtime.intermediate
        if sp_group is not None:
            if (not _shared_tp.row_parallel(runtime, sp_group, fused_activation) or trace is not None
                    or weights[1].size(1) * sp_group.size() != width):
                raise ValueError("Invalid TP8 shared expert schedule")
            self.originals = weights
            weights = _shared_tp.pad_weights(*weights)
            width = _shared_tp.STORAGE_WIDTH
            self.rows *= sp_group.size()
        if not supported(runtime, x, weights) or weights[1].size(1) != width:
            raise ValueError("Expected a BF16 shared expert matching the single-node Blackwell training shape")
        if sp_group is not None:
            self.sp_x = _shared_tp.gather_rows(sp_group, x)
        # One dummy row keeps tensor-map bases valid on ranks with no local tokens.
        n = max(1, self.rows)
        self.w1, self.w2 = weights
        extent = n if sp_group is not None else self.rows
        self.ab = x.new_empty((n, 2 * width))[:extent] if retain else None
        self.mid = x.new_empty((n, width))
        self.output = x.new_empty((n, runtime.hidden))[:extent]
        self.trace = trace
        if trace is not None and fused_activation:
            raise ValueError("Instrumented standalone shared path requires native BF16 rounding")
        self.kernel_mode = 4 if sp_group is not None else 3 if fused_activation else 2 if trace is not None else 1

    def pointers(self, workspace, rows, m, save):
        if (self.ab is not None) != save or rows != self.local_rows:
            raise ValueError("Mismatched shared expert tape or row count")
        if self.trace is not None:
            count = trace_size(workspace, rows, m)
            if (self.trace.dtype != torch.int64 or self.trace.device != self.output.device
                    or not self.trace.is_contiguous() or self.trace.numel() < count):
                raise ValueError(f"Expected a contiguous CUDA int64 trace with at least {count} elements")
        ptrs = [0 if t is None else t.data_ptr() for t in
                (self.w1, self.w2, self.mid, self.ab, self.output, self.trace)]
        if self.sp_group is not None:
            ptrs.extend((self.sp_x.data_ptr(), _shared_tp.STORAGE_WIDTH))
        return ptrs

    def local_output(self):
        if self.sp_group is not None:
            return _shared_tp.scatter_rows(self.sp_group, self.output[:self.rows])
        return self.output

    def saved(self, x):
        if self.sp_group is not None:
            return self.sp_x[:self.rows], *self.originals, self.ab[:self.rows], self.mid[:self.rows]
        return x, self.w1, self.w2, self.ab, self.mid[:len(x)]


def trace_size(workspace, rows, m):
    blocks = (rows + m - 1) // m
    h, i = ((workspace.hidden, workspace.intermediate_hidden) if hasattr(workspace, "hidden")
            else (workspace.h, workspace.i))
    return 8 * workspace.sms + 2 * (blocks * ((2 * i + h) // 256) + rows)


def backward(saved, dy, *, fused_activation=False):
    """dS already includes the output gate. Autograd owns the separate gate edge."""
    x, w1, w2, ab, mid = saved
    a, b = ab.chunk(2, -1)
    du = dy @ w2
    if len(x) and x.is_cuda and x.dtype == torch.bfloat16:
        from ._shared_pointwise import activation_grad
        dab = activation_grad(ab, du, fused_activation=fused_activation)
    else:
        da = torch.ops.aten.silu_backward(du * b, a)
        dab = torch.cat((da, du * F.silu(a)), -1)
    return dab @ w1, dab.T @ x, dy.T @ mid


class _SharedMoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, runtime, x, routes, gates, w1, w2, s1, s2, prepared, retain, trace):
        ctx.fused = s1 is not None
        shared = SharedBuffers(runtime, x, (s1, s2), retain, trace) if ctx.fused else None
        ctx.runtime = runtime
        if getattr(runtime, "precision", "bf16") == "fp8":
            prepared.check_masters(x, w1, w2)
            dtype = torch.bfloat16 if w1.dtype == w2.dtype == torch.bfloat16 else torch.float32
            ctx.tape = runtime.forward_fp8(
                x, routes, gates, prepared, retain_backward_state=retain, shared=shared,
                weight_grad_dtype=dtype, synchronize=False
            )
        else:
            ctx.tape = runtime.forward_async(
                x, routes, gates, *(prepared or (w1, w2)), retain_backward_state=retain, shared=shared
            )
        if retain:
            ctx.save_for_backward(w1, w2, *(shared.saved(x) if ctx.fused else ()))
        return (ctx.tape.output, shared.output) if ctx.fused else ctx.tape.output

    @staticmethod
    def backward(ctx, dy, ds=None):
        _, _, *saved = ctx.saved_tensors
        dx, dg, dw1, dw2 = ctx.runtime.backward_async(ctx.tape, dy)
        ctx.tape = ctx.runtime = None
        if not ctx.fused:
            return None, dx, None, dg, dw1, dw2, None, None, None, None, None
        dx_shared, ds1, ds2 = backward(saved, ds)
        return None, dx + dx_shared, None, dg, dw1, dw2, ds1, ds2, None, None, None


def training(runtime, x, routes, gates, w1, w2, shared_weights, prepared, trace, fuse):
    # Both branches use the same asynchronous routed API. The ordinary
    # synchronous moe() wrapper would add two host waits to the control.
    # Do not create a routed backward edge on one rank only when all
    # routed inputs are frozen and just the shared weights need gradients.
    frozen = torch.is_grad_enabled() and not any(t.requires_grad for t in (x, gates, w1, w2))
    if not fuse or frozen or not canonical(runtime, x, shared_weights):
        if trace is not None:
            raise ValueError("A shared trace requires fused execution")
        shared = dense(x, *shared_weights)
        routed = _SharedMoE.apply(runtime, x, routes, gates, w1, w2, None, None, prepared,
                                  torch.is_grad_enabled(), None)
        return routed, shared, False
    routed, shared = _SharedMoE.apply(
        runtime, x, routes, gates, w1, w2, *shared_weights, prepared, torch.is_grad_enabled(), trace
    )
    return routed, shared, True
