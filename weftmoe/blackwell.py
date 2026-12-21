"""Single-node BF16 Blackwell training and decode, using canonical expert parameters and NVLink."""

import weakref

import torch
import triton
import triton.language as tl


def _validate_expert_weights(w1, w2):
    if w1.ndim != 3 or w2.ndim != 3 or w1.shape != (w2.size(0), 2 * w2.size(2), w2.size(1)):
        raise ValueError("Expected canonical expert weights [E,2I,H] and [E,H,I]")
    if w1.device != w2.device or any(
        not w.is_cuda or w.dtype != torch.bfloat16 or not w.is_contiguous() for w in (w1, w2)
    ):
        raise ValueError("Expected contiguous CUDA BF16 weights on the same device")
    if min(w1.shape) <= 0 or w2.size(1) % 128 or w2.size(2) % 128:
        raise ValueError("Expected positive expert dimensions and H and I divisible by 128")


def prepare_bf16_weights(w1, w2):
    """Prepare reusable row-major experts for the selected SM103 placement."""
    from . import blackwell_locality as locality

    _validate_expert_weights(w1, w2)
    return locality.place_rows((w1, w2)) if locality.enabled(w1.device) else (w1, w2)


@triton.jit
def _sorted_route_keys(ids, slots, experts: tl.constexpr, block: tl.constexpr):
    # Invalid routes sort last. The original slot breaks ties between experts.
    return tl.sort(tl.where((ids >= 0) & (ids < experts), ids, experts) * block + slots)


@triton.jit
def _stage_routes(R, G, SR, SG, E: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, Placement=None):
    row = tl.program_id(0)
    slot = tl.arange(0, BK)
    ids = tl.load(R + row * K + slot, slot < K, -1)
    gates = tl.load(G + row * K + slot, slot < K, 0.0)
    keys = _sorted_route_keys(ids, slot, E, BK)
    # Sort logical ids first. The return mailbox order must not change
    # when a different EP rank owns this microbatch's compute image.
    expert = keys // BK
    physical = expert
    if Placement is not None:
        physical = tl.load(Placement + expert, expert < E, -1)
    tl.store(SR + row * K + slot, tl.where(expert < E, physical, -1), slot < K)
    tl.store(SG + row * K + slot, tl.gather(gates, keys % BK, 0), slot < K)


@triton.jit
def _stage_inputs(
    X,
    Routes,
    Gates,
    SX,
    SR,
    SG,
    tokens,
    H: tl.constexpr,
    E: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    ROWS: tl.constexpr,
    Placement=None,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    columns = tl.arange(0, BH)
    offset = rows[:, None] * H + columns[None, :]
    live = (rows[:, None] < tokens) & (columns[None, :] < H)
    tl.store(SX + offset, tl.load(X + offset, live, 0), live)

    # The combine warp visits slots in ascending order. Sort (expert, original
    # slot) before dispatch so that its FP32 reduction follows the training contract.
    slots = tl.arange(0, BK)
    indices = rows[:, None] * K + slots[None, :]
    valid = (rows[:, None] < tokens) & (slots[None, :] < K)
    ids = tl.load(Routes + indices, valid, -1)
    weights = tl.load(Gates + indices, valid, 0.0)
    ordered = _sorted_route_keys(ids, slots[None, :], E, BK)
    expert = ordered // BK
    physical = expert
    if Placement is not None:
        physical = tl.load(Placement + expert, expert < E, -1)
    tl.store(SR + indices, tl.where(expert < E, physical, -1), valid)
    tl.store(SG + indices, tl.gather(weights, ordered % BK, axis=1), valid)


class BlackwellRuntime:
    """One symmetric workspace, serialized on the supplied CUDA stream."""

    def __init__(
        self, group, experts, top_k, hidden, intermediate, capacity, stream, training, max_saved, *, fp4=False, compute_sms=None,
        decode_max_tokens=None,
    ):
        from .blackwell_cutlass import ExpertWorkspace, launch

        # A legacy default stream cannot join a caller's CUDA Graph capture.
        self.stream = (
            torch.cuda.Stream(device=stream.device)
            if not training and stream == torch.cuda.default_stream(stream.device)
            else stream
        )
        self.training = training
        self.max_saved = max_saved
        self.tapes = weakref.WeakSet()
        self.launch = launch
        self.buffer = ExpertWorkspace(
            group,
            experts,
            max(1, capacity),
            top_k,
            hidden,
            intermediate,
            fp4=fp4, compute_sms=compute_sms, decode_max_tokens=0 if training else decode_max_tokens,
            single_node=getattr(self, "nodes", 1) == 1,
        )
        self.decode_plan = self.buffer.decode_plan
        self.strided_dy = training

        if training:
            self.alignment = 128
            self.peers = torch.tensor(self.buffer.handle.buffer_ptrs, dtype=torch.int64, device=stream.device)

    def _run(self, x, routes, gates, w1, w2, *, save=False, shared=None, placement=None):
        caller = torch.cuda.current_stream()
        if caller.device != self.stream.device or x.device != self.stream.device:
            raise ValueError("Blackwell workspace and tensors must share the current device")
        if caller != self.stream:
            self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            b = self.buffer
            n, h = x.shape
            if n:
                _stage_inputs[(triton.cdiv(n, 4),)](
                    x,
                    routes,
                    gates,
                    b.x,
                    b.topk_idx,
                    b.topk_weights,
                    n,
                    h,
                    b.num_experts,
                    b.num_topk,
                    triton.next_power_of_2(b.num_topk),
                    triton.next_power_of_2(h),
                    4,
                    placement,
                )
            y = torch.empty_like(x)
            if save:
                from .blackwell_backward import Tape, checkpoint

                if len(self.tapes) >= self.max_saved:
                    raise RuntimeError("Blackwell training tape capacity exhausted")
                buffers, ends = checkpoint(b, n, x.device, self.alignment)
                self.launch(y, w1, w2, b, saved=buffers, shared=shared)
                tape = Tape(y, (routes.clone(), w1, w2, *buffers[-4:], ends), placement)
                self.tapes.add(tape)
            else:
                self.launch(y, w1, w2, b, shared=shared)
            if caller != self.stream:
                for tensor in (x, routes, gates, w1, w2):
                    tensor.record_stream(self.stream)
                y.record_stream(caller)
        if caller != self.stream:
            caller.wait_stream(self.stream)
        return tape if save else y

    def forward_async(self, x, routes, gates, w1, w2, retain_backward_state=True, *, shared=None, placement=None):
        from .blackwell_backward import Tape

        if shared is not None or placement is not None:
            result = self._run(x, routes, gates, w1, w2, save=retain_backward_state, shared=shared, placement=placement)
            return result if retain_backward_state else Tape(result)
        if self.training and retain_backward_state:
            return self._run(x, routes, gates, w1, w2, save=True)
        return Tape(self._run(x, routes, gates, w1, w2))

    def forward(self, x, routes, gates, w1, w2):
        tape = self.forward_async(x, routes, gates, w1, w2)
        self.stream.synchronize()
        return tape

    def backward_async(self, tape, dy, *, main_grads=None, overwrite=False):
        from .blackwell_backward import gradients

        return gradients(self, tape, dy, main_grads=main_grads, overwrite=overwrite)

    def backward(self, tape, dy):
        result = self.backward_async(tape, dy)
        self.stream.synchronize()
        return result

    def usage(self):
        return dict(notify_slots_in_use=len(self.tapes), symmetric_bytes=self.buffer.buffer.nbytes)

    def session(self):
        return None

    def graph_forward(self, layer, x, routes, gates, w1, w2, caller_stream):
        return self._run(x, routes, gates, w1, w2)

    def eager_inference_async(self, x, routes, gates, w1, w2, caller_stream, layer=None):
        return self._run(x, routes, gates, w1, w2)

    def eager_inference(self, x, routes, gates, w1, w2, caller_stream, layer=None):
        output = self._run(x, routes, gates, w1, w2)
        self.stream.synchronize()
        return output

    def invalidate_inference_layer(self, layer, caller_stream):
        self.stream.synchronize()

    def drain_eager_inference(self):
        self.stream.synchronize()

    def drain_training(self):
        self.stream.synchronize()

    def retire_peer_mappings(self):
        self.buffer.destroy()
