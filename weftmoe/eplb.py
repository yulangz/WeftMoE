"""Single-node, single-copy training expert placement for Megatron.

The optimizer always owns the logical order. Only the BF16 or FP8 compute image and
the current microbatch's gradients cross ranks. All methods are EP collectives
except local queries. Call them in the same order on each participant.
"""

from dataclasses import dataclass
from math import gcd
import weakref

import torch
import torch.distributed as dist

from . import _eplb_kernels as kernels
from .blackwell_locality import LocalRows


def _stale_prefetch(controller, ticket, parameters):
    # Only the local rank can compare storage addresses and tensor versions.
    # Agree on the result before any peer launches the next collective kernel.
    adapter = controller.adapter
    stale = ticket.version != adapter.weight_version
    try:
        if ticket.key:
            stale |= ticket.key != adapter._resident_key(parameters)
        else:
            adapter._check_master_order(ticket.layer, parameters)
    except RuntimeError:
        stale = True
    flag = torch.full((), int(stale), dtype=torch.int32, device=controller.device)
    dist.all_reduce(flag, op=dist.ReduceOp.MAX, group=controller.group)
    return bool(flag.item())


def peek_replay(layer):
    """Borrow this invocation's ids without consuming Megatron's replay FIFO."""
    from megatron.core.transformer.moe.router_replay import RouterReplayAction as Action

    replay = getattr(layer.router, "router_replay", None)
    if replay is None:
        return None
    if replay.router_replay_action == Action.REPLAY_FORWARD:
        return replay.target_topk_idx
    if replay.router_replay_action == Action.REPLAY_BACKWARD and replay.replay_backward_list:
        return replay.replay_backward_list[0]
    return None


@dataclass(eq=False, repr=False)
class Transfer:
    """A single-use receipt. A pending transfer is consumed by the next MoE call."""
    layer: object
    version: int
    key: tuple
    placement: torch.Tensor
    moved: torch.Tensor
    counts: torch.Tensor
    _mailboxes: torch.Tensor
    weights: tuple
    ready: torch.cuda.Event
    started: torch.cuda.Event | None
    source: str
    serial: int
    sending: torch.cuda.Event | None
    sent: torch.cuda.Event | None
    state: str = "pending"


class ExpertBalancer:
    """Call prefetch_experts before attention, or let consume use actual routes."""

    def __init__(self, adapter, *, max_swaps=4, min_gain=128, trace=False):
        import torch.distributed._symmetric_memory as symm

        runtime = adapter.get_runtime(adapter.layers[0])
        group = adapter.layers[0].ep_group
        self.adapter = adapter
        self.device = runtime.stream.device
        self.caller = runtime.stream
        self.rank = group.rank()
        self.world = group.size()
        self.local = runtime.experts // self.world
        self.top_k = runtime.top_k
        self.unit = runtime.hidden * runtime.intermediate
        self.fp8 = runtime.precision == "fp8"
        self.max_swaps = max_swaps
        self.min_gain = min_gain
        self.trace = trace
        self.pending = {}
        self.live = weakref.WeakSet()
        self.hooks = []
        self.closed = False
        self.mode = "live"
        self.group = group
        self.indices = {layer: i for i, layer in enumerate(adapter.layers)}
        self._serial = 0
        self._spare = self._deferred = None
        self.options = dict(max_swaps=max_swaps, min_gain=min_gain, trace=trace)
        # Check the collective contract once, before creating any peer pointers.
        layers = tuple((layer.layer_number, layer.num_local_experts, layer.config.num_moe_experts,
                        layer.config.hidden_size, layer.config.moe_ffn_hidden_size, layer.config.moe_router_topk)
                       for layer in adapter.layers)
        supported = (
            self.world == 8 and runtime.nodes == 1 and runtime.die_affinity
            and (runtime.die_local_bf16 or (self.fp8 and runtime.native.local_return))
            and 2 <= self.local <= 64 and self.local & (self.local - 1) == 0
            and self.unit * 3 * self.local < 2**31
            and type(max_swaps) is int and type(min_gain) is int
            and 1 <= max_swaps <= min(8, self.local) and 1 <= min_gain < 2**30
            and all(layer.ep_group is group and (layer.config.tensor_model_parallel_size == 1
                                             or (layer.config.sequence_parallel
                                                 and layer.config.tensor_model_parallel_size in (2, 4, 8)))
                    and layer.config.pipeline_model_parallel_size == 1 and layer.config.context_parallel_size == 1
                    and tuple(layer.local_expert_indices) == tuple(range(self.rank * self.local,
                                                                   (self.rank + 1) * self.local))
                    for layer in adapter.layers)
            and all(spec[1:] == layers[0][1:] for spec in layers)
        )
        states = [None] * self.world
        dist.all_gather_object(states, (supported, layers, max_swaps, min_gain, self.fp8,
                                        adapter.layers[0].config.tensor_model_parallel_size), group=group)
        if not supported or any(s != states[0] for s in states):
            raise ValueError("Training EPLB requires matching single-node EP8 BF16/FP8 die-local layers, TP1 or SP, and PP/CP1")
        self.stream = torch.cuda.Stream(device=self.device)
        self.words = max_swaps * 3 * self.unit
        self.arena = symm.empty(self.words + 2 * runtime.experts + 16, device=self.device, dtype=torch.bfloat16)
        self.control = self.arena[-16:].view(torch.int64)
        self.handle = symm.rendezvous(self.arena, group=group)
        self.peers = torch.tensor(self.handle.buffer_ptrs, device=self.device, dtype=torch.int64)

    def _caller(self):
        if self.closed or torch.cuda.current_stream() != self.caller or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Training EPLB requires a live controller on the eager runtime stream")

    def _agree(self, action, safe):
        records = [None] * self.world
        dist.all_gather_object(records, (action, self.adapter.weight_version, safe), group=self.group)
        if not safe or any(r != records[0] for r in records):
            raise RuntimeError(f"Unsafe or inconsistent EPLB transition: {records}")

    def set_mode(self, mode):
        """Switch collectively at a graph boundary. Keep the arena allocated."""
        self._caller()
        self._agree((mode, len(self.hooks)), not (self.pending or self.live or
                                                 self.adapter.runtime.native.tapes))
        if mode not in ("off", "live", "replay"):
            raise ValueError("Expected off, live or replay")
        self.mode = mode

    def _barrier(self):
        self.handle.barrier(channel=0, timeout_ms=120000)

    def _rendezvous(self, ticket, backward):
        # The next barrier (after peer writes) keeps this tag stable until
        # every rank has verified it. A mismatch is fatal for the whole job.
        kernels.stamp[(1,)](self.control, ticket.serial, self.indices[ticket.layer],
                            ticket.version, int(backward))
        self._barrier()
        kernels.verify[(1,)](self.peers, self.control, self.arena.numel() // 4 - 4, self.world)

    def _exchange(self, ticket, src, dst, *, forward=False):
        # The BF16 gradient mailboxes have room for the complete byte image
        # and canonical FP32 scales. Transfer both without dequantizing.
        packed = forward and self.fp8
        unit = self.unit // 2 if packed else self.unit
        grid = (3 * unit // 4096, self.max_swaps)
        args = (self.peers, self.arena, ticket.placement, ticket.moved, self.rank,
                self.local, self.max_swaps)

        def copy(tensors, push):
            kernels.exchange[grid](*tensors[:4], *args, unit, push, 4096)
            if packed:
                scales = self.unit // 512  # Two 16-bit words per 32x32 block.
                # One CTA must not straddle the w1/w2 split or a mailbox end.
                block = gcd(scales, 128)
                kernels.exchange[(3 * scales // block, self.max_swaps)](
                    *tensors[4:], None, None, *args, scales, push, block, 3 * unit * self.max_swaps)

        if forward and ticket.sending is not None:
            ticket.sending.record()
        copy(src, True)
        if forward and ticket.sent is not None:
            ticket.sent.record()
        self._barrier()  # all remote writes visible before local reads
        copy(dst, False)

    def prefetch_experts(self, layer, routes):
        """Enqueue a plan and both weight transfers. Only ids affect the plan.

        The caller may now launch unrelated work, including attention. Passing
        None contributes no prediction, e.g. for a rank without valid R3 data.
        All slots still contain the correct weights for *any* subsequent route.
        """
        return self._prefetch(layer, routes, "external")

    @torch.no_grad()
    def _prefetch(self, layer, routes, source, parameters=None, *, defer=False):
        self._caller()
        self._flush()
        if self.mode == "off" or layer not in self.adapter.layers or layer in self.pending:
            raise RuntimeError("Unknown layer or an unconsumed transfer for this layer")
        if routes is not None and (
            not isinstance(routes, torch.Tensor) or routes.ndim != 2 or routes.size(1) != self.top_k
            or routes.numel() >= 2**30 // self.world or routes.layout != torch.strided
            or routes.dtype not in (torch.int32, torch.int64) or routes.device not in (self.device, torch.device("cpu"))
        ):
            # Malformed hints cannot let just one rank skip its barriers.
            routes, source = None, "missing"
        self.adapter._check_publication()
        parameters = parameters or self.adapter._parameters(layer)
        if self.fp8:
            from .fp8 import LocalFP8Weight
            prepared = self.adapter._prepared_fp8(layer, parameters)
            prepared.wait(training=True)
            weights = prepared.w1, prepared.w2
            dst = self._spare or tuple(LocalFP8Weight.allocate(w.shape, w.gate, self.device) for w in weights)
        else:
            weights = self.adapter._compute_weights(layer, parameters)
            dst = self._spare or tuple(LocalRows.allocate(w.shape, w.dtype, w.device.index) for w in weights)
        key = ()
        if self.adapter._masters is None and source != "live":
            entry = self.adapter.resident_weights.get(layer)
            key = entry[0] if entry is not None else self.adapter._resident_key(parameters)
        self._serial += 1
        self._spare = None
        e = self.world * self.local
        perm = torch.empty(e, device=self.device, dtype=torch.int32)
        moved = perm.new_empty(self.world * self.max_swaps)
        counts = torch.empty_like(perm)
        mailboxes = perm.new_empty(e, dtype=torch.int64)

        def timing():
            return torch.cuda.Event(enable_timing=True) if self.trace else None

        ticket = Transfer(layer, self.adapter.weight_version, key, perm, moved, counts,
                          mailboxes.view(self.world, self.local)[self.rank], dst,
                          torch.cuda.Event(enable_timing=self.trace),
                          timing(), source, self._serial, timing(), timing())
        self.stream.wait_stream(self.caller)
        with torch.cuda.stream(self.stream):
            if ticket.started is not None:
                ticket.started.record()
            local = self.arena[self.words:-16].view(torch.int32)
            local.zero_()
            if routes is not None and routes.numel():
                ids = routes.to(self.device, non_blocking=True).contiguous()
                ids.record_stream(self.stream)
                kernels.histogram[((ids.numel() + 1023) // 1024,)](ids, local, ids.numel(), e, 1024)
            self._rendezvous(ticket, False)
            kernels.plan[(self.world,)](self.peers, perm, moved, counts, mailboxes, self.unit, self.words // 2,
                                        self.world, self.local, self.max_swaps, self.min_gain)
            src = (*weights[0].halves, *weights[1].halves)
            out = (*dst[0].halves, *dst[1].halves)
            if self.fp8:
                src = tuple(t.view(torch.bfloat16) for t in (*src, weights[0].scales, weights[1].scales))
                out = tuple(t.view(torch.bfloat16) for t in (*out, dst[0].scales, dst[1].scales))
            for a, b in zip(src, out, strict=True):
                a.record_stream(self.stream)
                b.record_stream(self.stream)
                b.copy_(a)
            if defer:
                self._deferred = ticket, src, out
            else:
                self._exchange(ticket, src, out, forward=True)
                ticket.ready.record()
        self.pending[layer] = ticket
        return ticket

    def _flush(self):
        if self._deferred is None:
            return
        ticket, src, out = self._deferred
        with torch.cuda.stream(self.stream):
            self._exchange(ticket, src, out, forward=True)
            ticket.ready.record()
        self._deferred = None

    def consume(self, layer, routes, retain, parameters):
        self._caller()
        # External and replay prefetch are collective. Live planning and
        # consumption are consecutive, with no intervening publication.
        prefetched = layer in self.pending
        if not prefetched:
            self._prefetch(layer, routes, "live", parameters)
        self._flush()
        ticket = self.pending.pop(layer)
        self.caller.wait_event(ticket.ready)
        if prefetched and _stale_prefetch(self, ticket, parameters):
            ticket.state = "stale"
            ticket.weights = ()
            raise RuntimeError("Expert publication changed during prefetch")
        weights = ticket.weights
        if self.fp8:
            # Rebuild all four MMA descriptors from this physical permutation.
            # Each retained tape keeps its private image until dX has finished.
            from .fp8 import _seal_weights
            weights = _seal_weights((*weights, None, None), ticket.version)
        ticket.state = "consumed"
        if retain:
            self.live.add(ticket)
        return ticket, weights

    def recycle(self, ticket):
        # Subsequent reuse waits for all work enqueued on the caller. At
        # most one idle image is retained, irrespective of transformer depth.
        self._spare, ticket.weights = ticket.weights, ()

    def begin_backward(self, ticket):
        self._caller()
        if ticket not in self.live or ticket.version != self.adapter.weight_version:
            raise RuntimeError("Stale or already returned expert gradients")
        self._flush()
        self.caller.wait_stream(self.stream)
        self._rendezvous(ticket, True)

    def return_gradients(self, ticket, dw1=None, dw2=None, targets=None):
        # Both paths send canonical BF16 to exactly the same exchange slots.
        # They can be mixed, even when only one rank needs the DDP fallback.
        if targets is None:
            pair = (dw1, dw2, None, None)
            self._exchange(ticket, pair, pair)
        else:
            # The dW epilogue already sent moved experts directly to the owner.
            addresses = torch.tensor([p.data_ptr() for p in targets], dtype=torch.int64,
                                     device="cpu", pin_memory=True).to(self.device, non_blocking=True)
            self._barrier()
            kernels.accumulate[(3 * self.unit // 4096, self.max_swaps)](
                self.arena, addresses, ticket.moved, self.rank, self.local, self.max_swaps,
                self.unit, targets[0].dtype == torch.float32, 4096)
        self.recycle(ticket)
        self.live.remove(ticket)
        ticket.state = "returned"

    def cancel(self):
        """Order the caller after unused transfers, including on forward abort."""
        self._caller()
        self._flush()
        for ticket in self.pending.values():
            self.caller.wait_event(ticket.ready)
            ticket.weights = ()
            ticket.state = "cancelled"
        self.pending.clear()

    def attach_attention(self):
        """Install external pre-hooks on Megatron attention for R3 execution."""
        self._caller()
        pairs = [(m.self_attention, m.mlp) for model in self.adapter._models for m in model.modules()
                 if hasattr(m, "self_attention") and getattr(m, "mlp", None) in self.adapter.layers]
        self._agree("attach", not (self.hooks or self.pending or self.live or self.adapter.runtime.native.tapes)
                    and len(pairs) == len(set(a for a, _ in pairs)) == len(self.adapter.layers)
                    and set(layer for _, layer in pairs) == set(self.adapter.layers))
        for attention, layer in pairs:
            # Plan and materialize local slots before attention. On MCore
            # self-attention, issue peer stores just after the SDPA launch
            # without inserting a dependency on its completion.
            # Modules without this boundary (e.g. GDN) launch at entry.
            core = getattr(attention, "core_attention", None)
            defer = isinstance(core, torch.nn.Module)

            def start(module, args, layer=layer, defer=defer):
                if self.mode == "replay":
                    routes = peek_replay(layer)
                    source = "r3" if routes is not None else "missing"
                    self._prefetch(layer, routes, source, defer=defer)

            self.hooks.append(attention.register_forward_pre_hook(start))
            if defer:
                self.hooks.append(core.register_forward_hook(lambda *_: self._flush()))
        self.set_mode("replay")

    def close(self):
        if self.closed:
            return
        self._caller()
        self._agree("close", not (self.live or self.adapter.runtime.native.tapes))
        self.cancel()
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
        self.caller.wait_stream(self.stream)
        self.caller.synchronize()
        dist.barrier(group=self.group)
        self._spare = self.control = None
        self.closed = True
        self.peers = self.handle = self.arena = None
