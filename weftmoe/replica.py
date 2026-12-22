"""Experimental EP8 BF16 single-hot routing with one temporary slot per source.

The most frequent logical id qualifies if it covers at least a fraction of the
tokens. Planning reads a small EP histogram on the CPU. The broadcasts run on
a dedicated CUDA stream. The dense slot is safe even for an inaccurate hint:
only actual hits leave the regular routed kernel. Requires distinct top-k ids.
"""
from dataclasses import dataclass
import weakref

import torch
import torch.distributed as dist

from . import _eplb_kernels as kernels
from .eplb import _stale_prefetch, peek_replay


@dataclass(eq=False)
class Replica:
    hot: int
    hits: int
    source: str
    version: int
    serial: int
    layer: object
    key: tuple
    ready: torch.cuda.Event
    state: str = "pending"
    pair: tuple = ()
    saved: tuple = ()


class HotReplica:
    """Run one additional dense, source-local expert and merge its dW at the owner."""

    replica = True

    def __init__(self, adapter, *, min_coverage=1.0):
        rt = adapter.get_runtime(adapter.layers[0])
        self.adapter = adapter
        self.group = adapter.layers[0].ep_group
        self.caller, self.device = rt.stream, rt.stream.device
        self.rank = self.group.rank()
        self.local = rt.experts // 8
        self.min_coverage = min_coverage
        self.options = dict(policy="replica", min_coverage=min_coverage)
        self.mode = "live"
        self.hooks, self.pending = [], {}
        self.live = weakref.WeakSet()
        self.serial = 0
        self.last = None
        self.closed = False
        self.indices = {layer: i for i, layer in enumerate(adapter.layers)}
        valid = (rt.nodes == 1 and rt.world == self.group.size() == 8 and rt.precision == "bf16"
                 and adapter._masters is None and not adapter.fuse_grad_add
                 and 0 < min_coverage <= 1 and rt.experts in (256, 512)
                 and all(layer.ep_group is self.group and layer.config.tensor_model_parallel_size == 1
                         and layer.config.pipeline_model_parallel_size == 1 and layer.config.context_parallel_size == 1
                         and layer.num_local_experts == self.local
                         and tuple(layer.local_expert_indices) == tuple(range(self.rank * self.local,
                                                                       (self.rank + 1) * self.local))
                         and all(p.is_cuda and p.is_contiguous() and p.dtype == torch.bfloat16
                                 and p.untyped_storage().nbytes() for p in adapter._parameters(layer))
                         for layer in adapter.layers))
        self._agree((min_coverage, rt.experts, rt.hidden, rt.intermediate, rt.top_k,
                     tuple(layer.layer_number for layer in adapter.layers)), valid)
        self.stream = torch.cuda.Stream(device=self.device)

    def _check(self):
        if self.closed or torch.cuda.current_stream() != self.caller or torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Replica routing requires the eager caller stream")
        if self.adapter._masters is not None or self.adapter.fuse_grad_add:
            raise RuntimeError("Replica routing requires resident BF16 parameters and ordinary gradient return")

    def _agree(self, spec, safe):
        states = [None] * self.group.size()
        dist.all_gather_object(states, (spec, self.adapter.weight_version, safe), group=self.group)
        if not safe or any(s != states[0] for s in states):
            raise RuntimeError("Invalid or inconsistent EP8 BF16 TP1 replica transition")

    def set_mode(self, mode):
        self._check()
        self._agree((mode, len(self.hooks)), mode in ("live", "replay", "off") and
                    not (self.pending or self.live or self.adapter.runtime.native.tapes))
        self.mode = mode

    def attach_attention(self):
        self._check()
        pairs = [(m.self_attention, m.mlp) for model in self.adapter._models for m in model.modules()
                 if hasattr(m, "self_attention") and getattr(m, "mlp", None) in self.indices]
        self._agree("attach", not self.hooks and len(pairs) == len(self.indices)
                    and len(set(a for a, _ in pairs)) == len(set(layer for _, layer in pairs)) == len(pairs))
        for attention, layer in pairs:
            def start(module, args, layer=layer):
                if self.mode == "replay":
                    self._issue(layer, peek_replay(layer), "r3")
            self.hooks.append(attention.register_forward_pre_hook(start))
        self.set_mode("replay")

    def prefetch_experts(self, layer, routes):
        return self._issue(layer, routes, "external")

    @torch.no_grad()
    def _issue(self, layer, routes, source):
        self._check()
        if layer in self.pending or self.mode == "off":
            raise RuntimeError("Unconsumed or disabled replica")
        rt = self.adapter.runtime
        e = rt.experts
        self.serial += 1
        valid = (isinstance(routes, torch.Tensor) and routes.ndim == 2 and routes.shape[-1] == rt.top_k
                 and routes.dtype in (torch.int32, torch.int64) and routes.layout == torch.strided
                 and routes.device in (self.device, torch.device("cpu")) and routes.numel() < 2**27)
        bins = torch.zeros(e + 5, device=self.device, dtype=torch.int32)
        if valid and routes.numel():
            ids = routes.to(self.device).contiguous()
            kernels.histogram[((ids.numel()+1023)//1024,)](ids, bins, ids.numel(), e, 1024)
        version = self.adapter.weight_version
        bins[e:] = torch.tensor([self.indices[layer], self.serial, version, int(valid),
                                 len(routes) if valid else 0], device=self.device, dtype=bins.dtype)
        gathered = bins.new_empty(8 * len(bins))
        dist.all_gather_into_tensor(gathered, bins, group=self.group)
        rows = gathered.view(8, -1).cpu()
        if not torch.equal(rows[:, e:e+3], rows[:1, e:e+3].expand(8, -1)):
            raise RuntimeError("Mismatched layer, ticket or weight version")
        n = int(rows[:, -1].sum())
        hits, hot = map(int, rows[:, :e].sum(0).max(0))
        if not rows[:, -2].all() or not n or hits < n * self.min_coverage:
            hot, hits = -1, 0
        params = self.adapter._parameters(layer)
        ticket = Replica(hot, hits, source, version, self.serial, layer,
                         self.adapter._resident_key(params), torch.cuda.Event())
        self.stream.wait_stream(self.caller)
        with torch.cuda.stream(self.stream):
            if hot >= 0:
                owner, idx = divmod(hot, self.local)
                pair = []
                for p in (params[idx], params[self.local + idx]):
                    buf = p.clone() if owner == self.rank else torch.empty_like(p)
                    dist.broadcast(buf, src=dist.get_global_rank(self.group, owner), group=self.group)
                    pair.append(buf)
                ticket.pair = tuple(pair)
            ticket.ready.record()
        self.pending[layer] = ticket
        return ticket

    def split(self, layer, routes, params, retain):
        self._check()
        prefetched = layer in self.pending
        if not prefetched:
            self._issue(layer, routes, "live")
        t = self.pending.pop(layer)
        self.caller.wait_event(t.ready)
        if prefetched and _stale_prefetch(self, t, params):
            t.state = "stale"
            t.pair = ()
            raise RuntimeError("Expert publication changed after replica planning")
        for p in t.pair:
            p.record_stream(self.caller)
        t.state = "consumed" if retain else "transient"
        self.last = t
        if retain:
            self.live.add(t)
        if t.hot < 0:
            return t, routes
        # Megatron topk yields distinct expert ids within each physical row.
        # A wrong R3 prediction merely changes where actual hits are computed.
        return t, routes.masked_fill(routes == t.hot, -1)

    @staticmethod
    def merge(t, cold, x, routes, gates):
        if t.hot >= 0:
            w1, w2 = t.pair
            matches = routes == t.hot
            score = torch.where(matches, gates, 0.).sum(-1, keepdim=True)
            ab = torch.mm(x, w1.T)
            a, b = ab.chunk(2, dim=-1)
            silu = a.float() * a.float().sigmoid()
            mid = (silu * b.float() * score).to(x.dtype)
            # The cold sum is rounded to BF16 before this last contribution.
            cold = cold + torch.mm(mid, w2.T)
            if t.state == "consumed":
                t.saved = x, ab, mid, score, matches
        if t.state == "transient":
            t.pair = ()
            t.state = "released"
        return cold

    def backward(self, t, dy, dx, dg, dw1, dw2):
        self._check()
        if t not in self.live or t.state != "consumed" or t.version != self.adapter.weight_version:
            raise RuntimeError("Expired replica during gradient return")
        # Two live microbatches may have different owners. Verify reverse
        # order before any rank selects its root for the gradient reductions.
        key = torch.tensor([self.indices[t.layer], t.version, t.serial, t.hot],
                           device=self.device, dtype=torch.int64)
        headers = key.new_empty(8 * len(key))
        dist.all_gather_into_tensor(headers, key, group=self.group)
        if not torch.equal(headers.view(8, -1), key.expand(8, -1)):
            raise RuntimeError("Inconsistent reverse order for replica gradients")
        if t.hot >= 0:
            owner, i = divmod(t.hot, self.local)
            dst = dist.get_global_rank(self.group, owner)
            x, ab, mid, score, matches = t.saved
            w1, w2 = t.pair
            du = torch.mm(dy, w2).float()
            a, b = ab.float().chunk(2, dim=-1)
            sig = a.sigmoid()
            silu = a * sig
            dscore = (du * (silu*b)).sum(-1, keepdim=True)
            dg.add_(torch.where(matches, dscore, 0.))
            weighted = du * score
            da = (weighted*b) * (sig * torch.addcmul(torch.ones_like(a), a, 1. - sig))
            dab = torch.cat((da, weighted*silu), -1).to(x.dtype)
            dx.add_(torch.mm(dab, w1))
            # Fresh buffers per microbatch. A zero-hit rank contributes zeros.
            # Original gates and the complete score gradients remain local.
            for lhs, rhs, dest in ((dab, x, dw1), (dy, mid, dw2)):
                grad = torch.mm(lhs.T, rhs, out_dtype=torch.float32)
                dist.reduce(grad, dst=dst, group=self.group)
                if self.rank == owner:
                    dest[i].copy_(grad)
        t.saved = t.pair = ()
        t.state = "returned"
        self.live.remove(t)

    def cancel(self):
        self._check()
        for t in self.pending.values():
            self.caller.wait_event(t.ready)
            t.pair = ()
            t.state = "cancelled"
        self.pending.clear()

    def close(self):
        if self.closed:
            return
        self._check()
        self._agree("close", not self.live and not self.adapter.runtime.native.tapes)
        self.cancel()
        self.caller.synchronize()
        for h in self.hooks:
            h.remove()
        self.hooks.clear()
        self.last = None
        self.closed = True
