"""CPU oracle for HotReplica with identical peers and simulated collectives."""

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist

from weftmoe.megatron import MegatronAdapter
from weftmoe.replica import HotReplica, kernels


@pytest.mark.parametrize("rank", [0, 1])
def test_hot_replica(monkeypatch, rank):
    layer, owner, local = object(), 1, 2
    hot = owner * local + 1
    rng = torch.Generator().manual_seed(12)

    def matrix(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.bfloat16)

    params = [matrix(8, 8) for _ in range(local)] + [matrix(8, 4) for _ in range(local)]
    ctrl = object.__new__(HotReplica)
    ctrl.adapter = SimpleNamespace(runtime=SimpleNamespace(experts=8 * local, top_k=2), weight_version=0,
                                   _parameters=lambda layer: params, _resident_key=MegatronAdapter._resident_key)
    ctrl.group, ctrl.device, ctrl.rank, ctrl.local = object(), torch.device("cpu"), rank, local
    ctrl.stream, ctrl.caller, ctrl._check = Mock(), Mock(), Mock()
    ctrl.min_coverage, ctrl.serial, ctrl.mode = 0.75, 0, "live"
    ctrl.indices, ctrl.live, ctrl.pending = {layer: 0}, set(), {}
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(dist, "get_global_rank", lambda group, r: r + 8)
    monkeypatch.setattr(dist, "all_gather_into_tensor", lambda out, src, group: out.copy_(src.repeat(8)))
    monkeypatch.setattr(dist, "all_reduce", lambda flag, op, group: None)

    def histogram(ids, bins, n, e, block):
        bins[:e] = torch.bincount(ids.flatten(), minlength=e)

    monkeypatch.setattr(kernels, "histogram", {(1,): histogram})
    weights = (params[1], params[local + 1])
    broadcasts, reductions = [], []

    def broadcast(buf, src, group):
        assert src == owner + 8 and group is ctrl.group
        weight = weights[len(broadcasts)]
        if rank == owner:
            assert torch.equal(buf, weight) and buf.data_ptr() != weight.data_ptr()
        else:
            buf.copy_(weight)
        broadcasts.append(buf)

    def reduce(grad, dst, group):
        assert dst == owner + 8 and group is ctrl.group
        reductions.append(grad.clone())
        grad.mul_(8)

    monkeypatch.setattr(dist, "broadcast", broadcast)
    monkeypatch.setattr(dist, "reduce", reduce)
    # CPU mm lacks CUDA's out_dtype option for BF16 operands.
    mm = torch.mm

    def cpu_mm(a, b, *, out_dtype=None):
        return mm(a.to(out_dtype), b.to(out_dtype)) if out_dtype else mm(a, b)

    monkeypatch.setattr(torch, "mm", cpu_mm)
    routes = torch.tensor([[hot, 0], [1, hot], [hot, 2], [0, 1]])
    hint = routes.clone()
    hint[0, 0] = 4
    bypass, cold = ctrl.split(layer, hint, params, False)
    assert bypass.hot == -1 and cold is hint and not broadcasts
    ticket = ctrl.prefetch_experts(layer, routes)
    assert ticket.hot == hot and ticket.hits == 24 and len(broadcasts) == 2
    t, cold = ctrl.split(layer, routes, params, True)
    assert t is ticket and torch.equal(cold, routes.masked_fill(routes == hot, -1))

    x, dy, residual = matrix(4, 8), matrix(4, 8), matrix(4, 8)
    gates = torch.rand(4, 2, generator=rng)
    actual = ctrl.merge(t, residual, x, routes, gates)
    # Keep FP32 gradients for weights, round the intermediates as in BF16 GEMM.
    xr, gr, w1, w2 = [p.float().clone().requires_grad_() for p in (x, gates, *weights)]
    a, b = (xr @ w1.T).bfloat16().float().chunk(2, -1)
    score = (gr * (routes == hot)).sum(-1, keepdim=True)
    mid = (torch.nn.functional.silu(a) * b * score).bfloat16()
    expected = residual + (mid.float() @ w2.T).bfloat16()
    expected.backward(dy)
    torch.testing.assert_close(actual, expected)
    dx, dg = torch.zeros_like(x), torch.zeros_like(gates)
    dw = [torch.zeros(local, *w.shape) for w in weights]
    ctrl.backward(t, dy, dx, dg, *dw)
    torch.testing.assert_close(dx, xr.grad.bfloat16())
    torch.testing.assert_close(dg, gr.grad)
    for dest, sent, weight in zip(dw, reductions, (w1, w2), strict=True):
        torch.testing.assert_close(sent, weight.grad)
        torch.testing.assert_close(dest[1], weight.grad * (8 if rank == owner else 0))
        assert dest[0].count_nonzero() == 0
    assert not ctrl.live and t.state == "returned" and not t.saved and not t.pair
