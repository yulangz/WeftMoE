"""CPU contracts for the shared branch. Device coverage is in the EP8 runner."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

from weftmoe import shared_expert as se
from weftmoe.runtime import moe


@pytest.mark.parametrize("rows", [0, 1, 13])
@pytest.mark.parametrize("gated", [False, True])
def test_shared_backward_matches_autograd(rows, gated):
    torch.manual_seed(17)
    x, w1, w2, router = [torch.randn(*shape, dtype=torch.float64, requires_grad=True)
                          for shape in ((rows, 12), (10, 12), (12, 5), (1, 12))]
    gate = router if gated else None
    routed, dy = torch.randn_like(x), torch.randn_like(x)
    ab = F.linear(x, w1)
    a, b = ab.chunk(2, -1)
    mid = F.silu(a) * b
    shared = F.linear(mid, w2)
    y = se.merge(x, routed, shared, gate)
    ref = routed + shared * (torch.sigmoid(x @ router.T) if gated else 1)
    torch.testing.assert_close(y, ref)
    ds, = torch.autograd.grad(y, shared, dy, retain_graph=True)
    expected = torch.autograd.grad(shared, (x, w1, w2), ds)
    actual = se.backward((x, w1, w2, ab, mid), ds)
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want)


class Runtime:
    """Small differentiable routed stub, with real BF16-like tape lifetimes."""

    training = True
    intermediate, hidden = 5, 12

    def forward_async(self, x, routes, gates, w1, w2, *, retain_backward_state, shared):
        if shared is not None:
            ab = x @ shared.w1.T
            a, b = ab.chunk(2, -1)
            mid = F.silu(a) * b
            shared.mid[:len(x)].copy_(mid)
            shared.output.copy_(mid @ shared.w2.T)
            assert (shared.ab is not None) == retain_backward_state
            if shared.ab is not None:
                shared.ab.copy_(ab)
        return SimpleNamespace(output=x * gates, x=x, gates=gates, w1=w1, w2=w2)

    def backward_async(self, t, dy):
        return dy * t.gates, (dy * t.x).sum(-1, keepdim=True), torch.zeros_like(t.w1), torch.zeros_like(t.w2)

    def forward(self, x, routes, gates, w1, w2):
        return self.forward_async(x, routes, gates, w1, w2, retain_backward_state=True, shared=None)

    backward = backward_async


@pytest.mark.parametrize("rows", [0, 7])
def test_shared_branches_and_versions(monkeypatch, rows):
    torch.manual_seed(19)
    rt = Runtime()
    inputs = [torch.randn(*shape, dtype=torch.float64, requires_grad=True)
              for shape in ((rows, 12), (rows, 1), (1,), (1,), (10, 12), (12, 5), (1, 12))]
    x, g, w1, w2, s1, s2, gate = inputs
    dy = torch.randn_like(x)

    def step(fused=True):
        return moe(rt, x, None, g, w1, w2, shared_weights=(s1, s2), shared_gate_weight=gate, fuse_shared=fused)

    # Unsupported backends compute the full dense branch.
    y = step()
    expected = torch.autograd.grad(y, inputs, dy)
    monkeypatch.setattr(se, "training_backend", lambda *args: True)
    monkeypatch.setattr(se, "supported", lambda *args: True)
    with torch.no_grad():
        torch.testing.assert_close(step(), y)
    first, second = step(), step(False)
    for output in (second, first):
        torch.testing.assert_close(output, y)
        for grad, ref in zip(torch.autograd.grad(output, inputs, dy), expected, strict=True):
            torch.testing.assert_close(grad, ref)
    stale = step()
    with torch.no_grad():
        s1.add_(1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        stale.backward(dy)


def test_shared_trace_size_and_validation():
    ws = SimpleNamespace(sms=148, hidden=2048, intermediate_hidden=512)
    assert se.trace_size(ws, 8192, 240) == 148 * 8 + 35 * 12 * 2 + 8192 * 2
    x = torch.zeros(2, 12)
    with pytest.raises(ValueError, match="require shared weights"):
        moe(Runtime(), x, None, None, None, None, shared_gate_weight=torch.zeros(1, 12))
    with pytest.raises(ValueError, match="trace requires fused"):
        moe(Runtime(), x, None, None, None, None, shared_weights=(torch.zeros(10, 12), torch.zeros(12, 5)),
            shared_trace=torch.empty(1))


@pytest.mark.parametrize("a,b", [(10, 1), (3, 12), (0, 12)])
def test_reject_accidental_broadcast(a, b):
    with pytest.raises(ValueError, match="shared weights"):
        se.validate(torch.randn(4, 12), (torch.randn(a, 12), torch.randn(b, 5)), None)


def test_layout_fallback_preserves_tape_free_collectives(monkeypatch):
    rt = Runtime()
    calls = []
    monkeypatch.setattr(se, "training_backend", lambda *args: True)
    monkeypatch.setattr(se, "supported", lambda rt, x, w: w[0].is_contiguous() and w[1].size(1) == 5)
    original = rt.forward_async

    def run(*args, **kwargs):
        calls.append((kwargs["retain_backward_state"], kwargs["shared"] is not None))
        return original(*args, **kwargs)

    rt.forward_async = run
    x, g = torch.randn(7, 12), torch.randn(7, 1)
    w1, w2 = torch.randn(1), torch.randn(1)
    s1, s2 = torch.randn(10, 12), torch.randn(12, 5)
    with torch.no_grad():
        y = moe(rt, x, None, g, w1, w2, shared_weights=(s1, s2))
        z = moe(rt, x, None, g, w1, w2, shared_weights=(s1.T.contiguous().T, s2))
        same = moe(rt, x, None, g, w1, w2, shared_weights=(s1, s2), fuse_shared=False)
        moe(rt, x, None, g, w1, w2, shared_weights=(torch.randn(14, 12), torch.randn(12, 7)))
    assert calls == [(False, True), (False, False), (False, False), (False, False)]
    torch.testing.assert_close(y, z)
    torch.testing.assert_close(y, same)
    with pytest.raises(ValueError, match="gate"):
        moe(rt, x, None, g, w1, w2, shared_weights=(s1, s2), shared_gate_weight=torch.randn(12, 1))
    assert len(calls) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("n,h", [(1, 256), (257, 2048), (8192, 2048), (91, 1536)])
def test_gate_rounding_and_strided_backward(n, h):
    from weftmoe._shared_pointwise import GatedMerge, activation_grad

    def matrix(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    torch.manual_seed(73)
    r, s, c, dy = matrix(n, h), matrix(n, h), matrix(n, 1).sigmoid(), matrix(h, n).T
    expected = r + s * c
    y = GatedMerge.apply(r, s, c)
    assert torch.equal(expected, y)  # BF16 FMA contracts the product incorrectly.
    ref = torch.autograd.grad(expected, (r, s, c), dy)
    actual = torch.autograd.grad(y, (r, s, c), dy)
    ab, du = matrix(n, 1024), matrix(n, 512)
    a, b = ab.chunk(2, -1)
    dab_ref, = torch.autograd.grad(F.silu(a) * b, ab, du)
    for t, expected in zip((*actual, activation_grad(ab, du)), (*ref, dab_ref), strict=True):
        assert (t.float() - expected.float()).norm() <= .01 * expected.float().norm().clamp_min(1e-20)


def test_megatron_activation_mode():
    from weftmoe.megatron import _fused_activation
    cfg = SimpleNamespace(bias_activation_fusion=True, use_te_activation_func=False)
    layer = SimpleNamespace(shared_experts=SimpleNamespace(config=cfg))
    assert _fused_activation(layer)
    cfg.use_te_activation_func = True
    assert not _fused_activation(layer)
    cfg.bias_activation_fusion = False
    cfg.use_te_activation_func = False
    assert not _fused_activation(layer)


def test_plain_te_swiglu_is_single_rounding(monkeypatch):
    from weftmoe.megatron import _fused_activation
    import sys

    class Example:
        glu_interleave_size = None
        cache_quantized_input = False

    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.ops", SimpleNamespace(SwiGLU=Example))
    op = Example()
    cfg = SimpleNamespace(use_te_activation_func=True, bias_activation_fusion=False)
    layer = SimpleNamespace(shared_experts=SimpleNamespace(config=cfg, activation_func=op))
    assert _fused_activation(layer)
    op.cache_quantized_input = True
    assert not _fused_activation(layer)
    op.cache_quantized_input = False
    op.glu_interleave_size = 32
    assert not _fused_activation(layer)
    layer.shared_experts.activation_func = object()
    assert not _fused_activation(layer)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.filterwarnings("error:The AccumulateGrad node's stream does not match")
def test_invariant_shared_leaf_streams():
    """Both gradient paths to an input leaf should end on the caller's stream."""
    def leaf(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16, requires_grad=True)

    rt = Runtime()
    inputs = [leaf(*shape) for shape in ((7, 128), (7, 1), (1,), (1,), (256, 128), (128, 128))]
    x, gates, w1, w2, a, b = inputs
    dy = torch.randn_like(x)

    def step():
        y = moe(rt, x, None, gates, w1, w2, shared_weights=(a, b), invariant_shared=True)
        return y.detach(), *torch.autograd.grad(y, inputs, dy)

    serial = step()
    rt.shared_stream = torch.cuda.Stream()
    for _ in range(2):
        for actual, expected in zip(step(), serial, strict=True):
            assert torch.equal(actual, expected)
