"""TP8 shared SP contracts with CPU stand-ins for NCCL and TE."""

from collections import Counter
import sys
from types import SimpleNamespace

import pytest
import torch

from weftmoe import _shared_tp as tp, megatron, shared_expert


class Layer:
    config = SimpleNamespace(tensor_model_parallel_size=8, sequence_parallel=True)
    tp_group = SimpleNamespace(size=lambda: 8)
    num_local_experts = 1
    shared_experts = SimpleNamespace(
        config=SimpleNamespace(bias_activation_fusion=True, use_te_activation_func=False),
        linear_fc1=SimpleNamespace(fuse_wgrad_accumulation=False),
        linear_fc2=SimpleNamespace(fuse_wgrad_accumulation=False),
    )


@pytest.mark.parametrize("precision", ["bf16", "fp8"])
@pytest.mark.parametrize("j", [64, 128])
@pytest.mark.parametrize("n", [0, 3])
def test_row_parallel(monkeypatch, precision, j, n):
    h = 256
    layer = Layer()
    events = []
    gemms = []
    dtype = torch.bfloat16
    x = torch.ones((n, h), dtype=dtype, requires_grad=True)
    w1 = torch.cat([torch.full((j, h), v, dtype=dtype) for v in (2, 3)]).requires_grad_()
    w2 = torch.ones(h, j, dtype=dtype, requires_grad=True)
    rows = n * 8

    def gather(dst, src, group):
        assert group is layer.tp_group and src.dtype == dst.dtype == dtype
        assert src.shape == (max(1, n), h) and dst.shape == (max(1, n) * 8, h)
        events.append("ag")
        dst.copy_(src.repeat(8, 1))

    def scatter(dst, src, group):
        assert group is layer.tp_group and src.dtype == dst.dtype == dtype
        assert src.shape == (max(1, n) * 8, h) and dst.shape == (max(1, n), h)
        events.append("rs")
        dst.copy_(src.view(8, -1, h).sum(0))

    def gemm(a, dy, *, layout, grad, out_dtype, out=None, accumulate=False):
        assert grad and out is None and not accumulate and out_dtype == dtype
        assert a.is_contiguous() and dy.is_contiguous()
        gemms.append((layout, tuple(a.shape), tuple(dy.shape)))
        return (dy @ a if layout == "NN" else dy.T @ a,)

    def activation(ab, du, fused_activation):
        assert fused_activation and du.shape == (rows, j)
        assert ab.shape == (rows, 2 * j) and ab.is_contiguous()
        assert (ab[:, :j] == 2).all() and (ab[:, j:] == 3).all()
        return ab

    monkeypatch.setattr(tp.dist, "all_gather_into_tensor", gather)
    monkeypatch.setattr(tp.dist, "reduce_scatter_tensor", scatter)
    monkeypatch.setattr(shared_expert, "training_backend", lambda *args: True)
    monkeypatch.setitem(sys.modules, "transformer_engine.pytorch.cpp_extensions", SimpleNamespace(general_gemm=gemm))
    monkeypatch.setitem(sys.modules, "weftmoe._shared_pointwise", SimpleNamespace(activation_grad=activation))
    rt = SimpleNamespace(nodes=1, hidden=h, intermediate=j * 8, precision=precision, die_affinity=False)
    r1 = torch.zeros(1, dtype=dtype, requires_grad=True)
    r2 = torch.zeros_like(r1, requires_grad=True)
    routes = torch.zeros(n, 1, dtype=torch.int32)
    gates = torch.ones(n, 1)

    def launch(layer, routed_x, routes, gates, params, shared):
        assert routed_x is x and shared.kernel_mode == 4
        ptrs = shared.pointers(None, n, 128, shared.ab is not None)
        assert len(ptrs) == 8 and ptrs[6:] == [shared.sp_x.data_ptr(), 128] and ptrs[6]
        assert shared.sp_x.shape == (max(1, n) * 8, h)
        assert shared.mid.shape == (max(1, rows), 128)
        assert shared.w1.shape == (256, h) and shared.w2.shape == (h, 128)
        for part, v in zip(shared.w1.chunk(2), (2, 3)):
            assert (part[:j] == v).all() and not part[j:].count_nonzero()
        assert (shared.w2[:, :j] == 1).all() and not shared.w2[:, j:].count_nonzero()
        if j == 128:
            assert shared.w1 is w1 and shared.w2 is w2
        if shared.ab is not None:
            shared.ab.zero_()
            shared.ab[:, :j] = 2
            shared.ab[:, 128:128 + j] = 3
        shared.mid.zero_()
        shared.mid[:, :j] = 4
        shared.output.fill_(1)
        return SimpleNamespace(output=torch.zeros_like(x))

    rt.backward_async = lambda tape, dy: (dy, torch.zeros_like(gates), r1[None], r2[None])
    manager = SimpleNamespace(get_runtime=lambda layer: rt, weight_version=0, _shared_accumulation={},
                              _grad_parameters={}, _masters=None, path_counts=Counter(),
                              forward_experts=launch, pack=lambda params: None)
    with torch.no_grad():
        buf = megatron._shared_buffers(rt, layer, x, (w1, w2), False)
        launch(layer, x, routes, gates, (), buf)
        assert buf.ab is None and buf.local_output().shape == x.shape
    routed, shared = megatron._Routed.apply(manager, layer, x, routes, gates, r1, r2, w1, w2, x.view_as(x))
    assert shared.shape == x.shape and (shared == 8).all()
    (routed + shared).sum().backward()
    assert x.grad.shape == x.shape and w1.grad.shape == w1.shape and w2.grad.shape == w2.shape
    assert events == ["ag", "rs"] * 3
    assert gemms == ([
        ("NN", (h, j), (rows, h)), ("NT", (rows, j), (rows, h)),
        ("NN", (2 * j, h), (rows, 2 * j)), ("NT", (rows, h), (rows, 2 * j)),
    ] if n else [])
    assert (w2.grad == 4 * rows).all()


def test_mode4_scope():
    runtime = SimpleNamespace(nodes=1, precision="bf16", intermediate=512)
    assert not tp.row_parallel(runtime, None, True)
    assert not tp.row_parallel(runtime, SimpleNamespace(size=lambda: 4), True)
    assert not tp.row_parallel(runtime, Layer.tp_group, False)
    runtime.precision = "nvfp4"
    assert not tp.row_parallel(runtime, Layer.tp_group, True)
    runtime.precision, runtime.intermediate = "fp8", 2048
    assert not tp.row_parallel(runtime, Layer.tp_group, True)
