import pytest
import torch

from weftmoe.gradient_add import UnsupportedDestinations, destinations, dummy_gradients, eligible


def slots(dtype=torch.float32):
    return [torch.empty(h, w, dtype=dtype) for h, w in ((16, 32), (16, 32), (32, 8), (32, 8))]


def pack(views, overwrite=False):
    return destinations(views, 2, 32, 8, torch.device("cpu"), overwrite)


@pytest.mark.parametrize("direct", [False, True])
def test_eplb_mailboxes_only_for_direct_dw(monkeypatch, direct):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from weftmoe import blackwell_backward, blackwell_cutlass

    x = torch.zeros(1, 32, dtype=torch.bfloat16)
    transfer = SimpleNamespace(_mailboxes=object())
    tape = blackwell_backward.Tape(x, (x,) * 8, placement=object(), transfer=transfer)
    kernel = Mock()
    monkeypatch.setattr(blackwell_cutlass, "fused_backward", kernel)
    blackwell_backward.gradients(SimpleNamespace(tapes={tape}), tape, x, main_grads=slots() if direct else None)
    assert kernel.call_args.kwargs["placement"] is tape.placement
    assert kernel.call_args.kwargs["remote_dw"] is (transfer._mailboxes if direct else None)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_target_order_and_guards(dtype):
    views = slots(dtype)
    size, words = pack(views, True)
    assert size == views[0].element_size()
    assert words == [1, *(g.data_ptr() for g in views)]
    assert pack(views)[1][0] == 0
    with pytest.raises(TypeError):
        pack(views, 1)
    with pytest.raises(ValueError, match="Overlapping"):
        pack([views[0], *views[:1], *views[2:]])
    with pytest.raises(UnsupportedDestinations, match="aligned"):
        pack([torch.empty(513, dtype=dtype)[1:].view(16, 32), *views[1:]])
    with pytest.raises(UnsupportedDestinations):
        pack([views[0].T.contiguous().T, *views[1:]])
    with pytest.raises(UnsupportedDestinations):
        pack([views[0].half(), *views[1:]])
    with pytest.raises(ValueError):
        pack([*views[:-1], None])
    with pytest.raises(UnsupportedDestinations):
        pack(views[:-1])
    views[0].untyped_storage().resize_(0)
    with pytest.raises(RuntimeError, match="Restore"):
        pack(views)


def test_ddp_flags_and_dummy():
    weights = [torch.nn.Parameter(t) for t in slots(torch.bfloat16)]
    assert not eligible(weights)
    for p, g in zip(weights, slots()):
        p.grad_added_to_main_grad = True
        p.main_grad = g
    assert eligible(weights)
    dummies = list(dummy_gradients(weights))
    assert len({t.data_ptr() for t in dummies}) == 2
    for grad, p in zip(dummies, weights):
        assert grad.dtype == p.dtype and grad.shape == p.shape and not grad.requires_grad
    for flag in ("zero_out_wgrad", "overwrite_main_grad"):
        setattr(weights[0], flag, True)
        assert not eligible(weights)
        setattr(weights[0], flag, False)
    weights[1].grad = torch.zeros_like(weights[1])
    assert not eligible(weights)


def test_actual_grad_task_leaves():
    from weftmoe.gradient_add import executing_leaves

    x, a, b = (torch.tensor(1., requires_grad=True) for _ in range(3))
    calls = []

    class Expert(torch.autograd.Function):
        @staticmethod
        def forward(ctx, manager, layer, x, routes, gates, a, b):
            return x + a + b

        @staticmethod
        def backward(ctx, dy):
            calls.append(tuple(map(id, executing_leaves(ctx, (a, b)))))
            return None, None, dy, None, None, dy, dy

    def run():
        return Expert.apply(None, None, x, torch.tensor(1), torch.tensor(1.), a, b)

    run().backward()
    run().backward(inputs=(b,))
    torch.autograd.grad(run(), a)
    torch.autograd.grad(run(), x)
    torch.autograd.grad(run(), (a, b))
    assert calls == [(id(a), id(b)), (id(b),), (), (), ()]
