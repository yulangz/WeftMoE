"""The prefetcher observes MCore routing state without consuming the FIFO."""

from types import SimpleNamespace

import pytest
import torch

from weftmoe.eplb import peek_replay


def test_borrow_current_invocation():
    module = pytest.importorskip("megatron.core.transformer.moe.router_replay")
    action = module.RouterReplayAction
    router = SimpleNamespace(router_replay=None)
    layer = SimpleNamespace(router=router)
    assert peek_replay(layer) is None
    replay = module.RouterReplay()
    try:
        router.router_replay = replay
        a = torch.tensor([[0, 7], [2, 1]])
        b = torch.tensor([[6, 3], [1, 2]])
        replay.set_target_indices(a)
        replay.set_target_indices(b)
        replay.set_router_replay_action(action.RECORD)
        assert peek_replay(layer) is None
        replay.set_router_replay_action(action.REPLAY_FORWARD)
        assert peek_replay(layer) is b
        replay.set_router_replay_action(action.REPLAY_BACKWARD)
        for slab in (a, b):
            assert peek_replay(layer) is slab
            assert peek_replay(layer) is slab
            scores = torch.randn(2, 8, requires_grad=True)
            selected, ids = replay.get_replay_topk(scores, 2)
            assert ids is slab
            assert torch.equal(selected, scores.gather(1, slab))
            selected.sum().backward()
            assert torch.equal(scores.grad, torch.zeros_like(scores).scatter_(1, slab, 1))
        assert peek_replay(layer) is None
        replay.clear_indices()
        assert not replay.replay_backward_list
    finally:
        module.RouterReplay.global_router_replay_instances.remove(replay)


def test_binding_rejects_same_shape_swaps():
    from weftmoe.megatron import MegatronAdapter

    adapter = object.__new__(MegatronAdapter)
    layer = SimpleNamespace(num_local_experts=2)
    params = [torch.nn.Parameter(torch.empty(8, 8)) for _ in range(4)]
    adapter.eplb = object()
    adapter._local_masters = SimpleNamespace(
        bindings={id(p): (layer, i // 2, i % 2, p) for i, p in enumerate(params)}
    )
    adapter._check_master_order(layer, params)
    for i, j in ((0, 1), (0, 2), (2, 3)):
        swapped = params.copy()
        swapped[i], swapped[j] = swapped[j], swapped[i]
        with pytest.raises(RuntimeError, match="Expert order"):
            adapter._check_master_order(layer, swapped)


def test_explicit_eplb_lifetime(monkeypatch):
    from unittest.mock import Mock
    from weftmoe import eplb
    from weftmoe.megatron import MegatronAdapter

    manager = object.__new__(MegatronAdapter)
    manager.eplb = manager._suspended_eplb = None
    manager.runtime = SimpleNamespace(native=SimpleNamespace(tapes=set()))
    factory = Mock()
    monkeypatch.setattr(eplb, "ExpertBalancer", factory)
    manager._resume_eplb()
    factory.assert_not_called()
    control = manager.enable_eplb(min_gain=1)
    factory.assert_called_once_with(manager, min_gain=1)
    with pytest.raises(RuntimeError, match="already enabled"):
        manager.enable_eplb()
    control.live, control.pending = {object()}, {object(): object()}
    with pytest.raises(RuntimeError, match="Outstanding"):
        manager.before_optimizer_step()
    control.cancel.assert_not_called()
    control.live.clear()
    manager.before_optimizer_step()
    control.cancel.assert_called_once()
    control.stream.synchronize.assert_called_once()
    manager.disable_eplb()
    manager.disable_eplb()
    control.close.assert_called_once()
    assert manager.eplb is None and manager._suspended_eplb is None
