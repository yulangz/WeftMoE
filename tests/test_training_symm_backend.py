"""Check the Blackwell EP handshake before allocating a symmetric workspace."""

from unittest.mock import Mock

import pytest
import torch

from weftmoe.runtime import TensorRuntime

symm = pytest.importorskip("torch.distributed._symmetric_memory")
pytest.importorskip("triton")


@pytest.fixture
def prepare(monkeypatch):
    from weftmoe import blackwell, blackwell_cutlass, blackwell_locality, blackwell_multinode

    monkeypatch.delenv("WEFTMOE_SYMM_BACKEND", raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(blackwell_cutlass, "native", lambda: None)
    monkeypatch.setattr(blackwell_locality, "status", lambda: (False, None))
    monkeypatch.setattr(blackwell, "BlackwellRuntime", Mock())
    monkeypatch.setattr(blackwell_multinode, "MultiNodeRuntime", Mock())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)

    def run(*, training=True, visible=1, world=8, nodes=1, mismatch=False, peer_error=None, precision="bf16"):
        def gather(out, obj, group):
            if isinstance(obj, str) and obj == "mock-host":
                out[:] = [f"host-{rank * nodes // world}" for rank in range(world)]
                return
            out[:] = [obj] * world
            if not isinstance(obj, tuple):
                if peer_error:
                    out[-1] = peer_error
            elif mismatch:
                request, error, reason = obj
                out[-1] = (dict(request, symm_backend="CUDA"), error, reason)

        monkeypatch.setattr("socket.gethostname", lambda: "mock-host")
        monkeypatch.setattr(torch.cuda, "device_count", lambda: visible)
        monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: world)
        monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
        return TensorRuntime(group=object(), stream=object(), experts=16, top_k=4, hidden=2048,
                             intermediate=512, max_tokens=64, max_rows=256, training=training, precision=precision)

    return run


@pytest.mark.parametrize("initial", [None, "CUDA", "NCCL", "NVSHMEM"])
def test_isolated_worker_backend(monkeypatch, prepare, initial):
    calls = []
    monkeypatch.setattr(symm, "get_backend", lambda device: calls[-1] if calls else initial)
    monkeypatch.setattr(symm, "set_backend", calls.append)
    prepare()
    prepare()
    assert calls == (["NCCL"] if initial in (None, "CUDA") else [])


def test_only_training_ep_selects_backend(monkeypatch, prepare):
    get = Mock(return_value="CUDA")
    select = Mock()
    monkeypatch.setattr(symm, "get_backend", get)
    monkeypatch.setattr(symm, "set_backend", select)
    prepare(visible=8)
    monkeypatch.setenv("WEFTMOE_SYMM_BACKEND", "NCCL")
    prepare(training=False)
    prepare(world=1)
    prepare(nodes=2)
    get.assert_not_called()
    select.assert_not_called()
    prepare(visible=8)
    select.assert_called_once_with("NCCL")
    monkeypatch.setenv("WEFTMOE_SYMM_BACKEND", "CUDA")
    prepare()
    select.assert_called_once_with("NCCL")


def test_backend_agreement_before_allocation(monkeypatch, prepare):
    from weftmoe import blackwell

    monkeypatch.setattr(symm, "get_backend", lambda device: "CUDA")
    monkeypatch.setattr(symm, "set_backend", Mock(side_effect=RuntimeError("backend in use")))
    with pytest.raises(ValueError, match="incompatible WeftMoE"):
        prepare(mismatch=True)
    symm.set_backend.assert_not_called()
    with pytest.raises(ValueError, match="Blackwell preparation failed: backend in use"):
        prepare()
    monkeypatch.setattr(symm, "get_backend", lambda device: "NCCL")
    with pytest.raises(ValueError, match="peer failed"):
        prepare(peer_error="peer failed")
    symm.set_backend.assert_called_once_with("NCCL")
    blackwell.BlackwellRuntime.assert_not_called()


def test_normalized_backend_and_invalid_request(monkeypatch, prepare):
    from weftmoe import blackwell_fp8

    monkeypatch.setattr(blackwell_fp8, "BlockFP8Runtime", Mock())
    monkeypatch.setattr(symm, "get_backend", lambda device: "NCCL")
    monkeypatch.setattr(symm, "set_backend", Mock())
    monkeypatch.setenv("WEFTMOE_SYMM_BACKEND", "  ncCl ")
    prepare(visible=8)
    monkeypatch.setenv("WEFTMOE_SYMM_BACKEND", "other")
    with pytest.raises(ValueError, match="WEFTMOE_SYMM_BACKEND"):
        prepare(precision="fp8")
    blackwell_fp8.BlockFP8Runtime.assert_not_called()
    symm.set_backend.assert_not_called()
    monkeypatch.setenv("WEFTMOE_SYMM_BACKEND", " nvshmem ")
    prepare(precision="fp8")
    symm.set_backend.assert_called_once_with("NVSHMEM")
