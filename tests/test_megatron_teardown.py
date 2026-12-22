"""Destruction releases the actor image without allocating a new export."""
from types import SimpleNamespace

import pytest
import torch

from weftmoe.megatron import MegatronAdapter


@pytest.mark.parametrize("destroy", [False, True])
def test_master_teardown(monkeypatch, destroy):
    events = []
    adapter = object.__new__(MegatronAdapter)

    def observer(name):
        return lambda: events.append(name)

    masters = SimpleNamespace(materialize=observer("export"), _drain=observer("drain"),
                              offload=observer("offload"), detach=observer("detach"),
                              discard_materialized=observer("discard"))
    adapter._local_masters = masters
    adapter.runtime = adapter.eplb = adapter._optimizer_hook = adapter._pre_step_hook = None
    adapter.fp8_weights, adapter.nvfp4_weights, adapter.packed = {}, {}, {}
    monkeypatch.setattr(torch.cuda, "empty_cache", observer("empty"))
    if destroy:
        adapter.close_for_destroy()
        assert events == ["drain", "discard", "offload", "detach", "empty"]
    else:
        adapter.close()
        assert events == ["export", "detach", "empty"]
    assert adapter._masters is None and adapter.session is None
