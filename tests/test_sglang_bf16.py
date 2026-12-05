from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import pytest
import torch

from weftmoe import _sglang_bf16 as resident
from weftmoe.blackwell import prepare_bf16_weights
from weftmoe.blackwell_cutlass import max_decode_tile, tile_m


def test_decode_workspace_covers_non_monotonic_tiles():
    assert tile_m(8, 256, 800, 8) == 240
    assert tile_m(8, 256, 1024, 8) == 192
    assert max_decode_tile(8, 256, 1024, 8, {}) == 240
    assert max_decode_tile(8, 256, 16, 8, {8: (128, False), 17: (240, False)}) == 128


@pytest.fixture
def canonical_layer(monkeypatch):
    monkeypatch.setenv("WEFTMOE_SM103_DIE_AFFINITY", "1")
    if torch.cuda.is_available() and torch.cuda.get_device_capability() != (10, 3):
        pytest.skip("die-local weights require SM103")
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA BF16 storage")
    layer = torch.nn.Module()
    for key, shape in (("w13_weight", (8, 512, 512)), ("w2_weight", (8, 512, 256))):
        tensor = torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        setattr(layer, key, torch.nn.Parameter(tensor, requires_grad=False))
    yield layer
    resident.close()


@pytest.fixture
def layer(canonical_layer):
    resident.prepare_layer(canonical_layer)
    return canonical_layer


def test_shard_batch_snapshot_failure_and_graph_replay(layer, monkeypatch):
    holder = resident._layers[layer]
    with resident.canonical_weights():
        snapshot = layer.state_dict()
        with pytest.raises(RuntimeError, match="weight update"):
            resident.prepare_for_replay()
    canonical = holder.canonical_copy()
    assert all(torch.equal(v, t) for v, t in zip(snapshot.values(), canonical))
    invalidations = []
    invalidate = holder.invalidate

    def count_invalidation():
        invalidations.append(1)
        invalidate()

    monkeypatch.setattr(holder, "invalidate", count_invalidation)

    @resident.checkpoint_loader
    def write_shard(layer, expert_id, weight_name="w13_weight", shard_id="w1"):
        layer.w13_weight[expert_id].fill_(expert_id + 1)

    with ThreadPoolExecutor(3) as readers:
        list(readers.map(lambda expert: write_shard(layer, expert), range(3)))
    assert holder.active and len(invalidations) == 3
    updated = layer.state_dict()
    resident.prepare_for_replay()
    assert holder.active
    assert torch.equal(holder.canonical_copy()[0], updated["w13_weight"])
    for expert in range(3):
        assert torch.all(updated["w13_weight"][expert] == expert + 1)

    def fail_load(*args):
        raise RuntimeError("interrupted load")

    hook = layer.register_load_state_dict_pre_hook(fail_load)
    with pytest.raises(RuntimeError, match="interrupted"):
        layer.load_state_dict(snapshot)
    with pytest.raises(RuntimeError, match="weight update"):
        resident.prepare_for_replay()
    hook.remove()
    layer.load_state_dict(snapshot)
    resident.prepare_for_replay()
    assert torch.equal(holder.canonical_copy()[0], canonical[0])


def test_refresh_reuses_storage_after_parameter_replacement(layer):
    holder = resident._layers[layer]
    addresses = [[v.data_ptr() for v in w.halves] for w in holder.local_weights]
    with resident.canonical_weights(layer):
        layer.w13_weight.data = torch.randn_like(layer.w13_weight)
        layer.w2_weight.data = torch.randn_like(layer.w2_weight)
        expected = prepare_bf16_weights(layer.w13_weight, layer.w2_weight)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    assert torch.cuda.max_memory_allocated() == before
    assert [[v.data_ptr() for v in w.halves] for w in holder.local_weights] == addresses
    for v, t in zip(holder.local_weights, expected):
        assert all(torch.equal(a, b) for a, b in zip(v.halves, t.halves))


def test_first_resident_allocation_can_retry(canonical_layer, monkeypatch):
    layer = canonical_layer
    expected = [weight.detach().clone() for weight in layer.parameters()]
    with monkeypatch.context() as patch:
        def oom(*_):
            raise torch.OutOfMemoryError("resident allocation")

        patch.setattr(resident.locality.LocalRows, "allocate", oom)
        with pytest.raises(torch.OutOfMemoryError) as error:
            resident.prepare_layer(layer)
    assert "resident allocation" in str(error.value)
    assert layer not in resident._layers
    resident.prepare_for_replay()
    assert all(torch.equal(w, v) for w, v in zip(layer.parameters(), expected))
    resident.prepare_layer(layer)
    actual = resident.serving_weights(layer)
    for w, v in zip(actual, prepare_bf16_weights(*expected)):
        assert all(torch.equal(a, b) for a, b in zip(w.halves, v.halves))
    assert all(torch.equal(w, v) for w, v in zip(layer.state_dict().values(), expected))


@pytest.mark.parametrize("replay", [False, True])
def test_retry_failed_shards_before_serving(layer, replay):
    original = layer.state_dict()
    addr = [p.data_ptr() for p in layer.parameters()]

    @resident.checkpoint_loader
    def load(layer, weight_name, shard_id, expert_id, fail=False):
        layer.w13_weight[expert_id].fill_(expert_id + 1)
        if fail:
            raise ValueError("short read")

    def assert_blocked():
        for op in (lambda: resident.serving_weights(layer), resident.prepare_for_replay, resident.prepare_all):
            with pytest.raises(RuntimeError):
                op()

    for expert in (1, 2):
        with pytest.raises(ValueError, match="short read"):
            load(layer, weight_name="w13_weight", shard_id="w1", expert_id=expert, fail=True)
    assert_blocked()
    with resident.canonical_weights(layer):
        layer.state_dict()
    load(layer, "w13_weight", "w1", 0)
    load(layer, "w13_weight", "w1", 1)
    assert_blocked()
    load(layer, "w13_weight", "w1", 2)
    if replay:
        resident.prepare_for_replay()
    else:
        resident.serving_weights(layer)
    resident.prepare_for_replay()
    assert resident._layers[layer].active
    assert [p.data_ptr() for p in layer.parameters()] == addr
    for expert in range(3):
        original["w13_weight"][expert].fill_(expert + 1)
    assert all(torch.equal(w, v) for w, v in zip(layer.state_dict().values(), original.values()))


@pytest.mark.parametrize("return_status", [False, True])
def test_failed_weight_update_blocks_all_layers_until_batch_retry(layer, return_status):
    other = torch.nn.Module()
    for name, value in layer.state_dict().items():
        setattr(other, name, torch.nn.Parameter(value, requires_grad=False))
    resident.prepare_layer(other)
    layers = (layer, other)
    addresses = [tuple(t.data_ptr() for t in resident.serving_weights(owner)[0].halves) for owner in layers]

    @resident.checkpoint_loader
    def load(owner, weight_name, shard_id, expert_id, value):
        if value < 0:
            raise ValueError("checkpoint read failed")
        owner.w13_weight[expert_id].fill_(value)

    def update_weights_from_tensor(named_tensors):
        try:
            for name, value in named_tensors:
                load(layers[int(name)], "w13_weight", "w1", 0, value)
        except ValueError as exc:
            if return_status:
                return False, str(exc)
            raise
        return True, "OK"

    update = resident.weight_api(update_weights_from_tensor, writes=True)
    export = resident.weight_api(lambda: layer.state_dict(), writes=False)
    if return_status:
        assert update([("0", 5), ("1", -1)]) == (False, "checkpoint read failed")
    else:
        with pytest.raises(ValueError, match="checkpoint read failed"):
            update([("0", 5), ("1", -1)])
    assert torch.all(export()["w13_weight"][0] == 5)
    # Repairing the individual failed shard alone does not finish the original batch.
    assert update([("1", 6)])[0]
    for op in (resident.prepare_for_replay, resident.prepare_all):
        with pytest.raises(RuntimeError):
            op()
    for owner in layers:
        with pytest.raises(RuntimeError):
            resident.serving_weights(owner)
    assert update([("1", 8), ("0", 7)])[0]
    resident.prepare_for_replay()
    for owner, address, value in zip(layers, addresses, (7, 8)):
        assert tuple(t.data_ptr() for t in resident.serving_weights(owner)[0].halves) == address
        assert torch.all(owner.state_dict()["w13_weight"][0] == value)


def test_partial_raw_update_requires_committed_recovery(layer):
    original = layer.state_dict()

    def assert_blocked():
        for op in (resident.prepare_for_replay, resident.prepare_all, lambda: resident.serving_weights(layer)):
            with pytest.raises(RuntimeError):
                op()

    resident.restore_all()  # An update can also run while graph addresses are suspended.
    with pytest.raises(ValueError, match="incomplete"):
        with resident.canonical_weights():
            layer.w13_weight.fill_(0)
            raise ValueError("incomplete transfer")
    with resident.canonical_weights():
        layer.state_dict()
    assert_blocked()
    with pytest.raises(ValueError, match="rollback"):
        with resident.canonical_weights(recover=True):
            layer.w13_weight.copy_(original["w13_weight"])
            raise ValueError("rollback interrupted")
    assert_blocked()
    def update_weights_from_tensor(named_tensors):
        return False, "failed"

    update = resident.weight_api(update_weights_from_tensor, writes=True)
    with pytest.raises(RuntimeError, match="incomplete weight update"):
        with resident.canonical_weights(recover=True):
            assert not update([("w13_weight", None)])[0]
    assert_blocked()
    with resident.canonical_weights(recover=True):
        layer.load_state_dict(original)
        assert_blocked()
    resident.prepare_all()  # Resume the suspended worker.
    resident.prepare_for_replay()
    assert all(torch.equal(x, y) for x, y in zip(layer.state_dict().values(), original.values()))


def test_async_transfer_error_is_not_committed(layer, monkeypatch):
    pending_error = False
    sync = torch.cuda.synchronize

    def synchronize(*args):
        nonlocal pending_error
        if pending_error:
            pending_error = False
            raise RuntimeError("deferred transfer error")
        sync(*args)

    def update_weights_from_distributed(names, fail=False):
        nonlocal pending_error
        layer.w2_weight.fill_(2)
        pending_error = fail
        return True, "OK"

    monkeypatch.setattr(torch.cuda, "synchronize", synchronize)
    update = resident.weight_api(update_weights_from_distributed, writes=True)
    with pytest.raises(RuntimeError, match="deferred transfer error"):
        update(["w2_weight"], fail=True)
    with pytest.raises(RuntimeError, match="weight update"):
        resident.prepare_for_replay()
    assert update(["w2_weight"])[0]
    resident.prepare_for_replay()
    assert torch.all(layer.state_dict()["w2_weight"] == 2)


@pytest.mark.parametrize("failure", ["shape", "copy", "missing", "unexpected", "late_hook"])
def test_root_load_outcome_guards_every_expert(layer, failure):
    other = torch.nn.Module()
    for key, value in layer.state_dict().items():
        setattr(other, key, torch.nn.Parameter(value, requires_grad=False))
    resident.prepare_layer(other)
    root = torch.nn.ModuleList([layer, other])
    inputs = root.state_dict()
    inputs["0.w13_weight"].fill_(5)
    bad = dict(inputs)
    hook = None
    if failure == "shape":
        bad["1.w2_weight"] = bad["1.w2_weight"][:1]
    elif failure == "copy":
        bad["1.w2_weight"] = torch.empty_like(bad["1.w2_weight"], device="meta")
    elif failure == "missing":
        del bad["1.w2_weight"]
    elif failure == "unexpected":
        bad["unused"] = torch.empty(0)
    else:
        def reject(*args):
            raise RuntimeError("reject at end of load")
        hook = root.register_load_state_dict_post_hook(reject)
    with pytest.raises(RuntimeError):
        root.load_state_dict(bad, strict=failure != "copy")
    if hook is not None:
        hook.remove()
    for owner in root:
        with pytest.raises(RuntimeError):
            resident.serving_weights(owner)
    with pytest.raises(RuntimeError):
        resident.prepare_for_replay()
    missing = root.load_state_dict({"0.w13_weight": inputs["0.w13_weight"]}, strict=False)
    assert "1.w2_weight" in missing.missing_keys
    with pytest.raises(RuntimeError):
        resident.prepare_for_replay()
    root.load_state_dict(inputs)
    resident.prepare_for_replay()
    assert all(torch.equal(v, inputs[k]) for k, v in root.state_dict().items())
    # Healthy non-strict partial loads retain PyTorch semantics.
    root.load_state_dict({"1.w2_weight": inputs["1.w2_weight"] + 1}, strict=False)
    resident.prepare_for_replay()
    assert torch.equal(root.state_dict()["1.w2_weight"], inputs["1.w2_weight"] + 1)


@pytest.mark.parametrize("method_name", ["save_sharded_model", "save_remote_model"])
def test_sync_export_borrows_only_until_save_returns(layer, method_name):
    expected = layer.state_dict()

    def save():
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        state = layer.state_dict()
        assert torch.cuda.max_memory_allocated() == before
        for key, value in state.items():
            assert value.data_ptr() == getattr(layer, key).data_ptr()
            assert torch.equal(value, expected[key])
        raise OSError("writer failed")

    save.__name__ = method_name
    with resident.canonical_weights():
        with pytest.raises(OSError):
            resident.weight_api(save, writes=False)()
        snapshot = layer.state_dict()
        for key, value in snapshot.items():
            assert value.data_ptr() != getattr(layer, key).data_ptr()
    resident.prepare_for_replay()
    assert all(torch.equal(v, expected[k]) for k, v in snapshot.items())


@pytest.mark.parametrize("replay", [False, True])
@pytest.mark.parametrize("explicit_scope", [False, True])
def test_consecutive_weight_buckets_convert_once(layer, monkeypatch, replay, explicit_scope):
    weights = resident._layers[layer]
    calls = []
    for method in ["invalidate", "publish"]:
        original = getattr(weights, method)
        def count(*args, method=method, original=original):
            calls.append(method)
            return original(*args)
        monkeypatch.setattr(weights, method, count)

    def update_weights_from_tensor(named_tensors):
        for name, val in named_tensors:
            layer.w2_weight[int(name)].fill_(val)
        return True, "OK"

    update = resident.weight_api(update_weights_from_tensor, writes=True)
    with resident.canonical_weights(layer) if explicit_scope else nullcontext():
        for bucket in range(5):
            assert update([(str(bucket), bucket)])[0]
        assert calls == ["invalidate"]
    assert calls == (["invalidate", "publish"] if explicit_scope else ["invalidate"])
    if replay:
        resident.prepare_for_replay()
    resident.serving_weights(layer)
    assert calls == ["invalidate", "publish"]
    for bucket in range(5):
        assert torch.all(layer.state_dict()["w2_weight"][bucket] == bucket)


def test_state_load_publication_can_retry(layer, monkeypatch):
    weights = resident._layers[layer]
    inputs = layer.state_dict()
    inputs["w2_weight"].fill_(3)
    with monkeypatch.context() as patch:
        def oom(_):
            raise torch.OutOfMemoryError("resident weight refresh")
        patch.setattr(weights, "publish", oom)
        with pytest.raises(torch.OutOfMemoryError, match="resident weight refresh"):
            layer.load_state_dict(inputs)
    resident.prepare_all()
    resident.prepare_for_replay()
    assert torch.equal(layer.state_dict()["w2_weight"], inputs["w2_weight"])


@pytest.mark.parametrize("strict_failure", [True, False])
def test_failed_root_retry_must_cover_nonexpert_weights(layer, strict_failure):
    linear = torch.nn.Linear(4, 4, bias=True, device="cuda")
    root = torch.nn.ModuleDict({"experts": layer, "linear": linear})
    inputs = root.state_dict()
    inputs["linear.weight"] = torch.full_like(linear.weight, 9)
    inputs["experts.w13_weight"].fill_(3)
    # The non-strict variant deliberately targets only part of the root.
    batch = inputs if strict_failure else {k: inputs[k] for k in ("experts.w13_weight", "linear.weight")}
    with pytest.raises(RuntimeError, match="size mismatch"):
        root.load_state_dict({**batch, "linear.weight": linear.weight[:1]}, strict=strict_failure)
    with pytest.raises(RuntimeError):
        resident.prepare_for_replay()

    experts = {k: inputs["experts." + k] for k in ("w13_weight", "w2_weight")}
    layer.load_state_dict(experts)
    with pytest.raises(RuntimeError):
        resident.serving_weights(layer)
    status = root.load_state_dict({"experts." + k: v for k, v in experts.items()}, strict=False)
    assert "linear.weight" in status.missing_keys
    with pytest.raises(RuntimeError):
        resident.prepare_for_replay()
    with pytest.raises(RuntimeError):
        with resident.canonical_weights(layer, recover=True):
            layer.load_state_dict(experts)
    root.load_state_dict(batch, strict=strict_failure)
    resident.prepare_for_replay()
    assert torch.equal(layer.state_dict()["w13_weight"], inputs["experts.w13_weight"])
    assert torch.equal(linear.weight, inputs["linear.weight"])


def test_unregistered_runner_replays_captured_local_weights(layer):
    local = resident.serving_weights(layer)[0].halves[0]
    output = torch.empty_like(local)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output.copy_(local)

    def update_weights_from_tensor(named_tensors):
        for name, value in named_tensors:
            getattr(layer, name).copy_(value)
        return True, "OK"

    new_weight = torch.randn_like(layer.w13_weight)
    update = resident.weight_api(update_weights_from_tensor, writes=True)
    assert update([("w13_weight", new_weight)])[0]
    assert not resident._layers[layer].active
    # This caller bypasses both SGLang runner.execute hooks.
    graph.replay()
    expected, _ = prepare_bf16_weights(new_weight, layer.state_dict()["w2_weight"])
    assert torch.equal(output, expected.halves[0])
    with resident.canonical_weights(layer):
        with pytest.raises(RuntimeError, match="weight update"):
            graph.replay()


def test_shared_expert_keeps_each_failed_root_until_repaired(layer):
    roots = [
        torch.nn.ModuleDict({"experts": layer, "linear": torch.nn.Linear(4, 4, device="cuda")})
        for _ in range(2)
    ]
    states = [root.state_dict() for root in roots]
    for root, state in zip(roots, states):
        with pytest.raises(RuntimeError, match="size mismatch"):
            root.load_state_dict({**state, "linear.weight": state["linear.weight"][:1]})
    roots[0].load_state_dict(states[0])
    with pytest.raises(RuntimeError, match="weight update"):
        resident.prepare_for_replay()
    with pytest.raises(RuntimeError, match="entire root"):
        with resident.canonical_weights(roots[0], recover=True):
            pytest.fail("the other root still requires recovery")
    with resident.canonical_weights(roots[1], recover=True):
        roots[1].load_state_dict(states[1])
    resident.prepare_for_replay()


@pytest.mark.skipif(torch.cuda.device_count() < 2, reason="requires two CUDA devices")
def test_local_rows_write_from_another_device(canonical_layer):
    from weftmoe.blackwell_locality import LocalRows

    src = canonical_layer.w2_weight.detach().to("cuda:1")
    with torch.cuda.device(0):
        local = LocalRows.allocate(src.shape, src.dtype, 1)
        local.write(src, gate=False)
        assert torch.cuda.current_device() == 0
    assert torch.equal(torch.cat(local.halves, dim=1), src)
