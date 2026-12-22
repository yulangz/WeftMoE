"""Adapter policy tests without CUDA allocation or a distributed launch."""

from types import SimpleNamespace

import pytest
import torch

from weftmoe.megatron import MegatronAdapter


def test_fp8_adapter_comparison():
    pytest.importorskip("megatron.core")
    from torchrun_megatron_adapter import _check_pair

    def compare(delta, reference_adapter=True, exact=False):
        ref = torch.ones(8)
        _check_pair(0, "dx", ref + delta, ref, fp8=True, reference_adapter=reference_adapter, exact=exact)

    compare(0.05, reference_adapter=False)
    with pytest.raises(AssertionError):
        compare(0.05)
    compare(0.01)
    with pytest.raises(AssertionError):
        compare(0.01, exact=True)
    compare(0, exact=True)


def make_layer():
    moe = pytest.importorskip("megatron.core.transformer.moe.moe_layer")
    layer = moe.MoELayer.__new__(moe.MoELayer)
    torch.nn.Module.__init__(layer)
    layer.config = SimpleNamespace(
        moe_latent_size=None, moe_shared_expert_overlap=False, add_bias_linear=False,
        expert_tensor_parallel_size=1, gated_linear_unit=True, activation_func=torch.nn.functional.silu,
        moe_apply_probs_on_input=False, activation_func_clamp_value=None, glu_linear_offset=0,
        fp8=None, fp4=None,
    )
    layer.moe_layer_recompute = layer.shared_experts_recompute = False
    layer.use_shared_expert = True
    layer.shared_experts = torch.nn.Identity()
    layer.num_local_experts = 1

    layer.experts = torch.nn.Module()
    for name, shape in (("linear_fc1", (8, 8)), ("linear_fc2", (8, 4))):
        linear = torch.nn.Module()
        linear.weight0 = torch.nn.Parameter(torch.zeros(shape, dtype=torch.bfloat16))
        setattr(layer.experts, name, linear)
    return layer


@pytest.mark.parametrize("env,overrides,expected", [
    ((None, None), {}, (True, True)),
    (("0", "1"), {}, (False, True)),
    (("1", "0"), {}, (True, False)),
    (("0", "0"), dict(fuse_shared=True, fuse_grad_add=True), (True, True)),
    (("1", "1"), dict(fuse_shared=False, fuse_grad_add=False), (False, False)),
])
def test_megatron_policy(monkeypatch, env, overrides, expected):
    for key, value in zip(("WEFTMOE_SHARED_EXPERT", "WEFTMOE_GRAD_ADD"), env):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    # A custom shared MLP and a model without DDP must keep ordinary paths.
    layer = make_layer()
    adapter = MegatronAdapter([layer], max_tokens=8, **overrides)
    assert (adapter.fuse_shared, adapter.fuse_grad_add) == expected
    assert not adapter._grad_parameters
    assert adapter._shared_weights(layer, torch.zeros(1)) == ()
    assert adapter.eplb is None
    assert adapter._suspended_eplb is None


@pytest.mark.parametrize("fallback", [False, True])
def test_main_grad_across_microbatches(monkeypatch, fallback):
    """Use MCore's real post-hook and no_sync with a CPU bucket and simulated device writes."""
    from weftmoe import gradient_add
    from weftmoe.megatron import _Routed

    layer = make_layer()
    from megatron.core.distributed import DistributedDataParallel

    monkeypatch.delenv("WEFTMOE_GRAD_ADD", raising=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(gradient_add, "supported", lambda runtime: True)
    ddp = DistributedDataParallel.__new__(DistributedDataParallel)
    torch.nn.Module.__init__(ddp)
    ddp.module, ddp.config = layer, layer.config
    ddp.ddp_config = SimpleNamespace(overlap_grad_reduce=True)
    ddp.force_all_reduce = False
    ready = []
    bucket = SimpleNamespace(is_last_microbatch=True,
                             register_grad_ready=lambda p, force: ready.append((p, bucket.is_last_microbatch)))
    ddp.bucket_groups, ddp.expert_parallel_bucket_groups = [], [bucket]
    weights = tuple(layer.parameters())
    ddp.param_to_bucket_group = dict.fromkeys(weights, bucket)
    ddp.grad_accs = []
    for p in weights:
        p.grad_added_to_main_grad = False
        p.main_grad = torch.zeros_like(p, dtype=torch.float32)
        acc = p.expand_as(p).grad_fn.next_functions[0][0]
        acc.register_hook(ddp._make_backward_post_hook(p))
        ddp.grad_accs.append(acc)

    def backward(tape, dy, main_grads=None):
        grads = [dy.expand_as(p).clone() for p in weights]
        if main_grads is not None:
            for target, grad in zip(main_grads, grads, strict=True):
                target.add_(grad)
            return dy, None, None, None
        return dy, None, grads[0][None], grads[1][None]

    adapter = MegatronAdapter([ddp], max_tokens=8)
    adapter.runtime = SimpleNamespace(precision="bf16", die_affinity=False, backward_async=backward)
    adapter.forward_experts = lambda layer, x, *args, **kw: SimpleNamespace(output=x.clone())

    def run():
        x = torch.ones(1, dtype=torch.bfloat16, requires_grad=True)
        return _Routed.apply(adapter, layer, x, torch.zeros(1), torch.ones(1), *weights)

    with ddp.no_sync():
        run().backward()
    assert all(p.grad_added_to_main_grad and p.grad is None and (p.main_grad == 1).all() for p in weights)
    # A query must return a real dW without touching either the bucket or its markers.
    queried, = torch.autograd.grad(run(), weights[0])
    assert (queried == 1).all() and all(p.grad_added_to_main_grad for p in weights)
    weights[0].zero_out_wgrad = fallback
    (run() * 2).backward()
    for p in weights:
        assert p.grad is None and p.grad_added_to_main_grad == (not fallback)
        assert (p.main_grad == 3).all()
        assert [last for param, last in ready if param is p] == [False, True]
    assert adapter.path_counts["direct"] == (1 if fallback else 2)


@pytest.mark.parametrize("reason", ["delayed", "alias", "hook"])
def test_ddp_fallback(reason):
    layer = make_layer()
    from megatron.core.distributed import DistributedDataParallel
    from weftmoe import gradient_add

    ddp = DistributedDataParallel.__new__(DistributedDataParallel)
    torch.nn.Module.__init__(ddp)
    ddp.module = layer
    ddp.ddp_config = SimpleNamespace(delay_wgrad_compute=reason == "delayed")
    params = tuple(layer.parameters())
    ddp.param_to_bucket_group = dict.fromkeys(params, object())
    if reason == "alias":
        layer.alias = params[0]
    adapter = MegatronAdapter([ddp], max_tokens=8, fuse_grad_add=True)
    if reason == "hook":
        weights = adapter._grad_parameters[layer]
        for p in weights:
            p.grad_added_to_main_grad = False
        assert gradient_add.eligible(weights)
        weights[0].register_hook(lambda grad: grad)
        assert not gradient_add.eligible(weights)
    else:
        assert not adapter._grad_parameters
