"""Compare the real Megatron router/experts/autograd path with the adapter."""

import os
import io
from functools import partial

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel
from megatron.core.distributed.distributed_data_parallel_config import (
    DistributedDataParallelConfig,
)
from megatron.core.models.gpt.gpt_layer_specs import (
    get_gpt_layer_with_transformer_engine_spec,
)
from megatron.core.tensor_parallel import checkpoint, model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig

from weftmoe.megatron import MegatronAdapter


def _check_pair(step, name, a, b, *, fp8, reference_adapter, exact):
    assert torch.isfinite(a).all() and torch.isfinite(b).all(), (step, name)
    if exact:
        assert torch.equal(a, b), (step, name, (a.float() - b.float()).abs().max().item())
        return
    # Only the native Megatron reference includes the FP8 vs BF16 quantization gap.
    if fp8 and not reference_adapter:
        diff = ((a.double() - b.double()).square().sum()
                / (a.double().square().sum() + b.double().square().sum()).clamp_min(1e-30))
        assert diff < 5e-3, (step, name, "diff", diff.item())
        return
    error = (a.float() - b.float()).square().mean().sqrt()
    scale = b.float().square().mean().sqrt().clamp_min(1e-10)
    assert error / scale <= 0.025, (step, name, (error / scale).item(), (a.float() - b.float()).abs().max().item())


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    ep = int(os.environ.get("TEST_EP_SIZE", str(world)))
    test_grad = os.environ.get("TEST_GRAD_ADD") == "1"
    test_eplb = os.environ.get("TEST_EPLB") == "1"
    if test_eplb:
        assert test_grad and ep == world == 8
    overlap_grad = os.environ.get("TEST_OVERLAP_GRAD") == "1"
    bf16_grad = os.environ.get("TEST_BF16_GRAD") == "1"
    tp = int(os.environ.get("TEST_TP_SIZE", "1"))
    experts = int(os.environ.get("TEST_EXPERTS", "16"))
    top_k = int(os.environ.get("TEST_TOP_K", "4"))
    capacity = int(os.environ.get("TEST_TOKENS", "16"))
    tokens = capacity
    uneven = os.environ.get("TEST_UNEVEN") == "1"
    if uneven:
        tokens -= (dist.get_rank() // tp) * max(1, capacity // 16)
    hidden = int(os.environ.get("TEST_HIDDEN", "2048"))
    intermediate = int(os.environ.get("TEST_INTERMEDIATE", "512"))
    recompute = os.environ.get("TEST_RECOMPUTE") == "1"
    reference_adapter = os.environ.get("TEST_REFERENCE_ADAPTER") == "1"
    test_shared = os.environ.get("TEST_SHARED") == "1"
    compare_shared = test_shared and reference_adapter and not test_grad
    compiled_swiglu = os.environ.get("TEST_COMPILED_SWIGLU") == "1"
    use_checkpoint = recompute
    parallel_state.initialize_model_parallel(
        tensor_model_parallel_size=tp,
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=1,
        create_gloo_process_groups=os.environ.get("TEST_STAGED_ADAMW") == "1",
    )
    # Router weights are initialized on CPU; CUDA's model-parallel RNG alone
    # neither reproduces them nor gives replicas the same initial parameters.
    torch.manual_seed(123)
    model_parallel_cuda_manual_seed(123)
    config = TransformerConfig(
        num_layers=2,
        tensor_model_parallel_size=tp,
        sequence_parallel=tp > 1,
        hidden_size=hidden,
        num_attention_heads=8,
        ffn_hidden_size=intermediate,
        moe_ffn_hidden_size=intermediate,
        moe_shared_expert_intermediate_size=intermediate if test_shared else None,
        moe_shared_expert_gate=test_shared,
        num_moe_experts=experts,
        moe_router_topk=top_k,
        expert_model_parallel_size=ep,
        expert_tensor_parallel_size=1,
        bf16=True,
        params_dtype=torch.bfloat16,
        moe_router_dtype="fp32",
        moe_aux_loss_coeff=0.01,
        add_bias_linear=False,
        gated_linear_unit=True,
        activation_func=F.silu,
        moe_grouped_gemm=True,
        moe_token_dispatcher_type="alltoall" if uneven else "allgather",
        variable_seq_lengths=uneven,
        use_te_activation_func=not compiled_swiglu,
        bias_activation_fusion=compiled_swiglu,
        gradient_accumulation_fusion=os.environ.get("TEST_TE_ACCUM") == "1",
        recompute_granularity="full" if recompute else "selective",
        recompute_method="uniform" if recompute else None,
        recompute_num_layers=2 if recompute else None,
        recompute_modules=None if recompute else ["moe_act"],
    )
    spec = get_gpt_layer_with_transformer_engine_spec(
        num_experts=experts, moe_grouped_gemm=True, use_te_activation_func=not compiled_swiglu
    )
    # MCore 0.19 exposes an MLP builder instead of a ModuleSpec.
    build_mlp = spec.submodules.mlp
    if not callable(build_mlp):
        build_mlp = partial(build_module, build_mlp)
    model = torch.nn.ModuleList(
        [
            build_mlp(
                config=config,
                pg_collection=get_default_pg_collection(),
            )
            .cuda()
            .bfloat16()
            for _ in range(2)
        ]
    )
    model.config = config
    for i, layer in enumerate(model):
        layer.set_layer_number(i + 1)
    staged_adamw = os.environ.get("TEST_STAGED_ADAMW") == "1"
    ddp = None
    if os.environ.get("TEST_DDP") == "1":
        ddp = DistributedDataParallel(
            config,
            DistributedDataParallelConfig(grad_reduce_in_fp32=not bf16_grad, overlap_grad_reduce=overlap_grad,
                                          use_distributed_optimizer=staged_adamw),
            model,
        )

    def gradient(parameter):
        return parameter.main_grad if ddp is not None else parameter.grad

    def backward(output, derivative):
        if ddp is None:
            output.backward(derivative)
            return
        with ddp.no_sync():
            output.backward(derivative)
        if test_grad:
            assert all(p.grad is None and p.grad_added_to_main_grad == adapter.fuse_grad_add for p in routed)
            fallback = adapter.fuse_grad_add and os.environ.get("TEST_GRAD_FALLBACK") == "1"
            if fallback:
                for p in routed:
                    p.zero_out_wgrad = True
            run(x * .75).backward(-derivative * .3)
            if fallback:
                for p in routed:
                    p.zero_out_wgrad = False
        else:
            run(x).backward(derivative)
        ddp.finish_grad_sync()
        if test_grad:
            expected_marker = adapter.fuse_grad_add and not fallback
            assert all(p.grad is None and p.grad_added_to_main_grad == expected_marker for p in routed)

    def run_layers(x):
        for layer in model:
            residual, _ = layer(x)
            x = x + residual
        return x

    def run(x):
        return checkpoint(run_layers, False, x) if use_checkpoint else run_layers(x)

    x = (
        torch.randn(tokens, 1, hidden, device="cuda", dtype=torch.bfloat16) * 0.03
    ).requires_grad_()
    dy = torch.randn_like(x) * 0.03
    originals = [layer.forward for layer in model]
    adapter = MegatronAdapter([ddp if ddp is not None else model], max_tokens=max(32, capacity))
    assert adapter.eplb is None
    if test_shared:
        assert adapter.fuse_shared
    if os.environ.get("TEST_TE_ACCUM") == "1":
        assert len(adapter._shared_accumulation) == len(model)
    if test_grad:
        assert reference_adapter and ddp is not None and adapter.fuse_grad_add
        routed = [p for layer in model for p in adapter._parameters(layer)]
        assert len(routed) == sum(map(len, adapter._grad_parameters.values()))
        assert all(p.main_grad.dtype == (torch.bfloat16 if bf16_grad else torch.float32) for p in routed)
        with torch.no_grad():
            # Distinguish expert DP replicas before their gradient collective.
            x.add_(.001 * dist.get_rank())
    inject_failure = os.environ.get("TEST_SM103_PEER_FAILURE") == "1"
    if inject_failure:
        from torchrun_sm103_die_affinity import inject_peer_failure

        assert adapter.fp8 and os.environ.get("TEST_FP32_MASTER") == "1"
        if not inject_peer_failure():
            adapter.close()
            parallel_state.destroy_model_parallel()
            dist.destroy_process_group()
            return
        # Bind masters before prepare() to exercise the lazy collective.
    else:
        adapter.prepare()
        if torch.cuda.get_device_capability() == (10, 3) and adapter.runtime.nodes == 1:
            assert adapter.runtime.native.decode_plan.limit == 0
    if os.environ.get("TEST_UNBOUND") == "1":
        # Keep the runtime resident across both an unhooked step and a checkpoint load.
        import copy
        layer = model[0]
        linear = layer.experts.linear_fc2
        checkpoint_weights = copy.deepcopy(linear.state_dict())
        params = list(linear.parameters())
        optimizer = torch.optim.SGD(params, lr=1.0)
        @torch.no_grad()
        def infer():
            return layer(x)[0]

        baseline = infer()
        baseline_dx, = torch.autograd.grad(layer(x)[0], x, dy)
        assert baseline.count_nonzero() and baseline_dx.count_nonzero()
        pending = layer(x)[0]
        key = adapter._resident_key(params)
        # DistributedOptimizer writes shards and gathers buckets via storage
        # aliases. Both writes are invisible to the expert Parameter versions.
        for param in params:
            param.data.copy_(-param.detach())
        assert adapter._resident_key(params) == key
        assert torch.equal(infer(), -baseline)
        expected_neg_dx, = torch.autograd.grad(layer(x)[0], x, dy)
        assert not torch.equal(expected_neg_dx, baseline_dx)
        training = layer(x)[0]
        assert torch.equal(training, -baseline)
        for param in params:
            bucket = param.data.view(-1)
            shard = bucket.new_zeros(bucket.numel() // world)
            dist.all_gather_into_tensor(bucket, shard)
        assert adapter._resident_key(params) == key
        assert infer().count_nonzero() == 0
        zero = layer(x)[0]
        assert zero.count_nonzero() == 0
        torch.autograd.grad(zero, x, dy)
        neg_dx, = torch.autograd.grad(training, x, dy)
        pending_dx, = torch.autograd.grad(pending, x, dy)
        assert torch.equal(neg_dx, expected_neg_dx)
        assert torch.equal(pending_dx, baseline_dx)
        linear.load_state_dict(checkpoint_weights)
        live = layer(x)[0]
        for param in params:
            param.grad = torch.ones_like(param)
        optimizer.step()
        try:
            live.sum().backward()
        except RuntimeError as exc:
            assert "changed before backward" in str(exc)
        else:
            raise AssertionError("A stale training tape was accepted")
        del live
        updated = infer()
        assert not torch.equal(updated, baseline)
        adapter.weights_updated()
        assert torch.equal(updated, infer())
        linear.load_state_dict(checkpoint_weights)
        assert torch.equal(baseline, infer())
        adapter.close()
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
        print("UNBOUND_UPDATE_CHECKPOINT_PASS", flush=True)
        return
    adapted = [layer.forward for layer in model]
    use_muon = os.environ.get("TEST_MUON") == "1"
    if staged_adamw:
        from megatron.core.optimizer import OptimizerConfig
        from areal.engine.megatron_utils.gpu_staged_optimizer import (
            GPUStagedAdamWConfig, get_megatron_optimizer_with_gpu_staged_adamw,
        )
        assert ddp is not None
        optimizer = get_megatron_optimizer_with_gpu_staged_adamw(
            OptimizerConfig(
                optimizer="adam", lr=0.001, min_lr=0.0, bf16=True,
                use_distributed_optimizer=True, use_precision_aware_optimizer=True,
                main_params_dtype=torch.float32, main_grads_dtype=torch.float32,
                exp_avg_dtype=torch.float32, exp_avg_sq_dtype=torch.float32, clip_grad=0.0,
            ),
            [ddp], GPUStagedAdamWConfig(buffer_count=1, bucket_size_mb=128),
        )
    elif use_muon:
        from megatron.core.optimizer import OptimizerConfig
        from megatron.core.process_groups_config import ProcessGroupCollection
        from areal.engine.megatron_utils.gpu_staged_muon import (
            GPUStagedMuonConfig, get_megatron_optimizer_with_gpu_staged_muon,
        )

        optimizer = get_megatron_optimizer_with_gpu_staged_muon(
            OptimizerConfig(
                optimizer="muon", use_layer_wise_distributed_optimizer=True,
                lr=0.001, min_lr=0.0, bf16=True,
                use_distributed_optimizer=False, use_precision_aware_optimizer=False,
                muon_scalar_optimizer="adam", muon_split_qkv=False,
                muon_tp_mode="duplicated", clip_grad=0.0,
            ),
            [ddp if ddp is not None else model],
            GPUStagedMuonConfig(buffer_count=1, slot_size_mb=128),
            pg_collection=ProcessGroupCollection.use_mpu_process_groups(
                ["tp", "expt_tp", "pp", "cp", "ep", "mp", "tp_ep_pp", "dp", "dp_cp", "expt_dp"]),
        )
        if os.environ.get("TEST_FP32_MASTER_CHECKPOINT") == "1":
            optimizer.bind_managed_checkpoint_process_group(dist.new_group(backend="gloo"))
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        adapter.bind_optimizer(optimizer)
    primary = os.environ.get("TEST_FP32_MASTER") == "1"
    if primary:
        from weftmoe.blackwell_locality import enabled
        assert adapter.fp8 or enabled()
        assert (use_muon or staged_adamw) and reference_adapter
        adapter.bind_fp32_masters(optimizer)
        if inject_failure:
            from weftmoe.fp8 import FP8Tensor
            assert not adapter.runtime.die_affinity
            assert all(isinstance(w, FP8Tensor) for pair in adapter.master_weights.weights.values() for w in pair)
            print(dist.get_rank(), "MEGATRON_FP8_MASTER_FALLBACK_PASS", flush=True)

    def clear_gradients():
        optimizer.zero_grad() if (use_muon or staged_adamw) else optimizer.zero_grad(set_to_none=True)
        if ddp is not None:
            ddp.zero_grad_buffer()
        elif use_muon:
            # The staged optimizer owns only local shards; the parity pass reads all model grads.
            model.zero_grad(set_to_none=True)
        x.grad = None

    if test_grad and os.environ.get("TEST_PARTIAL_GRAD") == "1":
        clear_gradients()
        params = adapter._parameters(model[0])
        for p in params:
            p.main_grad.fill_(.125)
            p.grad_added_to_main_grad = True
        for target in (x, params[0]):
            results = []
            for adapter.fuse_grad_add in (False, True):
                results.append(torch.autograd.grad(model[0](x)[0], target, dy)[0])
                assert all(p.grad_added_to_main_grad for p in params)
                assert torch.stack([(p.main_grad == .125).all() for p in params]).all()
            assert torch.equal(*results)
        print(dist.get_rank(), "PARTIAL_GRAD_PASS", flush=True)

    for step in range(2):
        adapter.release_bf16_weights()
        clear_gradients()
        # At long sequence lengths, tiny BF16 differences between GEMM
        # implementations can flip the next layer's top-k boundary. Compare
        # checkpoint against the same adapter without checkpoint to isolate
        # recomputation, keeping native Megatron as the default reference.
        use_checkpoint = recompute and (not reference_adapter or use_muon or test_grad or compiled_swiglu)
        for layer, forward in zip(model, adapted if reference_adapter else originals):
            layer.forward = forward
        if test_grad:
            adapter.fuse_grad_add = False
            assert not any(p.grad_added_to_main_grad for p in routed)
        if test_shared:
            adapter.fuse_shared = test_grad
        if test_eplb:
            if step == 0:
                adapter.enable_eplb(min_gain=1)
            adapter.eplb.set_mode("off")
        if compare_shared:
            before = adapter.path_counts.copy()
        reference = run(x)
        backward(reference, dy)
        if compare_shared:
            serial = adapter.path_counts - before
            assert serial["shared_serial"] and not serial["shared_kernel"]
            before = adapter.path_counts.copy()
        expected = {
            name: gradient(p).clone()
            for name, p in model.named_parameters()
            if gradient(p) is not None
        }
        expected_dx = x.grad.clone()
        clear_gradients()
        use_checkpoint = recompute
        for layer, forward in zip(model, adapted):
            layer.forward = forward
        expected_fp8 = None
        if adapter.fp8 and not primary:
            if reference_adapter:
                expected_fp8 = {layer: tuple(t.clone() for t in entry[1]._tensors())
                                for layer, entry in adapter.fp8_weights.items()}
            # Rebuild the standalone BF16-backed cache for the replay check.
            adapter.fp8_weights.clear()
        if test_shared:
            adapter.fuse_shared = True
            for layer in model:
                assert adapter._shared_weights(layer, x), "shared fusion unexpectedly fell back"
            assert any("shared_experts.gate_weight" in name for name in expected)
        if test_grad:
            adapter.fuse_grad_add = True
            assert not any(p.grad_added_to_main_grad for p in routed)
        if test_eplb:
            adapter.eplb.set_mode("live")
            # Force one non-identity placement even if the actual router
            # happens to balance its load. The remaining layers use live ids.
            hint = torch.full((8, top_k), -1, device=x.device, dtype=torch.int32)
            hint[:, 0] = torch.arange(8, device=x.device) % 2
            transfer = adapter.eplb.prefetch_experts(model[0], hint)
        actual = run(x)
        if adapter.fp8:
            if torch.cuda.get_device_capability() == (10, 3):
                assert len(adapter.fp8_weights) == len(model)
                assert all(w.w1_t is w.w2_t is None for _, w in adapter.fp8_weights.values())
            else:
                assert adapter.runtime.native.usage()['fp8_weight_cache_entries'] == len(model)
        if recompute:
            adapter.runtime.drain()
            # The initial no-grad pass must not leave backward tapes alive.
            assert adapter.runtime.native.usage()["notify_slots_in_use"] == 0
        backward(actual, dy)
        if test_eplb:
            assert adapter.path_counts["exchange_live"] and not adapter.eplb.live
            assert transfer.state in ("consumed", "returned") and (transfer.moved >= 0).any()
            adapter.before_optimizer_step()
        if expected_fp8 is not None:
            for layer, tensors in expected_fp8.items():
                assert all(torch.equal(a.view(torch.uint8), b.view(torch.uint8))
                           for a, b in zip(adapter.fp8_weights[layer][1]._tensors(), tensors))
            del expected_fp8
        pairs = [("output", actual, reference), ("dx", x.grad, expected_dx)]
        pairs += [
            (name, gradient(p), expected[name])
            for name, p in model.named_parameters()
            if name in expected
        ]
        for name, a, b in pairs:
            _check_pair(step, name, a, b, fp8=adapter.fp8, reference_adapter=reference_adapter,
                        exact=test_grad or (compiled_swiglu and test_shared and reference_adapter))
        if compare_shared:
            fused = adapter.path_counts - before
            assert fused["shared_kernel"] and not fused["shared_serial"]
            # DDP preallocates main_grad even for unused parameters. Require a
            # real signal on both shared matrices and the output gate per layer.
            for key in ("linear_fc1.weight", "linear_fc2.weight", "gate_weight"):
                grads = [g for name, g in expected.items() if name.endswith("shared_experts." + key)]
                assert len(grads) == len(model) and all(g.count_nonzero() for g in grads), key
            print(dist.get_rank(), "SHARED_PARITY_PASS", adapter.runtime.precision, "step", step,
                  "serial", serial["shared_serial"], "kernel", fused["shared_kernel"],
                  "exact", compiled_swiglu, flush=True)
        if ddp is not None and not (use_muon or staged_adamw):
            for p in model.parameters():
                p.grad = p.main_grad.to(p.dtype)
        weight_version = adapter.weight_version
        update = optimizer.step()
        if use_muon or staged_adamw:
            assert update[0] and torch.isfinite(torch.as_tensor(update[1])), update
            adapter.weights_updated()
        assert adapter.weight_version == weight_version + 1
        if primary and not adapter.fp8:
            manager = adapter._local_masters
            manager._drain()
            assert not adapter.packed and adapter.master_weights is None
            for layer in model:
                for index, p in enumerate(adapter._parameters(layer)):
                    kind, expert = divmod(index, layer.num_local_experts)
                    assert p.untyped_storage().nbytes() == 0
                    master = manager.masters[id(p)].view(p.shape).bfloat16()
                    groups = 1 if kind else 2
                    halves = master.reshape(groups, -1, master.size(1)).chunk(2, dim=1)
                    for want, got in zip(halves, manager.weights[layer][kind].halves):
                        assert torch.equal(want.reshape_as(got[expert]).cpu(), got[expert].cpu())
        if primary and adapter.fp8:
            from weftmoe.fp8 import LocalFP8Weight, _quantize_fp8_weight_pair
            adapter.master_weights._drain()
            for layer in model:
                weights = adapter.fp8_weights[layer][1]
                for kind, index in ((0, 0), (1, layer.num_local_experts)):
                    p = adapter._parameters(layer)[index]
                    assert p.untyped_storage().nbytes() == 0
                    master = adapter.master_weights.masters[id(p)].cuda().view(p.shape)
                    row, col = _quantize_fp8_weight_pair(master)
                    actual_pair = ((weights.w1, weights.w1_t), (weights.w2, weights.w2_t))[kind]
                    for expected_q, actual_q in zip((row, col), actual_pair):
                        if actual_q is None:
                            assert torch.cuda.get_device_capability() == (10, 3) and expected_q is col
                            continue
                        if isinstance(actual_q, LocalFP8Weight):
                            actual_q = actual_q.canonical()
                        assert torch.equal(expected_q.data.view(torch.uint8), actual_q.data[0].view(torch.uint8))
                        assert torch.equal(expected_q.scales, actual_q.scales[0])
        if os.environ.get("TEST_AWEX_EXPORT") == "1":
            from awex_publish import check_publish
            assert staged_adamw and primary and not adapter.fp8
            check_publish(ddp, optimizer, adapter, step + 1)
        runtime = adapter.runtime
        session = adapter.session
        adapter.suspend()
        if primary and not adapter.fp8:
            assert not adapter._local_masters.weights
        if primary and adapter.fp8:
            assert all(t.untyped_storage().nbytes() == 0
                       for weights in adapter.master_weights.weights.values()
                       for w in weights for t in (w.data, w.scales))
        assert adapter.runtime is None and (runtime is None or runtime.native is None)
        assert adapter.session is session
        assert not adapter.packed and not adapter.fp8_weights
        if os.environ.get("TEST_WEIGHT_OFFLOAD") == "1":
            from types import SimpleNamespace
            from areal.engine.megatron_utils.weight_residency import MegatronWeightResidency
            assert ddp is not None
            residency = MegatronWeightResidency(SimpleNamespace(model=[ddp], optimizer=optimizer))
            resident = [p for p in model.parameters() if p.untyped_storage().nbytes()]
            saved = [p.detach().cpu().clone() for p in resident]
            identities = [p.untyped_storage()._cdata for p in model.parameters()]
            # Exercise the older MCore API with real DDP buffers, too. These
            # optional residency methods are not present in every MCore build.
            if os.environ.get("TEST_BUFFER_FALLBACK") == "1":
                for cls in {type(b) for b in (*ddp.buffers, *ddp.expert_parallel_buffers)}:
                    for name in ("offload_to_cpu", "reload_from_cpu"):
                        if name in cls.__dict__:
                            delattr(cls, name)
            residency.release_memory(tags=["weights"])
            if use_muon and not primary:
                assert len(residency._master_backed_weights) > 0
            assert all(p.untyped_storage().nbytes() == 0 for p in model.parameters())
            residency.resume_memory(tags=["weights"])
            residency.ensure_grad_buffers()
            assert identities == [p.untyped_storage()._cdata for p in model.parameters()]
            if primary:
                assert all(p.untyped_storage().nbytes() == 0
                           for layer in model for p in adapter._parameters(layer))
            if os.environ.get("TEST_BUFFER_FALLBACK") == "1":
                print(dist.get_rank(), "DDP_BUFFER_FALLBACK_PASS", flush=True)
            assert all(torch.equal(a, p.cpu()) for a, p in zip(saved, resident))
        print(
            dist.get_rank(),
            "MEGATRON_PARITY_AND_WORKSPACE_RELEASE_PASS",
            "step",
            step,
            "full_recompute",
            recompute,
            "reference",
            ("adapter_full_recompute" if recompute and (test_grad or use_muon or compiled_swiglu) else "adapter_no_recompute")
            if reference_adapter else "megatron",
            flush=True,
        )
    if primary and os.environ.get("TEST_FP32_MASTER_CHECKPOINT") == "1":
        import copy
        adapter.release_bf16_weights()
        manager = adapter._masters

        def compute_tensors(weights):
            return [t for w in weights for t in (w.halves if manager.die_local else w.tensors())]

        saved_weights = {layer: [t.cpu().clone() for t in compute_tensors(weights)]
                         for layer, weights in manager.weights.items()}
        adapter.restore_bf16_weights()
        for key, (_, _, _, parameter) in manager.bindings.items():
            assert torch.equal(parameter.cpu(), manager.masters[key].view(parameter.shape).bfloat16())
        checkpoint_owners = ([leaf.optimizer for leaf in manager.leaves]
                             if staged_adamw else [optimizer])
        checkpoint_state = [copy.deepcopy(owner.state_dict()) for owner in checkpoint_owners]
        for master in manager.masters.values():
            master.mul_(0.5)
        manager.refresh()
        adapter.restore_bf16_weights()
        for owner, state in zip(checkpoint_owners, checkpoint_state):
            owner.load_state_dict(state)
        if manager.die_local:
            adapter.weights_updated()
        else:
            manager.refresh()
        for layer, expected_tensors in saved_weights.items():
            for actual_tensor, expected_tensor in zip(compute_tensors(manager.weights[layer]), expected_tensors, strict=True):
                assert torch.equal(actual_tensor.view(torch.uint8).cpu(), expected_tensor.view(torch.uint8))
        assert all(p.untyped_storage().nbytes() == 0 for layer in model for p in adapter._parameters(layer))
        print(dist.get_rank(), "FP32_MASTER_CHECKPOINT_ROUNDTRIP_PASS", flush=True)
    if primary:
        close_expected = {id(p): adapter._masters.masters[id(p)].view(p.shape).bfloat16().cpu()
                          for layer in model for p in adapter._parameters(layer)}
    manager = adapter._masters
    adapter.close()
    if primary:
        for layer in model:
            for p in adapter._parameters(layer):
                assert torch.equal(p.cpu(), close_expected[id(p)])
        # A checkpoint remains readable after removing the adapter.
        torch.save(model.state_dict(), io.BytesIO())
        if staged_adamw:
            for p in model.parameters():
                p.main_grad.fill_(0.01)
            optimizer.step()
            manager._drain()
            for key, (_, _, _, p) in manager.bindings.items():
                torch.testing.assert_close(p.cpu(), manager.masters[key].view(p.shape).bfloat16(),
                                           rtol=0, atol=0)
            print(dist.get_rank(), "ADAMW_BF16_WRITEBACK_AFTER_CLOSE_PASS", flush=True)
    assert adapter.runtime is None and adapter.session is None and not adapter.packed
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
