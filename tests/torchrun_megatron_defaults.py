"""SM103 BF16 training regression. Run with torchrun --standalone --nproc-per-node=8."""
from contextlib import nullcontext
from functools import partial
import os

import torch
import torch.distributed as dist
import torch.nn.functional as F
from megatron.core import parallel_state
from megatron.core.distributed import DistributedDataParallel, DistributedDataParallelConfig
from megatron.core.models.gpt.gpt_layer_specs import get_gpt_layer_with_transformer_engine_spec
from megatron.core.tensor_parallel import checkpoint, model_parallel_cuda_manual_seed
from megatron.core.transformer.moe.moe_utils import get_default_pg_collection
from megatron.core.transformer.spec_utils import build_module
from megatron.core.transformer.transformer_config import TransformerConfig

from weftmoe.megatron import MegatronAdapter


class Stack(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = TransformerConfig(
            num_layers=2, hidden_size=2048, num_attention_heads=8, ffn_hidden_size=512,
            moe_ffn_hidden_size=512, moe_shared_expert_intermediate_size=512,
            moe_shared_expert_gate=True, num_moe_experts=256, moe_router_topk=8,
            expert_model_parallel_size=8, expert_tensor_parallel_size=1,
            bf16=True, params_dtype=torch.bfloat16, moe_router_dtype="fp32",
            add_bias_linear=False, gated_linear_unit=True, activation_func=F.silu,
            moe_grouped_gemm=True, moe_token_dispatcher_type="allgather",
            use_te_activation_func=False, bias_activation_fusion=True, gradient_accumulation_fusion=True,
            recompute_granularity="full", recompute_method="uniform", recompute_num_layers=2,
        )
        spec = get_gpt_layer_with_transformer_engine_spec(
            num_experts=256, moe_grouped_gemm=True, use_te_activation_func=False
        ).submodules.mlp
        build = spec if callable(spec) else partial(build_module, spec)
        self.layers = torch.nn.ModuleList()
        for i in range(2):
            layer = build(config=self.config, pg_collection=get_default_pg_collection()).cuda().bfloat16()
            layer.set_layer_number(i + 1)
            self.layers.append(layer)

    def forward(self, x):
        for layer in self.layers:
            x = x + layer(x)[0]
        return x


def run():
    assert dist.get_world_size() == 8 and torch.cuda.get_device_capability() == (10, 3)
    for key in ("WEFTMOE_SHARED_EXPERT", "WEFTMOE_GRAD_ADD", "WEFTMOE_FP8", "WEFTMOE_NVFP4"):
        assert key not in os.environ, f"Unset {key} to test the defaults"
    parallel_state.initialize_model_parallel(expert_model_parallel_size=8, expert_tensor_parallel_size=1)
    torch.manual_seed(123)
    model_parallel_cuda_manual_seed(123)
    model = Stack()
    ddp = DistributedDataParallel(
        model.config, DistributedDataParallelConfig(grad_reduce_in_fp32=True, overlap_grad_reduce=False,
                                                    use_distributed_optimizer=False), model
    )
    ddp.broadcast_params()
    params = list(model.parameters())
    initial = [p.detach().clone() for p in params]
    groups = {key: [] for key in ("routed", "shared", "router")}
    for name, p in model.named_parameters():
        group = "routed" if not getattr(p, "allreduce", True) else "shared" if "shared_experts" in name else "router"
        groups[group].append(p)
        assert p.main_grad.dtype == torch.float32
    assert all(groups.values())
    gen = torch.Generator(device="cuda").manual_seed(618 + dist.get_rank())

    def batch():
        return torch.randn(128, 1, 2048, device="cuda", dtype=torch.bfloat16, generator=gen) * .03

    batches = [(batch(), batch()) for _ in range(2)]
    reference = {}

    def compare(name, value):
        assert torch.isfinite(value).all(), name
        if name not in reference:
            reference[name] = value.detach().clone()
        else:
            torch.testing.assert_close(value, reference[name], rtol=0, atol=0, msg=lambda msg: f"{name}: {msg}")

    def gradients():
        return {key: torch.cat([p.main_grad.flatten() for p in ps]) for key, ps in groups.items()}

    for label, shared, direct in (("off", False, False), ("repeat", False, False),
                                  ("shared", True, False), ("grad", False, True), ("default", True, True)):
        with torch.no_grad():
            for p, start in zip(params, initial, strict=True):
                p.copy_(start)
        options = {} if label == "default" else dict(fuse_shared=shared, fuse_grad_add=direct)
        adapter = MegatronAdapter([ddp], max_tokens=128, **options)
        assert (adapter.fuse_shared, adapter.fuse_grad_add, adapter.eplb) == (shared, direct, None)
        adapter.prepare()
        masters = [p.detach().float() for p in params]
        optimizer = torch.optim.AdamW(masters, lr=1e-4, weight_decay=0., fused=True)
        for step, (data, target) in enumerate(batches):
            ddp.zero_grad_buffer()
            adapter.path_counts.clear()
            # Repeat the same microbatch so that missing or duplicate DDP adds
            # have an independent oracle before any data-parallel reduction.
            first = {}
            for mb in range(2):
                x = data.detach().requires_grad_()
                with ddp.no_sync() if mb == 0 else nullcontext():
                    y = checkpoint(ddp, False, x)
                    loss = (y.float() * target).sum()
                    loss.backward()
                compare((step, mb, "loss"), loss)
                compare((step, mb, "dx"), x.grad)
                local = gradients()
                for key, g in local.items():
                    compare((step, mb, key), g)
                    if mb:
                        torch.testing.assert_close(g, first[key] * 2, rtol=1e-4, atol=1e-6)
                if not mb:
                    first = local
            assert all(p.grad is None for p in params)
            assert all(p.grad_added_to_main_grad == direct for p in groups["routed"])
            assert adapter.path_counts["shared_kernel" if shared else "shared_serial"] == 8
            assert adapter.path_counts["direct" if direct else "ordinary"] == 4
            ddp.finish_grad_sync()
            # DP=8 averages shared/router gradients. Expert DP=1 retains the
            # local routed contribution, scaled by the same global DP size.
            total = torch.zeros((), device="cuda", dtype=torch.float64)
            for key, g in gradients().items():
                expected = local[key].div(8)
                if key != "routed":
                    dist.all_reduce(expected)
                torch.testing.assert_close(g, expected, rtol=1e-4, atol=1e-6)
                compare((step, "sync", key), g)
                norm = torch.linalg.vector_norm(g, dtype=torch.float64)
                assert norm > 0
                if key == "routed" or dist.get_rank() == 0:
                    total += norm.square()
            dist.all_reduce(total)
            compare((step, "norm"), total.sqrt())
            adapter.before_optimizer_step()
            for master, p in zip(masters, params, strict=True):
                master.grad = p.main_grad
            optimizer.step()
            with torch.no_grad():
                for master, p in zip(masters, params, strict=True):
                    p.copy_(master)
            adapter.weights_updated()
            assert any(not torch.equal(p, start) for p, start in zip(params, initial, strict=True))
            compare((step, "weights"), torch.cat([m.flatten() for m in masters]))
            dist.barrier()
            if not dist.get_rank():
                print(label, step, "rank0 loss", loss.item(), "global grad norm", total.sqrt().item(),
                      dict(adapter.path_counts), flush=True)
        adapter.close()
    if not dist.get_rank():
        print("MEGATRON_DEFAULTS_PASS", flush=True)


if __name__ == "__main__":
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        run()
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
