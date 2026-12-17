"""Megatron routed-MoE adapter; router, shared experts and DDP remain Megatron-owned."""

from __future__ import annotations

from types import MethodType
from dataclasses import replace
import os

import torch

from .runtime import TensorRuntime


class _Routed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, manager, layer, x, routes, gates, *parameters):
        runtime = manager.get_runtime(layer)
        ctx.manager = manager
        ctx.weight_version = manager.weight_version
        # Autograd checks the original parameter versions before backward.
        ctx.save_for_backward(*parameters)
        ctx.runtime = runtime
        ctx.tape = manager.forward_experts(layer, x, routes, gates, parameters)
        ctx.resident = None
        if runtime.die_affinity and manager._masters is None:
            entry = manager.resident_weights.get(layer)
            key = entry[0] if entry is not None else manager._resident_key(parameters)
            ctx.resident = (layer, key)
        return ctx.tape.output

    @staticmethod
    def backward(ctx, dy):
        # Only the shared canonical workspace needs this layer repacked.
        versioned = ctx.runtime.precision in ("fp8", "nvfp4") or ctx.manager._masters is not None or ctx.runtime.die_affinity
        if versioned and ctx.weight_version != ctx.manager.weight_version:
            ctx.tape = None
            path = "FP8 " if ctx.manager.fp8 else ""
            raise RuntimeError(f"Expert weights changed before {path}backward")
        if ctx.resident is not None:
            layer, key = ctx.resident
            if key != ctx.manager._resident_key(ctx.manager._parameters(layer)):
                ctx.tape = None
                raise RuntimeError("Expert weights changed before backward")
        parameters = ctx.saved_tensors
        if ctx.runtime.precision == "bf16" and not ctx.runtime.die_affinity:
            ctx.manager.pack(parameters)
        dx, dg, dw1, dw2 = ctx.runtime.backward_async(ctx.tape, dy)
        ctx.tape = None
        ctx.resident = None
        ctx.runtime = None
        ctx.manager = None
        # Returning each parameter gradient invokes Megatron DDP's normal hooks.
        return (None, None, dx, None, dg, *dw1.unbind(), *dw2.unbind())


class MegatronAdapter:
    _local_masters = None

    def __init__(self, models, *, max_tokens, fp8=None, batch_invariant=True):
        from megatron.core.transformer.moe.moe_layer import MoELayer

        self.max_tokens = max_tokens
        self.batch_invariant = batch_invariant
        self.fp8 = os.environ.get("WEFTMOE_FP8", "0") == "1" if fp8 is None else fp8
        self.fp8_weights = {}
        self.nvfp4_weights = {}
        self.resident_weights = {}
        self.master_weights = None
        self._optimizer_hook = None
        self._models = tuple(models)
        self.weight_version = 0
        self.runtime = None
        # Keep the NCCL session across residency switches; rebuild the larger
        # compute/communication workspaces when training next needs them.
        self.session = None
        self.packed = {}
        self.layers = []
        for model in self._models:
            if getattr(
                getattr(model, "ddp_config", None), "overlap_param_gather", False
            ):
                raise ValueError("WeftMoE requires overlap_param_gather=False")
            for layer in model.modules():
                if not isinstance(layer, MoELayer):
                    continue
                config = layer.config
                if (
                    config.moe_latent_size
                    or config.moe_shared_expert_overlap
                    or config.add_bias_linear
                    or config.expert_tensor_parallel_size != 1
                    or layer.moe_layer_recompute
                    or not config.gated_linear_unit
                    or config.activation_func is not torch.nn.functional.silu
                    or config.moe_apply_probs_on_input
                    or config.activation_func_clamp_value is not None
                    or config.glu_linear_offset != 0
                ):
                    raise ValueError(
                        "WeftMoE requires ETP1, bias-free SwiGLU, separate shared experts, "
                        "and no partial MoE checkpoint (full-layer checkpoint is supported)"
                    )
                self.layers.append(layer)
                layer.forward = MethodType(self._make_forward(), layer)
        if not self.layers:
            raise ValueError("No Megatron MoE layers found")

    def prepare(self):
        """Validate and allocate the communication context before rollout starts."""
        runtime = self.get_runtime(self.layers[0])
        if not self.fp8 and runtime.die_affinity and self._masters is None and self._optimizer_hook is not None:
            self._publish_resident()

    @staticmethod
    def _resident_key(parameters):
        return tuple((id(p), p.data_ptr(), p._version) for p in parameters)

    def _publish_resident(self):
        for layer in self.layers:
            parameters = self._parameters(layer)
            self._publish_layer(layer, parameters, self._resident_key(parameters))
        self.packed.clear()

    @torch.no_grad()
    def _publish_layer(self, layer, parameters, key=None):
        from .blackwell_locality import LocalRows

        count = layer.num_local_experts
        if self.runtime.precision == "nvfp4":
            weights = self.runtime.prepare_training_weights(*self.pack(parameters))
        else:
            entry = self.resident_weights.get(layer) if key is not None else None
            weights = entry[1] if entry is not None else tuple(
                LocalRows.allocate((count, *p.shape), p.dtype, p.device.index)
                for p in (parameters[0], parameters[count])
            )
            for index, parameter in enumerate(parameters):
                kind, expert = divmod(index, count)
                weights[kind].write(parameter, gate=kind == 0, expert=expert)
        if key is not None:
            self.resident_weights[layer] = (key, weights)
        return weights

    @property
    def _masters(self):
        # master_weights is also the external FP8 AWEX serializer. BF16 uses
        # standard parameter export via restore_bf16_weights().
        return self._local_masters or self.master_weights

    def bind_fp32_masters(self, optimizer):
        from ._master_weights import MasterWeights
        # Runtime construction is collective. A local probe must never decide
        # whether this rank enters it, even if prepare() was skipped.
        runtime = self.get_runtime(self.layers[0])
        if self.fp8:
            self.master_weights = MasterWeights(self, optimizer, fp8_die_local=runtime.die_affinity)
        elif runtime.die_local_bf16:
            self.resident_weights.clear()
            self._local_masters = MasterWeights(self, optimizer, die_local=True)

    def bind_optimizer(self, optimizer):
        """Enable non-master cache reuse for a torch.optim.AdamW instance.

        Megatron optimizer wrappers are not unwrapped; use the unbound path
        or bind_fp32_masters() for the supported AReaL GPU-staged AdamW/Muon path.
        Direct parameter writes outside optimizer.step still require
        weights_updated(), including checkpoint loads.
        """
        register = getattr(optimizer, "register_step_post_hook", None)
        if not isinstance(optimizer, torch.optim.AdamW) or not callable(register):
            raise TypeError(
                "bind_optimizer requires torch.optim.AdamW with register_step_post_hook; "
                "MegatronOptimizer/ChainedOptimizer wrappers are not supported. "
                "Leave the adapter unbound for per-forward quantization, or use "
                "bind_fp32_masters() for AReaL GPU-staged AdamW/Muon.")
        hook = register(
            lambda *_: self.weights_updated())
        if self._optimizer_hook is not None:
            self._optimizer_hook.remove()
        self._optimizer_hook = hook
        self.weights_updated()

    def pack(self, parameters):
        count = len(parameters) // 2
        key = (count, parameters[0].shape, parameters[count].shape)
        packed = self.packed.get(key)
        if packed is None:
            packed = (
                parameters[0].new_empty((count, *parameters[0].shape)),
                parameters[count].new_empty((count, *parameters[count].shape)),
            )
            self.packed[key] = packed
        torch.stack(parameters[:count], out=packed[0])
        torch.stack(parameters[count:], out=packed[1])
        return packed

    def release_bf16_weights(self):
        """Restore compute weights backed by FP32 masters and release export buffers."""
        if self._masters is not None:
            self._masters.discard_materialized()
            self._masters.resume()
        elif not self.resident_weights:
            self.prepare()

    def restore_bf16_weights(self):
        """Materialize checkpoint BF16 weights on demand from FP32 masters."""
        if self._masters is not None:
            self._masters.materialize()

    @staticmethod
    def _parameters(layer):
        return [getattr(linear, f"weight{i}")
                for linear in (layer.experts.linear_fc1, layer.experts.linear_fc2)
                for i in range(layer.num_local_experts)]

    def weights_updated(self):
        """Invalidate after optimizer/checkpoint writes, including .data copies."""
        if self._local_masters is not None and self._local_masters.materialized:
            self._masters.refresh()
            return
        if self._masters is None or not self._masters.dirty:
            self.weight_version += 1
        if self._masters is not None:
            self._masters.publish()
        else:
            self.fp8_weights.clear()
            self.nvfp4_weights.clear()
            if (not self.fp8 and self._optimizer_hook is not None and self.runtime is not None
                    and self.runtime.die_affinity):
                self._publish_resident()

    def forward_experts(self, layer, x, routes, gates, parameters, *, retain=True):
        if self._masters is not None and self._masters.dirty:
            raise RuntimeError("Publish updated master weights before compute")
        runtime = self.get_runtime(layer)
        if not self.fp8:
            if self._local_masters is not None:
                weights = self._local_masters.weights[layer]
            elif runtime.die_affinity and self._optimizer_hook is None:
                # DistributedOptimizer can replace bucket contents without bumping
                # Parameter versions. Each tape must own the weights its FWD read.
                weights = self._publish_layer(layer, parameters)
            elif runtime.die_affinity:
                if layer not in self.resident_weights:
                    raise RuntimeError("Prepare Megatron expert weights before compute")
                key, weights = self.resident_weights[layer]
                current = self._resident_key(parameters)
                if current != key:
                    weights = self._publish_layer(layer, parameters, current)
                    self.packed.clear()
            elif runtime.precision == "nvfp4" and self._optimizer_hook is not None:
                versions = tuple(p._version for p in parameters)
                entry = self.nvfp4_weights.get(layer)
                if entry is None or entry[0] != versions:
                    entry = (versions, runtime.prepare_training_weights(*self.pack(parameters)))
                    self.nvfp4_weights[layer] = entry
                weights = entry[1]
            else:
                weights = self.pack(parameters)
            return runtime.forward_async(x, routes, gates, *weights,
                                         retain_backward_state=retain)
        from .fp8 import prepare_fp8_weights

        versions = tuple(p._version for p in parameters)
        cacheable = self._masters is not None or self._optimizer_hook is not None
        entry = self.fp8_weights.get(layer) if cacheable else None
        if entry is None or entry[0] != versions:
            if self._masters is not None:
                raise RuntimeError("FP32-master FP8 weights are not ready for compute")
            weights = prepare_fp8_weights(*self.pack(parameters), training=True,
                                          version=self.weight_version, die_local=runtime.die_affinity)
            if cacheable:
                weights = replace(weights, _cache_key=id(layer))
            entry = (versions, weights)
            if cacheable:
                self.fp8_weights[layer] = entry
        return runtime.forward_fp8(x, routes, gates, entry[1], synchronize=False,
                                   retain_backward_state=retain,
                                   weight_grad_dtype=torch.bfloat16)

    def get_runtime(self, layer):
        if self.runtime is None:
            cfg = layer.config
            from .nvfp4 import framework_scales
            nvfp4 = os.environ.get("WEFTMOE_NVFP4") == "1"
            self.runtime = TensorRuntime(
                precision="nvfp4" if nvfp4 else None,
                nvfp4_scales=framework_scales() if nvfp4 else None,
                group=layer.ep_group,
                experts=cfg.num_moe_experts,
                top_k=cfg.moe_router_topk,
                hidden=cfg.hidden_size,
                intermediate=cfg.moe_ffn_hidden_size,
                max_tokens=self.max_tokens,
                decode_max_tokens=0,
                max_rows=self.max_tokens * cfg.moe_router_topk * 2
                + layer.num_local_experts * 128,
                training=True,
                max_saved=len(self.layers) + 8,
                session=self.session,
                fp8_workspace=self.fp8,
                batch_invariant=self.batch_invariant,
            )
            self.session = self.runtime.native.session()
        return self.runtime

    def _make_forward(self):
        manager = self

        def forward(layer, hidden_states, intermediate_tensors=None, padding_mask=None):
            if intermediate_tensors is not None:
                raise ValueError(
                    "WeftMoE replaces the whole routed path; partial MoE execution is unsupported"
                )
            if padding_mask is not None:
                padding_mask = padding_mask.transpose(0, 1).bool()
            shared = layer.shared_experts_compute(hidden_states)
            probabilities, _ = layer.route(hidden_states, padding_mask)
            gates, routes = probabilities.topk(layer.config.moe_router_topk, dim=-1)
            parameters = manager._parameters(layer)
            inputs = (
                hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous(),
                routes.int().contiguous(),
                gates.float().contiguous(),
            )
            # Megatron's full checkpoint runs the first pass under no_grad;
            # only its grad-enabled replay needs a tape. Check outside
            # autograd.Function.forward, which always runs with grad disabled.
            if torch.is_grad_enabled():
                output = _Routed.apply(manager, layer, *inputs, *parameters)
            else:
                output = manager.forward_experts(layer, *inputs, parameters,
                                                 retain=False).output
            output = output.view_as(hidden_states)
            if shared is not None:
                output = output + shared
            return output, None

        return forward

    def suspend(self):
        """Release idle training workspaces while rollout owns the GPUs."""
        release_local = (self.runtime is not None and self.runtime.die_affinity
                         and self._masters is None)
        if self.runtime is not None:
            torch.cuda.synchronize()
            self.runtime.drain()
            if self.runtime.native.usage()["notify_slots_in_use"]:
                raise RuntimeError(
                    "Cannot offload WeftMoE while autograd still owns saved X/AB"
                )
            self.runtime.close()
            self.runtime = None
        if self._masters is not None:
            self._masters.discard_materialized()
            self._masters.offload()
        else:
            self.weights_updated()
        if release_local:
            from .blackwell_locality import release_pools
            device = self._parameters(self.layers[0])[0].device
            self.resident_weights.clear()
            release_pools(device)
        self.packed.clear()

    def close(self):
        """Release buffers and the session when the training engine is destroyed."""
        if self._masters is not None:
            self._masters.materialize()
        else:
            self.suspend()
        if self.runtime is not None:
            self.runtime.close()
            self.runtime = None
        self.packed.clear()
        self.fp8_weights.clear()
        self.nvfp4_weights.clear()
        self.session = None
        if self._masters is not None:
            self._masters.detach()
            self._local_masters = self.master_weights = None
        if self._optimizer_hook is not None:
            self._optimizer_hook.remove()
            self._optimizer_hook = None
        torch.cuda.empty_cache()
