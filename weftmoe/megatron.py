"""Megatron MoE adapter with optional shared expert fusion and DDP gradient accumulation."""

from __future__ import annotations

from collections import Counter
from types import MethodType
from dataclasses import replace
import os

import torch

from .runtime import TensorRuntime
from . import _shared_tp, gradient_add, shared_expert


def _te_swiglu(layer):
    module = layer.shared_experts
    if not module.config.use_te_activation_func or getattr(module, "activation_func", None) is None:
        return False
    from transformer_engine.pytorch.ops import SwiGLU

    op = module.activation_func
    return (type(op) is SwiGLU and not getattr(op, "cache_quantized_input", False)
            and getattr(op, "glu_interleave_size", None) is None)


def _fused_activation(layer):
    # Both MCore's compiled activation and TE keep SiLU in FP32 through
    # the multiply. Eager F.silu on a BF16 tensor rounds twice.
    cfg = layer.shared_experts.config
    return _te_swiglu(layer) if cfg.use_te_activation_func else cfg.bias_activation_fusion


def _shared_buffers(runtime, layer, x, weights, retain):
    fused = _fused_activation(layer)
    group = layer.tp_group if layer.config.tensor_model_parallel_size > 1 else None
    te = fused and layer.shared_experts.config.use_te_activation_func
    if not te and _shared_tp.row_parallel(runtime, group, fused):
        return shared_expert.SharedBuffers(runtime, x, weights, retain, fused_activation=True, sp_group=group)
    local = shared_expert.SharedBuffers(runtime, x, _shared_tp.gather(layer, weights), retain,
                                        fused_activation=fused)
    if te:
        local.kernel_mode = 5
    return local


def _shared_backward(ctx, saved, ds):
    group = ctx.shared_tp
    if not ctx.use_te_backward:
        dx, dw1, dw2 = shared_expert.backward(saved, ds, fused_activation=ctx.fused_activation)
        if group is not None:
            dw2 = _shared_tp.reduce(group, 1, dw2).to(dw2.dtype)
            dw1 = _shared_tp.reduce(group, 0, dw1).to(dw1.dtype)
        return dx, dw1, dw2
    # Use the same TE layouts as the model. In particular, an FP32 wgrad
    # accumulation must never go through a standalone BF16 parameter gradient.
    from transformer_engine.pytorch.cpp_extensions import general_gemm
    from ._shared_pointwise import activation_grad

    x, w1, w2, ab, mid = saved
    params = ctx.shared_accumulation
    active = gradient_add.executing_leaves(ctx, params, offset=ctx.routed_count)
    direct = (len(active) == 2 and not torch.is_grad_enabled()
              and not torch.cuda.is_current_stream_capturing() and gradient_add.eligible(params))
    if direct:
        try:
            local_width = mid.size(1) // (group.size() if group is not None else 1)
            gradient_add.destinations(tuple(p.main_grad for p in params), 1, x.size(1), local_width,
                                      x.device, False)
        except gradient_add.UnsupportedDestinations:
            direct = False

    def dgrad(w, dy):
        return general_gemm(w, dy, grad=True, layout="NN", out_dtype=x.dtype)[0]

    def wgrad(i, a, dy):
        out = params[i].main_grad if direct else None
        if group is not None:
            # One FP32 partial per SP slice. Reduce before rounding to main_grad.
            partial = torch.mm(dy.T, a, out_dtype=torch.float32)
            reduced = _shared_tp.reduce(group, i, partial)
            if direct:
                if ctx.first[i]:
                    out.copy_(reduced)
                else:
                    out.add_(reduced)
                return out
            return reduced.to(x.dtype)
        return general_gemm(a, dy, grad=True, layout="NT", out=out,
                            out_dtype=out.dtype if direct else x.dtype,
                            accumulate=direct and not ctx.first[i])[0]

    if not x.size(0) and group is not None:
        dw2 = wgrad(1, mid, ds)
        dw1 = wgrad(0, x, ab)
        for p in active:
            p.grad_added_to_main_grad = direct
        if direct:
            dw1, dw2 = gradient_add.dummy_gradients(params)
        return torch.zeros_like(x), dw1, dw2
    if not x.size(0):
        for p in active:
            p.grad_added_to_main_grad = False
        return shared_expert.backward(saved, ds)

    du = dgrad(w2, ds)
    dw2 = wgrad(1, mid, ds)
    if ctx.te_swiglu:
        import transformer_engine_torch as tex
        dab = tex.dswiglu(du.contiguous(), ab, None)
    else:
        dab = activation_grad(ab, du, fused_activation=True)
    dx = dgrad(w1, dab)
    dw1 = wgrad(0, x, dab)
    for p in active:
        p.grad_added_to_main_grad = direct
    if direct:
        dw1, dw2 = gradient_add.dummy_gradients(params)
    return dx, dw1, dw2


class _Routed(torch.autograd.Function):
    @staticmethod
    def forward(ctx, manager, layer, x, routes, gates, *parameters):
        runtime = manager.get_runtime(layer)
        ctx.manager = manager
        ctx.layer = layer
        ctx.weight_version = manager.weight_version
        ctx.routed_count = 2 * layer.num_local_experts
        ctx.shared = len(parameters) > ctx.routed_count
        local = None
        shards = ()
        if ctx.shared:
            ctx.fused_activation = _fused_activation(layer)
            ctx.te_swiglu = ctx.fused_activation and layer.shared_experts.config.use_te_activation_func
            linears = layer.shared_experts.linear_fc1, layer.shared_experts.linear_fc2
            ctx.use_te_backward = ctx.fused_activation and all(
                hasattr(op, "fuse_wgrad_accumulation") for op in linears)
            ctx.shared_accumulation = manager._shared_accumulation.get(layer, ())
            if ctx.shared_accumulation:
                if any(p is not op.weight for p, op in zip(ctx.shared_accumulation, linears, strict=True)):
                    raise RuntimeError("Shared expert parameters replaced after binding DDP")
                ctx.first = tuple(not linear.disable_parameter_transpose_cache and linear.is_first_microbatch
                                  for linear in linears)
            # Final input is a separate autograd edge to the same hidden state.
            originals = parameters[ctx.routed_count:-1]
            local = _shared_buffers(runtime, layer, x, originals, True)
            ctx.sp_group = local.sp_group
            ctx.shared_tp = None
            if ctx.sp_group is not None:
                # The tape already saves the original local parameters and full X.
                # Preserve the autograd version check on the routed input too.
                shards = (x,)
                ctx.use_te_backward = True
            elif layer.config.tensor_model_parallel_size > 1:
                ctx.shared_tp = layer.tp_group
                shards = originals
            parameters = parameters[:ctx.routed_count]
        # Autograd checks the original parameter versions before backward.
        ctx.save_for_backward(*parameters, *(local.saved(x) if ctx.shared else ()), *shards)
        ctx.runtime = runtime
        ctx.tape = manager.forward_experts(layer, x, routes, gates, parameters, shared=local)
        ctx.resident = None
        if runtime.die_affinity and manager._masters is None:
            entry = manager.resident_weights.get(layer)
            key = entry[0] if entry is not None else manager._resident_key(parameters)
            ctx.resident = (layer, key)
        return (ctx.tape.output, local.local_output()) if ctx.shared else ctx.tape.output

    @staticmethod
    def backward(ctx, dy, ds=None):
        # Only the shared canonical workspace needs this layer repacked.
        versioned = ctx.runtime.precision in ("fp8", "nvfp4") or ctx.manager._masters is not None or ctx.runtime.die_affinity
        if versioned and ctx.weight_version != ctx.manager.weight_version:
            ctx.tape = None
            path = "FP8 " if ctx.manager.fp8 else ""
            raise RuntimeError(f"Expert weights changed before {path}backward")
        current = None
        if ctx.resident is not None:
            layer, key = ctx.resident
            current = ctx.manager._parameters(layer)
            if key != ctx.manager._resident_key(current):
                ctx.tape = None
                raise RuntimeError("Expert weights changed before backward")
        parameters = ctx.saved_tensors[:ctx.routed_count]
        if ctx.runtime.precision == "bf16" and not ctx.runtime.die_affinity:
            ctx.manager.pack(parameters)
        weights = ctx.manager._grad_parameters.get(ctx.layer, ())
        executing = gradient_add.executing_leaves(ctx, weights) if weights else ()
        direct = False
        replica = getattr(ctx.tape, "replica", None)
        transfer = getattr(ctx.tape, "transfer", None)
        if transfer is not None:
            ctx.manager.eplb.begin_backward(transfer)
        if (replica is None and weights and len(executing) == len(weights)
                and ctx.manager.fuse_grad_add and gradient_add.supported(ctx.runtime)
                and not torch.is_grad_enabled() and not torch.cuda.is_current_stream_capturing()
                and gradient_add.eligible(weights)):
            # The original leaves own DDP metadata, even when saved-tensor hooks
            # reconstructed Python wrappers while unpacking the tape.
            if any(p is not q for p, q in zip(weights, current or ctx.manager._parameters(ctx.layer), strict=True)):
                raise RuntimeError("Expert parameters replaced after binding DDP")
            targets = tuple(p.main_grad for p in weights)
            try:
                dx, dg, _, _ = ctx.runtime.backward_async(ctx.tape, dy, main_grads=targets)
                direct = True
            except gradient_add.UnsupportedDestinations:
                # Only validation can raise this. Never retry after a device write.
                pass
        ctx.manager.path_counts["direct" if direct else "ordinary"] += 1
        if direct:
            if transfer is not None:
                ctx.manager.eplb.return_gradients(transfer, targets=targets)
            gradients = tuple(gradient_add.dummy_gradients(weights))
            for p in weights:
                p.grad_added_to_main_grad = True
        else:
            dx, dg, dw1, dw2 = ctx.runtime.backward_async(ctx.tape, dy)
            if transfer is not None:
                ctx.manager.eplb.return_gradients(transfer, dw1, dw2)
            if replica is not None:
                ctx.manager.eplb.backward(replica, dy, dx, dg, dw1, dw2)
            gradients = (*dw1.unbind(), *dw2.unbind())
            # A prior microbatch might have fused. Its marker must never
            # suppress this ordinary gradient in the DDP post-hook.
            for p in executing:
                p.grad_added_to_main_grad = False
        ctx.layer = None
        ctx.tape = None
        ctx.resident = None
        ctx.runtime = None
        ctx.manager = None
        extra = ()
        if ctx.shared:
            saved = ctx.saved_tensors[ctx.routed_count:ctx.routed_count + 5]
            if ctx.sp_group is not None:
                # dS is already gated. Local wgrad uses all SP rows with the
                # original local J, including TE's first-microbatch policy.
                ds = _shared_tp.gather_rows(ctx.sp_group, ds)[:len(saved[0])]
                saved = _shared_tp.unpack_saved(saved)
            dx_shared, ds1, ds2 = _shared_backward(ctx, saved, ds)
            if ctx.sp_group is not None:
                dx_shared = _shared_tp.scatter_rows(ctx.sp_group, dx_shared)
            # Let autograd reduce the routed, router, output gate and MLP
            # contributions in the same order as Megatron's separate branch.
            extra = (ds1, ds2, dx_shared)
        # Returning each parameter gradient invokes Megatron DDP's normal hooks.
        return (None, None, dx, None, dg, *gradients, *extra)


class MegatronAdapter:
    _local_masters = None

    def __init__(self, models, *, max_tokens, fp8=None, batch_invariant=True, fuse_shared=None, fuse_grad_add=None):
        from megatron.core.transformer.moe.moe_layer import MoELayer

        self.max_tokens = max_tokens
        self.fuse_shared = (os.environ.get("WEFTMOE_SHARED_EXPERT", "1") == "1"
                            if fuse_shared is None else fuse_shared)
        self.fuse_grad_add = (os.environ.get("WEFTMOE_GRAD_ADD", "1") == "1"
                              if fuse_grad_add is None else fuse_grad_add)
        self.eplb = self._suspended_eplb = self._pre_step_hook = None
        self.path_counts = Counter()
        self._grad_parameters = {}
        self._shared_accumulation = {}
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
        if self.fuse_shared:
            from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
        if self.fuse_grad_add or self.fuse_shared:
            uses = Counter(id(p) for model in self._models for _, p in model.named_parameters(remove_duplicate=False))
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
                if self.fuse_grad_add:
                    params = gradient_add.managed_parameters(model, layer, self._parameters(layer))
                    if params and all(uses[id(p)] == 1 for p in params):
                        self._grad_parameters[layer] = params
                if (self.fuse_shared and layer.use_shared_expert
                        and type(layer.shared_experts) is SharedExpertMLP and _fused_activation(layer)):
                    linears = layer.shared_experts.linear_fc1, layer.shared_experts.linear_fc2
                    if all(getattr(op, "fuse_wgrad_accumulation", False) for op in linears):
                        local = tuple(op.weight for op in linears)
                        managed = gradient_add.managed_parameters(model, layer, local)
                        if managed and all(uses[id(p)] == 1 for p in managed):
                            self._shared_accumulation[layer] = managed
                self.layers.append(layer)
                layer.forward = MethodType(self._make_forward(), layer)
        if not self.layers:
            raise ValueError("No Megatron MoE layers found")

    def enable_eplb(self, *, policy="exchange", **options):
        """Collectively enable BF16 or block-FP8 expert exchange. Attach R3 hooks separately."""
        from .eplb import ExpertBalancer
        if self.eplb is not None:
            raise RuntimeError("Training EPLB already enabled")
        if policy == "exchange":
            self.eplb = ExpertBalancer(self, **options)
        elif policy == "replica":
            from .replica import HotReplica
            self.eplb = HotReplica(self, **options)
        else:
            raise ValueError("Expected exchange or replica")
        self._suspended_eplb = None
        return self.eplb

    def _resume_eplb(self):
        if self._suspended_eplb is not None:
            options, mode, attention = self._suspended_eplb
            controller = self.enable_eplb(**options)
            if attention:
                controller.attach_attention()
            controller.set_mode(mode)

    def disable_eplb(self):
        self._suspended_eplb = None
        if self.eplb is not None:
            self.eplb.close()
            self.eplb = None

    def before_optimizer_step(self):
        """Call before external optimizers, loads and writes at a graph boundary."""
        if self.eplb is not None:
            if self.eplb.live or self.runtime.native.tapes:
                raise RuntimeError("Outstanding expert gradients at publication boundary")
            if self.eplb.pending:
                self.eplb.cancel()
                self.eplb.stream.synchronize()

    def prepare(self):
        """Validate and allocate the communication context before rollout starts."""
        runtime = self.get_runtime(self.layers[0])
        if not self.fp8 and runtime.die_affinity and self._masters is None and self._optimizer_hook is not None:
            self._publish_resident()
        if self._masters is None or not self._masters.offloaded:
            self._resume_eplb()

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
        self.before_optimizer_step()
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
        self.before_optimizer_step()
        if self._pre_step_hook is not None:
            self._pre_step_hook.remove()
        self._pre_step_hook = optimizer.register_step_pre_hook(lambda *_: self.before_optimizer_step())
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
            self._resume_eplb()
        elif not self.resident_weights:
            self.prepare()

    def restore_bf16_weights(self):
        """Materialize checkpoint BF16 weights on demand from FP32 masters."""
        self.before_optimizer_step()
        if self._masters is not None:
            self._masters.materialize()

    @staticmethod
    def _parameters(layer):
        return [getattr(linear, f"weight{i}")
                for linear in (layer.experts.linear_fc1, layer.experts.linear_fc2)
                for i in range(layer.num_local_experts)]

    def weights_updated(self):
        """Invalidate after optimizer/checkpoint writes, including .data copies."""
        self.before_optimizer_step()
        if self._local_masters is not None and self._local_masters.materialized:
            self._masters.refresh()
            self._resume_eplb()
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

    def _check_publication(self):
        if self._masters is not None and (self._masters.dirty or self._masters.offloaded):
            raise RuntimeError("Publish updated master weights before compute")
        if self.eplb is not None and self._masters is not None and self._masters.materialized:
            raise RuntimeError("Release materialized weights before expert exchange")

    def _check_master_order(self, layer, parameters):
        if self.eplb is None or self._masters is None:
            return
        bindings = self._masters.bindings
        count = layer.num_local_experts
        for j, p in enumerate(parameters):
            binding = bindings.get(id(p))
            if (binding is None or binding[0] is not layer or binding[3] is not p
                    or binding[1] != j // count or binding[2] != j % count):
                raise RuntimeError("Expert order or parameter changed after binding master weights")

    def _compute_weights(self, layer, parameters):
        runtime = self.get_runtime(layer)
        if self._local_masters is not None:
            self._check_master_order(layer, parameters)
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
        return weights

    def _prepared_fp8(self, layer, parameters):
        from .fp8 import prepare_fp8_weights

        runtime = self.get_runtime(layer)
        self._check_master_order(layer, parameters)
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
        return entry[1]

    def forward_experts(self, layer, x, routes, gates, parameters, *, retain=True, shared=None):
        self._check_publication()
        runtime = self.get_runtime(layer)
        ticket = replica = None
        original = routes
        placement = None
        if self.eplb is not None and self.eplb.mode != "off":
            if getattr(self.eplb, "replica", False):
                replica, routes = self.eplb.split(layer, routes, parameters, retain)
                self.path_counts["replica_" + (replica.source if replica.hot >= 0 else "fallback")] += 1
                weights = self._compute_weights(layer, parameters)
            else:
                ticket, weights = self.eplb.consume(layer, routes, retain, parameters)
                placement = ticket.placement
                self.path_counts["exchange_" + ticket.source] += 1
        elif self.fp8:
            weights = self._prepared_fp8(layer, parameters)
        else:
            weights = self._compute_weights(layer, parameters)
        if self.fp8:
            tape = runtime.forward_fp8(x, routes, gates, weights, synchronize=False, shared=shared,
                                       retain_backward_state=retain, _placement=placement,
                                       weight_grad_dtype=torch.bfloat16)
        else:
            tape = runtime.forward_async(x, routes, gates, *weights, retain_backward_state=retain,
                                         shared=shared, _placement=placement)
        if replica is not None:
            tape.output = self.eplb.merge(replica, tape.output, x, original, gates)
            tape.replica = replica
        if ticket is not None:
            tape.transfer = ticket
            if not retain:
                self.eplb.recycle(ticket)
        if shared is not None and shared.kernel_mode == 4:
            self.path_counts["shared_sp_rows"] += 1
        self.path_counts[runtime.precision] += 1
        return tape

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

    def _shared_weights(self, layer, hidden_states):
        # Preserve Megatron's own path for selective recomputation, TE
        # low-precision state, non-SP TP and custom MLP implementations.
        if (not self.fuse_shared or not layer.use_shared_expert or layer.shared_experts_recompute
                or layer.config.fp8 or layer.config.fp4):
            return ()
        from megatron.core.transformer.moe.shared_experts import SharedExpertMLP
        module = layer.shared_experts
        if type(module) is not SharedExpertMLP:
            return ()
        if module.config.use_te_activation_func and not _te_swiglu(layer):
            return ()
        if (_fused_activation(layer) and layer not in self._shared_accumulation
                and any(getattr(op, "fuse_wgrad_accumulation", False)
                        for op in (module.linear_fc1, module.linear_fc2))):
            return ()
        weights = (module.linear_fc1.weight, module.linear_fc2.weight)
        x = hidden_states.reshape(-1, hidden_states.shape[-1])
        runtime = self.get_runtime(layer)
        tp = layer.config.tensor_model_parallel_size
        if tp > 1:
            h, i = runtime.hidden, runtime.intermediate
            if not (layer.config.sequence_parallel and layer.tp_group.size() == tp
                    and shared_expert.training_backend(runtime, x) and x.dtype == torch.bfloat16
                    and h % 256 == 0 and i % 256 == 0 and i % tp == 0
                    and weights[0].shape == (2 * (i // tp), h) and weights[1].shape == (h, i // tp)
                    and all(w.device == x.device and w.dtype == x.dtype for w in weights)):
                return ()
            return weights
        return weights if shared_expert.canonical(runtime, x, weights) else ()

    def _make_forward(self):
        manager = self

        def forward(layer, hidden_states, intermediate_tensors=None, padding_mask=None):
            if intermediate_tensors is not None:
                raise ValueError(
                    "WeftMoE replaces the whole routed path; partial MoE execution is unsupported"
                )
            if padding_mask is not None:
                padding_mask = padding_mask.transpose(0, 1).bool()
            local = manager._shared_weights(layer, hidden_states)
            if layer.use_shared_expert:
                manager.path_counts["shared_kernel" if local else "shared_serial"] += 1
                if local and layer.config.tensor_model_parallel_size > 1:
                    manager.path_counts["shared_tp_gather"] += 1
            shared = score = None
            local_inputs = ()
            if local:
                # Create this view before the gate and router. Their backward
                # edges must precede dX_shared at the common BF16 accumulator.
                x_shared = hidden_states.reshape(-1, hidden_states.size(-1))
                local_inputs = (*local, x_shared)
                gate_weight = layer.shared_experts.gate_weight
                if gate_weight is not None:
                    score = torch.nn.functional.linear(hidden_states, gate_weight).sigmoid().reshape(-1, 1)
            else:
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
                output = _Routed.apply(manager, layer, *inputs, *parameters, *local_inputs)
                if local:
                    output, shared = output
            else:
                buffers = (_shared_buffers(manager.get_runtime(layer), layer, inputs[0], local, False)
                           if local else None)
                output = manager.forward_experts(layer, *inputs, parameters,
                                                 retain=False, shared=buffers).output
                if local:
                    shared = buffers.local_output()
            if local:
                if score is None or not len(output):
                    output = output + (shared if score is None else shared * score)
                else:
                    from ._shared_pointwise import MegatronGatedMerge
                    output = MegatronGatedMerge.apply(output, shared, score)
                if layer in manager._shared_accumulation:
                    layer.shared_experts.linear_fc1.is_first_microbatch = False
                    layer.shared_experts.linear_fc2.is_first_microbatch = False
                return output.view_as(hidden_states), None
            output = output.view_as(hidden_states)
            if shared is not None:
                output = output + shared
            return output, None

        return forward

    def suspend(self):
        """Release idle training workspaces while rollout owns the GPUs."""
        if self.eplb is not None:
            saved = (self.eplb.options, self.eplb.mode, bool(self.eplb.hooks))
            self.disable_eplb()
            self._suspended_eplb = saved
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

    def close_for_destroy(self):
        """Terminal teardown only. The enclosing engine must discard its model.

        Avoid rebuilding the full BF16 export view alongside the existing
        gradient buffers and CUDA pool allocations. A normal close still
        restores the parameters for a caller retaining its model.
        """
        self._close(restore=False)

    def close(self):
        """Close and return ordinary BF16 parameters to the owner."""
        self._close(restore=True)

    def _close(self, *, restore):
        self.disable_eplb()
        if self._masters is not None and restore:
            self._masters.materialize()
        else:
            if self._masters is not None:
                self._masters._drain()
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
        if self._pre_step_hook is not None:
            self._pre_step_hook.remove()
            self._pre_step_hook = None
        torch.cuda.empty_cache()
