"""SGLang expert adapter with warmed CUDA child graphs and no X/AB retention."""

from __future__ import annotations

import os
import functools
import logging
import time
from contextlib import contextmanager, nullcontext
from dataclasses import replace

import torch
import torch.distributed as dist
import triton

from . import _sglang_bf16
from ._sglang_api import worker_api
from ._sglang_bf16 import canonical_weights as canonical_weights
from ._sglang_kernels import sanitize_routes, scatter_output, stage_inputs
from .runtime import TensorRuntime

_runtime = None
_decode_runtime = None
_recapture = False
_recapture_prefill = False
_stream = None
_dp_layout_patched = False
# True once patch_dp_attention_layout() converted the layout so the MoE block
# sees DP-sharded rows. With the stock layout the layer communicator gathers
# every rank's rows, so the transport must shard them itself.
_rows_are_dp_sharded = False
_eager_pending = None
_decode_batch = None
_phase_batch = None
_capture_rows = None
_graph_inputs = {}
_fp8_weights = {}
_fp8_devices = {}
_fp8_wire = {}
_fp8_offloaded = False
_fp8_needs_update = False
_fp8_initial_pool = None


@contextmanager
def _batch_phase(decode, batch=None, *, capture_rows=None):
    global _decode_batch, _phase_batch, _capture_rows
    previous = _decode_batch, _phase_batch, _capture_rows
    _decode_batch, _phase_batch, _capture_rows = decode, batch, capture_rows
    try:
        yield
    finally:
        _decode_batch, _phase_batch, _capture_rows = previous


def _is_decode_batch(batch):
    mode = batch.global_forward_mode or batch.forward_mode
    return not batch.is_extend_in_batch and (mode.is_decode() or mode.is_idle())


def _collective_decode_rows(local_rows, dp_sharded):
    """Return the same per-rank row bound on every EP peer, or zero.

    Read eager CPU counts at the layer, after ModelRunner has applied MLP
    padding. A captured graph owns its padded shape even on a smaller replay.
    """
    if _capture_rows is not None:
        return _capture_rows if dp_sharded or not _capture_rows else local_rows
    batch = _phase_batch
    if batch is None:
        return local_rows if _decode_batch and not dp_sharded else 0
    mode = batch.global_forward_mode or batch.forward_mode
    verify = getattr(mode, "is_target_verify", lambda: False)()
    if not (_decode_batch or verify):
        return 0
    if not dp_sharded:
        return local_rows
    # TARGET_VERIFY is also classified as EXTEND. With an ambiguous global
    # phase, all peers (including idle peers) must choose streaming.
    if batch.is_extend_in_batch and batch.global_forward_mode is None:
        return 0
    counts = batch.global_num_tokens_cpu
    return max(1, max(counts)) if counts else 0


def _capture_bound(runner, size, dp):
    # Without MLP gather, DP peers may replay different local buckets.
    # Use a common bound for that entire graph family in this case.
    if dp and not runner.require_mlp_tp_gather:
        return runner.max_num_token
    return size * runner.captured_req_width


def _use_fp8():
    return os.environ.get("WEFTMOE_FP8", "0") == "1"


def _prepare_fp8_layer(layer):
    from .fp8 import prepare_fp8_weights
    global _fp8_initial_pool

    if _fp8_needs_update:
        raise RuntimeError("Complete the FP8 weight update before inference")

    if layer.layer_id not in _fp8_weights:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm FP8 expert weights before graph capture")
        # End the temporary allocation pool after the loader's outer TMS
        # region has exited. PyTorch cannot destroy nested pools inside another
        # active use_mem_pool scope. Live BF16 allocations remain valid until
        # their tensors are released below; freed blocks can now be reclaimed.
        _fp8_initial_pool = None
        parameters = (layer.w13_weight, layer.w2_weight)
        # SGLang FusedMoE owns its two complete allocations. Fail before
        # releasing an unexpectedly shared flat buffer belonging to other layers.
        if any(p.storage_offset() != 0 or p.numel() * p.element_size()
               != p.untyped_storage().nbytes() for p in parameters):
            raise ValueError("FP8 SGLang residency requires whole expert weight allocations")
        # AWEX can request the parameter map before the first model forward.
        die_local = False
        if torch.cuda.get_device_capability(layer.w13_weight.device) == (10, 3):
            die_local = _prefill_runtime(layer, layer.top_k).die_affinity
        packed = prepare_fp8_weights(*parameters, training=False, die_local=die_local)
        _fp8_weights[layer.layer_id] = replace(packed, _cache_key=id(layer))
        _fp8_devices[layer.layer_id] = layer.w13_weight.device
        torch.cuda.synchronize(layer.w13_weight.device)
        for p in parameters:
            p.untyped_storage().resize_(0)
        torch.cuda.empty_cache()
    return _fp8_weights[layer.layer_id]


@torch.no_grad()
def resume_fp8_weights(*, for_update=False):
    from .fp8 import LocalFP8Weight, _seal_weights
    from .blackwell_locality import empty
    global _fp8_offloaded
    if _fp8_needs_update and not for_update:
        raise RuntimeError("Complete the FP8 weight update before inference")
    if not _fp8_offloaded:
        return
    for key, weights in _fp8_weights.items():
        for weight in (weights.w1, weights.w2):
            for index, tensor in enumerate(weight.tensors()):
                device = _fp8_devices[key]
                if isinstance(weight, LocalFP8Weight) and index < 2:
                    buf = empty(tensor.shape, tensor.dtype, device, index)
                else:
                    buf = torch.empty_like(tensor, device=device)
                if not _fp8_needs_update:
                    buf.copy_(tensor)
                tensor.data = buf
        if not _fp8_needs_update:
            _fp8_weights[key] = _seal_weights(
                (weights.w1, weights.w2, None, None), weights.version,
                cache_key=weights._cache_key)
    _fp8_offloaded = False


def commit_fp8_weights(version):
    global _fp8_needs_update
    from .fp8 import _seal_weights
    for key, weights in list(_fp8_weights.items()):
        for kind, weight in enumerate((weights.w1, weights.w2)):
            wire = _fp8_wire.pop((key, kind), None)
            if wire is not None:
                weight.copy_bytes(wire)
            if torch.cuda.get_device_capability(weight.scales.device) == (10, 3):
                from .blackwell_fp8 import normalize_imported_weight
                normalize_imported_weight(weight)
        _fp8_weights[key] = _seal_weights((weights.w1, weights.w2, None, None), version,
                                         cache_key=weights._cache_key)
    _fp8_needs_update = False


def fp8_parameter_map(model):
    """AWEX binds these views directly; BF16 expert Parameters are metadata only."""
    if not _use_fp8():
        return {}
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from .fp8 import LocalFP8Weight
    resume_fp8_weights(for_update=True)
    result = {}
    for layer in model.modules():
        if isinstance(layer, FusedMoE):
            weights = _fp8_weights.get(layer.layer_id)
            if weights is None:
                weights = _prepare_fp8_layer(layer)
            for kind, (parameter, weight) in enumerate(((layer.w13_weight, weights.w1), (layer.w2_weight, weights.w2))):
                if isinstance(weight, LocalFP8Weight):
                    key = (layer.layer_id, kind)
                    if key not in _fp8_wire:
                        _fp8_wire[key] = (torch.empty(weight.shape, device=weight.scales.device, dtype=torch.float8_e4m3fn)
                                          if _fp8_needs_update else weight.canonical().data)
                    data = _fp8_wire[key]
                else:
                    data = weight.data
                result[id(parameter)] = (data.view(torch.uint8), weight.scales)
    return result


@torch.inference_mode(False)
@torch.no_grad()
def nvfp4_parameter_map(model):
    """AWEX receives the deployed wire format, including its FC1 row order."""
    result = {}
    for layer in model.modules():
        holder = _sglang_bf16._layers.get(layer)
        if holder is None or holder.nvfp4 is None:
            continue
        receive = holder.wire_buffers
        if receive is None:
            receive = []
            for data, sf in (holder.nvfp4.fc1, holder.nvfp4.fc2):
                device = layer.w13_weight.device
                receive.append((torch.empty(data.shape, device=device, dtype=data.dtype),
                                torch.empty_like(sf, device=device)))
            holder.wire_buffers = receive
        result[id(layer.w13_weight)], result[id(layer.w2_weight)] = receive
    return result


@torch.inference_mode()
def publish_nvfp4_weights(model, *, from_wire):
    """Publish this worker model's completed transfer into its serving allocations."""
    from .blackwell_locality import LocalRows
    from .nvfp4 import NVFP4Weights

    for layer in model.modules() if model is not None else list(_sglang_bf16._layers):
        holder = _sglang_bf16._layers.get(layer)
        if holder is None or holder.nvfp4 is None:
            continue
        if not from_wire:
            holder.wire_current = False
            if holder.active:
                holder.invalidate()
                holder.publish(layer)
            continue
        holder.move_nvfp4(layer.w13_weight.device)
        canonical = NVFP4Weights(*holder.wire_buffers, holder.scales)
        for index, (src, dst) in enumerate(zip((canonical.fc1, canonical.fc2),
                                                (holder.nvfp4.fc1, holder.nvfp4.fc2))):
            if isinstance(dst[0], LocalRows):
                dst[0].write(src[0], gate=index == 0)
            else:
                dst[0].copy_(src[0])
            dst[1].copy_(src[1])
        holder.wire_current = True
    torch.cuda.synchronize()


def refresh_nvfp4_weights(version):
    """Compatibility with BF16-transfer workers that do not pass their model."""
    publish_nvfp4_weights(None, from_wire=False)


def _prepare_runtime(layer, group, top_k, max_tokens, *, batch_invariant, decode_only=False,
                     decode_max_tokens=None):
    global _stream
    if _stream is None:
        _stream = torch.cuda.Stream()
    from .nvfp4 import framework_scales
    nvfp4 = os.environ.get("WEFTMOE_NVFP4") == "1"
    runtime = TensorRuntime(
        precision="nvfp4" if nvfp4 else None,
        nvfp4_scales=framework_scales() if nvfp4 else None,
        group=group,
        experts=layer.num_experts,
        top_k=top_k,
        hidden=layer.hidden_size,
        intermediate=layer.w2_weight.shape[-1],
        max_tokens=max_tokens,
        decode_max_tokens=decode_max_tokens,
        max_rows=max_tokens * top_k * 2 + layer.num_local_experts * 128,
        training=False,
        stream=_stream,
        decode_only=decode_only,
        fp8_workspace=_use_fp8(),
        batch_invariant=batch_invariant,
    )
    return runtime


def _prefill_runtime(layer, top_k, runner=None):
    """Agree on the EP layout before allocating any resident expert weights."""
    global _runtime
    if _runtime is None:
        from sglang.srt.distributed import get_tp_group

        group = get_tp_group().device_group
        world = dist.get_world_size(group)
        if layer.moe_ep_size != world or layer.moe_tp_size != 1:
            raise ValueError("WeftMoE SGLang requires EP=TP and expert TP=1")
        api = worker_api()
        if torch.cuda.get_device_capability() == (10, 3):
            max_tokens, decode_tokens = api.shared_tokens(runner)
            max_tokens = max(max_tokens, decode_tokens)
        else:
            max_tokens, decode_tokens = api.workspace_tokens(decode=False), None
        if not (_rows_are_dp_sharded and api.dp()):
            max_tokens = (max_tokens + world - 1) // world
            if decode_tokens is not None:
                decode_tokens = (decode_tokens + world - 1) // world
        _runtime = _prepare_runtime(
            layer, group, top_k, max_tokens, batch_invariant=layer._weftmoe_batch_invariant,
            decode_max_tokens=decode_tokens,
        )
        if _runtime.single_node_sm103_inference:
            logging.getLogger(__name__).info(
                "WeftMoE shared input capacity %d rows per rank, decode requested %d, direct limit %d",
                max_tokens, decode_tokens, _runtime.native.decode_plan.limit,
            )
    return _runtime


def participate_idle_layers(model):
    """Join one transport handshake per MoE layer with a single dummy row.

    A DP rank that owns no tokens still has to take part in the transport's
    per-layer dispatch/return protocol, otherwise its peers block. Running the
    layer stack would feed empty tensors to kernels that assume non-empty
    batches, so the rank instead dispatches one dummy row per MoE layer; the
    result is discarded and the logits path afterwards is shared with every
    rank.
    """
    for layer in model.layers:
        experts = getattr(getattr(layer, "mlp", None), "experts", None)
        if experts is None:
            continue
        experts.forward(*_idle_inputs(experts))


def _idle_inputs(experts):
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    top_k = experts.top_k
    device = experts.w13_weight.device
    x = torch.zeros((1, experts.hidden_size), dtype=torch.bfloat16, device=device)
    ids = torch.arange(top_k, dtype=torch.int32, device=device).reshape(1, top_k)
    weights = torch.zeros((1, top_k), dtype=torch.float32, device=device)
    return x, StandardTopKOutput(weights, ids, None)


@torch.no_grad()
def _prepare_memory_budget(model, runner=None):
    """Prepare compute weights and inference workspaces before SGLang sizes KV."""
    global _decode_batch, _eager_pending
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.layers.moe.topk import StandardTopKOutput

    layers = [layer for layer in model.modules() if isinstance(layer, FusedMoE)]
    if not layers:
        return
    from .nvfp4 import framework_scales
    nvfp4 = os.environ.get("WEFTMOE_NVFP4") == "1"
    die_local = False
    if torch.cuda.get_device_capability() == (10, 3):
        die_local = _prefill_runtime(layers[0], layers[0].top_k, runner).die_affinity
    if nvfp4 or (not _use_fp8() and die_local):
        scales = framework_scales() if nvfp4 else None
        for layer in layers:
            _sglang_bf16.prepare_layer(layer, (scales.w1, scales.w2) if scales else None, die_local=die_local)
    if nvfp4 and os.environ.get("WEFTMOE_NVFP4_WIRE") == "1":
        nvfp4_parameter_map(model)
    previous_decode = _decode_batch
    try:
        # SM103 shares its prefill workspace with every decode bucket.
        for decode in ((False,) if torch.cuda.get_device_capability() == (10, 3) else (False, True)):
            _decode_batch = decode
            for layer in layers:
                device = layer.w13_weight.device
                x = torch.zeros((1, layer.hidden_size), dtype=torch.bfloat16, device=device)
                ids = torch.arange(layer.top_k, dtype=torch.int32, device=device).view(1, -1)
                gates = torch.zeros((1, layer.top_k), dtype=torch.float32, device=device)
                layer(x, StandardTopKOutput(gates, ids, None))
        if _eager_pending is not None:
            _eager_pending.native.drain_eager_inference()
            _eager_pending = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        logging.getLogger(__name__).info(
            "Prepared %s WeftMoE before KV sizing: %d layers; "
            "inference workspaces included in available-memory measurement",
            "NVFP4" if nvfp4 else "FP8" if _use_fp8() else "BF16", len(layers),
        )
    finally:
        _decode_batch = previous_decode


def _check_fp8_tms_compatibility(impl):
    """Guard only the allocation-pool workaround that uses private APIs."""
    memory = torch.cuda.memory
    required = ("_cuda_endAllocateToPool", "_cuda_releasePool",
                "_cuda_beginAllocateCurrentThreadToPool")
    if (torch.__version__.split(".")[:2] != ["2", "9"]
            or any(not callable(getattr(memory, name, None)) for name in required)
            or getattr(impl, "_primary_mem_pool", None) is None):
        raise RuntimeError(
            "WeftMoE FP8 with TMS requires the validated PyTorch 2.9 allocation-pool "
            "interfaces; revalidate the TMS lifecycle before upgrading")


def install(*, batch_invariant=True):
    # Keep graph allocations outside TMS: their native child-graph addresses
    # stay resident, or are explicitly destroyed by the low-memory policy.
    # Model weights and KV memory still use TMS normally.
    os.environ["SGLANG_MEMORY_SAVER_CUDA_GRAPH"] = "0"
    from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    api = worker_api()
    from sglang.srt.distributed.device_communicators.custom_all_reduce import (
        CustomAllreduce,
    )

    global _dp_layout_patched
    if not _dp_layout_patched:
        patch_dp_attention_layout()
        _dp_layout_patched = True
    if getattr(FusedMoE, "_weftmoe_installed", False):
        if FusedMoE._weftmoe_batch_invariant != batch_invariant:
            raise ValueError("SGLang adapter already installed with a different batch_invariant setting")
        return

    original_runner_forward = api.model_runner.forward

    @functools.wraps(original_runner_forward)
    def runner_forward(self, forward_batch, *args, **kwargs):
        with _batch_phase(_is_decode_batch(forward_batch), forward_batch):
            return original_runner_forward(self, forward_batch, *args, **kwargs)

    api.model_runner.forward = runner_forward
    if api.prefill_capture is not None:
        original_prefill_capture = api.prefill_capture.capture

        @functools.wraps(original_prefill_capture)
        def prefill_capture(self, *args, **kwargs):
            with _batch_phase(False):
                return original_prefill_capture(self, *args, **kwargs)

        api.prefill_capture.capture = prefill_capture

    decode_runner = api.replay[0]
    if api.prefill_capture is not None and hasattr(decode_runner, "capture_one_shape"):
        original_capture_shape = decode_runner.capture_one_shape

        @functools.wraps(original_capture_shape)
        def capture_shape(self, size, *args, **kwargs):
            mode = self.capture_forward_mode
            rows = _capture_bound(self, size, api.dp()) if mode.is_decode() or mode.is_target_verify() else 0
            with _batch_phase(bool(rows), capture_rows=rows):
                return original_capture_shape(self, size, *args, **kwargs)

        decode_runner.capture_one_shape = capture_shape

    pool_cls, pool_method = api.pool
    original_init_memory_pool = getattr(pool_cls, pool_method)

    @functools.wraps(original_init_memory_pool)
    def init_memory_pool(self, *args, **kwargs):
        _prepare_memory_budget(self.model, self)
        return original_init_memory_pool(self, *args, **kwargs)

    setattr(pool_cls, pool_method, init_memory_pool)

    for name in ("weight_loader", "weight_loader_fused"):
        loader = getattr(FusedMoE, name, None)
        if loader is not None:
            setattr(FusedMoE, name, _sglang_bf16.checkpoint_loader(loader))

    for cls in api.weight_apis:
        for name in ("update_weights_from_disk", "update_weights_from_tensor", "update_weights_from_distributed",
                     "update_weights_from_ipc", "save_remote_model", "save_sharded_model",
                     "get_weights_by_name", "send_weights_to_remote_instance"):
            method = getattr(cls, name, None)
            if method is not None:
                setattr(cls, name, _sglang_bf16.weight_api(method, writes=name.startswith("update_weights_from_")))

    original_moe_init = FusedMoE.__init__

    @functools.wraps(original_moe_init)
    def moe_init(self, *args, **kwargs):
        global _fp8_initial_pool
        if _use_fp8():
            from sglang.srt.utils.torch_memory_saver_adapter import _memory_saver
            impl = getattr(_memory_saver, "_impl", None)
            if impl is not None and impl._binary_wrapper.cdll.tms_get_interesting_region():
                if hasattr(impl, "_mem_pools") and torch.__version__.split(".")[:2] == ["2", "13"]:
                    with _memory_saver.disable():
                        return original_moe_init(self, *args, **kwargs)
                _check_fp8_tms_compatibility(impl)
                # These initial BF16 tensors are discarded after quantization.
                # A persistent TMS pool would retain/remap their freed blocks.
                # Keep the ordinary pool until the outer loader region exits;
                # TMS.disable() destroys its nested pool too early on torch2.9.
                # torch2.9's allocation filters select the outer pool first;
                # suspend its filter while entering our ordinary pool. Balance
                # begin/end/release exactly as use_mem_pool does, then restore
                # the loader's filter before its context manager resumes.
                memory = torch.cuda.memory
                device = torch.cuda.current_device()
                outer_id = impl._primary_mem_pool.id
                memory._cuda_endAllocateToPool(device, outer_id)
                memory._cuda_releasePool(device, outer_id)
                impl._binary_wrapper.cdll.tms_set_interesting_region(False)
                try:
                    if _fp8_initial_pool is None:
                        _fp8_initial_pool = torch.cuda.MemPool()
                    with torch.cuda.use_mem_pool(_fp8_initial_pool):
                        original_moe_init(self, *args, **kwargs)
                finally:
                    impl._binary_wrapper.cdll.tms_set_interesting_region(True)
                    memory._cuda_beginAllocateCurrentThreadToPool(device, outer_id)
                return
        original_moe_init(self, *args, **kwargs)

    FusedMoE.__init__ = moe_init

    # Graph-buffer IPC mappings live for the all-reduce communicator's entire
    # lifetime. Use the existing TMS staging path so graph allocations are never
    # exported through long-lived IPC mappings, including on final teardown.
    original_ar_init = CustomAllreduce.__init__

    @functools.wraps(original_ar_init)
    def ar_init(self, *args, **kwargs):
        original_ar_init(self, *args, **kwargs)
        self.tms_cudagraph = True

    CustomAllreduce.__init__ = ar_init
    original_capture = GroupCoordinator.graph_capture

    @functools.wraps(original_capture)
    def graph_capture(self, graph_capture_context=None, stream=None):
        if graph_capture_context is None and stream is None:
            if not hasattr(self, "_weftmoe_capture_stream"):
                self._weftmoe_capture_stream = self.device_module.Stream()
            stream = self._weftmoe_capture_stream
        return original_capture(self, graph_capture_context, stream)

    # Reuse the capture stream so cuBLAS does not allocate another per-stream
    # workspace on every residency transition.
    GroupCoordinator.graph_capture = graph_capture

    def guard_replay(method):
        @functools.wraps(method)
        def graph_replay(self, *args, **kwargs):
            global _eager_pending
            _sglang_bf16.prepare_for_replay()
            if _eager_pending is not None:
                _eager_pending.native.drain_eager_inference()
                _eager_pending = None
            return method(self, *args, **kwargs)
        return graph_replay

    replay_cls, replay_method = api.replay
    setattr(replay_cls, replay_method, guard_replay(getattr(replay_cls, replay_method)))
    if api.prefill_capture is not None:
        api.prefill_capture.execute = guard_replay(api.prefill_capture.execute)

    def forward(layer, hidden_states, topk_output):
        from sglang.srt.distributed import get_tp_group

        global _decode_runtime, _eager_pending
        group = get_tp_group().device_group
        world = dist.get_world_size(group)
        if layer.moe_ep_size != world or layer.moe_tp_size != 1:
            raise ValueError("WeftMoE SGLang requires EP=TP and expert TP=1")
        if (
            layer.w13_weight.dtype != torch.bfloat16
            or layer.w2_weight.dtype != torch.bfloat16
        ):
            raise ValueError("WeftMoE SGLang requires unquantized BF16 experts")
        tokens, hidden = hidden_states.shape
        rows_are_dp_sharded = _rows_are_dp_sharded and api.dp()
        if tokens == 0:
            if not rows_are_dp_sharded or torch.cuda.get_device_capability() != (10, 3):
                return torch.empty_like(hidden_states)
            # Other DP peers may have work. Join dispatch and return without
            # reading an empty top-k tensor or exposing the dummy output.
            x, topk = _idle_inputs(layer)
            return forward(layer, x, topk)[:0]
        capturing = api.capturing()
        if _runtime is None:
            _prefill_runtime(layer, topk_output.topk_ids.shape[-1])
        rank = dist.get_rank(group)
        # Two layouts reach this point:
        #  * replicated tokens (TP attention, or DP attention with the layer
        #    communicator's gather): shard rows across ranks here, and let the
        #    model's tensor-parallel reduce/scatter reassemble every row;
        #  * DP-sharded tokens: these rows already belong to this rank alone,
        #    the transport returns their complete expert results, and
        #    patch_dp_attention_layout() removed the redundant collectives.
        sharded_rows = not rows_are_dp_sharded
        if sharded_rows:
            local_tokens = (tokens + world - 1) // world
            start = rank * local_tokens
            valid_tokens = max(0, min(local_tokens, tokens - start))
            if capturing or valid_tokens == local_tokens:
                x = hidden_states[start : start + local_tokens]
            else:
                x = hidden_states.new_zeros((local_tokens, hidden))
                x[:valid_tokens].copy_(hidden_states[start : start + valid_tokens])
        else:
            local_tokens = tokens
            start = 0
            valid_tokens = tokens
            x = hidden_states
        k = topk_output.topk_ids.shape[-1]
        ids = topk_output.topk_ids[start : start + valid_tokens]
        weights = topk_output.topk_weights[start : start + valid_tokens]
        if capturing:
            # The child graph binds stable addresses. Fuse padding, invalid-ID
            # sanitization and the three staging copies into one outer node.
            if local_tokens not in _graph_inputs:
                _graph_inputs[local_tokens] = (
                    hidden_states.new_empty((local_tokens, hidden)),
                    torch.empty((local_tokens, k), dtype=torch.int32, device=x.device),
                    torch.empty((local_tokens, k), dtype=torch.float32, device=x.device),
                )
            x, routes, gates = _graph_inputs[local_tokens]
            stage_inputs[(local_tokens,)](
                hidden_states, topk_output.topk_ids, topk_output.topk_weights,
                x, routes, gates, *hidden_states.stride(),
                *topk_output.topk_ids.stride(), *topk_output.topk_weights.stride(),
                start, valid_tokens, hidden, k,
                triton.next_power_of_2(hidden), triton.next_power_of_2(k),
            )
        # DP rows need no X copy. Masked top-k entries still need sanitization:
        # raw -1 expert IDs cannot enter the native dispatch planner. Match the
        # graph staging kernel in one launch without copying activations.
        elif (
            not sharded_rows
            and valid_tokens == local_tokens
            and ids.dtype == torch.int32
            and weights.dtype == torch.float32
            and ids.is_contiguous()
            and weights.is_contiguous()
        ):
            routes = torch.empty_like(ids)
            gates = torch.empty_like(weights)
            sanitize_routes[(local_tokens,)](
                ids, weights, routes, gates, k, triton.next_power_of_2(k))
        else:
            x = hidden_states.new_empty((local_tokens, hidden))
            routes = torch.empty((local_tokens, k), dtype=torch.int32, device=x.device)
            gates = torch.empty((local_tokens, k), dtype=torch.float32, device=x.device)
            stage_inputs[(local_tokens,)](
                hidden_states, topk_output.topk_ids, topk_output.topk_weights,
                x, routes, gates, *hidden_states.stride(),
                *topk_output.topk_ids.stride(), *topk_output.topk_weights.stride(),
                start, valid_tokens, hidden, k,
                triton.next_power_of_2(hidden), triton.next_power_of_2(k))
        runtime = _runtime
        # Select by collective phase, never by a rank's actual token count.
        decode = capturing if _decode_batch is None else _decode_batch
        if decode and torch.cuda.get_device_capability(x.device) != (10, 3):
            if _decode_runtime is None:
                capacity = api.workspace_tokens(decode=True)
                if not rows_are_dp_sharded:
                    capacity = (capacity + world - 1) // world
                _decode_runtime = _prepare_runtime(
                    layer, group, k, capacity, batch_invariant=batch_invariant, decode_only=True
                )
            runtime = _decode_runtime
        phase = nullcontext()
        if runtime.single_node_sm103_inference:
            phase = runtime.decode_batch(_collective_decode_rows(local_tokens, rows_are_dp_sharded))
        with phase:
            if runtime.precision == "nvfp4":
                output = runtime.inference_nvfp4(layer.layer_id, x, routes, gates, _sglang_bf16.serving_weights(layer))
            elif _use_fp8():
                prepared = _prepare_fp8_layer(layer)
                if _eager_pending is not None:
                    _eager_pending.native.drain_eager_inference()
                    _eager_pending = None
                if capturing:
                    output = runtime.inference_fp8(layer.layer_id, x, routes, gates, prepared)
                else:
                    output = runtime.forward_fp8(
                        x, routes, gates, prepared, synchronize=False,
                        retain_backward_state=False).output
                    _eager_pending = runtime
            else:
                weights = (_sglang_bf16.serving_weights(layer) if runtime.die_affinity
                           else (layer.w13_weight, layer.w2_weight))
                inputs = (x, routes, gates, *weights)
                if capturing:
                    if _eager_pending is not None:
                        _eager_pending.native.drain_eager_inference()
                        _eager_pending = None
                    output = runtime.inference(layer.layer_id, *inputs)
                else:
                    if _eager_pending is not None and _eager_pending is not runtime:
                        _eager_pending.native.drain_eager_inference()
                    output = runtime.inference_eager_async(*inputs, layer=layer.layer_id)
                    _eager_pending = runtime
        if not sharded_rows:
            # Every row in this rank's batch is complete already.
            return output
        # Qwen2MoeSparseMoeBlock subsequently sums routed + TP-sharded shared
        # expert contributions. Contribute each routed row from its owner and
        # let that existing reduction reconstruct it, avoiding all-gather/divide.
        if not layer.reduce_results:
            if capturing:
                result = hidden_states.new_empty((tokens, hidden))
                scatter_output[(triton.cdiv(tokens * hidden, 4096),)](
                    output, result, start, valid_tokens, hidden, tokens * hidden, 4096,
                )
                return result
            result = hidden_states.new_zeros((tokens, hidden))
            result[start : start + valid_tokens].copy_(output[:valid_tokens])
            return result
        gathered = hidden_states.new_empty((local_tokens * world, hidden))
        dist.all_gather_into_tensor(gathered, output, group=group)
        return gathered[:tokens]

    FusedMoE.forward = forward
    FusedMoE._weftmoe_batch_invariant = batch_invariant
    FusedMoE._weftmoe_installed = True


def patch_dp_attention_layout():
    """Let the WeftMoE transport own dispatch/combine under DP attention.

    SGLang's DP-attention layout gathers every DP rank's tokens into each
    layer's MoE block and reduce-scatters the result back, because a rank only
    computes the experts it owns and its shared expert is tensor-parallel
    sharded. WeftMoE instead routes each rank's own rows to the experts that
    own them and returns the results to the row owner, so both collectives are
    redundant: the block can consume and produce the DP-sharded layout
    directly. This is the layout SGLang itself selects when a token dispatcher
    (``moe_a2a_backend``) is configured, so only the layout selection and the
    two reduce sites that assume the gathered layout need to change.
    """
    from sglang.srt.layers.communicator import LayerScatterModes, ScatterMode
    from sglang.srt.models.qwen2_moe import Qwen2MoeMLP, Qwen2MoeSparseMoeBlock

    global _rows_are_dp_sharded
    _rows_are_dp_sharded = True

    original_mlp_mode = LayerScatterModes._compute_mlp_mode.__func__

    def mlp_mode(cls, context):
        original = original_mlp_mode(cls, context)
        if (
            context.is_layer_sparse
            and original == ScatterMode.FULL
            and worker_api().dp()
        ):
            return ScatterMode.SCATTERED
        return original

    LayerScatterModes._compute_mlp_mode = classmethod(mlp_mode)

    original_init = Qwen2MoeSparseMoeBlock.__init__

    def block_init(self, layer_id, config, quant_config=None, alt_stream=None,
                   prefix="", is_nextn=False, **kwargs):
        original_init(
            self,
            layer_id=layer_id,
            config=config,
            quant_config=quant_config,
            alt_stream=alt_stream,
            prefix=prefix,
            is_nextn=is_nextn,
            **kwargs,
        )
        if not worker_api().dp():
            return
        # The routed path already returns complete DP-local rows, so the
        # block's own tensor-parallel reduce would sum unrelated tokens.
        self.tp_size = 1
        if getattr(self, "shared_expert", None) is not None:
            # A tensor-parallel shared expert would need the same cross-rank
            # sum. Replicate it (the layout SGLang uses with a token
            # dispatcher) so the whole dense path stays DP-local.
            self.shared_expert = Qwen2MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.shared_expert_intermediate_size,
                hidden_act=config.hidden_act,
                quant_config=quant_config,
                reduce_results=False,
                prefix=prefix + ".shared_expert",
                tp_rank=0,
                tp_size=1,
            )
            if os.environ.get("AWEX_META_SERVER_ADDR"):
                from .awex import replicate_qwen35_shared_experts

                replicate_qwen35_shared_experts()

    Qwen2MoeSparseMoeBlock.__init__ = block_init

    # A DP rank without local tokens still has to join one transport handshake
    # per MoE layer: the dispatch/return protocol involves every EP rank, and
    # the kernels downstream assume non-empty local batches (in the gathered
    # layout the per-layer DP gather fills such a rank with its peers' rows).
    #
    # Instead of fabricating a padded SGLang batch (which fights several batch
    # invariants), the idle rank skips the layer stack entirely and calls the
    # transport once per MoE layer with a single dummy row, then falls through
    # to the logits path (which every rank enters anyway).
    from sglang.srt.models.qwen3_5 import Qwen3_5ForCausalLM

    original_lm_forward = Qwen3_5ForCausalLM.forward

    def lm_forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        pp_proxy_tensors=None,
        input_deepstack_embeds=None,
    ):
        # Capture can invoke the model directly without ModelRunner.forward.
        phase = (_batch_phase(_is_decode_batch(forward_batch), forward_batch)
                 if _decode_batch is None else nullcontext())
        with phase:
            return run_lm_forward(
                self, input_ids, positions, forward_batch, input_embeds,
                pp_proxy_tensors, input_deepstack_embeds,
            )

    def run_lm_forward(
        self, input_ids, positions, forward_batch, input_embeds,
        pp_proxy_tensors, input_deepstack_embeds,
    ):
        if (
            worker_api().dp()
            and forward_batch is not None
            and forward_batch.forward_mode.is_idle()
            and (input_ids is None or input_ids.numel() == 0)
        ):
            participate_idle_layers(self)
            weight = self.embed_tokens.weight
            return torch.empty(
                (0, weight.shape[1]), dtype=weight.dtype, device=weight.device
            )
        return original_lm_forward(
            self,
            input_ids,
            positions,
            forward_batch,
            input_embeds=input_embeds,
            pp_proxy_tensors=pp_proxy_tensors,
            input_deepstack_embeds=input_deepstack_embeds,
        )

    Qwen3_5ForCausalLM.forward = lm_forward

    # is_allocation_symmetric() -> is_dp_max_padding() reads this class state,
    # which SGLang only assigns inside set_dp_buffer_len(). The first forward of
    # a process (the embedding) can run before any batch went through the DP
    # sync, so give the wrapper the same defaults it would have before the
    # first padded batch.
    from sglang.srt.layers.dp_attention import _DpGatheredBufferWrapper

    for name, value in (
        ("_global_dp_buffer_len", 0),
        ("_local_dp_buffer_len", 0),
        ("_dp_max_padding", False),
        ("_global_num_tokens", None),
    ):
        if not hasattr(_DpGatheredBufferWrapper, name):
            setattr(_DpGatheredBufferWrapper, name, value)



def _release_prefill():
    global _runtime, _eager_pending
    if _runtime is None and _eager_pending is None:
        return
    torch.cuda.synchronize()
    if _eager_pending is not None:
        _eager_pending.native.drain_eager_inference()
        _eager_pending = None
    if _runtime is not None:
        _runtime.close()
        _runtime = None
    torch.cuda.empty_cache()


def _graph_runner(model_runner, name):
    # SGLang 0.5.20 also stores EagerRunner in the split graph slots.
    # It owns no captured addresses and must survive suspend/resume.
    runner = getattr(model_runner, name, None)
    return runner if getattr(runner, "backend", None) is not None else None


def suspend(model_runner, *, discard_fp8=False):
    """FP8 releases weight addresses; BF16 can retain its decode graphs."""
    global _recapture, _recapture_prefill
    torch.cuda.synchronize()
    prefill = _graph_runner(model_runner, "prefill_cuda_graph_runner")
    if prefill is not None:
        prefill.backend.cleanup()
        model_runner.prefill_cuda_graph_runner = None
        _recapture_prefill = True
    if _use_fp8() or os.environ.get("WEFTMOE_SGLANG_KEEP_DECODE_GRAPHS", "1") == "0":
        # Prepared FP8 versions are immutable. Rebuild plans after AWEX rather
        # than leaving captured graphs pointing at the previous weight version.
        _recapture = (_recapture or _graph_runner(model_runner, "decode_cuda_graph_runner") is not None
                      or getattr(model_runner, "graph_runner", None) is not None)
        close(model_runner, keep_fp8=_use_fp8(), discard_fp8=discard_fp8, keep_bf16_bindings=True)
        for holder in _sglang_bf16._layers.values():
            if holder.nvfp4 is not None and isinstance(holder.nvfp4.fc1[0], torch.Tensor):
                holder.wire_buffers = None
                holder.move_nvfp4(torch.device("cpu"))
    elif _runtime is not None and torch.cuda.get_device_capability() != (10, 3):
        _release_prefill()
    # Retained SM103 decode graphs reference the common inference workspace.
    _sglang_bf16.restore_all()


def resume(model_runner):
    global _recapture, _recapture_prefill
    _sglang_bf16.prepare_all()
    resume_fp8_weights()
    if _recapture:
        started = time.perf_counter()
        if hasattr(model_runner, "init_decode_cuda_graph"):
            model_runner.init_decode_cuda_graph()
        else:
            with torch.no_grad(), worker_api().capture_mode():
                _reset_decode_inputs(model_runner.graph_runner)
                model_runner.graph_runner.capture()
        _recapture = False
        logging.getLogger(__name__).info(
            "WeftMoE decode graph recapture wall time: %.3f s (outside weight transfer)",
            time.perf_counter() - started)
    if _recapture_prefill:
        model_runner.init_prefill_cuda_graph()
        _recapture_prefill = False


def _reset_decode_inputs(runner):
    """Restore capture dummy inputs after live requests and KV-cache release.

    Keep shared buffer addresses, but never reuse request/sequence/Mamba indices
    written by the last decode batch after the request pool has been flushed.
    Matches SGLang DecodeInputBuffers.create().
    """
    buffers = runner.buffers
    for name in (
        "input_ids", "input_embeds", "req_pool_indices", "out_cache_loc",
        "positions", "mrope_positions", "num_token_non_padded",
        "next_token_logits_buffer", "mamba_track_indices", "mamba_track_mask",
        "global_num_tokens_gpu", "global_num_tokens_for_logprob_gpu",
    ):
        tensor = getattr(buffers, name, None)
        if tensor is not None:
            tensor.zero_()
    buffers.seq_lens.fill_(runner.seq_len_fill_value)
    buffers.seq_lens_cpu.fill_(runner.seq_len_fill_value)
    if getattr(buffers, "custom_mask", None) is not None:
        buffers.custom_mask.fill_(True)
    if getattr(buffers, "encoder_lens", None) is not None:
        buffers.encoder_lens.fill_(runner.encoder_len_fill_value)
    if getattr(buffers, "pp_proxy_tensors", None) is not None:
        for tensor in buffers.pp_proxy_tensors.values():
            tensor.zero_()
    info = getattr(buffers, "ngram_embedding_info", None)
    if info is not None:
        info.column_starts.zero_()
        info.out_column_starts.zero_()
        info.req_lens.fill_(1)
        info.out_req_lens.fill_(1)


def close(model_runner, *, keep_fp8=False, discard_fp8=False, keep_bf16_bindings=False):
    """Final teardown: discard outer graphs before freeing native addresses."""
    global _decode_runtime, _fp8_offloaded, _fp8_needs_update, _recapture, _recapture_prefill
    torch.cuda.synchronize()
    for name in ("decode_cuda_graph_runner", "prefill_cuda_graph_runner"):
        modern = _graph_runner(model_runner, name)
        if modern is not None:
            modern.backend.cleanup()
            setattr(model_runner, name, None)
    runner = getattr(model_runner, "graph_runner", None)
    if runner is not None:
        runner.graphs.clear()
        runner.output_buffers.clear()
    _release_prefill()
    if _decode_runtime is not None:
        _decode_runtime.close()
        _decode_runtime = None
    _graph_inputs.clear()
    if not keep_bf16_bindings:
        _sglang_bf16.close()
        _recapture = _recapture_prefill = False
    from .fp8 import LocalFP8Weight
    local_devices = {_fp8_devices[key] for key, w in _fp8_weights.items()
                     if isinstance(w.w1, LocalFP8Weight)}
    _fp8_wire.clear()
    if keep_fp8 and not _fp8_offloaded:
        for weights in _fp8_weights.values():
            for tensor in weights._tensors():
                host = torch.empty_like(tensor, device="cpu", pin_memory=not discard_fp8)
                if discard_fp8:
                    host.untyped_storage().resize_(0)
                else:
                    host.copy_(tensor)
                tensor.data = host
        _fp8_offloaded = True
        _fp8_needs_update = discard_fp8
    elif keep_fp8 and discard_fp8:
        # A preceding KV-only offload may already have saved a CPU snapshot.
        # Once a full weight update is scheduled, that snapshot is obsolete.
        for weights in _fp8_weights.values():
            for tensor in weights._tensors():
                tensor.untyped_storage().resize_(0)
        _fp8_needs_update = True
    elif not keep_fp8:
        _fp8_weights.clear()
        _fp8_devices.clear()
        _fp8_offloaded = False
        _fp8_needs_update = False
    if local_devices:
        from .blackwell_locality import release_pools
        for device in local_devices:
            release_pools(device)
    torch.cuda.empty_cache()
