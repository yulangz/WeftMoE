"""Tensor execution with one persistent native workspace per explicit EP group.

This module is separate from the benchmark API. Preparation is collective;
all ranks must call layers in the same order. Expert weights use BF16
[local_experts, 2 * intermediate, hidden] and [local_experts, hidden, intermediate].
"""

from __future__ import annotations

import logging
import os
import socket

import torch
import torch.distributed as dist


def _extension():
    from .jit import helpers
    return helpers()


def _training_symm_backend():
    # Ray workers can each see a different physical GPU as cuda:0. Only
    # negotiate here. Changing the process-wide backend must wait for EP.
    requested = os.environ.get("WEFTMOE_SYMM_BACKEND", "").strip().upper()
    if requested:
        if requested not in ("CUDA", "NCCL", "NVSHMEM"):
            raise ValueError("WEFTMOE_SYMM_BACKEND must be CUDA, NCCL or NVSHMEM")
        return requested
    if torch.cuda.device_count() != 1:
        return None
    from torch.distributed import _symmetric_memory as symm

    current = symm.get_backend("cuda")
    return "NCCL" if current in (None, "CUDA") else current


def _apply_training_symm_backend(backend, group, world):
    if backend is None:
        return
    # Some ranks may already have the desired backend. Everyone must learn
    # about a failed switch before any rank starts a symmetric allocation.
    error = None
    try:
        from torch.distributed import _symmetric_memory as symm

        if symm.get_backend("cuda") != backend:
            symm.set_backend(backend)
    except Exception as exc:
        error = str(exc)
    errors = [None] * world
    dist.all_gather_object(errors, error, group=group)
    for message in errors:
        if message is not None:
            raise ValueError(f"Blackwell preparation failed: {message}")


def _validate_gin_policy(policy, capability, precision, training, nodes, world,
                         hidden, intermediate, experts, top_k, capacity):
    if policy == "default":
        return
    if policy not in ("ordered", "balanced"):
        raise ValueError("gin_policy must be default, ordered or balanced")
    if (capability != (10, 3) or not training or precision not in ("fp8", "nvfp4")
            or nodes not in (2, 4) or world != 8 * nodes):
        raise ValueError("Ordered GIN requires SM103 FP8 or NVFP4 training on two or four eight-rank nodes")
    # The relay packs each node's count in a nibble. The two-node path
    # reserves space for one FP32 prefix and a separate BF16 suffix.
    if (top_k not in (8, 10) or hidden not in (2048, 3072, 4096)
            or not 4096 <= capacity <= 32768 or (nodes == 2 and capacity * hidden < 2**24)):
        raise ValueError("Unsupported ordered GIN shape or capacity")
    if policy == "balanced" and (precision != "nvfp4" or experts // world not in (8, 16, 32, 64)
                                 or experts // world * hidden * intermediate * 6 >= 2**31):
        raise ValueError("Balanced GIN requires 8/16/32/64 NVFP4 experts per rank and a bounded dW mailbox")


class TensorRuntime:
    def __init__(
        self,
        *,
        group,
        experts: int,
        top_k: int,
        hidden: int,
        intermediate: int,
        max_tokens: int,
        max_rows: int,
        training: bool,
        max_saved: int = 64,
        stream=None,
        input_layout: str = "dp",
        interconnect: str | None = None,
        decode_only: bool = False,
        decode_max_tokens: int | None = None,
        fp8_workspace: bool = False,
        precision: str | None = None,
        nvfp4_scales=None,
        session=None,
        batch_invariant: bool = True,
        allow_unvalidated_shape: bool = False,
        decode_plan: dict | None = None,
        gin_policy: str = "default",
    ):
        if group is None:
            raise ValueError("Pass the explicit expert process group")
        self.group = group
        self.local_exchange = None
        self.rank = dist.get_rank(group)
        self.world = dist.get_world_size(group)
        hosts = [None] * self.world
        dist.all_gather_object(hosts, socket.gethostname(), group=group)
        ordered_hosts = list(dict.fromkeys(hosts))
        self.nodes = len(ordered_hosts)
        expected = [
            host for host in ordered_hosts for _ in range(self.world // self.nodes)
        ]
        if hosts != expected:
            raise ValueError(
                "WeftMoE requires equal-size, contiguous node-local EP teams"
            )
        self.experts, self.top_k = experts, top_k
        self.hidden, self.intermediate = hidden, intermediate
        self.training = training
        capability = torch.cuda.get_device_capability()
        if capability == (10, 3):
            decode_only = False
        self.decode_only = decode_only
        self.fp8_workspace = fp8_workspace
        self.precision = precision or ("fp8" if fp8_workspace else "bf16")
        self.max_tokens = max_tokens
        self.stream = stream
        if self.stream is None:
            self.stream = (
                torch.cuda.current_stream() if training else torch.cuda.Stream()
            )
        from . import jit
        key = dict(gpu=torch.cuda.get_device_name(),
                   interconnect=interconnect or ("nvlink" if self.nodes == 1 else "nvlink+gin"),
                   dtype="fp8" if self.precision == "fp8" else "bfloat16", hidden=hidden,
                   intermediate=intermediate, experts=experts, top_k=top_k,
                   nodes=self.nodes, gpus_per_node=self.world // self.nodes,
                   input_layout=input_layout,
                   mode="decode" if decode_only else "training" if training else "inference")
        # Agree before compilation or native collectives. A bad shape/build on
        # one node must report a collective error, not strand peers in bootstrap.
        requests = [None] * self.world
        self.single_node_sm103_inference = not training and self.nodes == 1 and capability == (10, 3)
        build_error = None
        symm_backend = None
        affinity_requested = False
        die_affinity = False
        affinity_error = None
        if capability[0] == 10:
            try:
                from . import blackwell_locality as locality
                from .blackwell_cutlass import check_routed_width, native
                # Inference (including SGLang) owns its process-wide backend.
                if training and self.nodes == 1 and self.world > 1:
                    symm_backend = _training_symm_backend()
                affinity_requested = locality.requested()
                die_affinity, affinity_error = locality.status()
                if affinity_error:
                    # Bound compiler diagnostics sent over the existing EP handshake.
                    affinity_error = affinity_error[:1024]
                if (capability == (10, 3) and self.precision == "fp8" and self.nodes > 1
                        and os.environ.get("WEFTMOE_EXPERIMENTAL_SM103_FP8_GIN") != "1"):
                    raise ValueError("Multi-node SM103 FP8 requires WEFTMOE_EXPERIMENTAL_SM103_FP8_GIN=1 on all EP ranks")
                if self.precision != "fp8" or capability == (10, 3):
                    native()
            except Exception as exc:
                build_error = str(exc)
        request = dict(
            key=key, precision=self.precision, nvfp4_scales=nvfp4_scales, capability=capability,
            max_tokens=max_tokens, max_saved=max_saved, batch_invariant=batch_invariant,
            fp8_workspace=fp8_workspace, decode_only=decode_only, decode_max_tokens=decode_max_tokens,
            allow_unvalidated_shape=allow_unvalidated_shape, decode_plan=decode_plan,
            die_affinity=affinity_requested, symm_backend=symm_backend, gin_policy=gin_policy,
        )
        dist.all_gather_object(requests, (request, build_error, affinity_error), group=group)
        for _, error, _ in requests:
            if error is not None:
                raise ValueError(f"Blackwell preparation failed: {error}")
        if any(r != request for r, _, _ in requests):
            raise ValueError("EP ranks requested incompatible WeftMoE configurations")
        # Validate only after agreement, before any rank enters GIN bootstrap.
        _validate_gin_policy(gin_policy, capability, self.precision, training, self.nodes, self.world,
                             hidden, intermediate, experts, top_k, max_tokens)
        ordered = gin_policy != "default"
        if decode_max_tokens is not None and (
            type(decode_max_tokens) is not int or not 0 <= decode_max_tokens <= max_tokens
        ):
            raise ValueError("decode_max_tokens must be between zero and max_tokens")
        if decode_max_tokens and (training or capability != (10, 3)):
            raise ValueError("Explicit decode capacity requires SM103 inference")
        self.decode_max_tokens = decode_max_tokens if self.single_node_sm103_inference else 0
        if die_affinity:
            unavailable = [i for i, (_, _, reason) in enumerate(requests) if reason is not None]
            if unavailable:
                locality.disable_for_peer(torch.cuda.current_device(), unavailable, requests[unavailable[0]][2])
                die_affinity = False
        self.die_affinity = die_affinity
        # A peer without die-local placement disables the exchange on every rank.
        self.gin_policy = "ordered" if gin_policy == "balanced" and not die_affinity else gin_policy
        self.shared_stream = torch.cuda.Stream(device=self.stream.device) if ordered else None
        self.die_local_bf16 = die_affinity and self.precision == "bf16"
        if decode_plan is not None:
            raise ValueError("decode_plan is unsupported on this device")
        if nvfp4_scales is not None and self.precision != "nvfp4":
            raise ValueError("nvfp4_scales requires NVFP4 precision")
        if capability[0] == 10:
            if self.precision == "fp8" and capability == (10, 3):
                if input_layout != "dp":
                    raise ValueError("SM103 FP8 requires DP-sharded inputs")
                if (experts <= 0 or experts % self.world or experts // self.nodes > 2048
                        or experts // self.world > 512 or not 1 <= top_k <= min(32, experts)
                        or min(hidden, intermediate) <= 0 or hidden % 128 or intermediate % 128 or max_tokens < 0):
                    raise ValueError("Unsupported FP8 expert shape or token capacity")
                from .blackwell_fp8 import BlockFP8Runtime
                self.fp8_workspace = True
                args = (group, experts, top_k, hidden, intermediate, max_tokens,
                        self.stream, training, max_saved, die_affinity)
                if self.nodes == 1:
                    _apply_training_symm_backend(symm_backend, group, self.world)
                    self.native = BlockFP8Runtime(*args, decode_max_tokens=self.decode_max_tokens)
                else:
                    from .blackwell_fp8_gin import MultiNodeFP8Runtime
                    self.native = MultiNodeFP8Runtime(*args, self.nodes, ordered=ordered)
                self.compilation = None
                return
            if self.precision not in ("bf16", "nvfp4") or fp8_workspace or input_layout != "dp":
                raise ValueError("Blackwell requires DP-sharded BF16 or NVFP4")
            nvfp4 = self.precision == "nvfp4"
            team_experts = experts if nvfp4 else experts // self.nodes
            if hidden > 4096 and hidden % 512:
                raise ValueError("Blackwell combine requires hidden divisible by 512 when hidden > 4096")
            check_routed_width(hidden, intermediate)
            if (max_tokens < 0 or hidden < 256 or hidden % 256 or intermediate < 128 or intermediate % 128
                    or experts % self.world or not 1 <= top_k <= min(32, team_experts) or team_experts > 2048
                    or experts // self.world > 512):
                raise ValueError("Unsupported Blackwell expert shape or token capacity")
            if nvfp4:
                from .nvfp4 import NVFP4Scales, _validate_scales
                self.nvfp4_scales = NVFP4Scales() if nvfp4_scales is None else NVFP4Scales(*nvfp4_scales)
                _validate_scales(self.nvfp4_scales)
                if training and nvfp4_scales is None and self.rank == 0:
                    logging.getLogger(__name__).warning(
                        "NVFP4 training is using default tensor scales. Small dY blocks can quantize "
                        "entirely to zero. Pass calibrated nvfp4_scales for your loss normalization "
                        "and gradient scaling."
                    )
            args = (group, experts, top_k, hidden, intermediate, max_tokens, self.stream, training, max_saved)
            if self.nodes == 1:
                from .blackwell import BlackwellRuntime
                from .nvfp4 import NVFP4Runtime
                backend = NVFP4Runtime if nvfp4 else BlackwellRuntime
                _apply_training_symm_backend(symm_backend, group, self.world)
                self.native = backend(*args, decode_max_tokens=self.decode_max_tokens)
            elif not ordered and max_tokens >= 4096:
                from .blackwell_pipeline import PipelinedMultiNodeRuntime
                self.native = PipelinedMultiNodeRuntime(*args, nodes=self.nodes, nvfp4=nvfp4)
            else:
                from .blackwell_multinode import MultiNodeRuntime, NVFP4MultiNodeRuntime
                backend = NVFP4MultiNodeRuntime if nvfp4 else MultiNodeRuntime
                self.native = backend(*args, nodes=self.nodes, ordered=ordered)
                if self.gin_policy == "balanced":
                    from .blackwell_gin_balance import LocalExchange

                    self.local_exchange = LocalExchange(self)
            self.compilation = None
            if nvfp4:
                self.native.scales = self.nvfp4_scales
                for window in getattr(self.native, "windows", ()):
                    window.scales = self.nvfp4_scales
            return
        if self.precision != ("fp8" if fp8_workspace else "bf16"):
            raise ValueError("Unsupported runtime precision")
        native, tuning, entry = None, None, None
        decision = dict(error=None)
        try:
            explicit = os.environ.get("WEFTMOE_TENSOR_EXTENSION")
            if explicit:
                native = jit.load(explicit)
                if os.environ.get("WEFTMOE_AUTOTUNE_TABLE"):
                    from .tuning import select_profile
                    legacy_key = {k: v for k, v in key.items() if k != "mode"}
                    legacy_key.update(dtype="bfloat16", max_tokens=max_tokens, training=training)
                    tuning = select_profile(os.environ["WEFTMOE_AUTOTUNE_TABLE"], legacy_key,
                                            native.forward_tuning_id())
                identity = native.forward_tuning_id()
            else:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("Prepare WeftMoE before CUDA Graph capture")
                entry = jit.prepare(key, max_tokens, batch_invariant=batch_invariant,
                                    allow_unvalidated_shape=allow_unvalidated_shape)
                tuning = entry["tuning"]
                native = jit.load(entry["extension"])
                identity = entry["header_digest"]
            if tuple(native.forward_shape()) != (hidden, intermediate):
                raise ValueError("Native library shape does not match the requested model")
            # A session is owned by its native module. Different bucket binaries
            # bootstrap separately; never pass a foreign C++ session across DSOs.
            if session is not None and not isinstance(session, native.Session):
                logging.getLogger(__name__).warning(
                    "Cannot reuse a WeftMoE session from another native library; "
                    "creating a separate NCCL/GIN session and workspace")
                session = None
            decision.update(identity=identity, tuning=tuning, reuse_session=session is not None)
        except Exception as error:
            decision["error"] = f"{type(error).__name__}: {error}"
        decisions = [None] * self.world
        dist.all_gather_object(decisions, decision, group=group)
        if any(d["error"] for d in decisions):
            raise RuntimeError(f"collective WeftMoE preparation failed: {decisions}")
        if any(d != decision for d in decisions):
            raise ValueError("EP ranks selected incompatible WeftMoE binaries")
        self.compilation = entry
        self._module = native  # keep its DSO alive for every tape/graph
        bootstrap = [b""]
        if session is None:
            bootstrap = [native.bootstrap_id() if self.rank == 0 else None]
            dist.broadcast_object_list(
                bootstrap, src=dist.get_global_rank(group, 0), group=group
            )
        arguments = (
            bootstrap[0],
            self.rank,
            self.world,
            self.nodes,
            torch.cuda.current_device(),
            self.stream.cuda_stream,
            self.stream,
            experts,
            top_k,
            hidden,
            intermediate,
            max_tokens,
            max_rows,
            training,
            max_saved if training else 1,
        )
        if fp8_workspace:
            tuning = dict(tuning or {}, fp8_workspace=True)
        if decode_only:
            tuning = dict(tuning or {}, decode_only=True, window_tokens=max_tokens)
        if session is not None:
            self.native = native.Runtime(*arguments, tuning or {}, session)
        else:
            self.native = (
                native.Runtime(*arguments, tuning) if tuning
                else native.Runtime(*arguments)
            )

    def inference_nvfp4(self, layer, x, routes, gates, weights, *, x_scale=None, intermediate_scale=None):
        """Run prepared NVFP4 experts with online block-16 activation quantization."""
        if self.precision != "nvfp4" or self.training:
            raise ValueError("Prepare an NVFP4 inference runtime first")
        if x.shape[0] > self.max_tokens:
            raise ValueError("Activation shape exceeds prepared capacity")
        if x_scale is None:
            x_scale = self.nvfp4_scales.x
        if intermediate_scale is None:
            intermediate_scale = self.nvfp4_scales.intermediate
        if self.nodes == 1:
            return self.native.inference(x, routes, gates, weights, x_scale, intermediate_scale)
        from .nvfp4 import validate_prepared
        window = self.native.windows[0] if hasattr(self.native, "windows") else self.native
        validate_prepared(window.buffer, self.stream.device, x, routes, gates, weights, x_scale, intermediate_scale)
        return self.native._run(x, routes, gates, None, None, prepared=weights, scales=(x_scale, intermediate_scale))

    def prepare_training_weights(self, w1, w2):
        """Publish canonical expert parameters for subsequent train/recompute calls."""
        if self.precision == "fp8" and torch.cuda.get_device_capability(self.stream.device) == (10, 3):
            from .fp8 import prepare_fp8_weights
            return prepare_fp8_weights(w1, w2, training=self.training, die_local=self.die_affinity)
        if self.precision == "nvfp4":
            from .nvfp4 import prepare_training_weights
            scales = self.nvfp4_scales
            return prepare_training_weights(w1, w2, weight_scales=(scales.w1, scales.w2), die_local=self.die_affinity)
        if not self.die_affinity:
            return w1, w2
        from .blackwell_locality import place_rows
        return place_rows((w1, w2))

    def _check(self, x, routes, gates, w1, w2):
        if self.fp8_workspace:
            raise ValueError("Compact FP8 workspace requires forward_fp8 or moe(..., fp8_weights=...)")
        if self.training and torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Runtime must be invoked on its preparation stream")
        if x.ndim != 2 or x.shape[1] != self.hidden or x.shape[0] > self.max_tokens:
            raise ValueError("Activation shape exceeds prepared capacity")
        owned = self.experts // self.world
        w1_shape = (owned, 2 * self.intermediate, self.hidden)
        w2_shape = (owned, self.hidden, self.intermediate)
        packed_nvfp4 = False
        if self.precision == "nvfp4":
            from .blackwell_locality import LocalRows
            from .nvfp4 import NVFP4TrainingMatrix
            packed_nvfp4 = all(isinstance(w, NVFP4TrainingMatrix) for w in (w1, w2))
            if packed_nvfp4 and any(isinstance(w.forward[0], LocalRows) != self.die_affinity for w in (w1, w2)):
                raise ValueError("Prepared weights must match runtime die affinity")
        if self.die_affinity and not packed_nvfp4:
            from .blackwell_locality import LocalRows
            if self.precision != "bf16" or not all(isinstance(w, LocalRows) for w in (w1, w2)):
                raise ValueError("Die affinity requires resident weights prepared before compute")
        elif not packed_nvfp4 and not all(isinstance(w, torch.Tensor) for w in (w1, w2)):
            raise ValueError("Expected a matching pair of expert parameters")
        shapes = ((len(x), self.top_k), (len(x), self.top_k), w1_shape, w2_shape)
        for tensor, shape in zip((routes, gates, w1, w2), shapes):
            if tensor.shape != shape:
                raise ValueError(f"Expected {shape}, got {tuple(tensor.shape)}")
        weight_dtype = torch.bfloat16
        if packed_nvfp4:
            w1, w2 = w1.forward[0], w2.forward[0]
            weight_dtype = torch.int8
        for tensor, dtype in zip(
            (x, routes, gates, w1, w2),
            (
                torch.bfloat16,
                torch.int32,
                torch.float32,
                weight_dtype,
                weight_dtype,
            ),
        ):
            if (
                tensor.dtype != dtype
                or tensor.device != x.device
                or not tensor.is_cuda
                or not tensor.is_contiguous()
            ):
                raise ValueError(f"Expected contiguous CUDA {dtype} on {x.device}")

    def forward(self, x, routes, gates, w1, w2):
        if self.local_exchange is not None:
            tape = self.forward_async(x, routes, gates, w1, w2)
            self.stream.synchronize()
            return tape
        self._check(x, routes, gates, w1, w2)
        return self.native.forward(x, routes, gates, w1, w2)

    def _source_input(self, value, *, allow_strided=False):
        from .fp8 import FP8Tensor

        if isinstance(value, FP8Tensor):
            if value.block_rows != 1 or len(value.shape) != 2:
                raise ValueError("FP8 source requires rowwise quantization")
            data = value.data
            if data.data_ptr() % 16:
                raise ValueError("FP8 source data must be 16-byte aligned")
            if tuple(data.shape) != value.shape:
                raise ValueError("FP8 source must have an unpadded hidden dimension")
            buffers = (data, value.scales)
        else:
            if not isinstance(value, torch.Tensor) or value.dtype != torch.bfloat16:
                raise ValueError("Source must be BF16 or FP8Tensor with explicit row scales")
            data, buffers = value, (value,)
        if (data.ndim != 2 or data.shape[1] != self.hidden
                or data.shape[0] > self.max_tokens or not data.is_cuda
                or (not allow_strided and not data.is_contiguous()) or data.device != self.stream.device):
            raise ValueError("Source shape/device/layout does not match runtime")
        return data, buffers

    def forward_fp8(self, x, routes, gates, weights, *,
                    synchronize=True, retain_backward_state=True,
                    weight_grad_dtype=torch.float32, _placement=None, shared=None):
        """training/decode forward with BF16 or prequantized rowwise FP8Tensor input.

        Prepare weights with weftmoe.fp8.prepare_fp8_weights before this call.
        FP8Tensor inputs require block_rows=1 and finite positive power-of-two
        FP32 scales and 16-byte-aligned data. Data/scales are copied unchanged
        into source packets. External scale values are a caller contract, not checked on the hot
        path (which would require device synchronization). Invalid scales can
        produce nonfinite outputs or additional rounding error in backward.
        Only BF16 inputs are quantized. Backward accepts either input format
        through the usual backward API and still returns BF16 dX.
        """
        from .fp8 import PreparedFP8Weights

        if weight_grad_dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("weight_grad_dtype must be torch.bfloat16 or torch.float32")
        if not isinstance(weights, PreparedFP8Weights):
            raise TypeError("weights must be PreparedFP8Weights")
        if self.training and torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Runtime must be invoked on its preparation stream")
        source, source_buffers = self._source_input(x)
        for value, dtype, shape in (
            (routes, torch.int32, (source.shape[0], self.top_k)),
            (gates, torch.float32, (source.shape[0], self.top_k)),
        ):
            if (value.shape != shape or value.dtype != dtype or not value.is_cuda
                    or value.device != source.device or not value.is_contiguous()):
                raise ValueError(f"Expected contiguous CUDA {dtype} of shape {shape}")
        if (weights.w1.shape != (self.experts // self.world, 2 * self.intermediate, self.hidden)
                or weights.w2.shape != (self.experts // self.world, self.hidden, self.intermediate)
                or weights.w1.scales.device != source.device):
            raise ValueError("Prepared FP8 weights do not match runtime shape/device")
        # Native calls run on the preparation stream. Include preparation of
        # weights and caller-produced inputs in its dependency chain.
        caller = torch.cuda.current_stream(source.device)
        if shared is not None:
            from .shared_expert import SharedBuffers, supported
            if not isinstance(shared, SharedBuffers) or not supported(self, x, (shared.w1, shared.w2)):
                raise ValueError("Unsupported shared FP8 training operands")
        if _placement is not None or shared is not None:
            from .blackwell_fp8 import BlockFP8Runtime
            if not (self.training and type(self.native) is BlockFP8Runtime and self.native.local_return):
                raise ValueError("FP8 placement requires single-node SM103 training")
            return self.native.forward_fp8(x, routes, gates, weights, synchronize, retain_backward_state,
                                           weight_grad_dtype == torch.float32, placement=_placement, shared=shared)
        if caller == self.stream:
            return self.native.forward_fp8(x, routes, gates, weights,
                                           synchronize, retain_backward_state,
                                           weight_grad_dtype == torch.float32)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            for value in (*source_buffers, routes, gates):
                value.record_stream(self.stream)
            tape = self.native.forward_fp8(x, routes, gates, weights,
                                          synchronize, retain_backward_state,
                                          weight_grad_dtype == torch.float32)
        caller.wait_stream(self.stream)
        return tape

    def _backward_input(self, dy):
        if torch.cuda.current_stream() != self.stream:
            raise RuntimeError("Backward must use the preparation stream")
        if not isinstance(dy, torch.Tensor) and torch.cuda.get_device_capability(self.stream.device) == (10, 3):
            raise ValueError("B300 backward requires BF16 dY")
        strided = getattr(self.native, "strided_dy", False) and isinstance(dy, torch.Tensor)
        if isinstance(dy, torch.Tensor) and not strided:
            dy = dy.contiguous()
        self._source_input(dy, allow_strided=strided)
        return dy

    def backward(self, tape, dy):
        """Consume BF16 dY. Hopper FP8 also accepts a rowwise FP8Tensor."""
        if self.local_exchange is not None:
            result = self.backward_async(tape, dy)
            self.stream.synchronize()
            return result
        return self.native.backward(tape, self._backward_input(dy))

    def forward_async(self, x, routes, gates, w1, w2, *, retain_backward_state=True, shared=None, _placement=None):
        """Enqueue FWD, optionally omitting X/AB for checkpoint's no-grad pass."""
        self._check(x, routes, gates, w1, w2)
        if shared is not None:
            from .shared_expert import SharedBuffers, supported
            if not isinstance(shared, SharedBuffers) or not supported(self, x, (shared.w1, shared.w2)):
                raise ValueError("Unsupported shared expert buffers")
        if _placement is not None or shared is not None:
            return self.native.forward_async(
                x, routes, gates, w1, w2, retain_backward_state, shared=shared, placement=_placement
            )
        if self.local_exchange is not None:
            return self.local_exchange.forward(
                routes, (w1, w2),
                lambda image: self.native.forward_async(x, routes, gates, *image, retain_backward_state),
                retain_backward_state=retain_backward_state)
        return self.native.forward_async(
            x, routes, gates, w1, w2, retain_backward_state
        )

    def backward_async(self, tape, dy, *, main_grads=None, overwrite=False):
        """Consume the tape on the preparation stream.

        With main_grads=(fc1_0, ..., fc2_0, ...), accumulate into exclusive
        BF16/FP32 gradient views and return (dx, dg, None, None). Only set
        overwrite on a caller-owned first write. Never alias live inputs.
        """
        if main_grads is not None:
            from .gradient_add import supported
            if not supported(self):
                raise ValueError("Direct dW accumulation requires single-node Blackwell training")
            return self.native.backward_async(tape, self._backward_input(dy),
                                              main_grads=main_grads, overwrite=overwrite)
        if overwrite:
            raise ValueError("overwrite requires main_grads")
        result = self.native.backward_async(tape, self._backward_input(dy))
        return self.local_exchange.finish(tape, result) if self.local_exchange is not None else result

    def drain(self):
        """Finish the pending training call before inspecting or releasing leases."""
        self.native.drain_training()

    def decode_batch(self, max_local_rows: int):
        """Select SM103 dispatch for a collective batch, including graph padding.

        Every rank supplies the SAME upper bound on rows per rank. Zero and
        oversized bounds select streaming. Graphs retain their capture choice.
        """
        if not self.single_node_sm103_inference:
            raise ValueError("decode_batch requires single-node SM103 inference")
        if type(max_local_rows) is not int or max_local_rows < 0:
            raise ValueError("max_local_rows must be a nonnegative integer")
        return self.native.decode_plan.batch(max_local_rows)

    def inference(self, layer, x, routes, gates, w1, w2):
        self._check(x, routes, gates, w1, w2)
        return self.native.graph_forward(
            layer, x, routes, gates, w1, w2, torch.cuda.current_stream().cuda_stream
        )

    def inference_fp8(self, layer, x, routes, gates, weights):
        """Replay a prepared FP8 inference graph, with stable input/scale addresses.

        Warm each layer/token bucket before outer capture. Replacing prepared
        weights requires invalidate_inference_layer and recapture. X may be
        BF16 or rowwise FP8Tensor; source preparation stays inside the decode kernel.
        """
        from .fp8 import PreparedFP8Weights
        if self.training:
            raise ValueError("inference_fp8 requires training=False")
        source, _ = self._source_input(x)
        if not isinstance(weights, PreparedFP8Weights):
            raise TypeError("weights must be PreparedFP8Weights")
        if (weights.w1.shape != (self.experts // self.world, 2 * self.intermediate, self.hidden)
                or weights.w2.shape != (self.experts // self.world, self.hidden, self.intermediate)
                or weights.w1.scales.device != source.device):
            raise ValueError("Prepared FP8 weights do not match runtime")
        for value, dtype in ((routes, torch.int32), (gates, torch.float32)):
            if (value.shape != (source.shape[0], self.top_k) or value.dtype != dtype
                    or value.device != source.device or not value.is_contiguous()):
                raise ValueError("Invalid inference routes/gates")
        if self.precision == "fp8" and torch.cuda.get_device_capability(source.device) == (10, 3):
            self.native.check_graph_inputs(layer, x, routes, gates, weights)
            return self.forward_fp8(x, routes, gates, weights, synchronize=False,
                                    retain_backward_state=False).output
        # A warmed native plan already owns completed weight preparation.
        # Outer capture must not add a dependency on the preparation stream.
        if torch.cuda.is_current_stream_capturing():
            weights._validate_version()
        else:
            weights.wait(training=False)
        return self.native.graph_forward(layer, x, routes, gates,
            weights.w1.data, weights.w2.data, torch.cuda.current_stream().cuda_stream, weights)

    def inference_eager(self, x, routes, gates, w1, w2, *, layer=None):
        """Run changing inputs/routes; an optional layer caches weight descriptors.

        Invalidate before replacing weight addresses. Complete in-place updates
        before submitting inference; BF16 descriptors read the original tensors.
        """
        self._check(x, routes, gates, w1, w2)
        return self.native.eager_inference(
            x, routes, gates, w1, w2, torch.cuda.current_stream().cuda_stream,
            *(() if layer is None else (layer,))
        )

    def invalidate_inference_layer(self, layer):
        """Release all token-bucket plans before replacing a layer's weights.

        Call on every EP rank outside capture, after discarding any outer CUDA
        graphs containing this layer. This waits for in-flight device work.
        Then update weights, warm the layer again, and recapture outer graphs.
        BF16 updates at unchanged addresses do not require invalidation; the
        caller must complete all writes before inference resumes.
        """
        self.native.invalidate_inference_layer(
            layer, torch.cuda.current_stream().cuda_stream
        )

    def inference_eager_async(self, x, routes, gates, w1, w2, *, layer=None):
        """Defer completion; optional layer caches weight descriptors and owners."""
        self._check(x, routes, gates, w1, w2)
        return self.native.eager_inference_async(
            x, routes, gates, w1, w2, torch.cuda.current_stream().cuda_stream,
            *(() if layer is None else (layer,))
        )

    def close(self):
        """Collectively release native CUDA/IPC/GIN storage at a phase boundary."""
        if self.native is None:
            return
        torch.cuda.synchronize()
        self.drain()
        self.native.drain_eager_inference()
        if self.training and self.native.usage()["notify_slots_in_use"]:
            raise RuntimeError("Live backward tapes prevent closing the runtime")
        dist.barrier(group=self.group)
        self.native.retire_peer_mappings()
        self.local_exchange = None
        # No exporter may free its storage while another rank still has an
        # IPC import. This boundary also covers inference graph workspaces.
        dist.barrier(group=self.group)
        self.native = None


class _MoE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, runtime, x, routes, gates, w1, w2, prepared):
        ctx.runtime = runtime
        ctx.save_for_backward(w1, w2)
        ctx.tape = runtime.forward(x, routes, gates, *(prepared or (w1, w2)))
        return ctx.tape.output

    @staticmethod
    def backward(ctx, dy):
        _ = ctx.saved_tensors  # Check the optimizer did not update a live tape.
        dx, dg, dw1, dw2 = ctx.runtime.backward(ctx.tape, dy)
        ctx.tape = None
        ctx.runtime = None
        return None, dx, None, dg, dw1, dw2, None


class _MoEFP8(torch.autograd.Function):
    @staticmethod
    def forward(ctx, runtime, x, routes, gates, w1, w2, weights):
        weights.check_masters(x, w1, w2)
        ctx.runtime = runtime
        ctx.save_for_backward(w1, w2)
        grad_dtype = torch.bfloat16 if w1.dtype == w2.dtype == torch.bfloat16 else torch.float32
        ctx.tape = runtime.forward_fp8(x, routes, gates, weights, weight_grad_dtype=grad_dtype)
        return ctx.tape.output

    @staticmethod
    def backward(ctx, dy):
        w1, w2 = ctx.saved_tensors  # Detect optimizer updates before backward.
        dx, dg, dw1, dw2 = ctx.runtime.backward(ctx.tape, dy)
        ctx.tape = None
        ctx.runtime = None
        return None, dx, None, dg, dw1.to(w1.dtype), dw2.to(w2.dtype), None


def moe(runtime, x, routes, gates, w1, w2, *, fp8_weights=None, prepared_weights=None,
        shared_weights=None, shared_gate_weight=None, fuse_shared=True, shared_trace=None, invariant_shared=False):
    """Apply routed MoE, optionally adding one local bias-free shared SwiGLU.

    shared_weights are canonical [2J,H] and [H,J]. A [1,H] weight gates
    the shared output with sigmoid(X @ weight.T). Unsupported schedules
    and fuse_shared=False use an ordinary dense shared branch. Set invariant_shared
    to use the fixed-reduction TP1 branch instead of the fused/dense selector.
    """
    if torch.is_grad_enabled() and not runtime.training:
        raise ValueError("Autograd requires a runtime prepared with training=True")
    if prepared_weights is not None:
        from .fp8 import PreparedFP8Weights
        if isinstance(prepared_weights, PreparedFP8Weights):
            if fp8_weights is not None:
                raise ValueError("Pass one prepared FP8 weight version")
            fp8_weights = prepared_weights
    if shared_weights is not None:
        from . import shared_expert
        shared_expert.validate(x, shared_weights, shared_gate_weight)
        if invariant_shared:
            if shared_trace is not None:
                raise ValueError("Invariant shared projections do not support fused traces")
            if getattr(runtime, 'shared_stream', None) is not None:
                # Create the view on the caller stream so both paths into a
                # leaf's AccumulateGrad run there, even on the first forward.
                shared_x = x.view_as(x) if torch.is_grad_enabled() and x.requires_grad and x.is_leaf else x
                routed, shared = shared_expert.concurrent_invariant(
                    runtime.shared_stream,
                    lambda: shared_expert.invariant_dense(shared_x, *shared_weights, gate_weight=shared_gate_weight),
                    lambda: moe(runtime, x, routes, gates, w1, w2, fp8_weights=fp8_weights,
                                prepared_weights=None if fp8_weights is not None else prepared_weights),
                )
                return routed + shared
            shared = shared_expert.invariant_dense(x, *shared_weights, gate_weight=shared_gate_weight)
            routed = moe(runtime, x, routes, gates, w1, w2, fp8_weights=fp8_weights,
                         prepared_weights=None if fp8_weights is not None else prepared_weights)
            return routed + shared
        fused = False
        if ((fp8_weights is not None) == (getattr(runtime, "precision", "bf16") == "fp8")
                and shared_expert.training_backend(runtime, x)):
            prepared = fp8_weights if fp8_weights is not None else prepared_weights
            routed, shared, fused = shared_expert.training(
                runtime, x, routes, gates, w1, w2, shared_weights, prepared, shared_trace, fuse_shared
            )
        else:
            if shared_trace is not None:
                raise ValueError("A shared trace requires fused execution")
            shared = shared_expert.dense(x, *shared_weights)
            routed = moe(runtime, x, routes, gates, w1, w2, fp8_weights=fp8_weights,
                         prepared_weights=None if fp8_weights is not None else prepared_weights)
        return shared_expert.merge(x, routed, shared, shared_gate_weight, fused=fused)
    if shared_gate_weight is not None or shared_trace is not None or invariant_shared:
        raise ValueError("Shared gate, trace and invariant_shared require shared weights")
    if fp8_weights is not None:
        return _MoEFP8.apply(runtime, x, routes, gates, w1, w2, fp8_weights)
    return _MoE.apply(runtime, x, routes, gates, w1, w2, prepared_weights)
