"""Resident expert weights for SGLang serving and weight updates."""

from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from inspect import signature
from threading import RLock
from weakref import ReferenceType, WeakKeyDictionary, WeakSet, ref

import torch

from . import blackwell_locality as locality
from .blackwell import _validate_expert_weights

_layers = WeakKeyDictionary()
_inactive = WeakSet()
_OPAQUE_UPDATE = object()
_load_wrapper = None
_replay_wrapper = None
_export_views = ContextVar("weftmoe_sglang_export_views", default=False)


@dataclass(frozen=True)
class _StateLoad:
    # A strict load is responsible for the whole root, including ordinary
    # parameters and buffers. Non-strict updates can target a named subset.
    root: ReferenceType
    keys: frozenset[str] | None


class _ExpertWeights:
    def __init__(self, layer, scales=None, *, die_local=None):
        self.storage = (layer.w13_weight.detach(), layer.w2_weight.detach())
        _validate_expert_weights(*self.storage)
        self.scales = scales
        self.die_local = die_local
        self.nvfp4 = None
        self.wire_current = False
        self.wire_buffers = None
        self.local_weights = [None, None]
        self.active = False
        self.pending_shards = False
        self.failed_shards = set()
        self.failed_updates = set()
        self.canonical_depth = 0
        self.loader_lock = RLock()

    @property
    def shards_ready(self):
        return self.pending_shards and not (self.failed_shards or self.failed_updates or self.canonical_depth)

    def canonical_copy(self):
        return tuple(p.clone() for p in self.storage)

    @torch.inference_mode()
    def move_nvfp4(self, device):
        # Only ordinary allocations migrate when the worker discards its graphs.
        weights = self.nvfp4
        if weights is not None and isinstance(weights.fc1[0], torch.Tensor):
            for tensor in (*weights.fc1, *weights.fc2):
                if tensor.device != device:
                    tensor.data = tensor.to(device)

    @torch.inference_mode()
    def publish(self, layer):
        if self.active:
            return
        if self.canonical_depth or self.failed_updates or self.failed_shards:
            raise RuntimeError("Complete or retry the BF16 weight update before inference")
        params = (layer.w13_weight, layer.w2_weight)
        _validate_expert_weights(*params)
        if any(p.shape != buf.shape or p.device != buf.device for p, buf in zip(params, self.storage)):
            raise ValueError("Reloaded BF16 experts must match the serving shape and device")
        inplace = [p.data_ptr() == buf.data_ptr() for p, buf in zip(params, self.storage)]
        # A replacement parameter may be another slice of a flattened allocation.
        # Only disjoint replacements can be copied directly back to the graph address.
        for p, same in zip(params, inplace):
            if not same and any(
                p.data_ptr() < buf.data_ptr() + buf.nbytes and buf.data_ptr() < p.data_ptr() + p.nbytes
                for buf in self.storage
            ):
                raise ValueError("Reloaded BF16 experts partially overlap serving storage")
        self.move_nvfp4(params[0].device)
        if self.scales is None:
            locality.place_rows(params, self.local_weights)
        elif not self.wire_current:
            from .nvfp4 import prepare_nvfp4_weights
            self.nvfp4 = prepare_nvfp4_weights(
                *params, weight_scales=self.scales, die_local=self.die_local, out=self.nvfp4
            )
        for p, buf, same in zip(params, self.storage, inplace):
            if not same:
                buf.copy_(p)
                p.data = buf
        self.active = True
        self.pending_shards = False
        _inactive.discard(self)

    @torch.inference_mode()
    def invalidate(self):
        if self.active:
            self.active = False
            _inactive.add(self)
        self.pending_shards = False


@torch.no_grad()
def prepare_layer(layer, scales=None, *, die_local=None):
    if layer not in _layers:
        weights = _ExpertWeights(layer, scales, die_local=die_local)
        weights.publish(layer)
        _layers[layer] = weights
        if not getattr(layer, "_weftmoe_state_hooks", False):
            layer.register_state_dict_post_hook(_save_state)
            layer._weftmoe_state_hooks = True
        _install_state_loader()
        _install_graph_replay()


def serving_weights(layer):
    weights = _layers.get(layer)
    if weights is not None and weights.shards_ready:
        prepare_for_replay()
    if weights is None or not weights.active:
        raise RuntimeError("Prepare expert weights before compute and finish any weight update or suspension")
    return weights.nvfp4 if weights.scales is not None else tuple(weights.local_weights)


def _save_state(layer, state, prefix, metadata):
    weights = _layers.get(layer)
    if weights is None:
        return
    keys = (prefix + "w13_weight", prefix + "w2_weight")
    if weights.active:
        state[keys[0]], state[keys[1]] = weights.canonical_copy()
    elif not _export_views.get():
        for key in keys:
            state[key] = state[key].clone()


def checkpoint_loader(method):
    loader_signature = signature(method)

    def shard_key(layer, args, kwargs):
        bound = loader_signature.bind(layer, *args, **kwargs)
        bound.apply_defaults()
        call = bound.arguments
        return call["weight_name"], call["shard_id"], call.get("expert_id")

    @wraps(method)
    def load(layer, *args, **kwargs):
        weights = _layers.get(layer)
        if weights is None:
            return method(layer, *args, **kwargs)
        # Parallel readers can load one layer, and fused loaders can delegate
        # to another loader on the same thread.
        with weights.loader_lock:
            standalone = weights.active or weights.pending_shards
            if weights.active:
                device = weights.storage[0].device
                torch.cuda.synchronize(device)
                weights.invalidate()
            weights.pending_shards = False
            weights.wire_current = False
            try:
                result = method(layer, *args, **kwargs)
            except BaseException:
                weights.failed_shards.add(shard_key(layer, args, kwargs))
                raise
            else:
                if weights.failed_shards:
                    weights.failed_shards.discard(shard_key(layer, args, kwargs))
                return result
            finally:
                weights.pending_shards = standalone
                if weights.shards_ready:
                    torch.cuda.synchronize(weights.storage[0].device)
                    weights.publish(layer)
                    torch.cuda.synchronize(weights.storage[0].device)

    return load


def prepare_for_replay():
    if _inactive:
        if not all(w.shards_ready for w in _inactive):
            raise RuntimeError("Expert weights are unavailable during a weight update or suspension")
        prepare_all()


def _install_graph_replay():
    # Draft and piecewise runners can replay CUDAGraph directly without going
    # through ModelRunner or the decode/prefill executor.
    global _replay_wrapper
    if _replay_wrapper is not None:
        return
    original = torch.cuda.CUDAGraph.replay

    @wraps(original)
    def replay(graph, *args, **kwargs):
        if _inactive:
            prepare_for_replay()
        return original(graph, *args, **kwargs)

    _replay_wrapper = torch.cuda.CUDAGraph.replay = replay


def _install_state_loader():
    # PyTorch passes strict=True to every recursive pre-hook, even when the
    # caller passed strict=False. Only the root call sees the final outcome.
    global _load_wrapper
    if _load_wrapper is not None:
        return
    original = torch.nn.Module.load_state_dict

    @wraps(original)
    def load(root, state_dict, strict=True, *args, **kwargs):
        if not _layers or not isinstance(state_dict, Mapping):
            return original(root, state_dict, strict, *args, **kwargs)
        owners = [(layer, _layers[layer]) for layer in root.modules() if layer in _layers]
        if not owners:
            return original(root, state_dict, strict, *args, **kwargs)
        key = _StateLoad(ref(root), None if strict else frozenset(state_dict))
        repairs = [
            (weights, failure)
            for _, weights in owners
            for failure in weights.failed_updates
            if isinstance(failure, _StateLoad) and failure.root() is root
        ]
        with _canonical_access(owners, key):
            result = original(root, state_dict, strict, *args, **kwargs)
        # The root and its CUDA copies have committed. A child or sibling can
        # never certify this load. A complete retry also repairs partial loads.
        if repairs:
            loaded = state_dict.keys() - set(result.missing_keys) - set(result.unexpected_keys)
            for weights, failure in repairs:
                if not result.missing_keys or (failure.keys is not None and failure.keys <= loaded):
                    weights.failed_updates.discard(failure)
        for layer, weights in owners:
            if weights.shards_ready:
                weights.publish(layer)
        if owners:
            torch.cuda.synchronize()
        return result

    _load_wrapper = torch.nn.Module.load_state_dict = load


@torch.no_grad()
def restore_all():
    if _layers:
        torch.cuda.synchronize()
        for weights in list(_layers.values()):
            weights.invalidate()


@torch.no_grad()
def prepare_all():
    if _layers:
        torch.cuda.synchronize()
    for layer, weights in list(_layers.items()):
        weights.publish(layer)
    if _layers:
        torch.cuda.synchronize()


def _update_key(name, arguments):
    # Use only declared destinations. Never retain uploaded tensors in a failed
    # batch key or consume a one-shot iterator to identify a retry.
    names = arguments.get("names")
    tensors = arguments.get("named_tensors")
    if isinstance(tensors, (tuple, list)):
        names = [n for n, _ in tensors]
    elif isinstance(tensors, dict) and isinstance(tensors.get("metadata"), (tuple, list)):
        names = [entry["name"] if isinstance(entry, dict) else entry.name for entry in tensors["metadata"]]
    if isinstance(names, (tuple, list)):
        return name, arguments.get("load_format"), tuple(sorted(names))
    if name == "update_weights_from_disk" and arguments.get("weight_name_filter") is None:
        return name, arguments.get("model_path")
    return _OPAQUE_UPDATE


def weight_api(method, *, writes):
    method_signature = signature(method)
    synchronous_save = method.__name__ in ("save_remote_model", "save_sharded_model")

    @wraps(method)
    def call(*args, **kwargs):
        if not _layers:
            return method(*args, **kwargs)
        key = _update_key(method.__name__, method_signature.bind(*args, **kwargs).arguments) if writes else None
        with _canonical_access(list(_layers.items()), key, defer_publish=writes) as reject:
            if synchronous_save:
                token = _export_views.set(True)
                try:
                    return method(*args, **kwargs)
                finally:
                    _export_views.reset(token)
            result = method(*args, **kwargs)
            if writes and (result is False or (isinstance(result, tuple) and result and result[0] is False)):
                reject()
            return result

    return call


@contextmanager
def _canonical_access(owners, key, recover=False, *, defer_publish=False):
    serving = [(owner, w) for owner, w in owners if w.active or w.pending_shards]
    # Track suspended layers too. A failed write during offload must still
    # prevent resume from publishing a mixture of old and new parameters.
    previous = {}
    rejected = False

    def reject():
        nonlocal rejected
        rejected = True

    try:
        if owners:
            torch.cuda.synchronize()
            for _, w in serving:
                if w.active:
                    w.invalidate()
                else:
                    w.pending_shards = False
        for _, w in owners:
            w.canonical_depth += 1
            if key is not None:
                w.wire_current = False
            if recover:
                previous[w] = w.failed_updates, w.failed_shards
                w.failed_updates, w.failed_shards = set(), set()
            elif key is not None and key is not _OPAQUE_UPDATE and not isinstance(key, _StateLoad):
                w.failed_updates.discard(key)
        try:
            yield reject
            if recover and any(w.failed_updates or w.failed_shards for _, w in owners):
                raise RuntimeError("BF16 recovery contains an incomplete weight update")
            if owners and key is not None and not rejected:
                # A transfer can report its CUDA error only at synchronization.
                # Wait before committing its version, including during offload.
                torch.cuda.synchronize()
        except BaseException:
            reject()
            raise
        finally:
            for _, w in owners:
                w.canonical_depth -= 1
                if rejected and key is not None:
                    w.failed_updates.add(key)
                    if recover:
                        old_updates, old_shards = previous[w]
                        w.failed_updates.update(old_updates)
                        w.failed_shards.update(old_shards)
    finally:
        # A suspended worker publishes on resume. Nested updates publish at outer commit.
        for _, w in serving:
            if not w.active:
                w.pending_shards = True
        if serving and not defer_publish and (not rejected or key is None):
            if key is None:
                torch.cuda.synchronize()
            for owner, w in serving:
                if w.shards_ready:
                    w.publish(owner)
            torch.cuda.synchronize()


@contextmanager
def canonical_weights(layer=None, *, recover=False):
    """Expose canonical weights. recover=True certifies a complete reload or rollback on successful exit."""
    if layer is None:
        owners = list(_layers.items())
    else:
        scope = set(layer.modules())
        owners = [(owner, w) for owner, w in _layers.items() if owner in scope]
        if recover and any(
            isinstance(failure, _StateLoad) and failure.root() not in scope
            for _, weights in owners for failure in weights.failed_updates
        ):
            raise RuntimeError("Recover the entire root module whose checkpoint load failed")
    with _canonical_access(owners, _OPAQUE_UPDATE, recover):
        yield


def close():
    global _load_wrapper, _replay_wrapper
    restore_all()
    _layers.clear()
    _inactive.clear()
    if torch.nn.Module.load_state_dict is _load_wrapper:
        torch.nn.Module.load_state_dict = _load_wrapper.__wrapped__
        _load_wrapper = None
    if torch.cuda.CUDAGraph.replay is _replay_wrapper:
        torch.cuda.CUDAGraph.replay = _replay_wrapper.__wrapped__
        _replay_wrapper = None
