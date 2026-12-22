"""Validated destinations for single-node Blackwell training weight gradients."""

import torch


def supported(runtime):
    """Trainable single-node backends with a direct BF16 contribution."""
    if not runtime.training or runtime.nodes != 1:
        return False
    from .blackwell import BlackwellRuntime
    from .blackwell_fp8 import BlockFP8Runtime
    from .nvfp4 import NVFP4Runtime
    return type(runtime.native) is {
        "bf16": BlackwellRuntime, "fp8": BlockFP8Runtime, "nvfp4": NVFP4Runtime,
    }.get(runtime.precision)


class UnsupportedDestinations(ValueError):
    """Raised before any dW work is enqueued. Safe to run the ordinary path."""


def destinations(grads, experts, hidden, intermediate, device, overwrite):
    """FC1 then FC2 in canonical expert order, independent of DDP bucket order."""
    if not isinstance(grads, (list, tuple)) or len(grads) != 2 * experts or not experts:
        raise UnsupportedDestinations("Expected one main_grad for each local FC1 and FC2")
    if type(overwrite) is not bool:
        raise TypeError("overwrite must be a boolean")
    if not isinstance(grads[0], torch.Tensor):
        raise ValueError("Missing main_grad")
    dtype = grads[0].dtype
    supported = dtype in (torch.float32, torch.bfloat16)
    size = grads[0].element_size()
    shapes = ((2 * intermediate, hidden), (hidden, intermediate))
    ranges, pointers = [], [int(overwrite)]
    for j, grad in enumerate(grads):
        if (not isinstance(grad, torch.Tensor) or grad.device != device or grad.shape != shapes[j >= experts]
                or grad.requires_grad or grad.layout != torch.strided or grad.is_neg() or grad.is_inference()
                or not grad.is_floating_point()):
            raise ValueError("Invalid main_grad shape, dtype, layout, device or autograd state")
        contiguous = grad.is_contiguous()
        extent = (grad.numel() if contiguous else
                  1 + sum((n - 1) * stride for n, stride in zip(grad.shape, grad.stride())))
        elem = grad.element_size()
        if grad.untyped_storage().nbytes() < (grad.storage_offset() + extent) * elem:
            raise RuntimeError("Restore main_grad storage before backward")
        address = grad.data_ptr()
        if not address:
            raise ValueError("Empty main_grad storage")
        supported = supported and grad.dtype == dtype and contiguous and address % 16 == 0
        pointers.append(address)
        ranges.append((address, address + elem * extent))
    ranges.sort()
    if any(a[1] > b[0] for a, b in zip(ranges, ranges[1:])):
        raise ValueError("Overlapping main_grad views")
    if not supported:
        raise UnsupportedDestinations("Expected aligned, contiguous FP32 or BF16 main_grad views")
    return size, pointers


def managed_parameters(model, layer, parameters):
    """Only the ordinary Megatron AccumulateGrad hook can consume dummy grads."""
    from megatron.core.distributed import DistributedDataParallel

    if (type(model) is not DistributedDataParallel
            or getattr(layer.config, "cuda_graph_impl", "none") not in ("none", None)
            or getattr(layer.config, "delay_wgrad_compute", False)
            or getattr(model.ddp_config, "delay_wgrad_compute", False)
            or len(set(parameters)) != len(parameters)):
        return ()
    if any(p not in model.param_to_bucket_group or p.dtype != torch.bfloat16 or not p.is_leaf
           or getattr(p, "is_gtp_weight_remat", False) or getattr(p, "skip_backward_post_hook", False)
           or getattr(p, "shared", False) for p in parameters):
        return ()
    return tuple(parameters)


def executing_leaves(ctx, parameters, *, offset=0):
    """Select only the routed AccumulateGrad nodes scheduled by this graph task.

    A partial backward or autograd.grad must return real dW. The latter can
    query a leaf without executing its post-hook. Use the same engine API as
    torch.autograd.graph.register_multi_grad_hook, failing closed if absent.
    """
    execute = getattr(torch._C, "_will_engine_execute_node", None)
    if execute is None or not parameters:
        return ()
    # _Routed's first three tensor inputs are x, routes and gates.
    nodes = ctx.next_functions[3 + offset:3 + offset + len(parameters)]
    try:
        return tuple(p for p, (node, _) in zip(parameters, nodes, strict=True)
                     if node is not None and execute(node))
    except RuntimeError:
        # The engine rejects queries on leaves requested by autograd.grad.
        return ()


def eligible(parameters):
    # Check live attributes on each microbatch. DDP can rebind storage.
    return all(p.requires_grad and p.grad is None and type(getattr(p, "grad_added_to_main_grad", None)) is bool
               and not getattr(p, "zero_out_wgrad", False)
               and not getattr(p, "overwrite_main_grad", False)
               and not p._backward_hooks and not p._post_accumulate_grad_hooks for p in parameters)


def dummy_gradients(parameters):
    # As in TE, use distinct detached tensor objects over one buffer per
    # shape. The AccumulateGrad post-hook consumes only the ready signal.
    buffers = {}
    for p in parameters:
        if p.shape not in buffers:
            buffers[p.shape] = torch.empty(p.shape, device=p.device, dtype=p.dtype)
        yield buffers[p.shape].detach()
