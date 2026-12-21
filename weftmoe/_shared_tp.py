"""Sequence-parallel shared experts.

The TP8 fused SwiGLU path follows TE's sequence-parallel row collectives.
Other TP schedules gather the weights and reduce their gradients instead.
"""
import torch
import torch.distributed as dist


STORAGE_WIDTH = 128


def row_parallel(runtime, group, fused_activation):
    return (group is not None and group.size() == 8 and fused_activation
            and runtime.nodes == 1 and runtime.precision in ("bf16", "fp8")
            and runtime.intermediate in (512, 1024))


def gather_rows(group, local):
    """Gather in TP rank order. Keep one real storage row per rank for empty SP."""
    rows, h = local.shape
    src = local.contiguous() if rows else local.new_zeros((1, h))
    full = src.new_empty((group.size() * len(src), h))
    dist.all_gather_into_tensor(full, src, group=group)
    return full


def scatter_rows(group, full):
    """Sum partial BF16 rows before the separate gate or input gradient edge."""
    rows, h = full.shape
    size = group.size()
    if rows % size:
        raise ValueError("Shared row count must be divisible by TP size")
    src = full.contiguous() if rows else full.new_zeros((size, h))
    local = src.new_empty((len(src) // size, h))
    dist.reduce_scatter_tensor(local, src, group=group)
    return local[:rows // size]


def pad_weights(w1, w2):
    h, j = w2.shape
    if j not in (64, STORAGE_WIDTH) or w1.shape != (2 * j, h):
        raise ValueError("Expected TP8 shared [2J,H] and [H,J] with J=64 or 128")
    if j == STORAGE_WIDTH:
        return w1.contiguous(), w2.contiguous()
    # Padding FC1 as one matrix would shift up into the gate half.
    first = w1.new_zeros((2, STORAGE_WIDTH, h))
    first[:, :j].copy_(w1.reshape(2, j, h))
    second = w2.new_zeros((h, STORAGE_WIDTH))
    second[:, :j].copy_(w2)
    return first.view(2 * STORAGE_WIDTH, h), second


def unpack_saved(saved):
    """Undo gate/up padding only after the kernel has populated the tape."""
    x, w1, w2, ab, mid = saved
    j = w2.size(1)
    if j != STORAGE_WIDTH:
        ab = ab.view(len(x), 2, STORAGE_WIDTH)[:, :, :j].contiguous().view(len(x), 2 * j)
        mid = mid[:, :j].contiguous()
    return x, w1, w2, ab, mid


def pack_shards(w1, w2):
    """[P,2J/P,H] and [P,H,J/P] to canonical [2J,H] and [H,J]."""
    p, width, h = w1.shape
    first = w1.view(p, 2, width // 2, h).transpose(0, 1).reshape(p * width, h)
    second = w2.transpose(0, 1).reshape(h, -1)
    return first, second


def split_gradient(index, dw, size):
    if index == 0:
        return dw.view(2, size, -1, dw.size(1)).transpose(0, 1).contiguous().view(size, -1)
    return dw.view(dw.size(0), size, -1).transpose(0, 1).contiguous().view(size, -1)


def gather(layer, weights):
    if layer.config.tensor_model_parallel_size == 1:
        return weights
    group = layer.tp_group
    # One all-gather for both matrices. Within a TP shard gate precedes up.
    w1, w2 = weights
    flat = torch.cat((w1.flatten(), w2.flatten()))
    full = flat.new_empty((group.size(), flat.numel()))
    dist.all_gather_into_tensor(full.view(-1), flat, group=group)
    first, second = full.split([w1.numel(), w2.numel()], dim=1)
    return pack_shards(first.view(-1, *w1.shape), second.view(-1, *w2.shape))


def reduce(group, index, dw):
    # Fix the reduction dtype for the entire TP group, even on a local DDP
    # fallback or an empty shard. Never reduce the router's or gate's dX here.
    shards = split_gradient(index, dw.float(), group.size())
    out = shards.new_empty(shards.size(1))
    dist.reduce_scatter_tensor(out, shards.view(-1), group=group)
    return out.view(-1, dw.size(1)) if index == 0 else out.view(dw.size(0), -1)
