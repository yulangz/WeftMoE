"""Blackwell training checkpoints and fused backward."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
import triton
import triton.language as tl


@dataclass(eq=False)
class Tape:
    output: torch.Tensor
    state: tuple | None = None


@triton.jit
def _ordinals(Sorted, Permutation, Bounds, Dest, n, experts: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    expert = tl.load(Sorted + j, j < n, 0)
    slot = tl.load(Permutation + j, j < n, 0)
    start = tl.load(Bounds + tl.minimum(tl.maximum(0, expert), experts))
    tl.store(Dest + slot, j - start, j < n)


@triton.jit
def _clear_padding(X, XS, AB, Gates, Origins, Ends, Counts, H: tl.constexpr, I2: tl.constexpr,
                   ALIGN: tl.constexpr, BLOCK: tl.constexpr):
    expert = tl.program_id(0)
    worker = tl.program_id(1)
    end = tl.load(Ends + expert).to(tl.int64)
    previous = tl.load(Ends + expert - 1, expert > 0, 0).to(tl.int64)
    start = previous + tl.load(Counts + expert)
    rows = (end - start).to(tl.int32)
    if worker == 0:
        row = tl.arange(0, ALIGN)
        tl.store(Gates + start + row, 0, row < rows)
        tl.store(Origins + start + row, -1, row < rows)
    if XS is not None:
        # The FC1 writer handles the partial group. Clear only whole unused groups,
        # including the reduction panel allocated to an expert with no tokens.
        groups = rows // 16
        for base in range(worker * BLOCK, groups * H, tl.num_programs(1) * BLOCK):
            ix = base + tl.arange(0, BLOCK)
            token = end - (ix // H + 1) * 16
            c = ix % H
            panel = token // 128 * (H // 128) + c // 128
            g = token % 128 // 16
            tl.store(X.to(tl.pointer_type(tl.uint64)) + panel * 1024 + c % 128 * 8 + g, 0, ix < groups * H)
            sf = (g // 4 * 128 + c % 32 * 4 + c % 128 // 32) * 4 + g % 4
            tl.store(XS + panel * 1024 + sf, 0, ix < groups * H)
    width: tl.constexpr = max(H, I2) if XS is None else I2
    for block in range(worker * BLOCK, rows * width, tl.num_programs(1) * BLOCK):
        offset = block + tl.arange(0, BLOCK)
        if XS is None:
            tl.store(X + start * H + offset, 0, offset < rows * H)
        tl.store(AB + start * I2 + offset, 0, offset < rows * I2)


def _source_ordinals(routes, num_experts):
    # Stable source slots make both the rank-interleaved owner rows and the
    # K reduction for each expert weight gradient independent of CTA arrival.
    ids, permutation = routes.reshape(-1).int().sort(stable=True)
    experts = torch.arange(num_experts + 1, device=routes.device, dtype=torch.int32)
    bounds = torch.searchsorted(ids, experts, out_int32=True)
    ordinals = torch.empty_like(ids)
    if ids.numel():
        _ordinals[(triton.cdiv(ids.numel(), 256),)](ids, permutation, bounds, ordinals, ids.numel(), num_experts, 256)
    return ordinals, bounds


def checkpoint_routes(routes, group, experts, alignment):
    ordinals, bounds = _source_ordinals(routes, experts)
    counts = bounds.diff()
    dist.all_reduce(counts, group=group)
    local = counts.chunk(group.size())[group.rank()]
    padded = ((local + alignment - 1) // alignment) * alignment
    # Give idle experts a valid reduction tile for dW.
    padded = padded.clamp_min(alignment)
    ends = padded.cumsum(0, dtype=torch.int32)
    starts = ends - padded
    return ordinals, bounds, local, starts, ends


def checkpoint(buffer, tokens, device, alignment):
    ordinals, bounds, local, starts, ends = checkpoint_routes(
        buffer.topk_idx[:tokens], buffer.group, buffer.num_experts, alignment
    )
    rows = int(ends[-1])
    # The fused forward writes each live row. Block quantization and wGrad
    # consume the padded reduction extent, including an entire tile for idle experts.
    if buffer.fp4:
        x = torch.empty(rows, buffer.hidden // 16 * 9, device=device, dtype=torch.uint8)
    else:
        x = torch.empty(rows, buffer.hidden, device=device, dtype=torch.bfloat16)
    ab = torch.empty(rows, 2 * buffer.intermediate_hidden, device=device, dtype=torch.bfloat16)
    gates = torch.empty(rows, device=device)
    origins = torch.empty((rows,), device=device, dtype=torch.int32)
    xs = x.view(-1)[rows * (buffer.hidden // 2):] if buffer.fp4 else None
    _clear_padding[(len(local), 32)](x, xs, ab, gates, origins, ends, local, buffer.hidden,
                                    2 * buffer.intermediate_hidden, alignment, 1024)
    return (ordinals, bounds, starts, x, ab, gates, origins), ends


def gradients(runtime, tape, dy):
    if tape not in runtime.tapes or tape.state is None:
        raise RuntimeError("Backward requires a live training tape from this runtime")
    routes, w1, w2, x, ab, gates, origins, ends = tape.state
    if (
        dy.dtype != torch.bfloat16
        or dy.shape != tape.output.shape
        or dy.device != x.device
    ):
        raise ValueError("Backward requires BF16 dY matching the forward output")
    from .blackwell_cutlass import fused_backward

    result = fused_backward(runtime, w1, w2, x, ab, gates, origins, ends, dy=dy, routes=routes)
    tape.state = None
    runtime.tapes.discard(tape)
    return result
