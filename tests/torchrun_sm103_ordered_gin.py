"""Compare a GIN training step to direct slots and to independent EP8 decode."""

import argparse
from datetime import timedelta
import os
from unittest.mock import patch

import torch
import torch.distributed as dist

from weftmoe.fp8 import prepare_fp8_weights
from weftmoe.nvfp4 import NVFP4Scales, prepare_nvfp4_weights
from weftmoe.runtime import TensorRuntime, moe
from weftmoe.shared_expert import invariant_dense


def replicate_for_decode(weight):
    """Give each eight-rank team a full copy, partitioned by logical expert."""
    rank, world = dist.get_rank(), dist.get_world_size()
    nodes = world // 8
    send = torch.cat([weight] * nodes)
    out = torch.empty_like(send)
    dist.all_to_all_single(out, send,
                           [len(weight) if p // nodes == rank % 8 else 0 for p in range(world)],
                           [len(weight) if p % 8 == rank // nodes else 0 for p in range(world)])
    return out


def compare(label, actual, expected):
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    errors = torch.stack([
        (~torch.isfinite(actual)).sum(),
        (actual.contiguous().view(torch.uint8) != expected.contiguous().view(torch.uint8)).sum(),
    ])
    dist.all_reduce(errors)
    if errors.any():
        raise AssertionError(f"{label} nonfinite / differing bytes = {errors.tolist()}")


def check_other_batch(runtime, inputs, masters, packed, shared, expected, dy):
    """Move one row across nodes, change its position, partners and local skew."""
    rank, world = dist.get_rank(), dist.get_world_size()

    def from_peer(t):
        gathered = t.new_empty((world, t.size(1)))
        dist.all_gather_into_tensor(gathered, t.detach()[:1].contiguous())
        return gathered[(rank + 8) % world]

    # Keep the target's fields tied together. Change the other rows without
    # transferring any weights or relying on the previous physical slots.
    x, ids, gates = [t.detach().flip(0) for t in inputs]
    ids[:len(ids) // 2, 1:] = -1
    for dst, src in zip((x, ids, gates), inputs, strict=True):
        dst[-1].copy_(from_peer(src))
    target = from_peer(expected)
    x.requires_grad_()
    gates.requires_grad_()
    y = moe(runtime, x, ids, gates, *masters, prepared_weights=packed, shared_weights=shared, invariant_shared=True)
    compare("same token in another batch", y[-1], target)
    # Consume the tape. Weight gradients deliberately depend on the new batch.
    torch.autograd.grad(y, (x, gates, *masters, *shared), dy)


def train(config, inputs, initial, shared, dy, capacity, *, reference=False):
    world = dist.get_world_size()
    group = dist.group.WORLD
    # Exercise the boundary fallback with identical inputs, without a public
    # policy switch or a second implementation in the training hot path.
    kwargs = dict(training=True, group=group, max_tokens=capacity,
                  max_rows=capacity * world * config["top_k"])
    if reference:
        with patch("weftmoe.runtime._ordered_gin", return_value=False):
            runtime = TensorRuntime(**config, **kwargs)
    else:
        runtime = TensorRuntime(**config, **kwargs)
        assert runtime.native.relay or runtime.native.ordered_return
        if config["precision"] == "nvfp4":
            assert (runtime.local_exchange is not None) == runtime.die_affinity
    x, ids, gates = inputs
    w1, w2 = [t.clone().requires_grad_() for t in initial]
    result = []
    swapped = torch.zeros((), dtype=torch.int64, device=x.device)
    try:
        for step in range(2):
            packed = runtime.prepare_training_weights(w1, w2)
            y = moe(runtime, x, ids, gates, w1, w2, prepared_weights=packed,
                    shared_weights=shared, invariant_shared=True)
            grads = torch.autograd.grad(y, (x, gates, w1, w2, *shared), dy)
            result.append((y.detach(), *grads))
            if runtime.local_exchange is not None:
                swapped += (runtime.local_exchange.last_moves >= 0).sum()
            if step == 0:
                if not reference:
                    check_other_batch(runtime, inputs, (w1, w2), packed, shared, y, dy)
                with torch.no_grad():
                    w1.add_(grads[2], alpha=-0.01)
                    w2.add_(grads[3], alpha=-0.01)
        dist.all_reduce(swapped)
        if runtime.local_exchange is not None and not swapped.item():
            raise AssertionError("Skewed input should trigger an expert exchange")
        return result, (w1.detach(), w2.detach())
    finally:
        runtime.close()


@torch.no_grad()
def decode(config, inputs, params, shared, group):
    x, ids, gates = inputs
    runtime = TensorRuntime(**config, group=group, training=False, max_tokens=128,
                            max_rows=128 * 8 * config["top_k"], decode_max_tokens=128)
    try:
        weights = [replicate_for_decode(t) for t in params]
        fp8 = config["precision"] == "fp8"
        if fp8:
            packed = prepare_fp8_weights(*weights, training=False, die_local=runtime.die_affinity)
        else:
            scales = runtime.nvfp4_scales
            packed = prepare_nvfp4_weights(*weights, weight_scales=(scales.w1, scales.w2),
                                          die_local=runtime.die_affinity)
        result = []
        for rows in zip(x.split(128), ids.split(128), gates.split(128), strict=True):
            with runtime.decode_batch(128):
                if fp8:
                    out = runtime.forward_fp8(*rows, packed, retain_backward_state=False).output
                else:
                    out = runtime.inference_nvfp4(0, *rows, packed)
            result.append(out + invariant_dense(rows[0], *shared))
        return torch.cat(result)
    finally:
        runtime.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--precision", choices=["nvfp4", "fp8"], default="nvfp4")
    parser.add_argument("--capacity", type=int, choices=[4096, 4097, 8192, 8193, 20480, 32768], default=8192)
    parser.add_argument("--cross-split", action="store_true",
                        help="Cross the default NVFP4 pipeline split with a short second window on every rank")
    args = parser.parse_args()
    if args.cross_split and args.precision != "nvfp4":
        parser.error("--cross-split requires --precision nvfp4")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=15))
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world in (16, 32) and rank % 8 == device.index
    nodes = world // 8
    if nodes == 2 and args.capacity < 8192:
        parser.error("This two-node test needs --capacity >= 8192 for hidden size 2048")
    group = dist.new_group(list(range(rank // 8 * 8, rank // 8 * 8 + 8)), use_local_synchronization=True)
    h, i, top_k, local = 2048, 512, 8, 8
    config = dict(experts=local * world, hidden=h, intermediate=i, top_k=top_k, precision=args.precision,
                  nvfp4_scales=NVFP4Scales() if args.precision == "nvfp4" else None)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device=device) * 0.03

    torch.manual_seed(12)
    shared = (sample(2 * i, h).requires_grad_(), sample(h, i).requires_grad_())
    torch.manual_seed(17 + rank)
    initial = sample(local, 2 * i, h), sample(local, h, i)
    # Every rank issues the same number of 128-row decode calls.
    split = (args.capacity + 1) // 2
    rows = (split + 64 if args.cross_split else 320) - rank
    x = sample(rows, h).requires_grad_()
    active = local - 1 if args.cross_split else local
    ids = torch.rand(rows, active * world, device=device).topk(top_k).indices.int()
    hot = torch.arange(top_k, device=device) + (rank // 8) * (local * world // nodes)
    if args.cross_split:
        # Reserve the last expert per rank. On each node one gets 8*201
        # and 8*17 hits (both 8 mod 16), two see only one window each,
        # and the others stay idle. Exercise dropped slots in both windows.
        ids += ids // active
        ids[split - 1:split + 17] = hot
        ids[split - 1, 0] = -1
        ids[split - 1, 1] = hot[-1] + local
        ids[split, 1] = hot[-1] + 2 * local
    ids[:200] = hot  # Skew local loads to trigger whole-expert swaps.
    ids[-1, -2:] = -1
    gates = torch.rand(rows, top_k, device=device, requires_grad=True)
    dy = sample(rows, h)
    inputs = x, ids, gates
    reference, updated = train(config, inputs, initial, shared, dy, args.capacity, reference=True)
    candidate, new = train(config, inputs, initial, shared, dy, args.capacity)
    for index, pair in enumerate(zip(new, updated, strict=True)):
        compare(f"updated W{index + 1}", *pair)
    for step, params in enumerate((initial, new)):
        for label, a, b in zip(("Y", "dX", "dGate", "dW1", "dW2", "dShared1", "dShared2"),
                               candidate[step], reference[step], strict=True):
            compare(f"step {step} {label}", a, b)
        compare(f"step {step} EP8", decode(config, inputs, params, shared, group), candidate[step][0])
    if not rank:
        print("Passed direct-slot, update and EP8 decode checks", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
