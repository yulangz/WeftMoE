"""BF16 shared expert correctness and progress under sparse and bounded dispatch.

Use torchrun --standalone --nproc-per-node=1 for smoke, then 8 for EP8.
"""
import argparse
from functools import partial
import os
from unittest.mock import patch

import torch
import torch.distributed as dist

from weftmoe import blackwell_cutlass as bc
from weftmoe import shared_expert as se
from weftmoe.runtime import TensorRuntime, moe


def check(args):
    rank, world = dist.get_rank(), dist.get_world_size()
    n, h, i, k, owned = 641, 2048, 512, 4, 4
    cfg = dict(group=dist.group.WORLD, experts=world * owned, top_k=k, hidden=h, intermediate=i,
               max_tokens=n, max_rows=n * k * world + owned * 128, max_saved=2,
               training=True, precision="bf16", batch_invariant=True)
    if args.bounded:
        host = bc.native()
        with patch.object(host, "Workspace", partial(host.Workspace, _test_ring_bytes=10 << 20)):
            rt = TensorRuntime(**cfg)
        assert rt.native.buffer.layout.bounded
    else:
        rt = TensorRuntime(**cfg)
    torch.manual_seed(17121 + rank)
    opts = dict(device="cuda", dtype=torch.bfloat16)

    def matrix(*shape):
        return (torch.randn(*shape, **opts) * .03).requires_grad_()

    w1, w2 = matrix(owned, 2 * i, h), matrix(owned, h, i)
    with torch.no_grad():
        prepared = rt.prepare_training_weights(w1, w2)
    torch.manual_seed(501)
    s1, s2, gate = matrix(2 * i, h), matrix(h, i), matrix(1, h)
    torch.manual_seed(2171 + rank)
    inputs = []
    for owner in (0, world - 1):
        x = matrix(n, h)
        routes = (torch.arange(k, dtype=torch.int32, device="cuda") + owner * owned).expand(n, k).contiguous()
        g = torch.rand(n, k, device="cuda").softmax(-1).requires_grad_()
        inputs.append((x, routes, g, torch.randn_like(x) * .03))
    assert se.supported(rt, inputs[0][0], (s1, s2))

    with torch.no_grad():
        # An identity FC1 isolates the two BF16 rounding points from GEMM noise.
        x, routes, g, _ = inputs[0]
        probe = x * 256
        shared = se.SharedBuffers(rt, probe, (torch.eye(2 * i, h, **opts), s2), retain=False)
        rt.forward_async(probe, routes, g, *prepared, retain_backward_state=False, shared=shared)
        mid = torch.nn.functional.silu(probe[:, :i]) * probe[:, i:2 * i]
        torch.testing.assert_close(shared.mid, mid, rtol=0, atol=0)

    def forward(data, mode):
        x, routes, g, _ = data
        if mode == "routed":
            return rt.forward_async(x, routes, g, *prepared, retain_backward_state=False).output
        return moe(rt, x, routes, g, w1, w2, prepared_weights=prepared, shared_weights=(s1, s2),
                   shared_gate_weight=gate, fuse_shared=mode == "fused")

    def grad(data, y):
        x, _, g, dy = data
        return (y.detach(), *torch.autograd.grad(y, (x, g, w1, w2, s1, s2, gate), dy))

    def compare(actual, expected):
        diffs = torch.stack([(a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-20)
                             for a, b in zip(actual, expected, strict=True)])
        dist.all_reduce(diffs, op=dist.ReduceOp.MAX)
        assert torch.isfinite(diffs).all() and (diffs <= 0.025).all(), diffs
        return diffs.tolist()

    if not rank:
        print("starting EP", world, "affinity", rt.die_affinity, "bounded", args.bounded, flush=True)
    ref = [grad(data, forward(data, "serial")) for data in inputs]
    if not rank:
        print("serial complete", flush=True)
    pending = [forward(data, "fused") for data in inputs]
    assert rt.native.usage()["notify_slots_in_use"] == 2
    # Max out the tape budget. A checkpoint first pass must still work.
    with torch.no_grad():
        for data, expected in zip(inputs, ref, strict=True):
            compare([forward(data, "fused")], expected[:1])
        x, routes, g, dy = inputs[0]
        empty = x, torch.full_like(routes, -1), g, dy
        assert forward(empty, "routed").count_nonzero() == 0
        for _ in range(3):
            y = forward(empty, "fused")
            compare([y], [se.merge(x, torch.zeros_like(x), se.dense(x, s1, s2), gate)])
    assert rt.native.usage()["notify_slots_in_use"] == 2
    for j in (1, 0):
        errors = compare(grad(inputs[j], pending[j]), ref[j])
        if not rank:
            print("relative errors", j, errors, flush=True)
    assert rt.native.usage()["notify_slots_in_use"] == 0
    rt.close()
    if not rank:
        print("SHARED_EDGES_PASS", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--bounded", action="store_true")
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() in (1, 8) and torch.cuda.get_device_capability() == (10, 3)
    check(args)
    dist.destroy_process_group()
