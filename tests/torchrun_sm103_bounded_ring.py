"""EP8 GPU regression for bounded FC1/FC2 tickets and ring generation reuse."""

import os
from functools import partial
from unittest.mock import patch

import torch
import torch.distributed as dist

from weftmoe import blackwell_cutlass as bc
from weftmoe.fp8 import prepare_fp8_weights
from weftmoe.nvfp4 import prepare_nvfp4_weights
from weftmoe.runtime import TensorRuntime


@torch.no_grad()
def check(precision, rank, device, *, n=641, h=2048, i=512, capacity=None, ring_bytes=None):
    world = dist.group.WORLD
    k, experts = 4, 32
    owned = experts // world.size()
    capacity = n if capacity is None else capacity
    args = dict(group=world, experts=experts, top_k=k, hidden=h, intermediate=i,
                max_tokens=capacity, max_rows=capacity * k * world.size(), training=False,
                precision=precision, decode_max_tokens=0)
    reference = TensorRuntime(**args)
    # Restrict only the second runtime's layout. The same JIT, routing and
    # synchronization code runs as when a production ring exceeds 3 GiB.
    host = bc.native()
    name = "fp8_ring" if precision == "fp8" else "Workspace"
    if ring_bytes is None:
        ring_bytes = (10 if precision == "bf16" else 5) << 20
    with patch.object(host, name, partial(getattr(host, name), _test_ring_bytes=ring_bytes)):
        bounded = TensorRuntime(**args)

    affinity = os.environ.get("WEFTMOE_SM103_DIE_AFFINITY", "1") == "1"
    assert reference.die_affinity == bounded.die_affinity == affinity

    def layout(rt):
        native = rt.native
        assert native.decode_plan.limit == 0
        if precision == "fp8":
            m = native.tile_m(n)
            return m, native.active_rings[m], m in native.bounded
        buffer = native.buffer
        assert buffer.forward_wave(n, False) == 0
        m = bc.tile_m(world.size(), experts, n, k)
        return m, buffer.ring_rows(False) // m, buffer.layout.bounded

    m, slots, clipped = layout(bounded)
    ref_m, ref_slots, ref_clipped = layout(reference)
    assert m == ref_m and clipped and not ref_clipped
    # Route every input to all four experts of one owner. Each expert has
    # a partial last tile. Exercise multiple wraps and both mask parities.
    count = n * world.size()
    blocks = owned * ((count + m - 1) // m)
    assert count % m and 3 * slots < blocks <= ref_slots, (slots, blocks, ref_slots)
    torch.manual_seed(8381 + rank)
    w1 = torch.randn(owned, 2 * i, h, dtype=torch.bfloat16, device=device) * 0.03
    w2 = torch.randn(owned, h, i, dtype=torch.bfloat16, device=device) * 0.03
    if precision == "fp8":
        packed = prepare_fp8_weights(w1, w2, training=False, die_local=affinity)
    elif precision == "nvfp4":
        packed = prepare_nvfp4_weights(w1, w2, die_local=affinity)
    else:
        packed = reference.prepare_training_weights(w1, w2)

    x = torch.randn(n, h, dtype=torch.bfloat16, device=device) * 0.03
    gates = torch.rand(n, k, device=device).softmax(-1)
    routes = torch.empty(n, k, dtype=torch.int32, device=device)

    def run(rt):
        if precision == "fp8":
            return rt.inference_fp8(0, x, routes, gates, packed)
        if precision == "nvfp4":
            return rt.inference_nvfp4(0, x, routes, gates, packed)
        return rt.inference(0, x, routes, gates, *packed)

    for owner in (0, world.size() - 1, 0):
        x.mul_(-0.875)
        routes.copy_(torch.arange(k, device=device) + owner * owned)
        expected = run(reference).clone()
        actual = run(bounded)
        ok = torch.isfinite(expected).all() & expected.ne(0).any()
        ok &= (actual.view(torch.uint8) == expected.view(torch.uint8)).all()
        dist.all_reduce(ok, op=dist.ReduceOp.MIN)
        assert ok.item(), (precision, owner, affinity)

    if rank == 0:
        print("BOUNDED_RING_PASS", precision, "H", h, "I", i, "affinity", affinity, "M", m,
              "blocks", blocks, "slots", slots, "reference", ref_slots, flush=True)
    bounded.close()
    reference.close()
    return blocks, slots


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == 8 and torch.cuda.get_device_capability() == (10, 3)
    for precision in ("bf16", "nvfp4", "fp8"):
        check(precision, dist.get_rank(), device)
    # With die affinity five FC1 clusters are padded to six. One queue
    # can exhaust its work while the other still owns FC1 producers.
    check("fp8", dist.get_rank(), device, n=321, h=1024, i=640)
    # Pad both FC1 and FC2 (11 -> 12 and 9 -> 10 clusters with affinity).
    # Reserve extra capacity in both runtimes so only the 40-slot ring wraps.
    layout = check("fp8", dist.get_rank(), device, n=1584, h=2304, i=1408,
                   capacity=9216, ring_bytes=38 << 20)
    assert layout == (200, 40), layout
    dist.destroy_process_group()
