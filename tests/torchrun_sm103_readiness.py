"""EP8 SM103 readiness regression. Run under torchrun with eight ranks.

Compare a full decode pool and an eight-slot streaming ring, including the
last FC1 N tiles. Compare saved forwards and dX, dg, dW1, dW2 separately
under the same inputs and weights. See docs/blackwell.md for the commands.
"""

import argparse
from functools import partial
import os
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.nn.functional as F

from torchrun_sm100_nvfp4 import reference as nvfp4_reference
from weftmoe import blackwell_cutlass as bc
from weftmoe.nvfp4 import NVFP4Scales, prepare_nvfp4_weights
from weftmoe.runtime import TensorRuntime


def reference(x, gates, w1, w2, fp4):
    # Every owner has the same two experts. Use only a few rows for the
    # independent FP32 reference and avoid gathering full weights across EP.
    ids = torch.arange(2, device=x.device).expand(len(x), -1)
    if fp4:
        return nvfp4_reference(x, ids, gates, w1, w2, NVFP4Scales()[:4])
    out = torch.zeros_like(x, dtype=torch.float32)
    for e in range(2):
        a, b = (x.float() @ w1[e].float().T).bfloat16().float().chunk(2, dim=1)
        mid = (F.silu(a) * b * gates[:, e, None]).bfloat16()
        out += (mid.float() @ w2[e].float().T).bfloat16().float()
    return out.bfloat16()


def require_all(value, context):
    passed = value.to(torch.int32)
    dist.all_reduce(passed, op=dist.ReduceOp.MIN)
    assert passed.item(), context


@torch.no_grad()
def check(precision, width, training, device):
    n, h, k, experts = 1025, 512, 2, 16
    world, rank = dist.group.WORLD, dist.get_rank()
    fp4 = precision == "nvfp4"
    opts = dict(group=world, experts=experts, top_k=k, hidden=h, intermediate=width,
                max_tokens=n, max_rows=n * k * world.size(), training=training, precision=precision)
    host = bc.native()
    budget = 1920 * ((h + width) * (1 if fp4 else 2) + 4)
    base = TensorRuntime(**opts, decode_max_tokens=0 if training else n)
    with patch.object(host, "Workspace", partial(host.Workspace, _test_ring_bytes=budget)):
        small = TensorRuntime(**opts, decode_max_tokens=0)
    try:
        m = bc.tile_m(world.size(), experts, n, k)
        slots = small.native.buffer.layout.active_ring // m
        blocks = k * ((n * world.size() + m - 1) // m)
        assert small.native.buffer.layout.bounded and slots * 3 < blocks
        if not training:
            assert base.native.decode_plan.limit == n and base.native.buffer.layout.ring // m >= blocks
        assert base.die_affinity == small.die_affinity
        requested = os.getenv("WEFTMOE_SM103_DIE_AFFINITY")
        if requested is not None:
            assert base.die_affinity == (requested == "1"), "Requested die affinity was unavailable"

        torch.manual_seed(617)
        w1 = torch.randn(2, 2 * width, h, dtype=torch.bfloat16, device=device) * 0.03
        w2 = torch.randn(2, h, width, dtype=torch.bfloat16, device=device) * 0.03
        # These output channels depend exclusively on the last 128 columns.
        w2[:, :64, :-128] = 0
        weights = (prepare_nvfp4_weights(w1, w2, die_local=base.die_affinity) if fp4 and not training
                   else base.prepare_training_weights(w1, w2))
        torch.manual_seed(831 + rank)
        x = torch.randn(n, h, dtype=torch.bfloat16, device=device) * 0.16
        gates = torch.rand(n, k, device=device).softmax(-1)
        dy = torch.randn_like(x) * 0.125
        routes = torch.empty(n, k, dtype=torch.int32, device=device)

        def run(rt):
            if training:
                tape = rt.forward(x, routes, gates, *weights)
                return (tape.output.clone(), *rt.backward(tape, dy))
            with rt.decode_batch(n if rt is base else 0):
                if fp4:
                    y = rt.inference_nvfp4(0, x, routes, gates, weights)
                else:
                    y = rt.inference(0, x, routes, gates, *weights)
            return (y.clone(),)

        for turn, owner in enumerate((0, world.size() - 1, 0)):
            routes.copy_(torch.arange(k, device=device) + k * owner)
            x.mul_(-0.875)
            expected, actual = run(base), run(small)
            context = (precision, width, training, turn, owner)
            names = ("y", "dx", "dg", "dw1", "dw2") if training else ("y",)
            for name, ref, result in zip(names, expected, actual, strict=True):
                same = (ref.view(torch.uint8) == result.view(torch.uint8)).all()
                require_all(same & torch.isfinite(result).all(), (*context, name))
            for rt in (base, small):
                signals = rt.native.buffer.buffer[host.dispatch_signal_bytes:host.signal_bytes]
                require_all((signals == 0).all(), (*context, "uncleared ring signals"))
            if turn == 0:
                ref = reference(x[:16], gates[:16], w1, w2, fp4).float()
                for cols in (slice(None), slice(64)):
                    norm = ref[:, cols].norm()
                    diff = (actual[0][:16, cols].float() - ref[:, cols]).norm()
                    require_all((norm > 0) & (diff < 0.01 * norm), (*context, "reference", cols))
        if rank == 0:
            print("READINESS_PASS", precision, width, "training", training, "affinity", base.die_affinity,
                  "blocks", blocks, "slots", slots, flush=True)
    finally:
        small.close()
        base.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--intermediate", type=int, nargs="+", default=[512, 4096, 4224, 8192, 8320, 8448, 16384])
    parser.add_argument("--precision", choices=("bf16", "nvfp4"), nargs="+", default=["bf16", "nvfp4"])
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group("nccl", device_id=device)
    try:
        assert dist.get_world_size() == 8 and torch.cuda.get_device_capability() == (10, 3)
        for precision in args.precision:
            for width in args.intermediate:
                for training in (False, True):
                    check(precision, width, training, device)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
