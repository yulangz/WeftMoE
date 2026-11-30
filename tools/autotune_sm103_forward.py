"""Compare dynamic and fixed-cluster schedules for the fused SM103 forward kernel."""

import argparse
import json
import os
from pathlib import Path
import random
import statistics
import sys

import torch
import torch.distributed as dist
import triton

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.models import add_model_arguments, resolve_model
from benchmarks.workload import make_workload
from tools.autotune_common import publish_profile
from weftmoe.blackwell import _stage_inputs, prepare_bf16_weights
from weftmoe.blackwell_backward import checkpoint
from weftmoe.blackwell_cutlass import ExpertWorkspace, launch, tile_m
from weftmoe.nvfp4 import NVFP4Scales, prepare_nvfp4_weights, stage_nvfp4


def check_results(tensors, reference):
    valid = (
        torch.stack(
            [
                (tensor.view(torch.uint8) == ref.view(torch.uint8)).all()
                for tensor, ref in zip(tensors, reference, strict=True)
            ]
        )
        .all()
        .int()
    )
    dist.all_reduce(valid, op=dist.ReduceOp.MIN)
    if not valid.item():
        raise RuntimeError(
            "Forward output or saved activation differs from dynamic scheduling"
        )


def time_route(workspace, x, weights, scales, saved, candidates, replays, rng):
    # Graphs capture only the fused kernel. Routing, allocations, checkpoint
    # construction and weight packing are outside the timed region for both paths.
    out = torch.empty_like(x)
    args = dict(saved=saved, tensor_scales=scales)
    graphs = {}
    workspace.forward_wave_blocks = 0
    launch(out, *weights, workspace, **args)
    finite = out.isfinite().all().int()
    dist.all_reduce(finite, op=dist.ReduceOp.MIN)
    if not finite.item():
        raise RuntimeError("Non-finite dynamic forward reference")
    reference = [tensor.clone() for tensor in (out, *saved[2:])]
    for wave in candidates:
        workspace.forward_wave_blocks = wave
        launch(out, *weights, workspace, **args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            launch(out, *weights, workspace, **args)
        out.fill_(float("nan"))
        for tensor in saved[2:]:
            tensor.fill_(-1 if tensor.dtype == torch.int32 else 0)
        graph.replay()
        check_results((out, *saved[2:]), reference)
        graphs[wave] = graph

    order = list(candidates)
    rng.shuffle(order)
    begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = {}
    for wave in order:
        graph = graphs[wave]
        graph.replay()
        dist.barrier()
        torch.cuda.synchronize()
        begin.record()
        for _ in range(replays):
            graph.replay()
        end.record()
        end.synchronize()
        times[wave] = begin.elapsed_time(end) * 1000 / replays
    maxima = torch.tensor(
        [times[w] for w in candidates], device=x.device, dtype=torch.float64
    )
    dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
    return dict(zip(candidates, maxima.tolist(), strict=True))


def measure(args, workspace, n, train_weights, prefill_weights, scales, alignment):
    rank, world = dist.get_rank(), dist.get_world_size()
    rng = random.Random(args.seed + n)
    routes = make_workload(args, n, rank, torch.device("cuda"))
    x = torch.randn(n, args.hidden, device="cuda", dtype=torch.bfloat16) * 0.15
    modes = ("prefill", "training")
    m = tile_m(world, args.experts, n, args.top_k)
    static_waves = sorted({min(w, workspace.layout.ring // m) for w in args.waves})
    waves = [0, *static_waves]
    search = {mode: {w: [] for w in waves} for mode in modes}
    confirm = {mode: {} for mode in modes}
    for index, (ids, gates) in enumerate(routes):
        ids, gates = ids.cuda(), gates.cuda()
        if workspace.fp4:
            stage_nvfp4(workspace, x, ids, gates, NVFP4Scales().x)
        else:
            _stage_inputs[(triton.cdiv(n, 4),)](
                x,
                ids,
                gates,
                workspace.x,
                workspace.topk_idx,
                workspace.topk_weights,
                n,
                args.hidden,
                args.experts,
                args.top_k,
                triton.next_power_of_2(args.top_k),
                triton.next_power_of_2(args.hidden),
                4,
            )
        saved, _ = checkpoint(workspace, n, x.device, alignment)
        for mode in modes:
            if index == args.search_samples:
                best = min(
                    static_waves, key=lambda w: statistics.median(search[mode][w])
                )
                confirm[mode] = {0: [], best: []}
            data = search[mode] if index < args.search_samples else confirm[mode]
            training = mode == "training"
            times = time_route(
                workspace,
                x,
                train_weights if training else prefill_weights,
                scales,
                saved if training else (),
                list(data),
                args.replays,
                rng,
            )
            for wave, us in times.items():
                data[wave].append(us)
    if rank == 0:
        for mode in modes:
            static = next(w for w in confirm[mode] if w)
            base_us, static_us = (
                statistics.median(confirm[mode][w]) for w in (0, static)
            )
            gain = 100 * (base_us - static_us) / base_us
            selected = static if gain >= args.min_gain else 0
            if args.output:
                key = workspace.forward_profile_key(
                    mode == "training", mode == "prefill"
                )
                publish_profile(args.output, key, {n: selected})
            print(
                "SM103_FORWARD "
                + json.dumps(
                    dict(
                        model=args.model,
                        precision=args.precision,
                        ep=world,
                        tokens=n,
                        mode=mode,
                        tile_m=m,
                        search_us=search[mode],
                        confirm_us=confirm[mode],
                        selected_wave=selected,
                        static_gain_pct=gain,
                        ring_tokens=workspace.layout.ring,
                    )
                ),
                flush=True,
            )


@torch.no_grad()
def run(args):
    rank, world = dist.get_rank(), dist.get_world_size()
    if torch.cuda.get_device_capability() != (10, 3) or world != int(
        os.environ["LOCAL_WORLD_SIZE"]
    ):
        raise ValueError("Run on a single SM103 node")
    torch.manual_seed(args.seed + rank)
    e, h, i = args.experts // world, args.hidden, args.intermediate
    weights = tuple(
        torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.03
        for shape in ((e, 2 * i, h), (e, h, i))
    )
    fp4 = args.precision == "nvfp4"
    scales = (1.0, 1.0, 1.0)
    if fp4:
        sx, s1, sm, s2 = NVFP4Scales()[:4]
        scales = (sx * s1, sm, sm * s2)
        standard, tiled = (
            prepare_nvfp4_weights(*weights, weight_scales=(s1, s2), tiled=t)
            for t in (False, True)
        )
        train_weights, prefill_weights = (
            (standard.fc1, standard.fc2),
            (tiled.fc1, tiled.fc2),
        )
    else:
        train_weights, prefill_weights = weights, prepare_bf16_weights(*weights)
    ws = ExpertWorkspace(
        dist.group.WORLD, args.experts, args.capacity, args.top_k, h, i, fp4=fp4
    )
    try:
        for n in args.tokens:
            measure(args, ws, n, train_weights, prefill_weights, scales, 128)
    finally:
        ws.destroy()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--precision", choices=("bf16", "nvfp4"), required=True)
    parser.add_argument("--tokens", type=int, nargs="+", default=[512, 2048, 8192])
    parser.add_argument(
        "--capacity",
        type=int,
        help="Workspace token capacity (default: largest bucket)",
    )
    parser.add_argument("--waves", type=int, nargs="+", default=[8, 32, 128])
    parser.add_argument("--search-samples", type=int, default=5)
    parser.add_argument("--confirm-samples", type=int, default=9)
    parser.add_argument("--replays", type=int, default=20)
    parser.add_argument(
        "--output", type=Path, help="Merge confirmed winners into this forward profile"
    )
    parser.add_argument(
        "--min-gain",
        type=float,
        default=1.5,
        help="Minimum confirmed latency reduction in percent",
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--route-bias-std", type=float, default=0.5)
    args = parser.parse_args()
    resolve_model(args)
    if (
        min(
            *args.waves,
            *args.tokens,
            args.search_samples,
            args.confirm_samples,
            args.replays,
        )
        < 1
    ):
        parser.error("Expected positive sizes and wave widths")
    if args.capacity is None:
        args.capacity = max(args.tokens)
    if args.capacity < max(args.tokens):
        parser.error("Capacity must cover every token bucket")
    args.token_std_fraction = 0.0
    args.warmups, args.samples = args.search_samples, args.confirm_samples
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", torch.cuda.current_device())
    )
    try:
        run(args)
    finally:
        dist.destroy_process_group()
