"""Tune the local block-FP8 training layer on fixed routes, then confirm on new routes."""

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.models import add_model_arguments, resolve_model
from benchmarks.workload import make_workload
from tools.autotune_common import publish_profile
from weftmoe.blackwell_fp8 import TrainingTile, training_profile_path
from weftmoe.fp8 import prepare_fp8_weights
from weftmoe.runtime import TensorRuntime


def candidates(default):
    # The search keeps K32 instruction order and the canonical BWD token panels.
    ms = sorted({default.m, 128, 192, 240, 256} if default.m >= 128 else {16, 32, 64, 128, default.m})
    forward = [default._replace(m=m, forward_k=k) for m in ms for k in (128, 256)]
    backward = [default._replace(backward_k=k, backward_stages=s)
                for k, s in ((128, 2), (128, 3), (128, 4), (128, 5), (256, 2))]
    return list(dict.fromkeys([default, *forward, *backward]))


def confirm_pair(default, candidate, batches, device, run):
    """Pair complete cycles on identical routes, balancing which candidate goes first."""
    gains = []
    for step, (ids, gates) in enumerate(batches):
        ids, gates = ids.to(device), gates.to(device)
        order = (default, candidate, candidate, default)
        if step % 2:
            order = (candidate, default, default, candidate)
        cycles = {default: [], candidate: []}
        for config in order:
            outputs, elapsed = run(config, ids, gates)
            del outputs
            slowest = torch.tensor(elapsed[2], dtype=torch.float64, device=device)
            dist.all_reduce(slowest, op=dist.ReduceOp.MAX)
            cycles[config].append(slowest.item())
        if step:
            gains.append(100 * (1 - statistics.mean(cycles[candidate]) / statistics.mean(cycles[default])))
    return gains


@torch.no_grad()
def tune(args, n):
    rank, world = dist.get_rank(), dist.get_world_size()
    h, i, e = args.hidden, args.intermediate, args.experts
    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(args.seed + rank)

    def rand(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16).mul_(0.03)

    w = prepare_fp8_weights(rand(e // world, 2 * i, h), rand(e // world, h, i))
    rt = TensorRuntime(group=dist.group.WORLD, experts=e, top_k=args.top_k, hidden=h, intermediate=i,
                       max_tokens=n, max_rows=n * world * args.top_k, training=True, precision="fp8",
                       batch_invariant=True)
    profile = rt.native.training_profile
    default = TrainingTile(m=rt.native.tile_m(n))
    x, dy = rand(n, h), rand(n, h)
    rng = random.Random(args.seed)
    search = candidates(default)

    def run(config, ids, gates):
        profile[n] = config
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter_ns()
        tape = rt.forward_fp8(x, ids, gates, w, weight_grad_dtype=torch.bfloat16)
        mid = time.perf_counter_ns()
        grads = rt.backward(tape, dy)
        end = time.perf_counter_ns()
        return (tape.output, *grads), ((mid - start) / 1e6, (end - mid) / 1e6, (end - start) / 1e6)

    def measure(options, batches):
        times = {c: [] for c in options}
        for index, (ids, gates) in enumerate(batches):
            ids, gates = ids.to(device), gates.to(device)
            order = options.copy()
            rng.shuffle(order)
            reference = None
            if index == 0:
                reference, _ = run(default, ids, gates)
            for c in order:
                outputs, elapsed = run(c, ids, gates)
                if reference is not None:
                    same = torch.stack([torch.eq(a.view(torch.uint8), b.view(torch.uint8)).all()
                                        for a, b in zip(reference, outputs, strict=True)]).all().int()
                    dist.all_reduce(same, op=dist.ReduceOp.MIN)
                    if not same.item():
                        raise ValueError(f"FP8 training parity failed for {c}")
                del outputs
                maxima = torch.tensor(elapsed, dtype=torch.float64, device=device)
                dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
                if index:
                    times[c].append(maxima.tolist())
            del reference
        return {c: tuple(statistics.median(v) for v in zip(*rows)) for c, rows in times.items()}

    def routes(seed, samples):
        workload = SimpleNamespace(seed=seed, warmups=1, samples=samples,
                                   route_bias_std=0.5, token_std_fraction=0,
                                   experts=e, top_k=args.top_k)
        return make_workload(workload, n, rank, device)

    batches = routes(args.seed, args.search_samples + args.confirm_samples + 1)
    split = 1 + args.search_samples
    scores = measure(search, batches[:split])
    forward = min((c for c in search if c.backward_k == 128 and c.backward_stages == 4),
                  key=lambda c: scores[c][0])
    backward = min((c for c in search if (c.m, c.forward_k) == (default.m, 128)), key=lambda c: scores[c][1])
    both = forward._replace(backward_k=backward.backward_k, backward_stages=backward.backward_stages)
    # Tile M also changes the saved layout and the state in which BWD starts.
    # Always confirm the best complete cycles, even if neither phase won alone.
    by_cycle = sorted(scores, key=lambda c: scores[c][2])
    best_cycle_with_backward = by_cycle[0]._replace(backward_k=backward.backward_k,
                                                     backward_stages=backward.backward_stages)
    finalists = list(dict.fromkeys((default, *by_cycle[:2], forward, backward, both, best_cycle_with_backward)))
    confirm = measure(finalists, batches[split:])
    winner = min(confirm, key=lambda c: confirm[c][2])
    if confirm[winner][2] >= confirm[default][2] * (1 - args.min_gain / 100):
        winner = default
    screened = winner
    gains = []
    if winner != default:
        gains = confirm_pair(default, winner, routes(args.seed + 1, args.confirm_samples), device, run)
        if statistics.median(gains) < args.min_gain:
            winner = default
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)

        def records(timings):
            return [dict(**c._asdict(), fwd_ms=t[0], bwd_ms=t[1], cycle_ms=t[2]) for c, t in timings.items()]
        record = dict(shape=rt.native.profile_key, tokens=n, selected=winner._asdict(),
                      search=records(scores), confirm=records(confirm), seed=args.seed,
                      finalist=screened._asdict(), paired_cycle_gain_pct=gains)
        (args.output / f"{args.model}-{n}.json").write_text(json.dumps(record, indent=2) + "\n")
        publish_profile(args.table, rt.native.profile_key, {n: winner._asdict()})
        print("FP8_TUNING " + json.dumps(record), flush=True)
    rt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_model_arguments(parser)
    parser.add_argument("--tokens", type=int, nargs="+", required=True)
    parser.add_argument("--table", type=Path, default=training_profile_path())
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--search-samples", type=int, default=7)
    parser.add_argument("--confirm-samples", type=int, default=11)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-gain", type=float, default=1.)
    args = parser.parse_args()
    resolve_model(args)
    if min(*args.tokens, args.search_samples, args.confirm_samples) < 1 or not 0 <= args.min_gain < 100:
        parser.error("expected positive token/sample counts and 0 <= min-gain < 100")
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", device_id=torch.device("cuda", torch.cuda.current_device()))
    try:
        if torch.cuda.get_device_capability() != (10, 3) or dist.get_world_size() != int(os.environ["LOCAL_WORLD_SIZE"]):
            raise ValueError("FP8 training search requires a single B300 node")
        for n in args.tokens:
            tune(args, n)
    finally:
        dist.destroy_process_group()
