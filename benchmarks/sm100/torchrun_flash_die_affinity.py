"""EP8 routed MoE, paired AB/BA by round, real training tape and complete backward."""

import argparse
import csv
import os
from pathlib import Path

import torch
import torch.distributed as dist
from weftmoe.runtime import TensorRuntime


def samples(tensor):
    flat = tensor.reshape(-1)
    idx = torch.linspace(
        0, flat.numel() - 1, 4096, device=flat.device, dtype=torch.float64
    ).long()
    return flat[idx].float()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--precision", choices=("bf16", "nvfp4"), required=True)
    parser.add_argument(
        "--model", choices=("DeepSeek V4 Flash", "GLM-5.3-Flash"), required=True
    )
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    n, precision = args.tokens, args.precision
    h, i = 4096, 2048
    e, k = (256, 6) if args.model == "DeepSeek V4 Flash" else (288, 8)
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    assert dist.get_world_size() == 8
    torch.manual_seed(9200 + rank)

    def mat(*shape):
        return torch.randn(shape, device=device, dtype=torch.bfloat16).mul_(0.125)

    x, dy = mat(n, h), mat(n, h)
    ids = torch.rand(n, e, device=device).topk(k).indices.int()
    gates = torch.rand(n, k, device=device)
    weights = mat(e // 8, 2 * i, h), mat(e // 8, h, i)
    runtimes = []
    for mode in (0, 1):
        os.environ["WEFTMOE_SM103_DIE_AFFINITY"] = str(mode)
        rt = TensorRuntime(
            group=dist.group.WORLD,
            experts=e,
            top_k=k,
            hidden=h,
            intermediate=i,
            max_tokens=n,
            max_rows=n * k * 8,
            training=True,
            precision=precision,
            batch_invariant=True,
        )
        if rt.die_affinity != bool(mode):
            raise RuntimeError("Die affinity is unavailable for this comparison")
        runtimes.append((rt, rt.prepare_training_weights(*weights)))
    del weights
    if rank == 0:
        file = args.output.open("w", buffering=1, newline="")
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "model",
                "precision",
                "tokens_per_rank",
                "round",
                "affinity",
                "rep",
                "fwd_max_rank_ms",
                "bwd_max_rank_ms",
            ]
        )
    reference = None
    for rnd in range(-1, args.rounds):
        for mode in (0, 1) if rnd % 2 == 0 or rnd == -1 else (1, 0):
            rt, resident = runtimes[mode]
            for rep in range(3):
                dist.barrier()
                torch.cuda.synchronize()
                fwd_start, fwd_end, bwd_start, bwd_end = (
                    torch.cuda.Event(enable_timing=True) for _ in range(4)
                )
                fwd_start.record()
                tape = rt.forward_async(x, ids, gates, *resident)
                fwd_end.record()
                fwd_end.synchronize()
                dist.barrier()
                torch.cuda.synchronize()
                bwd_start.record()
                grads = rt.backward_async(tape, dy)
                bwd_end.record()
                bwd_end.synchronize()
                if rnd == -1 and rep == 2:
                    probes = torch.stack([samples(v) for v in (tape.output, *grads)])
                    assert (
                        torch.isfinite(probes).all() and probes.abs().amax(1).min() > 0
                    )
                    if reference is None:
                        reference = probes
                    else:
                        diff = (probes != reference).sum(1)
                        dist.all_reduce(diff)
                        if rank == 0:
                            print(
                                "sample mismatches Y/dX/dGate/dW1/dW2",
                                diff.tolist(),
                                flush=True,
                            )
                if rnd >= 0 and rep >= 1:
                    elapsed = torch.tensor(
                        [
                            fwd_start.elapsed_time(fwd_end),
                            bwd_start.elapsed_time(bwd_end),
                        ],
                        device=device,
                    )
                    dist.all_reduce(elapsed, op=dist.ReduceOp.MAX)
                    if rank == 0:
                        writer.writerow(
                            [
                                args.model,
                                precision,
                                n,
                                rnd,
                                mode,
                                rep,
                                *elapsed.tolist(),
                            ]
                        )
                del tape, grads
        if rank == 0:
            print(precision, n, rnd, flush=True)
    for rt, _ in runtimes:
        rt.close()
    if rank == 0:
        file.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
