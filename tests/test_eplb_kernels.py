"""Run the EPLB kernels with Triton's CPU interpreter or directly on one GPU."""

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def test_plan_and_exchange():
    pytest.importorskip("triton")
    # The interpreter must be enabled before importing Triton.
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, TRITON_INTERPRET="1", PYTHONPATH=os.pathsep.join(map(str, sys.path)))
    subprocess.run([sys.executable, __file__], cwd=root, env=env, check=True)


def check_plan(device):
    from weftmoe import _eplb_kernels as kernels

    world, local, swaps, unit = 8, 4, 2, 128
    offset = 3 * swaps * unit // 2
    n = world * local
    arenas = torch.zeros(world, offset + n, dtype=torch.int32, device=device)
    # Split the counts across peers. The first and last ranks must swap
    # twice, with stable tie breaking on the empty rank's local slots.
    arenas[:2, offset:offset + local] = torch.tensor([50, 40, 25, 10], device=device)
    peers = torch.tensor([a.data_ptr() for a in arenas], device=device)
    placement = arenas.new_empty(n)
    moved = arenas.new_empty((world, swaps))
    counts = arenas.new_empty(n)
    remote = peers.new_empty(n)
    kernels.plan[(world,)](peers, placement, moved, counts, remote, unit, offset, world, local, swaps, 1)
    assert torch.equal(counts, arenas[:, offset:].sum(0))
    assert torch.equal(placement[placement.long()], torch.arange(n, device=device))
    assert moved[0].tolist() == [0, 3] and moved[-1].tolist() == [0, 1]
    assert (moved[1:-1] == -1).all()
    expected = torch.zeros_like(remote)
    for rank, dest in ((0, 7), (7, 0)):
        for j, slot in enumerate(moved[rank].tolist()):
            idx = rank * local + slot
            assert placement[idx] == dest * local + moved[dest, j]
            expected[idx] = peers[dest] + j * (6 * unit)
    assert torch.equal(remote, expected)


def check_exchange(device, h, i):
    from weftmoe.eplb import ExpertBalancer

    # Run the two ends of a swap on one stream. At the barrier both pushes
    # must finish before either pull. Verify every packed word, including
    # the tail of w2's FP32 scale array, and the untouched neighbor slots.
    unit = h * i
    scale = unit // 512
    words = unit // 2
    widths = (words, words, words // 2, words // 2, 2 * scale, scale)
    arenas = torch.zeros(2, 3 * unit, dtype=torch.bfloat16, device=device)
    peers = torch.tensor([a.data_ptr() for a in arenas], device=device)
    ticket = SimpleNamespace(placement=torch.tensor([3, 1, 2, 0], dtype=torch.int32, device=device),
                             moved=torch.tensor([0, 1], dtype=torch.int32, device=device), sending=None, sent=None)
    controllers, inputs, outputs = [], [], []
    for rank in range(2):
        ctrl = object.__new__(ExpertBalancer)
        ctrl.fp8, ctrl.rank, ctrl.local, ctrl.max_swaps, ctrl.unit = True, rank, 2, 1, unit
        ctrl.peers, ctrl.arena = peers, arenas[rank]
        controllers.append(ctrl)
        inputs.append([torch.full((2, width), 10 * rank + j + 1, device=device, dtype=torch.bfloat16)
                       for j, width in enumerate(widths)])
        for matrix in inputs[-1]:
            matrix[1].add_(32)
        outputs.append([x.clone() for x in inputs[-1]])
    controllers[1]._barrier = lambda: None
    controllers[0]._barrier = lambda: controllers[1]._exchange(ticket, inputs[1], outputs[1], forward=True)
    controllers[0]._exchange(ticket, inputs[0], outputs[0], forward=True)
    for rank, output in enumerate(outputs):
        for j, matrix in enumerate(output):
            assert torch.equal(matrix[rank], inputs[1 - rank][j][1 - rank])
            assert torch.equal(matrix[1 - rank], inputs[rank][j][1 - rank])


if __name__ == "__main__":
    device = "cpu" if os.environ.get("TRITON_INTERPRET") == "1" else "cuda"
    check_plan(device)
    check_exchange(device, 1280, 896)
