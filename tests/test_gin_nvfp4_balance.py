"""Check the placement contract on CPU and the packed NVFP4 exchange on one GPU."""

import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def reference_plan(hits):
    """Minimize the pair peak directly, with a stable rank/slot tie break."""
    ranks, local = hits.shape
    original = torch.arange(hits.numel(), device="cpu").reshape_as(hits)
    placement = original.clone()
    moved = torch.full((ranks, 4), -1, device="cpu")
    for step in range(4):
        rows = hits.flatten()[placement].sum(1)
        order = rows.argsort(descending=True, stable=True).tolist()
        for a, b in zip(order[:4], order[:3:-1]):
            diff = hits[a, :, None] - hits[b, None, :]
            peak = torch.maximum(rows[a] - diff, rows[b] + diff)
            locked = placement != original
            peak.masked_fill_(locked[a, :, None] | locked[b, None, :], rows[a])
            i, j = divmod(int(peak.argmin()), local)
            if rows[a] - peak[i, j] >= 128:
                moved[a, step], moved[b, step] = i, j
                placement[a, i], placement[b, j] = original[b, j], original[a, i]
    return placement.flatten(), moved.flatten()


@pytest.mark.parametrize("local", [8, 16, 32, 64])
def test_plan_contract(local):
    hits = torch.zeros(8, local, dtype=torch.int64)
    for n in (0, 127, 128, 129):
        hits[0, :2] = n
        perm, moved = reference_plan(hits)
        assert torch.equal(perm[perm], torch.arange(hits.numel()))
        # The heaviest rank and the last tied idle rank choose their first
        # slots. Once the peaks are equal, no further exchange is useful.
        pair = [0, 7 * local]
        assert perm[pair].tolist() == (pair[::-1] if n >= 128 else pair)
        assert (moved >= 0).sum().item() == (2 if n >= 128 else 0)

    hits[0] = 0
    hits[0, :8] = torch.tensor([4096, 2048, 1024, 1024, 512, 512, 512, 256])
    perm, moved = reference_plan(hits)
    assert moved.view(8, 4)[0].tolist() == [0, 1, 2, 3]
    assert perm[:4].tolist() == [i * local for i in (7, 6, 4, 3)]
    assert torch.equal(perm[perm], torch.arange(hits.numel()))


@pytest.mark.skipif(os.environ.get("WEFTMOE_TEST_SM103_GIN_ROWS") != "1", reason="needs SM103 and GIN headers")
def test_nvfp4_exchange():
    with torch.device("cuda"):
        check_rematch()
        with patch("weftmoe.blackwell_locality.empty", lambda shape, dtype, *_: torch.empty(shape, dtype=dtype)):
            check_exchange()


def check_rematch():
    from weftmoe.blackwell_gin_balance import LocalExchange, remap_

    ctrl = object.__new__(LocalExchange)
    ctrl.rank, ctrl.lanes, ctrl.local, ctrl.swaps = 1, 8, 8, 4
    ctrl.count, ctrl.words, ctrl.unit, ctrl.start = 64, 64, 4096, 0
    arenas = torch.zeros((8, ctrl.words + 2 * ctrl.count), dtype=torch.bfloat16)
    ctrl.peers = torch.tensor([t.data_ptr() for t in arenas])
    ctrl.arena, ctrl.barrier = arenas[ctrl.rank], lambda: None
    # Only lane 0 saw tokens. Even a lane with empty input must get the same plan.
    arenas[0, ctrl.words:].view(torch.int32)[:8] = torch.tensor([4096, 2048, 1024, 1024, 512, 512, 512, 256])
    placement, moved = ctrl.plan(torch.empty((0, 8), dtype=torch.int32))
    hits = arenas[:, ctrl.words:].view(torch.int32).cpu().long().sum(0)
    expected, swaps = reference_plan(hits.view(8, 8))
    assert torch.equal(placement.cpu(), expected) and torch.equal(moved.cpu(), swaps)
    assert torch.equal(placement[placement.long()], torch.arange(64))
    assert moved.view(8, 4)[0].tolist() == [0, 1, 2, 3]
    # The packet already sorted logical ids. Never re-sort by physical id.
    ids = torch.tensor([[0, 1, 1, 2, 3, 4, -1, -1]], dtype=torch.int64)
    remap_(ids, placement)
    assert ids.tolist() == [[56, 48, 48, 32, 24, 4, -1, -1]]
    for rank, slots in enumerate(moved.view(8, 4).tolist()):
        for j, slot in enumerate(slots):
            if slot >= 0:
                peer, other = divmod(int(placement[rank * 8 + slot]), 8)
                assert peer != rank and moved[peer * 4 + j] == other


def check_exchange():
    from weftmoe.blackwell_gin_balance import LocalExchange
    from weftmoe.nvfp4 import _training_storage

    # FC1 has a single WT partition, FC2 splits WT into 256 and 128 columns.
    local, swaps, h, i = 2, 4, 256, 384
    shapes = ((local, 2 * i, h), (local, h, i))
    scales = (0.011, 0.013)
    words = 3 * h * i * swaps
    arenas = torch.zeros((2, words + 32), dtype=torch.bfloat16)
    arenas[:, words:] = 37
    peers = torch.tensor([t.data_ptr() for t in arenas])
    controllers, weights = [], []
    torch.manual_seed(123)
    for rank in range(2):
        ctrl = object.__new__(LocalExchange)
        ctrl.rank, ctrl.local, ctrl.swaps, ctrl.unit = rank, local, swaps, h * i
        ctrl.words = words
        ctrl.peers, ctrl.arena = peers, arenas[rank]
        ctrl.nv_scales = scales
        ctrl.nv_spare = None
        ctrl.plan = lambda plan: plan
        controllers.append(ctrl)
        pair = tuple(_training_storage(torch.empty(shape, device="cuda"), scale, True)
                     for shape, scale in zip(shapes, scales))
        weights.append(pair)
        assert pair[0].transposed_high == (None, None)
        assert pair[1].transposed[0].shape[0] == 256 * local
        assert pair[1].transposed_high[0].shape[0] == 128 * local
        assert sum(t.nbytes for w in pair for t in w.local_panels()) == local * h * i * 27 // 8
        for w in pair:
            for t in w.local_panels():
                t.view(torch.uint8).random_(0, 256)

    def both(call):
        # Pause lane 0 after its push, run lane 1's push and pull, then resume lane 0.
        out = [None, None]
        controllers[1].barrier = lambda: None
        barriers = iter([lambda: None, lambda: out.__setitem__(1, call(1))])
        controllers[0].barrier = lambda: next(barriers)()
        out[0] = call(0)
        assert (arenas[:, words:] == 37).all()
        return out

    def forward(perm, moved, save=True):
        exchanges = torch.full((2, swaps), -1, dtype=torch.int32)
        exchanges[:, :2] = torch.tensor(moved, dtype=torch.int32).view(2, 2)
        plan = torch.tensor(perm, dtype=torch.int32), exchanges.flatten()

        def run(rank):
            def check(image):
                for m, w in enumerate(image):
                    assert w.scale == scales[m] and w.forward[1].stride(1) == 1
                    for slot in range(local):
                        peer, src = divmod(perm[rank * local + slot], local)
                        source = weights[peer][m]
                        for a, b in zip(w.local_panels(save), source.local_panels(save), strict=True):
                            assert torch.equal(a.view(local, -1)[slot], b.view(local, -1)[src])
                return SimpleNamespace(state=image if save else None)

            ctrl = controllers[rank]
            _, image = ctrl.publish(plan, weights[rank], save)
            tape = check(image)
            if save:
                tape.local_swap, tape.nv_image = plan, image
            else:
                ctrl.nv_spare = image
            return tape

        return both(run)

    first = forward([3, 1, 2, 0], [-1, 0, -1, 1])
    # The temporary forward output and then dY can overwrite
    # all mailbox payloads. Live tapes must retain the packed images alone.
    arenas[:, :words].fill_(11)
    second = forward([0, 2, 1, 3], [1, -1, 0, -1])
    assert first[0].state is not second[0].state
    for tapes, perm in ((second, [0, 2, 1, 3]), (first, [3, 1, 2, 0])):
        arenas[:, :words].fill_(19)
        for rank, tape in enumerate(tapes):
            for slot in range(local):
                peer, src = divmod(perm[rank * local + slot], local)
                for w, source in zip(tape.state, weights[peer], strict=True):
                    for a, b in zip(w.local_panels(), source.local_panels(), strict=True):
                        assert torch.equal(a.view(local, -1)[slot], b.view(local, -1)[src])
        # Simulate dW produced on physical slots. Check exact dense BF16 bytes
        # after reversing each tape's own permutation, including inactive rounds.
        grads = [torch.randn((4, *shape[1:]), dtype=torch.bfloat16) for shape in shapes]
        physical = [g[perm] for g in grads]
        results = [(None, None, *(g.chunk(2)[rank] for g in physical)) for rank in range(2)]
        both(lambda rank: controllers[rank].finish(tapes[rank], results[rank]))
        assert all(torch.equal(g, p) for g, p in zip(grads, physical))
        assert all(t.local_swap is None and t.nv_image is None for t in tapes)

    spare = controllers[0].nv_spare
    for pair in weights:
        for w in pair:
            for t in w.local_panels():
                t.view(torch.uint8).bitwise_xor_(0xff)
    forward([0, 1, 2, 3], [-1] * 4, save=False)
    assert controllers[0].nv_spare is spare
    updated = forward([3, 1, 2, 0], [-1, 0, -1, 1])
    assert updated[0].state is spare
