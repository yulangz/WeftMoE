"""CPU layout and reduction contracts, independent of accelerator availability."""

import pytest
import torch
from weftmoe import _shared_tp as tp


@pytest.mark.parametrize("world", [2, 4, 8])
def test_tensor_shards_and_inverse(monkeypatch, world):
    h, j = 13, 24
    g = torch.Generator().manual_seed(340)
    w1, w2 = (torch.randn(s, generator=g) for s in ((2 * j, h), (h, j)))
    gates, ups = w1.chunk(2)
    parts = [(torch.cat((a, b)), c) for a, b, c in zip(
        gates.chunk(world), ups.chunk(world), w2.chunk(world, dim=1), strict=True)]
    sender = torch.stack([torch.cat([a.flatten(), b.flatten()]) for a, b in parts])

    class Group:
        def size(self):
            return world

    class Layer:
        tp_group = Group()
        config = type("Config", (), {"tensor_model_parallel_size": world})()

    def all_gather_into_tensor(dest, src, group):
        assert torch.equal(src, sender[rank]) and group is Layer.tp_group
        dest.copy_(sender.flatten())

    def reduce_scatter_tensor(dest, src, group):
        assert group is Layer.tp_group and src.dtype == torch.float32
        chunks = src.chunk(world)
        for j, t in enumerate(chunks):
            assert torch.equal(t, parts[j][matrix].flatten())
        dest.copy_(chunks[rank] * world)

    monkeypatch.setattr(tp.dist, "all_gather_into_tensor", all_gather_into_tensor)
    monkeypatch.setattr(tp.dist, "reduce_scatter_tensor", reduce_scatter_tensor)
    for rank, shards in enumerate(parts):
        canonical = tp.gather(Layer(), shards)
        for matrix, w in enumerate((w1, w2)):
            assert canonical[matrix].is_contiguous() and torch.equal(w, canonical[matrix])
            assert torch.equal(tp.reduce(Layer.tp_group, matrix, w), shards[matrix] * world)
