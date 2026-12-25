"""Exercise real packing and reductions with a synchronous CPU rail."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch


def test_policy():
    from weftmoe.runtime import _validate_gin_policy as validate

    validate("default", (9, 0), "bf16", False, 1, 1, 512, 128, 4, 1, 0)
    for nodes in (2, 4):
        args = (True, nodes, 8 * nodes, 4096, 1280, 512, 8, 32768)
        validate("ordered", (10, 3), "fp8", *args)
        validate("balanced", (10, 3), "nvfp4", *args)
        with pytest.raises(ValueError):
            validate("balanced", (10, 3), "fp8", *args)
        with pytest.raises(ValueError):
            validate("ordered", (10, 3), "nvfp4", *args[:-2], 16, 32768)
        with pytest.raises(ValueError):
            validate("ordered", (10, 3), "nvfp4", False, *args[1:])


def test_policy_handshake(monkeypatch):
    pytest.importorskip("triton")
    from unittest.mock import Mock

    from weftmoe import blackwell_cutlass, blackwell_locality, blackwell_multinode
    from weftmoe.runtime import TensorRuntime

    backend = Mock(return_value=SimpleNamespace())
    monkeypatch.setattr(blackwell_multinode, "NVFP4MultiNodeRuntime", backend)
    monkeypatch.setattr(blackwell_locality, "status", lambda: (True, None))
    monkeypatch.setattr(blackwell_locality, "disable_for_peer", Mock())
    monkeypatch.setattr(blackwell_cutlass, "native", Mock())
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: (10, 3))
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "test")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Stream", Mock())
    monkeypatch.setattr(torch.distributed, "get_rank", lambda group: 0)
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 16)
    mismatch = True

    def gather(peers, request, group):
        if isinstance(request, str):
            peers[:] = ["a"] * 8 + ["b"] * 8
        else:
            peers[:] = [request] * 16
            config, error, _ = request
            remote = dict(config, gin_policy="default") if mismatch else config
            peers[-1] = remote, error, "no affinity"

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    args = dict(group=object(), stream=SimpleNamespace(device="cuda"), training=True, precision="nvfp4",
                experts=128, top_k=8, hidden=2048, intermediate=512, max_tokens=8192, max_rows=8192 * 16 * 8,
                gin_policy="balanced", nvfp4_scales=(1.,) * 6)
    with pytest.raises(ValueError, match="incompatible"):
        TensorRuntime(**args)
    backend.assert_not_called()
    mismatch = False
    rt = TensorRuntime(**args)
    assert rt.gin_policy == "ordered" and rt.local_exchange is None
    assert backend.call_args.kwargs["ordered"]


def test_sparse_dy_map():
    pytest.importorskip("triton")
    from weftmoe.blackwell_multinode import route_prefix, sparse_dy_map

    rows, cap, k = 3, 5, 8
    hits = torch.tensor([[2, 0, 3], [0, 0, 0], [1, 2, 0], [0, 1, 3]])
    send = route_prefix((torch.arange(k) < hits[:, :, None]).flatten(1))
    receive = torch.nn.functional.pad(send.flip(0), (0, (cap - rows) * k), mode="replicate")
    mapping = sparse_dy_map(send, receive, cap, rows, k)
    want = torch.tensor([[1, 0, 2, 0, 0], [0] * cap, [1, 2, 0, 0, 0], [0, 1, 2, 0, 0]])
    assert mapping.dtype == torch.int32
    assert torch.equal(mapping[:-4].view(8, cap), torch.cat([want, want.flip(0)]))
    assert mapping[-4:].tolist() == [2, 0, 2, 2]
    empty = sparse_dy_map(send[:, :0], receive, cap, 0, k)
    assert empty[-4:].tolist() == [0] * 4


def test_segment_completion(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a host C++17 compiler")
    root = Path(__file__).resolve().parents[1]
    # Only the device API is stubbed. Compile the actual stripe loop.
    (tmp_path / "nccl_device.h").touch()
    exe = tmp_path / "segments"
    subprocess.run([compiler, "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", tmp_path,
                    "-I", root / "src/cuda/blackwell", root / "tests/sm103_gin_segments_host.cpp",
                    "-o", exe], check=True, timeout=30)
    subprocess.run([exe], check=True, timeout=10)


def test_ordered_gin():
    pytest.importorskip("triton")
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1",
               PYTHONPATH=os.pathsep.join(map(str, sys.path)))
    subprocess.run([sys.executable, __file__], cwd=Path(__file__).resolve().parents[1], env=env, check=True)


class Pause(Exception):
    pass


class Rail:
    """Replay up to each collective and transfer exactly the declared bytes."""

    def __init__(self, node, peers, stride):
        self.node, self.peers = node, peers
        self.data = torch.zeros(3 * len(peers) * stride, dtype=torch.uint8)

    def exchange(self, src, dst, stride, sizes, *, broadcast):
        assert not broadcast
        self.wave += 1
        if self.wave < self.stop:
            return
        assert self.wave == self.stop
        for i, n in enumerate(sizes.tolist()):
            assert 0 <= n <= stride
            if self.node != i and n:
                self.peers[i].rail.data[dst + self.node * stride:][:n].copy_(self.data[src + i * stride:][:n])
        raise Pause

    def return_packet(self, stride, sizes):
        rt = self.peers[self.node]
        self.exchange(rt.send_offset, rt.recv_offset, stride, sizes, broadcast=False)


def exercise(nodes, fp8):
    from weftmoe.blackwell_multinode import return_output, route_prefix
    from weftmoe.blackwell_relay import relay_plan

    cap, k, h, local = 5, 8, 1024, 16
    bcap = 0 if fp8 else nodes * cap
    stride = cap * k * h * 2
    peers = [None] * nodes
    # Mixed, all remote, long suffix, empty, duplicate and dropped routes.
    owners = torch.tensor([[0, 0, 0, 1, 1, 1, 1, 1], [1] * 8, [0] + [1] * 7, [-1] * 8,
                           [0, 1, 2, 2, 2, 3, -1, -1]], dtype=torch.int32)
    ids = torch.where(owners < 0, -1, (owners % nodes) * local)
    ids = ids[:, [3, 2, 6, 1, 0, 5, 4, 7]].repeat(nodes, 1)
    keys = (torch.where(ids < 0, nodes * local, ids) * k + torch.arange(k)).int().sort(1).values
    physical = ids if fp8 else keys // k
    groups = torch.where(physical < 0, nodes, physical // local)
    # The first three terms must reach the next peer as FP32. Rounding
    # 257 to BF16 prematurely or grouping the suffix changes the result.
    values = torch.tensor([[256, 1, 0, -256, 0, 0, 0, 0], [1] * k,
                           [2**25, 1, -(2**25), 3, 0, 0, 0, 0], [0] * k,
                           [2, 1, 3, 4, 5, 6, 0, 0]], dtype=torch.bfloat16)
    expected = torch.zeros(cap)
    for term in values.T:
        expected += term.float()
    assert expected.tolist() == [1, 8, 3, 0, 21]
    data = values.repeat(nodes, 1)
    if fp8:
        data = data.gather(1, (keys % k).argsort(1))
    for node in range(nodes):
        rail = Rail(node, peers, stride)
        rt = peers[node] = SimpleNamespace(
            node=node, nodes=nodes, rail=rail, send_offset=nodes * stride, recv_offset=2 * nodes * stride,
            return_stride=stride, return_packet=rail.return_packet, nvfp4=not fp8, ordered_return=nodes == 2,
            cap=nodes * cap, route_offset=0, layout=None,
        )
        team = torch.where(groups == node, physical - node * local, -1)
        rt.buffer = team.view(torch.uint8).flatten() if fp8 else SimpleNamespace(topk_idx=team)
        slots = torch.where(groups == node, data, torch.nan)
        rt.mail = (slots if fp8 else slots.T).contiguous().view(-1, 1).expand(-1, h).contiguous()
        rt.prefix = route_prefix((groups == node).view(nodes, -1))
        rt.incoming = route_prefix(torch.stack([(groups.chunk(nodes)[node] == p).flatten() for p in range(nodes)]))
        if nodes == 4:
            payload = h + h // 32 if fp8 else h // 2 + h // 16
            rt.packet_stride = 16 + cap * (payload + 8 * k)
            for packet, rows in zip(rail.data[:nodes * rt.packet_stride].view(nodes, -1), physical.chunk(nodes)):
                packet[:4].view(torch.int32).fill_(cap)
                packet[16:].view(cap, -1)[:, payload:payload + 4 * k].view(torch.int32).copy_(rows)
            rt.layout = relay_plan(rt, cap, h, k, local, fp8)
    if nodes == 4:
        assert all(torch.equal(rt.layout[1], peers[0].layout[1]) for rt in peers)
        assert (peers[0].layout[1] != torch.arange(nodes).repeat_interleave(cap)).any()
    for stop in (1, 2, 3):
        for node, rt in enumerate(peers):
            rt.rail.stop, rt.rail.wave = stop, 0
            try:
                out = return_output(rt, rt.mail, keys.chunk(nodes)[node], rt.prefix, rt.incoming,
                                    cap=cap, bcap=bcap, rows=cap, hidden=h, top_k=k, experts=local, layout=rt.layout)
            except Pause:
                assert stop < 3
            else:
                assert stop == 3
                torch.testing.assert_close(out, expected.bfloat16()[:, None].expand_as(out), rtol=0, atol=0)


if __name__ == "__main__":
    for count in (2, 4):
        for original_slots in (False, True):
            exercise(count, original_slots)
