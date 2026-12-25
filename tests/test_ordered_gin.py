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


@pytest.mark.parametrize("policy", ["ordered", "balanced"])
@pytest.mark.parametrize("nodes,hidden,minimum", [(2, 2048, 8192), (2, 4096, 4096), (4, 2048, 4096)])
def test_nvfp4_policy_capacity(policy, nodes, hidden, minimum):
    from weftmoe.runtime import _validate_gin_policy as validate

    args = (policy, (10, 3), "nvfp4", True, nodes, nodes * 8, hidden, 512, nodes * 64, 8)
    for capacity in (minimum - 1, 32769):
        with pytest.raises(ValueError, match="capacity"):
            validate(*args, capacity)
    for capacity in (minimum, minimum + 1, 32768):
        validate(*args, capacity)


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
            self.transfer(i, src, dst, stride, n)
        raise Pause

    def transfer(self, peer, src, dst, stride, n):
        assert 0 <= n <= stride
        if self.node != peer and n:
            self.peers[peer].rail.data[dst + self.node * stride:][:n].copy_(self.data[src + peer * stride:][:n])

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

    exercise_backward(peers, fp8, ids, keys, groups, values, expected, local, h)


def exercise_backward(peers, fp8, ids, keys, groups, values, expected, local, h):
    from weftmoe.blackwell_ordered import finish_ordered_gradients, ordered_output
    from weftmoe.blackwell_relay import relay_exchange

    nodes = len(peers)
    cap, k = values.shape
    bcap = 0 if fp8 else nodes * cap
    # Repurpose the rail, leaving stale slots and all padding poisoned.
    # A saved dX must use the tape permutation, not the next forward's IDs.
    stride = (cap * k * (2 * h + 4) + 127) // 128 * 128
    source = torch.arange(nodes).repeat_interleave(cap)
    scale = (2 ** source).view(-1, 1)
    dx_ref = expected.repeat(nodes) * scale.flatten()
    dg_ref = 1.0 + torch.arange(ids.numel()).view_as(ids).float() / 512
    dg_ref[ids < 0] = 0
    dg_physical = dg_ref if fp8 else dg_ref.gather(1, keys % k)
    for node, rt in enumerate(peers):
        rt.rail = Rail(node, peers, stride)
        rt.rail.data.fill_(255)
        rt.send_offset, rt.recv_offset = nodes * stride, 2 * nodes * stride
        rt.mail.mul_((scale.repeat_interleave(k, 0) if fp8 else scale.repeat(k, 1)).bfloat16())
        rt.gates = torch.where(groups == node, dg_physical, torch.nan).flatten()
        rt.dx = torch.full((cap, h), torch.nan, dtype=torch.bfloat16)
        rt.dg = torch.full((cap, k), torch.nan)
        rt.keys = keys.chunk(nodes)[node]
        if fp8:
            rt.saved_ids = rt.buffer.view(torch.int32).view(-1, k).clone()
            rt.buffer.fill_(255)
        else:
            rt.buffer.topk_weights = rt.gates
            rt.buffer.num_max_tokens_per_rank = bcap
            rt.cap, rt.experts, rt.mailbox = cap, nodes * local, rt.mail

    logical = keys // (k * local)
    terms = values.repeat(nodes, 1) * scale.float()
    if nodes == 4:
        pack_relay(peers, logical, terms, groups, cap, h, stride)
        waves = 1  # The fused kernel has already sent dX and dGate.
    elif fp8:
        waves = 2  # Both exchanges occur in ordered_output.
    else:
        pack_ordered(peers, logical, terms, cap, h)
        waves = 0  # The fused kernel sends both packets.
    for stop in range(1, waves + 2):
        for node, rt in enumerate(peers):
            rt.rail.stop, rt.rail.wave = stop, 0
            try:
                if nodes == 4:
                    relay_exchange(rt, rt.layout, rt.mail, rt.keys, rt.dx, cap, bcap, k, local, stride,
                                   grad=(rt.gates, rt.prefix, rt.incoming, rt.dg))
                elif fp8:
                    ordered_output(rt, rt.mail, rt.keys, rt.prefix, rt.incoming, cap=cap, bcap=0, rows=cap,
                                   hidden=h, top_k=k, experts=local, gradient=(rt.saved_ids, rt.gates, rt.dx, rt.dg))
                else:
                    finish_ordered_gradients(rt, rt.keys, rt.incoming, rt.split, rt.dx, rt.dg)
            except Pause:
                assert stop <= waves
            else:
                assert stop == waves + 1
                ref = dx_ref.chunk(nodes)[node][:, None].expand_as(rt.dx).bfloat16()
                assert torch.equal(rt.dx.view(torch.int16), ref.view(torch.int16))
                assert torch.equal(rt.dg.view(torch.int32), dg_ref.chunk(nodes)[node].view(torch.int32))


def fp32_sum(terms):
    # cumsum can use a wider accumulator on the host. Round at each add.
    result = torch.zeros(terms.shape[:-1], dtype=torch.float32)
    for term in terms.unbind(-1):
        result.add_(term)
    return result


def pack_relay(peers, owners, terms, physical, cap, h, stride):
    """Model return_gradients independently of the relay's End and Base arrays."""
    k = owners.shape[1]
    packet = stride - cap * h * 2
    kinds = set()
    for rt in peers:
        dest = rt.layout[1]
        for peer in peers:
            if peer is rt:
                continue
            # dX follows the reducer. dGate goes straight to the token source.
            blocks = []
            for n in (dest == peer.node).nonzero().flatten().tolist():
                x = terms[n, owners[n] == rt.node]
                if not len(x):
                    continue
                if owners[n, 0] == rt.node and len(x) > 2:
                    x = fp32_sum(x).reshape(1).to(torch.bfloat16 if len(x) == k else torch.float32)
                    kinds.add("complete" if x.dtype == torch.bfloat16 else "prefix")
                else:
                    x = x.bfloat16()
                    kinds.add("slots")
                blocks.append(x[:, None].expand(-1, h).contiguous().view(torch.uint8).flatten())
            rows = slice(peer.node * cap, (peer.node + 1) * cap)
            dg = rt.gates.view(-1, k)[rows][physical[rows] == rt.node]
            blocks.append(dg.view(torch.uint8))
            wire = torch.cat(blocks)
            offset = rt.send_offset + peer.node * packet
            rt.rail.data[offset:][:len(wire)].copy_(wire)
            rt.rail.transfer(peer.node, rt.send_offset, rt.recv_offset, packet, len(wire))
    assert kinds == {"complete", "prefix", "slots"}


def pack_ordered(peers, owners, terms, cap, h):
    """Model return_ordered_gradients with an aligned gate header and two disjoint tails."""
    from weftmoe.blackwell_ordered import prefix_layout

    k = owners.shape[1]
    slot, header = cap * h * 2, (cap * k * 4 + 127) // 128 * 128
    assert header > cap * k * 4
    layout = prefix_layout(peers[0].incoming[1], cap, cap, k)
    dense = layout[0].diff(prepend=torch.zeros(1, dtype=torch.int32)).bool()
    split = cap - int(dense.sum()) // 2
    assert 0 < split < cap and not dense.all()
    prefix = fp32_sum(terms.masked_fill(owners != 0, 0))
    for rt in peers:
        rt.split = layout
        sender = peers[1 - rt.node]
        stride = slot * (k - 1)
        start = sender.send_offset + 2 * slot + rt.node * stride
        packet = sender.rail.data[start:]
        gates = sender.gates.view(2, cap * k)[rt.node].nan_to_num()
        packet[:cap * k * 4].view(torch.float32).copy_(gates)
        if sender.node == 0:
            body = torch.cat((prefix[cap:cap + split], prefix[:cap][dense]))
            tail = prefix[cap + split:]
        else:
            body = terms[:cap][(owners[:cap] == 1) & ~dense[:, None]].bfloat16()
            tail = fp32_sum(terms[:cap][dense]).bfloat16()
        for offset, span, skip, rows in ((2 * slot, stride, header, body), (0, slot, 0, tail)):
            n = rows.numel() * rows.element_size() * h
            tx = sender.send_offset + offset
            dst = tx + rt.node * span + skip
            sender.rail.data[dst:][:n].view(rows.dtype).view(-1, h).copy_(rows[:, None])
            sender.rail.transfer(rt.node, tx, rt.recv_offset + offset, span, skip + n)


if __name__ == "__main__":
    for count in (2, 4):
        for original_slots in (False, True):
            exercise(count, original_slots)
