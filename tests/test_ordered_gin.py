"""Exercise real packing and reductions with a synchronous in-memory rail."""

import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sysconfig
from types import SimpleNamespace

import pytest
import torch


def test_training_scope():
    from weftmoe.runtime import _exchange_supported, _ordered_gin

    args = ((10, 3), "nvfp4", True, 4, 32, 4096, 8, 32768)
    assert _ordered_gin(*args)
    for i, v in enumerate(((10, 0), "bf16", False, 1, 16, 512, 16, 32769)):
        assert not _ordered_gin(*args[:i], v, *args[i + 1:])
    assert _exchange_supported("nvfp4", True, 16, 4096, 1280)
    for args in (("fp8", True, 16), ("nvfp4", False, 16), ("nvfp4", True, 4), ("nvfp4", True, 64)):
        assert not _exchange_supported(*args, 4096, 1536)


@pytest.mark.parametrize("precision", ["fp8", "nvfp4"])
@pytest.mark.parametrize("nodes,hidden,minimum", [(2, 2048, 8192), (2, 4096, 4096), (4, 2048, 4096)])
def test_ordered_capacity(precision, nodes, hidden, minimum):
    from weftmoe.runtime import _ordered_gin

    args = ((10, 3), precision, True, nodes, nodes * 8, hidden, 10)
    for capacity in (minimum - 1, 32769):
        assert not _ordered_gin(*args, capacity)
    for capacity in (minimum, minimum + 1, 32768):
        assert _ordered_gin(*args, capacity)


def test_affinity_handshake(monkeypatch):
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
            remote = dict(config, max_tokens=8191) if mismatch else config
            peers[-1] = remote, error, "no affinity"

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    args = dict(group=object(), stream=SimpleNamespace(device="cuda"), training=True, precision="nvfp4",
                experts=128, top_k=8, hidden=2048, intermediate=512, max_tokens=8192, max_rows=8192 * 16 * 8,
                nvfp4_scales=(1.,) * 6)
    with pytest.raises(ValueError, match="incompatible"):
        TensorRuntime(**args)
    backend.assert_not_called()
    mismatch = False
    rt = TensorRuntime(**args)
    assert rt.local_exchange is None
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


@pytest.fixture(scope="module")
def host_kernels(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a host C++17 compiler")
    directory = tmp_path_factory.mktemp("gin_return")
    for name in ("cuda_runtime.h", "cuda_bf16.h"):
        (directory / name).touch()
    root = Path(__file__).resolve().parents[1]
    lib = directory / ("_gin_return_host" + sysconfig.get_config_var("EXT_SUFFIX"))
    subprocess.run([
        compiler, "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", "-ffp-contract=off",
        "-I", directory, "-I", sysconfig.get_path("include"), "-I", Path(torch.__file__).parent / "include",
        "-I", root / "src/cuda/blackwell", root / "tests/sm103_gin_return_host.cpp", "-o", lib,
    ], check=True, timeout=120)
    spec = importlib.util.spec_from_file_location("_gin_return_host", lib)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("k", [8, 10])
def test_host_prefix(host_kernels, k):
    # Dense rows use a returned BF16 row. For the others, send individual
    # slots. Switch the earliest eligible rows while the imbalance improves.
    half, cap = k // 2, 9
    for counts in ([half] * cap, [half + 1] * cap, [0, 2, k, half, 0, half + 1]):
        slots = torch.tensor(counts)
        prefix = (torch.arange(k) < slots[:, None]).flatten().cumsum(0, dtype=torch.int32)
        flags = torch.empty(4, cap, dtype=torch.int32)
        out = torch.empty(2, cap, dtype=torch.int32)
        host_kernels.prefix_flags(prefix.data_ptr(), flags.data_ptr(), len(counts), cap, k, 0)
        scan = flags.flatten().cumsum(0, dtype=torch.int32)
        host_kernels.prefix_match(scan.data_ptr(), out.data_ptr(), cap, k, 0)

        slots = torch.cat((slots, slots.new_zeros(cap - len(counts))))
        dense = slots > half

        def imbalance(mask):
            return 2 * cap + mask.sum() - slots[~mask].sum()

        threshold = half + int(imbalance(dense) > 0)
        for i in (slots == threshold).nonzero().flatten():
            trial = dense.clone()
            trial[i] = ~trial[i]
            if abs(imbalance(trial)) <= abs(imbalance(dense)):
                dense = trial
        assert torch.equal(out[0], dense.cumsum(0))
        assert torch.equal(out[1], (slots * ~dense).cumsum(0))


@pytest.mark.parametrize("k", [8, 10])
def test_host_relay_capacity(host_kernels, k):
    # All sources elect the same reducer. Its per-source reservation cannot
    # fit, so every node must agree to reduce at the original source.
    cap, local = 3, 16
    counts = [2, 6, 0, 0] if k == 8 else [1, 3, 6, 0]
    ids = torch.arange(4, dtype=torch.int32).repeat_interleave(torch.tensor(counts)) * local
    packets = torch.zeros(4, 4 + cap * 2 * k, dtype=torch.int32)
    packets[:, 0] = cap
    packets[:, 4:].view(4, cap, -1)[:, :, :k] = ids
    geometry = (cap, 0, 0, 4096, k, local, 0, packets.stride(0) * 4)
    packed = torch.empty(4 * cap, dtype=torch.int32)
    bound = torch.empty(4, 4 * cap, dtype=torch.int32)
    candidate = torch.empty_like(packed)
    host_kernels.relay_count(geometry, packets.data_ptr(), 0, packed.data_ptr(), bound.data_ptr(), 0, 0)
    assert (packed == sum(n << (4 * i) for i, n in enumerate(counts))).all()
    assert torch.equal(bound, torch.tensor(counts)[:, None].expand_as(bound))
    load = bound.sum(1, dtype=torch.int32)
    host_kernels.relay_choose(geometry, bound.data_ptr(), load.data_ptr(), candidate.data_ptr(), 0)
    assert (candidate == counts.index(max(counts))).all()
    fit = bound.sum(1).max() <= cap * (k - 1)
    assert not fit
    dest, desc = torch.empty_like(packed), torch.empty_like(packed)
    lengths, tails = torch.empty(8, 4 * cap, dtype=torch.int32), torch.empty(8, cap, dtype=torch.int32)
    host_kernels.relay_lengths(geometry, packed.data_ptr(), candidate.data_ptr(), fit.data_ptr(),
                               dest.data_ptr(), desc.data_ptr(), lengths.data_ptr(), tails.data_ptr(), 0)
    assert torch.equal(dest, torch.arange(4).repeat_interleave(cap))
    assert not tails.any()
    assert torch.equal(lengths[:4].sum(1), cap * counts[0] * torch.tensor([0, 1, 1, 1]))
    assert torch.equal(lengths[4:].sum(1), cap * torch.tensor(counts))


def check_relay_offsets(layout, groups, node, cap):
    """Rebuild the sender, receiver and tail offsets from the slot owners."""
    _, dest, _, _, end, base, tail, tail_base = layout
    rows, k = groups.shape
    source = torch.arange(rows, device=groups.device) // cap
    costs = []
    first = groups.min(1).values
    for owner in range(4):
        n = (groups == owner).sum(1)
        # One full BF16 result or two BF16 slots for an FP32 prefix.
        n = torch.where((first == owner) & (n > 2), torch.where(n == k, 1, 2), n)
        costs.append(n)
    sends = [costs[node] * ((dest == p) & (dest != node)) for p in range(4)]
    receives = [cost * (dest == node) for cost in costs]
    assert torch.equal(end - base[:, None], torch.stack(sends + receives).cumsum(1))
    remote = dest != source
    tx = (remote & (dest == node)).view(4, cap)
    rx = torch.stack([remote & (dest == p) for p in range(4)]).view(4, 4, cap)[:, node]
    assert torch.equal(tail - tail_base[:, None], torch.cat((tx, rx)).cumsum(1))


@pytest.fixture
def host_returns(host_kernels, monkeypatch):
    pytest.importorskip("triton")
    from weftmoe import blackwell_ordered, blackwell_relay

    monkeypatch.setattr(torch.cuda, "current_stream", lambda: SimpleNamespace(cuda_stream=0))
    for module in (blackwell_ordered, blackwell_relay):
        monkeypatch.setattr(module, "extension", lambda: host_kernels)


@pytest.mark.parametrize("nodes", [2, 4])
@pytest.mark.parametrize("fp8", [False, True])
def test_return_on_host(host_returns, nodes, fp8):
    with torch.device("cpu"):
        exercise(nodes, fp8)


@pytest.mark.skipif(os.environ.get("WEFTMOE_TEST_SM103_GIN_ROWS") != "1", reason="needs SM103 and GIN headers")
def test_ordered_gin():
    # Emulate the rail on one device, running the production CUDA kernels.
    with torch.device("cuda"):
        for count in (2, 4):
            for original_slots in (False, True):
                exercise(count, original_slots)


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
        rt.buffer = team.view(torch.uint8).flatten() if fp8 else SimpleNamespace(topk_idx=team.long())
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
            check_relay_offsets(rt.layout, groups, node, cap)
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
