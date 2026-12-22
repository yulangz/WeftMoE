"""Host-only SM103 ring planning checks. The layout binding needs the CUDA toolkit."""

import os
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("triton")
from weftmoe import blackwell_cutlass as bc


@pytest.fixture(scope="module")
def host():
    from torch.utils.cpp_extension import CUDA_HOME

    cuda_home = CUDA_HOME or os.environ.get("CUDA_HOME")
    if not cuda_home or not (Path(cuda_home) / "bin/nvcc").is_file():
        pytest.skip("requires CUDA toolkit")
    if not (Path(os.getenv("CUTLASS_INCLUDE_DIR", "third_party/cutlass/include")) / "cute/tensor.hpp").is_file():
        pytest.skip("requires CUTLASS headers")
    return bc.native()


def test_combine_groups():
    assert [bc.combine_groups(n, 8192) for n in (0, 1, 64, 65, 128, 129)] == [0, 16, 16, 8, 8, 0]
    assert bc.combine_groups(64, 2048) == 8
    assert bc.combine_groups(64, 768) == 3
    assert bc.combine_groups(64, 1152) == 0


@pytest.mark.parametrize("capacity", [1, 64, 512, 513, 8192, 131072])
@pytest.mark.parametrize("shape", [(2048, 512, 256, 8), (4096, 2048, 288, 8), (8192, 2048, 512, 10)])
def test_activation_budget(host, shape, capacity):
    h, i, e, k = shape
    limit = 3 << 30
    args = (8, e, capacity, k, h, i, 148)
    # A first route to each expert, then full M-sized groups on one expert.
    routes = min(capacity, 512) * k * 8
    active = min(e // 8, routes)

    def floor(m):
        return active + (routes - active) // m

    for fp4 in (False, True):
        ws = host.Workspace(*args, fp4, 0, True, min(capacity, 512))
        assert ws.full == (capacity <= 512)
        assert ws.ring % 1920 == 0
        assert 0 < ws.active_ring <= ws.ring and ws.active_ring % 1920 == 0
        if h == 4096 and capacity == 8192:
            assert ws.active_ring == 3840 < ws.ring
        assert all(ws.ring // m >= floor(m) for m in bc.FORWARD_TILES)
        # Check the actual address range up to the return mailbox.
        ring_bytes = ws.bytes - ws.capacity * k * h * 2 - ws.offsets[4]
        assert 0 < ring_bytes <= limit
        if ws.bounded:
            assert ring_bytes + 1920 * ((h + i) * (1 if fp4 else 2) + 4) > limit
        if shape[0] == 8192 and capacity == 8192:
            assert ws.bounded
        if shape[0] == 2048 and capacity == 64:
            assert ws.ring == 13440  # logical input bound, independent of 1920-row input stride
    for m in (*bc.FORWARD_TILES, 256):
        blocks, bounded, full, active_blocks = host.fp8_ring(*args, True, m, min(capacity, 512))
        assert 0 < active_blocks <= blocks
        if h == 4096 and capacity == 8192 and m == 256:
            assert active_blocks * m == 3840
        assert full == (capacity <= 512)
        block_bytes = (h + i) * (m + ((m + 127) // 128) * 4)
        assert blocks >= floor(m)
        assert blocks * block_bytes <= limit
        if bounded:
            assert (blocks + 1) * block_bytes > limit


@pytest.mark.parametrize("name", ["interleaved", "readiness"])
def test_scheduler_dependencies(host, tmp_path, name):
    import subprocess

    src, cuda, include, _ = bc._toolchain()
    exe = tmp_path / f"check_{name}"
    subprocess.run([
        os.getenv("CXX", "c++"), "-std=c++20", f"-I{src}", f"-I{include}",
        f"-I{cuda}/include", f"-I{cuda}/include/cccl",
        str(Path(__file__).with_name(f"test_sm103_{name}.cpp")), "-pthread", "-o", str(exe)
    ], check=True)
    subprocess.run([exe], check=True, timeout=30)


@pytest.mark.parametrize("i", [512, 4096, 4224, 8192, 8320, 8448, 16384])
@pytest.mark.parametrize("fp4", [False, True])
def test_readiness_layout(host, i, fp4):
    # Reconstruct every host offset independently. The mask reuses the
    # original signal slab, including for streaming and full decode.
    ranks, experts, cap, k, h = 8, 256, 8192, 8, 2048
    for decode in (0, 64):
        ws = host.Workspace(ranks, experts, cap, k, h, i, 148, fp4, 0, True, decode)
        words = (2 * i // 128 + 63) // 64
        assert ws.ring // min(bc.FORWARD_TILES) * words <= 1 << 20
        n = ws.capacity
        pool = n * ranks * k + experts // ranks * (max(bc.FORWARD_TILES) - 1)
        pool = (pool + 1919) // 1920 * 1920
        token = host.signal_bytes + experts * n * k * 4 + pool * 12
        data = h // 2 if fp4 else h * 2
        scale = h // 16 if fp4 else 0
        sf = token + data * n
        ids = sf + scale * n
        gates = ids + n * k * 8
        first = gates + n * k * 4
        first_sf = first + data * ws.ring
        second = first_sf + scale * ws.sf_ring + ws.ring * 4
        second_sf = second + (i // 2 if fp4 else 2 * i) * ws.ring
        end = second_sf + (i // 16 if fp4 else 0) * ws.sf_ring
        assert list(ws.offsets) == [token, sf, ids, gates, first, first_sf, second, second_sf]
        assert ws.bytes == end + n * k * h * 2


def test_wide_ticket_overflow(host):
    with pytest.raises(ValueError, match="tickets"):
        host.Workspace(8, 256, 1 << 24, 8, 2048, 16384, 148, False, 0)


@pytest.mark.parametrize("requested", [0, 128, 640, 8192])
def test_shared_ring(host, requested):
    args = (8, 288, 8192, 8, 4096, 2048, 148)
    for fp4 in (False, True):
        ws = host.Workspace(*args, fp4, 0, True, requested)
        assert ws.active_ring == 3840
        if requested == 0:
            assert ws.ring == ws.active_ring
        blocks = {m: ws.ring // m for m in bc.FORWARD_TILES}
        plan = bc.DecodePlan(8, 8, 36, blocks, requested, False)
        assert plan.capacity() == 0
        if requested == 8192:
            assert 0 < plan.limit < requested
        else:
            assert plan.limit == requested
        with plan.batch(plan.limit):
            assert plan.capacity() == plan.limit
            with plan.batch(plan.limit + 1):
                assert plan.capacity() == 0
            if requested:
                with pytest.raises(ValueError):
                    plan.capacity(plan.limit + 1)
                assert plan.capacity(plan.limit) == plan.limit
        assert plan.capacity() == 0

    for m in (*bc.FORWARD_TILES, 256):
        count, _, full, live = host.fp8_ring(*args, True, m, requested)
        plan = bc.DecodePlan(8, 8, 36, {m: count}, requested, False)
        assert full == (plan.limit == args[2])
        if not requested:
            assert count == live
        elif requested <= 640:
            assert plan.limit == requested


def test_decode_plan_all_tiles():
    # One tile can run out of blocks before every expert has one.
    plan = bc.DecodePlan(8, 4, 64, {16: 100, 128: 63}, 128, False)
    assert plan.limit == 1
    plan = bc.DecodePlan(8, 4, 64, {16: 64, 128: 65}, 128, False)
    assert plan.limit == 2
    assert bc.DecodePlan(8, 4, 64, {16: 64}, 2, True).capacity() == 2


@pytest.mark.parametrize("precision", ["bf16", "nvfp4"])
@pytest.mark.parametrize("decode_only", [False, True])
@pytest.mark.parametrize("capability, expected", [((10, 0), 0), ((10, 3), None)])
def test_short_inference_protocol(monkeypatch, precision, decode_only, capability, expected):
    """Only single-node SM103 inference may pass automatic sizing to the backend."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch
    import torch.distributed as dist
    from weftmoe import blackwell_locality
    from weftmoe.runtime import TensorRuntime

    monkeypatch.setattr(dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(dist, "get_rank", lambda group: 0)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, obj, group: out.__setitem__(0, obj))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "mock")
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device: None)
    monkeypatch.setattr(blackwell_locality, "requested", lambda: False)
    monkeypatch.setattr(blackwell_locality, "status", lambda: (False, None))
    monkeypatch.setattr(bc, "native", lambda: None)
    workspace = Mock()
    monkeypatch.setattr(bc, "ExpertWorkspace", workspace)
    args = dict(group=object(), stream=SimpleNamespace(device=0), experts=16, top_k=4, hidden=2048,
                intermediate=512, max_tokens=64, max_rows=256, training=False, precision=precision,
                decode_only=decode_only)
    runtime = TensorRuntime(**args)
    assert workspace.call_args.kwargs["decode_max_tokens"] == expected
    for width in (4096, 4224, 8192, 8320, 16384):
        TensorRuntime(**dict(args, intermediate=width))
    for width in (4225, 16512):
        with pytest.raises(ValueError, match="shape|intermediate"):
            TensorRuntime(**dict(args, intermediate=width))
    with pytest.raises(ValueError, match="int32"):
        TensorRuntime(**dict(args, hidden=65536, intermediate=16384))
    if capability == (10, 0):
        with pytest.raises(ValueError, match="SM103"):
            runtime.decode_batch(64)
        with pytest.raises(ValueError, match="SM103"):
            TensorRuntime(**args, decode_max_tokens=64)


@pytest.mark.parametrize("fp4", [False, True])
def test_multi_node_child_always_streams(monkeypatch, fp4):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import torch
    from weftmoe.blackwell_multinode import MultiNodeRuntime, NVFP4MultiNodeRuntime, NodeTransport

    class StopBeforeAllocation(Exception):
        pass

    monkeypatch.setattr(NodeTransport, "init_team", lambda self, group, nodes: setattr(self, "local_group", group))
    monkeypatch.setattr(torch.cuda, "default_stream", lambda device: None)
    workspace = Mock(side_effect=StopBeforeAllocation)
    monkeypatch.setattr(bc, "ExpertWorkspace", workspace)
    backend = NVFP4MultiNodeRuntime if fp4 else MultiNodeRuntime
    with pytest.raises(StopBeforeAllocation):
        backend(object(), 32, 4, 2048, 512, 64, SimpleNamespace(device=0), False, 1, nodes=2)
    assert workspace.call_args.kwargs["decode_max_tokens"] == 0


@pytest.mark.parametrize("budget", [0, -1, (3 << 30) + 1])
def test_ring_override_cannot_raise_budget(host, budget):
    args = (8, 32, 641, 4, 2048, 512, 148)
    with pytest.raises(ValueError, match="budget"):
        host.Workspace(*args, False, 0, _test_ring_bytes=budget)
    with pytest.raises(ValueError, match="budget"):
        host.fp8_ring(*args, False, 256, _test_ring_bytes=budget)
