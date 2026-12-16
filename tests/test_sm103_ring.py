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

    if not CUDA_HOME or not (Path(CUDA_HOME) / "bin/nvcc").is_file():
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
        ws = host.Workspace(*args, fp4, 0, True)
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
        blocks, bounded, full, active_blocks = host.fp8_ring(*args, True, m)
        assert 0 < active_blocks <= blocks
        if h == 4096 and capacity == 8192 and m == 256:
            assert active_blocks * m == 3840
        assert full == (capacity <= 512)
        block_bytes = (h + i) * (m + ((m + 127) // 128) * 4)
        assert blocks >= floor(m)
        assert blocks * block_bytes <= limit
        if bounded:
            assert (blocks + 1) * block_bytes > limit


def test_interleaved_dependencies(host, tmp_path):
    import subprocess

    src, cuda, include, _ = bc._toolchain()
    exe = tmp_path / "check_interleaved"
    subprocess.run([
        os.getenv("CXX", "c++"), "-std=c++20", f"-I{src}", f"-I{include}",
        f"-I{cuda}/include", f"-I{cuda}/include/cccl",
        str(Path(__file__).with_name("test_sm103_interleaved.cpp")), "-o", str(exe)
    ], check=True)
    subprocess.run([exe], check=True)
