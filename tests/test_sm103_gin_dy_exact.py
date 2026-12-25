"""Lightweight CPU exercise of the real DYX1 codec and the independent wire audit."""

from pathlib import Path
import shutil
import struct
import subprocess

import pytest
import torch

from weftmoe import blackwell_gin as gin


def packet_nbytes(packet):
    _, _, count, raw = packet[:16].view(torch.int32).tolist()
    return ((16 + count * 4 + 15) // 16) * 16 + count * 192 + raw * 64


@pytest.fixture(scope="module")
def codec(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("requires a host C++17 compiler")
    root = Path(__file__).resolve().parents[1]
    exe = tmp_path_factory.mktemp("dy-exact") / "cpu"
    subprocess.run([compiler, "-std=c++17", "-O0", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas",
                    "-I", root / "src/cuda/blackwell", root / "tests/sm103_gin_dy_exact_host.cpp", "-o", exe],
                   check=True, timeout=20)

    def generate(parts):
        hidden = parts[0].shape[1]
        cap = max(1, *(len(part) for part in parts))
        assert len(parts) == 4 and all(part.shape[1] == hidden and part.dtype == torch.int16 for part in parts)
        source = b"".join(struct.pack("<I", len(part)) + part.contiguous().numpy().tobytes() for part in parts)
        result = subprocess.run([exe, str(hidden), str(cap)], input=source, capture_output=True, timeout=10, check=True)
        stride = gin.dy_exact_stride(cap, hidden)
        assert len(result.stdout) == 4 * stride
        packets = torch.frombuffer(bytearray(result.stdout), dtype=torch.uint8).view(4, stride)
        for packet, part in zip(packets, parts, strict=True):
            magic, rows, count, raw = packet[:16].view(torch.int32).tolist()
            assert (magic, rows, count) == (0x31585944, len(part), part.numel() // 128)
            assert packet_nbytes(packet) <= stride
            # Independently derive the canonical base and raw escape mask.
            mag = part.reshape(-1, 128).int() & 0x7fff
            exp = mag >> 7
            base = (exp.amax(1) - 14).clamp_min(0)
            literal = ((mag != 0) & (exp < base[:, None])).any(1)
            descriptors = packet[16:16 + 4 * len(mag)].view(torch.int32)
            assert torch.equal(literal, descriptors < 0)
            assert torch.equal(base[~literal], descriptors[~literal])
            assert raw == int(literal.sum())
            assert sorted((~descriptors[literal]).tolist()) == list(range(raw))
        return packets
    return generate


def test_all_patterns_and_random(codec):
    # All 65536 BF16 patterns reach the compact path, including every
    # signaling/quiet NaN payload, signed zeros, and all subnormals.
    all_bits = torch.arange(65536).short().view(512, 128)
    generator = torch.Generator().manual_seed(4713)
    noise = torch.randint(-32768, 32768, (512, 128), dtype=torch.int16, generator=generator)
    mixed = noise.clone()
    mixed[::3] = all_bits[::3]
    packets = codec([all_bits, noise, mixed, all_bits[:0]])
    assert [int(p[:16].view(torch.int32)[3]) for p in packets] == [0, 512, 341, 0]
    assert int(packet_nbytes(packets[-1])) == 16


def test_boundaries_and_padding(codec):
    blocks = torch.zeros(5, 128, dtype=torch.int16)
    blocks[:, 1::2] = -32768
    blocks[1, :2] = torch.tensor([110 << 7, 124 << 7])
    blocks[2, :2] = torch.tensor([110 << 7, 125 << 7])
    blocks[3, :4] = torch.tensor([1, 0x7f80, -1, -128])
    blocks[4, :4] = torch.tensor([0x7f80, -128, 0x7fc1, -1])
    packets = codec([blocks, blocks[:3], blocks[:1], blocks[:4]])
    assert packets[0, 16:36].view(torch.int32).tolist() == [0, 110, -2, -1, 241]
    codec([blocks[:0]] * 4)


def test_wide_rows_uneven_peers(codec):
    generator = torch.Generator().manual_seed(472)
    for hidden, rows in ((256, 296), (4096, 18)):
        data = torch.randn((rows, hidden * 2), generator=generator).bfloat16().view(torch.int16)[:, ::2]
        packets = codec([data, data[:1], data[:rows - 1], data.t().contiguous().t()])
        assert int(packet_nbytes(packets[0])) < data.numel() * 2
