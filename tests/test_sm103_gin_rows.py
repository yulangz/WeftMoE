"""Single-GPU check for the native NVFP4 GIN row permutation.

Run on SM103 with the GIN build dependencies installed. No process group is needed.

    PYTHONPATH=. python tests/test_sm103_gin_rows.py

For allocation boundary checks, disable the caching allocator and run under memcheck.

    PYTHONPATH=. PYTORCH_NO_CUDA_MEMORY_CACHING=1 compute-sanitizer --tool memcheck \
        --padding 128 --error-exitcode 1 python tests/test_sm103_gin_rows.py
"""

from itertools import zip_longest
import os
import random
from types import SimpleNamespace

import torch


def _dispatch(lanes):
    """Pull one token per active source in rank order, then pad the expert."""
    rows = [v for group in zip_longest(*lanes) for v in group if v is not None]
    return rows + [-1] * (max(128, (len(rows) + 127) // 128 * 128) - len(rows))


def _layout(cap, nodes, stride, k, sizes, rng):
    split = (cap + 1) // 2
    src, ends, expected, targets = [], [], [], []
    for expert, (first, second) in enumerate(sizes):
        # Build the two independent dispatches from source coordinates. Keep
        # the original single-window addresses for dY and the return slots.
        windows = []
        for n, start, width in ((first, 0, split), (second, split, cap - split)):
            lanes = [[] for _ in range(8)]
            span = 8 * nodes * width
            # Concentrate the first expert on rank seven through the last
            # token of each window. Other experts exhaust ranks unevenly.
            if expert == 0:
                hits = range(span - n, span)
            elif expert == len(sizes) - 1 and n >= 2:
                hits = [0, *sorted(rng.sample(range(1, span - 1), n - 2)), span - 1]
            else:
                hits = sorted(rng.sample(range(span), n))
            for hit in hits:
                lane_node, token = divmod(hit, width)
                lane, node = divmod(lane_node, nodes)
                origin = (lane * stride + node * cap + start + token) * k + k - 1 - expert
                lanes[lane].append(origin)
            windows.append(lanes)
            expected.extend(_dispatch(lanes))
        src.extend(_dispatch([sorted(a + b) for a, b in zip(*windows, strict=True)]))
        ends.append(len(src))
        targets.append(len(expected))
    return src, ends, expected, targets


def _check(match, device, h, i, k, nodes, cap, sizes, extra):
    stride = (nodes * cap + 127) // 128 * 128
    buffer = SimpleNamespace(hidden=h, intermediate_hidden=i, num_topk=k, num_max_tokens_per_rank=stride)
    src, ends, expected, targets = _layout(cap, nodes, stride, k, sizes, random.Random(cap))
    # Distinct slot per expert makes each live origin unique. Build the
    # lookup before poisoning capacity beyond the last scheduled row.
    lookup = {v: row for row, v in enumerate(src) if v >= 0}
    src.extend([(7 * stride + nodes * cap - 1) * k + k - 1] * extra)
    rows = len(src)
    x = torch.randint(256, (rows, h // 16 * 9), dtype=torch.uint8, device=device)
    ab = torch.randint(-32768, 32768, (rows, 2 * i), dtype=torch.int16, device=device).view(torch.bfloat16)
    gates = torch.randn(rows, device=device, dtype=torch.float32)
    origins = torch.tensor(src, dtype=torch.int32, device=device)
    bounds = origins.new_tensor(ends)
    inputs = x, ab, gates, origins, bounds
    snapshot = tuple(t.clone() for t in inputs)
    y, out_ab, out_gates, out_origins, out_ends = match(buffer, cap, *inputs)
    for before, after in zip(snapshot, inputs, strict=True):
        assert torch.equal(before.view(torch.uint8), after.view(torch.uint8)), "input was modified"

    case = (h, k, cap)
    assert out_ends.device == out_origins.device == device
    assert out_ends.dtype == out_origins.dtype == torch.int32
    assert out_ends.tolist() == targets, case
    reserved = len(out_origins)
    assert len(expected) <= reserved <= rows + 128 * len(ends)
    expected.extend([-1] * (reserved - len(expected)))
    assert out_origins.tolist() == expected, ("source addresses or padding", case)
    index = torch.tensor([lookup[v] if v >= 0 else -1 for v in expected], device=device)
    padding = index < 0
    index.clamp_min_(0)

    def panels(packed):
        # All E2M1 codes precede all E4M3 scales, including reserved rows.
        codes, scales = packed.view(-1).split([len(packed) * (h // 2), len(packed) * (h // 16)])
        return codes.view(len(packed), -1), scales.view(len(packed), -1)

    for name, old, new in zip(("X", "X scales", "AB", "gates"), (*panels(x), ab, gates),
                              (*panels(y), out_ab, out_gates), strict=True):
        assert new.shape == (reserved, *old.shape[1:]) and new.dtype == old.dtype, (name, case)
        ref = old.view(torch.uint8).view(rows, -1).index_select(0, index)
        ref.masked_fill_(padding[:, None], 0)
        assert torch.equal(new.view(torch.uint8).view(reserved, -1), ref), (name, case)


def main():
    from weftmoe.blackwell_gin import match_pipeline_rows

    device = torch.device("cuda", torch.cuda.current_device())
    torch.cuda.manual_seed(312)
    with torch.cuda.stream(torch.cuda.Stream(device=device)):
        for h, i, nodes in ((2048, 512, 2), (3072, 768, 4), (4096, 1280, 4)):
            for j, cap in enumerate((4095, 4096, 4097, 8191, 8192, 8193)):
                k = (8, 10)[j % 2]
                sizes = [(cap, 0), (17, cap - 17), (0, 129), (65, 63), (128, 128), (0, 0), (1, 1), (127, 2)]
                _check(match_pipeline_rows, device, h, i, k, nodes, cap, sizes, 256 if cap % 2 else 0)
        # Cross a warp boundary in the expert prefix scan.
        _check(match_pipeline_rows, device, 2048, 512, 8, 2, 8193, sizes + [(0, 0)] * 56, 128)
        # Test sparse and completely empty batches at larger capacities.
        _check(match_pipeline_rows, device, 3072, 768, 10, 4, 20481, [(1, 17), (33, 2), (0, 0), (7, 9)] * 2, 128)
        _check(match_pipeline_rows, device, 4096, 1280, 10, 4, 32768, [(0, 0)] * 8, 128)
    print("Native NVFP4 GIN row checks passed")


def test_sm103_gin_rows():
    if os.getenv("WEFTMOE_TEST_SM103_GIN_ROWS") != "1":
        import pytest
        pytest.skip("Opt in with WEFTMOE_TEST_SM103_GIN_ROWS=1 on an SM103 GIN build host")
    main()


if __name__ == "__main__":
    main()
