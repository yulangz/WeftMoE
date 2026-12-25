"""Exercise NVFP4 SwiGLU and dW2 rounding boundaries on one eight-GPU SM103 node.

PYTHONPATH=. torchrun --standalone --nproc-per-node=8 tests/torchrun_sm103_nvfp4_recompute.py
"""

import math
import os

import torch
import torch.distributed as dist

from torchrun_sm100_nvfp4 import reference_gemm
from weftmoe.nvfp4 import NVFP4Scales, prepare_nvfp4_weights
from weftmoe.runtime import TensorRuntime


EP, H, INTERMEDIATE, E, K = 8, 2048, 512, 256, 8
# A power of two exercises the reciprocal shortcut in the old block encoder.
SU = 2.0**-32
SCALES = NVFP4Scales(1.0, 1.0, SU, 1.0, 1.0, SU)


def fixture():
    """Compute a CPU oracle on the only nonzero blocks, independently of the training tape."""
    # X and each FC1 row have their scale-setting peaks in disjoint columns.
    # Only column zero contributes to the dot, so both BF16 projections are exact.
    x = torch.zeros(2, 16, dtype=torch.bfloat16)
    x[:, 0], x[:, 1] = 1, 6
    w1 = torch.zeros(2, 2, 16, 16, dtype=x.dtype)
    w1[0, 0, :2, 0], w1[1, 0, :2, 0] = 32, -24
    w1[:, 0, :2, 2] = 48
    w1[:, 1, :2, 0] = torch.tensor([1.0, 1 / 32])
    w1[:, 1, :2, 2] = 6 * w1[:, 1, :2, 0]
    w2 = 6 * torch.eye(2, 16, dtype=x.dtype)
    dy = 6 * torch.eye(2, dtype=x.dtype)

    # sigmoid(32) rounds to 1. Just below 28.5, division by 6 gives an
    # E4M3 scale of 4.5. Multiplication by float(1/6) hits the tie and gives 5.
    below = torch.nextafter(torch.tensor(28.5), torch.tensor(0.0))
    # For gate -24, a rounded base-2 exponent models the fast exponential.
    # The score puts the two paths on opposite sides of an E4M3 midpoint.
    scores = torch.tensor([below * SU / 32, 0.9154848])[:, None] * torch.tensor([1.0, 0.125])
    outputs, gradients = [], []
    for expert in range(2):
        ab = reference_gemm(x, w1[expert].flatten(0, 1), 1.0, 1.0).bfloat16()
        gate, up = ab.float().chunk(2, 1)
        weighted = gate * torch.sigmoid(gate) * up * scores[expert, :, None]
        peak = weighted[0, 0].abs() / SU
        if expert == 0:
            assert peak == below
            assert (peak / 6).to(torch.float8_e4m3fn).float() == 4.5
            assert (peak * (1 / 6)).to(torch.float8_e4m3fn).float() == 5
        else:
            exp2 = torch.exp2(torch.tensor(24.0) * math.log2(math.e))
            approx = 24 * (1 / (1 + exp2)) * scores[expert, 0] / SU
            assert peak < 3.5625 < approx
            assert (peak / 6).to(torch.float8_e4m3fn).float() == 0.5625
            assert (approx / 6).to(torch.float8_e4m3fn).float() == 0.625

        # The K owners return identical BF16 contributions. Each local expert
        # sees two rows from each source, exactly one block along the dW2
        # reduction axis. A common permutation of these 16 rows is immaterial.
        y = reference_gemm(weighted, w2, SU, 1.0).bfloat16() * K
        dw2 = reference_gemm(dy.T.repeat(1, EP), weighted.T.repeat(1, EP), 1.0, SU).bfloat16()
        # The small channel disappears in row quantization but survives when
        # recomputing from FP32 activations and quantizing along tokens.
        assert not y[:, 1].any() and dw2[:, 1].all()
        outputs.append(y)
        gradients.append(dw2)
    return x.repeat(2, 1), scores.flatten(), w1, w2, dy.repeat(2, 1), torch.cat(outputs), torch.stack(gradients)


@torch.no_grad()
def exercise(device):
    rows, scores, fc1, fc2, upstream, y_ref, dw2_ref = fixture()
    n = len(rows)
    local = E // EP
    x = torch.zeros(n, H, device=device, dtype=rows.dtype)
    dy = torch.zeros_like(x)
    x[:, :16], dy[:, :2] = rows, upstream
    w1 = x.new_zeros(local, 2 * INTERMEDIATE, H)
    w2 = x.new_zeros(local, H, INTERMEDIATE)
    w1[:2].view(2, 2, INTERMEDIATE, H)[:, :, :16, :16] = fc1
    w2[:2, :2, :16] = fc2
    # Send the two pairs to the first two experts on every rank.
    ids = torch.arange(K, device=device, dtype=torch.int32) * local
    routes = ids[None, :] + torch.arange(n, device=device, dtype=torch.int32)[:, None] // 2
    gates = scores.to(device)[:, None].expand(n, K).contiguous()
    config = dict(group=dist.group.WORLD, hidden=H, intermediate=INTERMEDIATE, experts=E, top_k=K,
                  precision="nvfp4", nvfp4_scales=SCALES, max_tokens=n, max_rows=n * EP * K)
    train = TensorRuntime(**config, training=True)
    try:
        packed = train.prepare_training_weights(w1, w2)
        first = train.forward_async(x, routes, gates, *packed, retain_backward_state=False)
        tape = train.forward(x, routes, gates, *packed)
        dw2 = train.backward(tape, dy)[3]
    finally:
        train.close()

    serve = TensorRuntime(**config, training=False, decode_max_tokens=1)
    try:
        packed = prepare_nvfp4_weights(w1, w2, weight_scales=(SCALES.w1, SCALES.w2), die_local=serve.die_affinity)
        with serve.decode_batch(1):
            assert serve.native.decode_plan.capacity(1) == 1
            decoded = torch.cat([serve.inference_nvfp4(0, *row, packed)
                                 for row in zip(x.split(1), routes.split(1), gates.split(1), strict=True)])
    finally:
        serve.close()

    y = torch.zeros_like(x)
    grad = torch.zeros_like(dw2)
    y[:, :2], grad[:2, :2, :16] = y_ref, dw2_ref
    checks = {
        "no-save vs recompute": (first.output, tape.output),
        "decode vs train": (decoded, tape.output),
        "Y scale": (tape.output[:2], y[:2]),
        "Y SiLU": (tape.output[2:], y[2:]),
        "dW2 scale": (dw2[0], grad[0]),
        "dW2 SiLU": (dw2[1], grad[1]),
        "dW2 idle": (dw2[2:], grad[2:]),
    }
    errors = torch.stack([(a.view(torch.int16) != b.view(torch.int16)).sum() for a, b in checks.values()])
    dist.all_reduce(errors)
    if errors.any():
        raise AssertionError(f"Differing BF16 elements across EP8: {dict(zip(checks, errors.tolist()))}")
    if not dist.get_rank():
        print("EP8 NVFP4 training, recompute, decode and independent dW2 references passed bitwise", flush=True)


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        assert dist.get_world_size() == EP and torch.cuda.get_device_capability() == (10, 3)
        exercise(device)
    finally:
        dist.destroy_process_group()
