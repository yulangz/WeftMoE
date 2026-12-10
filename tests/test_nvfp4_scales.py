"""Scale range diagnostics for representative NVFP4 training blocks."""

import pickle

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from weftmoe.nvfp4 import NVFP4Weights, nvfp4_block_stats, prepare_nvfp4_weights  # noqa: E402


def test_default_dy_scale_boundaries():
    scale = 1 / 32
    # Zero input, underflow, half-ulp tie, min subnormal, normal, max, overflow.
    maxima = torch.tensor([0, 2**-16, 6 * scale * 2**-10, 6 * scale * 2**-9, 0.1, 84, 100])
    blocks = maxima[:, None].expand(-1, 16)
    assert nvfp4_block_stats(blocks, scale) == {
        "blocks": 7, "nonzero_to_zero": 2, "subnormal_scale": 1, "above_range": 1,
    }


def test_input_x_scale_boundaries():
    scale = 1 / 32
    maxima = torch.tensor([0, 2**-16, 6 * scale * 2**-9, 6 * scale * 2**-6, 49, 84, 85])
    stats = nvfp4_block_stats(maxima[:, None].expand(-1, 16), scale, operand="x")
    assert stats == {"blocks": 7, "nonzero_to_zero": 1, "subnormal_scale": 1, "above_range": 1}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Weight preparation requires CUDA")
def test_row_pack_accepts_partial_k_tile():
    # FC1 has 192 packed bytes per row, shorter than a packing program.
    w1 = torch.empty((1, 512, 384), dtype=torch.bfloat16, device="cuda")
    w2 = torch.empty((1, 384, 256), dtype=torch.bfloat16, device="cuda")
    assert prepare_nvfp4_weights(w1, w2).fc1[0].shape == (1, 512, 192)


def test_old_nvfp4_rows_are_migrated_once():
    canonical = torch.arange(32, dtype=torch.int8).reshape(1, 32, 1)
    wire = canonical.view(1, 2, 2, 8, 1).transpose(1, 2).reshape_as(canonical)
    scales = torch.arange(32)
    weights = NVFP4Weights((wire, scales), (wire, scales), (1., 1.))
    assert torch.equal(weights.fc1[0], canonical)
    assert weights.fc1[1] is scales and weights.fc2[0] is wire
    assert torch.equal(pickle.loads(pickle.dumps(weights)).fc1[0], canonical)
    archived = object.__new__(NVFP4Weights)
    archived.__setstate__(dict(fc1=(wire, scales), fc2=(wire, scales), tensor_scales=(1., 1.)))
    assert torch.equal(archived.fc1[0], canonical)
