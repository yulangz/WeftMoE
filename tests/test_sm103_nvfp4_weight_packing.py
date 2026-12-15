import pytest
import torch

from weftmoe.nvfp4_backward import quantize


pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)


@pytest.mark.parametrize("scales", [(1 / 64, 1 / 32), (0.011, 0.013)])
def test_dual_weight_pack_matches_both_orientations(scales):
    from weftmoe.nvfp4 import prepare_nvfp4_weights, prepare_training_weights

    device = torch.device("cuda")
    params = [
        torch.randn(shape, dtype=torch.bfloat16, device=device)
        for shape in ((3, 768, 512), (3, 512, 384))
    ]
    for w in params:
        w[:, -1, :4] = w.new_tensor([-0.0, 1.0, -1e38, 1e38])
        w[:, :16, :16] = 2**-22  # Zero-scale block in both directions.
    forward = prepare_nvfp4_weights(*params, weight_scales=scales, die_local=False)
    dual = prepare_training_weights(*params, weight_scales=scales, die_local=False)
    for w, scale, got, expected in zip(
        params, scales, dual, (forward.fc1, forward.fc2)
    ):
        assert all(torch.equal(a, b) for a, b in zip(got.forward, expected))
        transposed = quantize(w.flatten(0, 1), None, scale, regular=w.shape[1])[1]
        assert all(
            torch.equal(a.flatten(), b.flatten())
            for a, b in zip(got.transposed, transposed)
        )


def test_die_local_transpose_bytes_and_scale_placement():
    from weftmoe.blackwell_locality import _native, enabled
    from weftmoe.nvfp4 import prepare_training_weights

    if not enabled():
        pytest.skip("requires CUDA locality domains")
    params = [
        torch.randn(shape, device="cuda", dtype=torch.bfloat16)
        for shape in ((3, 768, 768), (3, 768, 384))
    ]
    ordinary = prepare_training_weights(*params, die_local=False)
    local = prepare_training_weights(*params, die_local=True)
    for standard, split in zip(ordinary, local):
        for low, high, expected in zip(
            split.transposed, split.transposed_high, standard.transposed
        ):
            assert [_native().ordinal(t.data_ptr()) for t in (low, high)] == [0, 1]
            combined = torch.cat([t.reshape(3, -1) for t in (low, high)], dim=1)
            assert torch.equal(combined, expected.reshape_as(combined))


@pytest.mark.parametrize("local", [True, False])
def test_repack_keeps_captured_layout_and_addresses(local, monkeypatch):
    from weftmoe import blackwell_locality
    from weftmoe.nvfp4 import prepare_nvfp4_weights

    if local and not blackwell_locality.enabled():
        pytest.skip("requires CUDA locality domains")
    params = [torch.randn(shape, device="cuda", dtype=torch.bfloat16)
              for shape in ((2, 512, 512), (2, 512, 256))]
    out = prepare_nvfp4_weights(*params, die_local=local)
    monkeypatch.setattr(blackwell_locality, "enabled", lambda *_: pytest.fail("re-probed during refresh"))
    params[1].neg_()
    expected = prepare_nvfp4_weights(*params, die_local=local)
    refreshed = prepare_nvfp4_weights(*params, out=out)
    for name in ("fc1", "fc2"):
        data, sf = getattr(refreshed, name)
        reference, ref_sf = getattr(expected, name)
        prev, prev_sf = getattr(out, name)
        assert data is prev and sf is prev_sf and torch.equal(sf, ref_sf)
        if local:
            assert all(torch.equal(a, b) for a, b in zip(data.halves, reference.halves, strict=True))
        else:
            assert torch.equal(data, reference)
    with pytest.raises(ValueError, match="placement"):
        prepare_nvfp4_weights(*params, die_local=not local, out=out)
