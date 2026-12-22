"""Recapture must not reuse request/KV indices from a completed rollout."""

from dataclasses import fields
from types import SimpleNamespace

import pytest
import torch


def test_recapture_without_optional_version_specific_buffers():
    from weftmoe.sglang import _reset_decode_inputs
    buffers = SimpleNamespace(seq_lens=torch.full((4,), 19),
                              seq_lens_cpu=torch.full((4,), 19))
    _reset_decode_inputs(SimpleNamespace(buffers=buffers, seq_len_fill_value=2))
    assert torch.equal(buffers.seq_lens, torch.full((4,), 2))
    assert torch.equal(buffers.seq_lens_cpu, torch.full((4,), 2))


def test_recapture_restores_sglang_constructor_inputs():
    pytest.importorskip("sglang")
    try:
        from sglang.srt.model_executor.cuda_graph_runner import DecodeInputBuffers
    except ModuleNotFoundError:
        # The split runner recreates its buffers when init_decode_cuda_graph runs.
        from sglang.srt.model_executor.runner_utils.buffers import DecodeInputBuffers
    from weftmoe.sglang import _reset_decode_inputs

    kwargs = dict(
        device=torch.device("cpu"), max_bs=4, max_num_token=4, hidden_size=128,
        vocab_size=256, dtype=torch.bfloat16, dp_size=2, pp_size=2,
        is_encoder_decoder=True, require_mlp_tp_gather=True,
        seq_len_fill_value=2, encoder_len_fill_value=3, num_tokens_per_bs=1,
        cache_loc_dtype=torch.int64, enable_mamba_track=True,
    )
    import inspect
    if "num_tokens_per_req" in inspect.signature(DecodeInputBuffers.create).parameters:
        kwargs["num_tokens_per_req"] = kwargs.pop("num_tokens_per_bs")
        kwargs["next_token_logits_buffer"] = torch.zeros((4, kwargs.pop("vocab_size")))
    buffers = DecodeInputBuffers.create(**kwargs)
    reference = DecodeInputBuffers.create(**kwargs)
    addresses = {}
    for field in fields(buffers):
        value = getattr(buffers, field.name)
        tensors = value.values() if isinstance(value, dict) else [value]
        for tensor in tensors:
            if isinstance(tensor, torch.Tensor):
                addresses[id(tensor)] = tensor.data_ptr()
                tensor.fill_(19 if tensor.dtype != torch.bool else False)
    _reset_decode_inputs(SimpleNamespace(
        buffers=buffers, seq_len_fill_value=2, encoder_len_fill_value=3))
    for field in fields(buffers):
        actual, expected = getattr(buffers, field.name), getattr(reference, field.name)
        pairs = zip(actual.values(), expected.values()) if isinstance(actual, dict) else [(actual, expected)]
        for actual_tensor, expected_tensor in pairs:
            if actual_tensor is not None:
                assert torch.equal(actual_tensor, expected_tensor), field.name
                assert addresses[id(actual_tensor)] == actual_tensor.data_ptr()


def test_tms_private_api_guard(monkeypatch):
    from weftmoe.sglang import _check_fp8_tms_compatibility
    impl = SimpleNamespace(_primary_mem_pool=object())
    monkeypatch.setattr(torch, "__version__", "2.9.1+cu129")
    _check_fp8_tms_compatibility(impl)
    monkeypatch.setattr(torch, "__version__", "2.10.0")
    with pytest.raises(RuntimeError, match="revalidate"):
        _check_fp8_tms_compatibility(impl)
    monkeypatch.setattr(torch, "__version__", "2.9.1")
    monkeypatch.setattr(torch.cuda.memory, "_cuda_releasePool", None)
    with pytest.raises(RuntimeError, match="allocation-pool"):
        _check_fp8_tms_compatibility(impl)


@pytest.mark.parametrize("prefill_graph,decode_graph", [(False, False), (True, False), (False, True), (True, True)])
def test_split_runner_lifetime(monkeypatch, prefill_graph, decode_graph):
    from weftmoe import sglang as sg

    monkeypatch.setenv("WEFTMOE_SGLANG_KEEP_DECODE_GRAPHS", "0")
    monkeypatch.setenv("WEFTMOE_FP8", "0")
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(sg, "_recapture", False)
    monkeypatch.setattr(sg, "_recapture_prefill", False)
    events = []

    def slot(kind, captured):
        return SimpleNamespace(backend=SimpleNamespace(
            cleanup=lambda: events.append(("free", kind)))) if captured else object()

    prefill, decode = slot("prefill", prefill_graph), slot("decode", decode_graph)
    model = SimpleNamespace(
        prefill_cuda_graph_runner=prefill, decode_cuda_graph_runner=decode,
        init_prefill_cuda_graph=lambda: events.append(("init", "prefill")),
        init_decode_cuda_graph=lambda: events.append(("init", "decode")),
    )
    sg.suspend(model)
    assert model.prefill_cuda_graph_runner is (None if prefill_graph else prefill)
    assert model.decode_cuda_graph_runner is (None if decode_graph else decode)
    sg.resume(model)
    sg.resume(model)
    sg.close(model)
    for kind, captured in (("prefill", prefill_graph), ("decode", decode_graph)):
        assert [op for op, name in events if name == kind] == (["free", "init"] if captured else [])
    if not prefill_graph:
        assert model.prefill_cuda_graph_runner is prefill
    if not decode_graph:
        assert model.decode_cuda_graph_runner is decode
