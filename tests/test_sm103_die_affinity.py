"""Test the affinity decision without requiring CUDA or a CUDA compiler."""

import warnings
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from weftmoe import blackwell_locality as locality


FLAG = "WEFTMOE_SM103_DIE_AFFINITY"


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.delenv(FLAG, raising=False)
    monkeypatch.setattr(locality, "_peer_disabled", set())
    locality._supported.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: (10, 3))
    for api in ("CUDAPluggableAllocator", "MemPool", "use_mem_pool"):
        monkeypatch.setattr(torch.cuda, api, object, raising=False)
    monkeypatch.setattr(locality, "_native", lambda: SimpleNamespace(ordinal=lambda ptr: ptr))
    calls = []

    def allocate(shape, dtype, device, domain):
        calls.append((device, domain))
        return SimpleNamespace(data_ptr=lambda: domain)

    monkeypatch.setattr(locality, "empty", allocate)
    monkeypatch.setattr(locality, "mapping", lambda device: calls.append((device, "map")))
    yield calls
    locality._supported.cache_clear()


def test_default_probes_both_pools_once_per_device(probe, monkeypatch):
    assert locality.enabled()
    assert locality.enabled(torch.device("cuda:0"))
    monkeypatch.setenv(FLAG, "1")
    assert locality.enabled(0)
    assert locality.enabled(torch.device("cuda:1"))
    assert probe == [(d, step) for d in (0, 1) for step in (0, 1, "map")]


def test_opt_out_skips_cuda_and_invalid_flag_is_an_error(probe, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected CUDA query"))
    monkeypatch.setenv(FLAG, "0")
    assert not locality.enabled()
    monkeypatch.setenv(FLAG, "2")
    with pytest.raises(ValueError, match=FLAG):
        locality.enabled()
    assert not probe


@pytest.mark.parametrize("capability", [(9, 0), (10, 0)])
def test_other_architectures_warn_only_on_explicit_request(probe, monkeypatch, capability):
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device: capability)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not locality.enabled()
    monkeypatch.setenv(FLAG, "1")
    with pytest.warns(RuntimeWarning, match="requires an SM103"):
        assert not locality.enabled()
    assert not probe


@pytest.mark.parametrize("failure", ["torch", "extension", "ordinal", "topology"])
def test_unavailable_warns_once_and_uses_ordinary_layout(probe, monkeypatch, failure):
    def unavailable(*args):
        raise RuntimeError("unsupported")

    if failure == "torch":
        monkeypatch.delattr(torch.cuda, "MemPool")
    elif failure == "extension":
        monkeypatch.setattr(locality, "_native", unavailable)
    elif failure == "ordinal":
        # A usable topology cache alone does not imply driver support.
        monkeypatch.setattr(locality, "_native", lambda: SimpleNamespace(ordinal=lambda ptr: 0))
    else:
        monkeypatch.setattr(locality, "mapping", unavailable)
    with pytest.warns(RuntimeWarning, match="die affinity disabled") as caught:
        assert not locality.enabled()
        monkeypatch.setenv(FLAG, "1")
        assert not locality.enabled()
    assert len(caught) == 1


def test_peer_fallback_is_device_local(probe):
    assert locality.enabled(0)
    with pytest.warns(RuntimeWarning, match="EP ranks"):
        locality.disable_for_peer(0, [1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert not locality.enabled()
        assert locality.enabled(1)


def test_oom_is_not_an_unsupported_environment(probe, monkeypatch):
    def oom(*args):
        raise torch.cuda.OutOfMemoryError("test")

    monkeypatch.setattr(locality, "empty", oom)
    with pytest.raises(torch.cuda.OutOfMemoryError):
        locality.enabled()
