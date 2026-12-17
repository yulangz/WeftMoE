from types import SimpleNamespace

import pytest

from weftmoe._sglang_api import _legacy_workspace_tokens, _split_workspace_tokens


@pytest.mark.parametrize("api", ["legacy", "split", "split_server_args"])
@pytest.mark.parametrize(
    ("graph", "max_bs", "buckets", "requests", "spec", "expected"),
    [
        # Graph padding and eager target verify both use the target width.
        (True, None, [1, 4, 63], 8, {"speculative_num_draft_tokens": 9}, (567, 567)),
        (True, 64, None, 1024, {"speculative_num_draft_tokens": 9}, (9216, 1024)),
        (False, 64, [64], 1024, {"speculative_num_draft_tokens": 9}, (9216, 1024)),
        (None, None, None, 1024, {"speculative_num_draft_tokens": 9}, (9216, 1024)),
        # Draft decode can be wider than verify, including outside capture.
        (True, 32, [32], 80, {"speculative_num_draft_tokens": 4,
                               "speculative_eagle_topk": 6}, (480, 480)),
        # Draft extend can exceed both target verify and draft decode.
        (True, 64, [64], 80, {"speculative_num_draft_tokens": 4,
                               "speculative_eagle_topk": 2,
                               "speculative_num_steps": 8}, (720, 576)),
        (True, 64, [64], 16, {"speculative_num_draft_tokens": 3,
                               "max_speculative_num_draft_tokens": 8}, (512, 512)),
        # Optional speculative fields may be absent in a non-spec worker.
        (True, 16, [1, 32], 8, {}, (128, 32)),
    ],
)
def test_workspace_tokens(api, graph, max_bs, buckets, requests, spec, expected):
    schedule = dict(chunked_prefill_size=64, max_prefill_tokens=128,
                    max_running_requests=requests)
    if api == "legacy":
        args = SimpleNamespace(**schedule, **spec, disable_cuda_graph=not graph,
                               cuda_graph_bs=buckets, cuda_graph_max_bs=max_bs)
        capacity = _legacy_workspace_tokens
    else:
        config = None if graph is None else SimpleNamespace(
            decode=SimpleNamespace(backend="full" if graph else "disabled",
                                   bs=buckets, max_bs=max_bs))
        args = SimpleNamespace(
            get_exec=lambda: SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=config)),
            get_schedule=lambda: SimpleNamespace(**schedule),
        )
        accessor = "get_spec" if api == "split" else "get_server_args"
        setattr(args, accessor, lambda: SimpleNamespace(**spec))
        capacity = _split_workspace_tokens

    assert (capacity(args, decode=False), capacity(args, decode=True)) == expected


@pytest.mark.parametrize("requests, graph_bs, dp, spec, expected", [
    (None, 0, 8, {}, 0),
    (None, 128, 8, {"speculative_num_draft_tokens": 9}, 1152),
    (512, 16, 8, {}, 64),
    (512, 64, 8, {"max_speculative_num_draft_tokens": 12}, 768),
    (512, 0, 8, {"speculative_eagle_topk": 6}, 384),
    (32, 0, 1, {"speculative_num_steps": 8, "enable_multi_layer_eagle": True}, 512),
    (32, 0, 1, {"speculative_num_steps": 8}, 288),
])
def test_decode_bound(requests, graph_bs, dp, spec, expected):
    from weftmoe._sglang_api import _decode_tokens

    schedule = SimpleNamespace(max_running_requests=requests)
    assert _decode_tokens(schedule, SimpleNamespace(**spec), graph_bs, dp) == expected


def test_decode_alignment_and_runner():
    from weftmoe._sglang_api import _decode_tokens

    schedule = SimpleNamespace(max_running_requests=520)
    runner = SimpleNamespace(decode_num_tokens_per_req=lambda *, num_draft_tokens: num_draft_tokens + 1)
    spec = SimpleNamespace(speculative_num_draft_tokens=6)
    assert _decode_tokens(schedule, spec, 0, 8, runner, lambda n: (n + 7) // 8 * 8) == 72 * 7
    assert _decode_tokens(schedule, spec, 0, 8, runner, adaptive_width=9) == 65 * 9


def test_collective_decode_rows():
    pytest.importorskip("triton")
    from weftmoe.sglang import _batch_phase, _capture_bound, _collective_decode_rows

    runner = SimpleNamespace(require_mlp_tp_gather=True, max_num_token=960, captured_req_width=5)
    assert _capture_bound(runner, 16, True) == 80
    runner.require_mlp_tp_gather = False
    assert _capture_bound(runner, 16, True) == 960
    assert _capture_bound(runner, 16, False) == 80
    batch = SimpleNamespace(global_forward_mode=None, forward_mode=SimpleNamespace(),
                            global_num_tokens_cpu=[0, 17, 65], is_extend_in_batch=False)
    with _batch_phase(True, batch):
        assert _collective_decode_rows(1, True) == _collective_decode_rows(65, True) == 65
        assert _collective_decode_rows(17, False) == 17
        with _batch_phase(False):
            assert _collective_decode_rows(1, True) == 0
        with _batch_phase(True, capture_rows=80):
            assert _collective_decode_rows(1, True) == 80
        assert _collective_decode_rows(1, True) == 65
    batch.is_extend_in_batch = True
    batch.forward_mode = SimpleNamespace(is_target_verify=lambda: True)
    with _batch_phase(False, batch):
        assert _collective_decode_rows(1, True) == 0
        batch.global_forward_mode = batch.forward_mode
        assert _collective_decode_rows(1, True) == 65
        batch.global_num_tokens_cpu = None
        assert _collective_decode_rows(1, True) == 0
    assert _collective_decode_rows(17, False) == 0


def test_split_worker_capacity(monkeypatch):
    common = pytest.importorskip("sglang.srt.utils.common")
    if not hasattr(common, "get_cuda_graph_max_batch_size"):
        pytest.skip("requires split SGLang runner")
    from weftmoe._sglang_api import _split_shared_tokens

    monkeypatch.setattr(common, "get_cuda_graph_max_batch_size", lambda n: (n + 7) // 8 * 8)
    monkeypatch.setattr(common, "get_eager_max_batch_size", lambda n: n)
    graph = SimpleNamespace(decode=SimpleNamespace(backend="full", max_bs=512, bs=[1, 512]),
                            prefill=SimpleNamespace(backend="piecewise", bs=[512, 2048]))
    schedule = SimpleNamespace(chunked_prefill_size=512, max_prefill_tokens=1024, max_running_requests=520)
    context = SimpleNamespace(
        get_exec=lambda: SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=graph)),
        get_parallel=lambda: SimpleNamespace(attn_dp_size=8),
        get_schedule=lambda: schedule,
        get_spec=lambda: SimpleNamespace(speculative_num_draft_tokens=9),
        max_prefill_buffer_tokens=lambda: 1536,
    )
    assert _split_shared_tokens(context, None) == (2048, 72 * 9)
    graph.prefill.backend = "disabled"
    graph.decode.backend = "disabled"
    assert _split_shared_tokens(context, None) == (1536, 65 * 9)
    schedule.max_running_requests = None
    assert _split_shared_tokens(context, None) == (1536, 0)
    graph.decode.backend = "full"
    assert _split_shared_tokens(context, None) == (512 * 9, 512 * 9)
