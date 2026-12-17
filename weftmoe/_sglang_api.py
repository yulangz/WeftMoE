"""SGLang worker hooks before and after the 0.5.20 executor split."""

from functools import cache
from types import SimpleNamespace


def _spec_width(spec):
    draft_topk = getattr(spec, "speculative_eagle_topk", None) or 1
    width = max(
        getattr(spec, "speculative_num_draft_tokens", None) or 1,
        getattr(spec, "max_speculative_num_draft_tokens", None) or 1,
        (getattr(spec, "speculative_num_steps", None) or 0) + 1,
        draft_topk,
    )
    return width, draft_topk


def _workspace_tokens(schedule, spec, graph_bs, *, decode):
    """Bound MoE input rows before allocating either worker workspace."""
    requests = schedule.max_running_requests or 1
    width, draft_topk = _spec_width(spec)
    if decode:
        # Capture can run any speculative phase here. Eager decode only
        # expands the batch for the draft model's top-k branches.
        return max(graph_bs * width, requests * draft_topk)
    return max(
        max(graph_bs, requests) * width,
        schedule.chunked_prefill_size or 8192,
        schedule.max_prefill_tokens or 16384,
    )


def _legacy_graph_bs(args):
    return 0 if args.disable_cuda_graph else max(
        args.cuda_graph_max_bs or 1, max(args.cuda_graph_bs or (), default=1)
    )


def _legacy_workspace_tokens(args, *, decode):
    return _workspace_tokens(args, args, _legacy_graph_bs(args), decode=decode)


def _split_config(context):
    graph = context.get_exec().graph.cuda_graph_config
    graph_bs = 0
    if graph is not None and getattr(graph.decode, "backend", None) != "disabled":
        graph_bs = max(graph.decode.max_bs or 1, max(getattr(graph.decode, "bs", None) or (), default=1))
    get_spec = getattr(context, "get_spec", None)
    spec = get_spec() if get_spec is not None else context.get_server_args()
    return context.get_schedule(), spec, graph_bs


def _split_workspace_tokens(context, *, decode):
    return _workspace_tokens(*_split_config(context), decode=decode)


def _decode_tokens(schedule, spec, graph_bs, dp_size, runner=None, align=lambda n: n, *, adaptive_width=1):
    """Pre-KV estimate for the shared Blackwell ring. Graph BS is per worker.

    The request limit is global under DP attention. A missing limit is
    resolved by the KV allocator later. Don't guess it or resize a live
    graph workspace: oversized eager batches use streaming dispatch.
    """
    requests = schedule.max_running_requests
    eager_bs = max(1, requests // dp_size) if requests else 0
    width, topk = _spec_width(spec)
    width = max(width, adaptive_width)
    if runner is not None and hasattr(runner, "decode_num_tokens_per_req"):
        drafts = max(getattr(spec, "speculative_num_draft_tokens", None) or 1,
                     getattr(spec, "max_speculative_num_draft_tokens", None) or 1)
        width = max(width, runner.decode_num_tokens_per_req(num_draft_tokens=drafts))
    if getattr(spec, "enable_multi_layer_eagle", False):
        width = max(width, 2 * (spec.speculative_num_steps or 0))
    if getattr(runner, "is_draft_worker", False) and getattr(
        runner.spec_algorithm, "is_frozen_kv_mtp", lambda: False
    )():
        eager_bs *= topk
    return max(graph_bs, align(eager_bs) if eager_bs else 0) * width


def _legacy_decode_tokens(args, runner):
    dp = args.dp_size if args.enable_dp_attention else 1
    return _decode_tokens(args, args, _legacy_graph_bs(args), dp, runner)


def _split_shared_tokens(context, runner):
    """Shared SM103 input stride and direct-dispatch reservation in worker rows."""
    from sglang.srt.utils.common import get_cuda_graph_max_batch_size, get_eager_max_batch_size

    dp = context.get_parallel().attn_dp_size
    schedule, spec, graph_bs = _split_config(context)
    if schedule.max_running_requests and graph_bs:
        # SGLang clips graph buckets to its padded, per-worker request pool.
        pool = max(1, schedule.max_running_requests // dp)
        graph_bs = min(graph_bs, get_cuda_graph_max_batch_size(pool))
    if getattr(spec, "speculative_adaptive", False):
        from sglang.srt.speculative.adaptive_spec_params import resolve_candidate_steps_from_config

        steps = resolve_candidate_steps_from_config(spec.speculative_adaptive_config)
        adaptive_width = max(steps, default=0) + 1
    else:
        adaptive_width = 1
    decode = _decode_tokens(schedule, spec, graph_bs, dp, runner, get_eager_max_batch_size,
                            adaptive_width=adaptive_width)
    config = context.get_exec().graph.cuda_graph_config
    prefill = getattr(config, "prefill", None)
    buckets = () if getattr(prefill, "backend", "disabled") == "disabled" else prefill.bs or ()
    ceiling = getattr(context, "max_prefill_buffer_tokens", lambda: 0)()
    capacity = max(schedule.chunked_prefill_size or 8192, schedule.max_prefill_tokens or 16384,
                   ceiling, max(buckets, default=0), decode)
    return capacity, decode


@cache
def worker_api():
    try:
        from sglang.srt.model_executor.cuda_graph_runner import CudaGraphRunner, get_is_capture_mode, model_capture_mode
    except ModuleNotFoundError as exc:
        if exc.name != "sglang.srt.model_executor.cuda_graph_runner":
            raise
    else:
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.model_executor.model_runner_kv_cache_mixin import ModelRunnerKVCacheMixin
        from sglang.srt.server_args import get_global_server_args

        return SimpleNamespace(
            prefill_capture=None, model_runner=ModelRunner,
            pool=(ModelRunnerKVCacheMixin, "init_memory_pool"), replay=(CudaGraphRunner, "replay"),
            capturing=get_is_capture_mode, capture_mode=model_capture_mode, weight_apis=(ModelRunner,),
            dp=lambda: get_global_server_args().enable_dp_attention,
            shared_tokens=lambda runner: (
                _legacy_workspace_tokens(get_global_server_args(), decode=False),
                _legacy_decode_tokens(get_global_server_args(), runner),
            ),
            workspace_tokens=lambda *, decode: _legacy_workspace_tokens(get_global_server_args(), decode=decode),
        )

    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.model_runner_components.weight_exporter import WeightExporter
    from sglang.srt.model_executor.model_runner_components.weight_updater import WeightUpdater
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import PrefillCudaGraphRunner
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode, model_capture_mode
    from sglang.srt import runtime_context

    return SimpleNamespace(
        prefill_capture=PrefillCudaGraphRunner, model_runner=ModelRunner,
        pool=(ModelRunner, "alloc_memory_pool"), replay=(DecodeCudaGraphRunner, "execute"),
        capturing=get_is_capture_mode, capture_mode=model_capture_mode, weight_apis=(WeightUpdater, WeightExporter),
        dp=lambda: runtime_context.get_parallel().enable_dp_attention,
        shared_tokens=lambda runner: _split_shared_tokens(runtime_context, runner),
        workspace_tokens=lambda *, decode: _split_workspace_tokens(runtime_context, decode=decode),
    )
