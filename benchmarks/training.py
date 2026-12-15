#!/usr/bin/env python3
"""Eager training cycle or isolated FWD/BWD with varying tokens/routes (torchrun).

Input preparation is untimed. This exercises changing communication sizes, not
a full training step: expert weights are fixed and there is no optimizer.
Forward-only retains X/GU until device completion and reports both cache-ready
and release-inclusive wall time. Default training timing includes weight packing.
FP8 prepares fixed quantized weights before timing;
source activation quantization remains inside the measured FWD/BWD calls.
Backward-only prepares and synchronizes a fresh Forward tape outside timing;
its cache-ready measurement ends with gradients live, before external release.
"""

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import time

import torch
import torch.distributed as dist

from benchmarks.models import add_model_arguments, resolve_model
from benchmarks.workload import make_workload, workload_sha256


def main(*, blackwell=False):
    description = "Blackwell Megatron grouped expert training." if blackwell else __doc__
    parser = argparse.ArgumentParser(description=description)
    training_parser = argparse.ArgumentParser(add_help=False) if blackwell else parser
    if blackwell:
        parser.add_argument("--batch-invariant", action=argparse.BooleanOptionalAction, default=True,
                            help="Pin the WeftMoE forward arithmetic across token counts and EP sizes")
        parser.add_argument("--backend", choices=("megatron", "weft"), default="megatron")
        parser.add_argument("--precision", choices=("bf16", "fp4", "fp8"), default="bf16")
        parser.add_argument("--numbered-domain-map", action="store_true",
                            help="Place weights on both dies but assign TPCs by number (single-node affinity control)")
        parser.add_argument("--resident-nvfp4-weights", action="store_true",
                            help="Publish both NVFP4 training weight layouts before timing")
    else:
        parser.add_argument("--backend", choices=("training", "megatron"), required=True)
        parser.set_defaults(precision="bf16")
    training_parser.add_argument("--prequantized-inputs", action="store_true",
                           help="Supply rowwise FP8 X (and dY on Hopper); prepare before timing, include packet copy")
    training_parser.add_argument("--fp8", action="store_true",
                           help="training block-wise FP8; prepare fixed weights outside timing")
    parser.add_argument("--dispatcher", choices=("alltoall", "flex"),
                        default="alltoall" if blackwell else "flex",
                        help="Megatron communication backend: NCCL all-to-all or DeepEP")
    parser.add_argument("--deepep-num-sms", type=int, default=20)
    parser.add_argument("--moe-permute-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bias-activation-fusion", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--route-trace",
                        help="Captured *.routes.pt path with {rank}; load sibling *.gates.pt and cycle layers")
    parser.add_argument("--tokens", type=int, nargs="+", default=[8192, 20480])
    add_model_arguments(parser)
    parser.add_argument("--warmups", type=int, default=10)
    parser.add_argument("--samples", type=int, default=20)
    parser.add_argument("--sample-pause-ms", type=float, default=0,
                        help="Untimed pause before each sample, e.g. for clock stability checks")
    parser.add_argument("--prime-trace", action=argparse.BooleanOptionalAction, default=blackwell,
                        help="Replay the trace once untimed to warm dynamic compiler/allocator variants")
    parser.add_argument("--verify", action="store_true",
                        help="Check output/dX/dGate/dW1/dW2 against Torch instead of timing")
    training_parser.add_argument("--backward-identity", action="store_true",
                           help="Verify the communication-only diagnostic, not a training kernel")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--forward-only", action="store_true",
                        help="Time training forward with saved X/GU, tape release and synchronize, without backward")
    mode.add_argument("--backward-only", action="store_true",
                      help="Time backward on a fresh, synchronized Forward tape; Forward is untimed")
    parser.add_argument("--sync-forward", action="store_true",
                        help="Synchronize at the FWD/BWD boundary for separate device-complete phase timings")
    training_parser.add_argument("--weight-grad-dtype", choices=("bf16", "float32"),
                           help="FP8 dW output type; default float32. Use bf16 to match BF16 baseline output.")
    training_parser.add_argument("--prepared-weights", action="store_true",
                        help="Time forward with resident expert weights prepared before measurement")
    training_parser.add_argument("--stream-ordered", action="store_true",
                           help="Use training async training entrypoints, matching the Megatron adapter")
    parser.add_argument("--accumulate-main-grad", action="store_true",
                        help="Accumulate FP32 parameter gradients: TE fused wgrad, training per-parameter add as in DDP")
    parser.add_argument("--trace-kernels", action="store_true",
                        help="Record CUDA entries during the first numerical check, outside performance runs")
    training_parser.add_argument("--profile-stages", action="store_true",
                           help="Collect cached-FWD stage counters from the diagnostic tensor adapter")
    training_parser.add_argument("--trace-stage-kernels", action="store_true",
                           help="Separate CUPTI diagnostic run for notify/repack/main GPU durations")
    parser.add_argument("--cuda-trace-dir", type=Path,
                        help="Export CUPTI CPU/CUDA traces with FWD/BWD ranges after warmup; diagnostic only")
    parser.add_argument("--ncu-range", action="store_true",
                        help="Bracket one measured iteration with cudaProfilerStart/Stop for NCU app-range replay")
    training_parser.add_argument("--report-window-padding", action="store_true",
                           help="Compare hypothetical per-window and canonical M128 padding, outside timing")
    parser.add_argument("--report-communication", action="store_true",
                        help="Count route-derived dispatch/return payloads outside timing")
    training_parser.add_argument("--timeline-dir", type=Path,
                           help="Download the final FWD timeline, outside timing; requires a timeline build")
    training_parser.add_argument("--ring-tokens", type=int, default=512)
    training_parser.add_argument("--ring-depth", type=int, default=8)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--token-std-fraction", type=float, default=0.1,
                        help="Per-rank normal token std / nominal tokens; truncate at +/-3 std")
    parser.add_argument("--route-bias-std", type=float, default=0.5,
                        help="Std of per-step shared expert-logit bias; 0 gives uniform routing in expectation")
    parser.add_argument("--route-distribution", choices=("random", "balanced"), default="random",
                        help="Balance expert counts in complete periods, keeping token lengths and gate scores")
    training_defaults = training_parser.parse_args([]) if blackwell else None
    args = parser.parse_args(namespace=training_defaults)
    resolve_model(args)
    if blackwell and args.numbered_domain_map and (args.backend != "weft" or
            os.environ.get("WORLD_SIZE") != os.environ.get("LOCAL_WORLD_SIZE")):
        parser.error("--numbered-domain-map requires single-node WeftMoE with die affinity enabled")
    if blackwell and args.resident_nvfp4_weights and (args.backend != "weft" or args.precision != "fp4"):
        parser.error("--resident-nvfp4-weights requires --backend weft --precision fp4")
    if blackwell and args.precision == "fp8":
        args.fp8 = True
        args.weight_grad_dtype = "bf16"
    if args.precision == "fp4" and args.verify:
        parser.error("--verify uses strict BF16 parity thresholds")
    if args.prequantized_inputs and not args.fp8:
        parser.error("--prequantized-inputs requires --fp8")
    if args.weight_grad_dtype is not None and not args.fp8:
        parser.error("--weight-grad-dtype is an FP8 option; BF16 already returns BF16 dW")
    if args.fp8 and (args.backend not in ("training", "weft") or args.prepared_weights):
        parser.error("--fp8 requires training without --prepared-weights")
    if args.backward_identity and (args.backend != "training" or not args.verify):
        parser.error("--backward-identity requires training --verify and an identity diagnostic build")
    if args.prepared_weights and (args.backend == "megatron" or not args.forward_only or args.precision != "bf16"):
        parser.error("--prepared-weights requires WeftMoE BF16 --forward-only")
    if args.trace_kernels and not args.verify:
        parser.error("--trace-kernels requires --verify")
    if args.accumulate_main_grad and args.verify:
        parser.error("--accumulate-main-grad is a cumulative timing mode, not per-call parity")
    if args.profile_stages and (args.backend != "training" or not args.forward_only):
        parser.error("--profile-stages requires --backend training --forward-only")
    if args.trace_stage_kernels and (args.backend != "training" or not args.forward_only):
        parser.error("--trace-stage-kernels requires --backend training --forward-only")
    if args.cuda_trace_dir and (args.backend == "megatron" or args.verify or args.trace_stage_kernels):
        parser.error("--cuda-trace-dir requires a WeftMoE timing run without --verify/--trace-stage-kernels")
    if args.cuda_trace_dir and args.prepared_weights:
        parser.error("--cuda-trace-dir does not support the direct --prepared-weights inference entrypoint")
    if args.ncu_range and (args.samples != 1 or args.verify or args.cuda_trace_dir or args.trace_stage_kernels):
        parser.error("--ncu-range requires --samples 1 and no other tracing/verification mode")
    if args.timeline_dir and (args.backend != "training" or not args.forward_only or args.verify):
        parser.error("--timeline-dir requires training forward-only diagnostics without --verify")
    if min(args.tokens) < 1 or args.samples < 1 or args.warmups < 0:
        parser.error("tokens and samples must be positive; warmups must be nonnegative")
    if not 1 <= args.top_k <= args.experts:
        parser.error("top-k must be between 1 and experts")
    if any(not math.isfinite(value) or value < 0
           for value in (args.token_std_fraction, args.route_bias_std)):
        parser.error("distribution standard deviations must be finite and nonnegative")
    os.environ["WEFTMOE_STATIC_RING_TOKENS"] = str(args.ring_tokens)
    os.environ["WEFTMOE_STATIC_RING_CONTRIBUTION_WINDOWS"] = str(args.ring_depth)

    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    if blackwell:
        from benchmarks.sm100.hardware import check_blackwell, check_finite

        check_blackwell()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    if args.experts % world:
        parser.error("experts must be divisible by the EP world size")
    generator = torch.Generator(device="cuda").manual_seed(args.seed + rank)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16,
                           generator=generator) * 0.03

    owned = args.experts // world
    w1 = rand(owned, 2 * args.intermediate, args.hidden)
    w2 = rand(owned, args.hidden, args.intermediate)
    for tokens in args.tokens:
        batches = make_workload(args, tokens, rank, "cuda", args.route_distribution)
        workload = dict(tokens=[routes.shape[0] for routes, _ in batches],
                        sha256=workload_sha256(batches))
        workloads = [None] * world
        dist.all_gather_object(workloads, workload)
        communication = None
        if args.report_communication:
            local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
            # Route-derived payload, not NIC counters. BWD Return leaves the
            # computing expert rank; this does not model FWD's rail assignment.
            traffic = torch.zeros((len(batches), world, 3), dtype=torch.int64)
            for step, (routes, _) in enumerate(batches):
                destination = routes.long() // owned
                nodes = destination // local_world
                for node in range(world // local_world):
                    if node != rank // local_world:
                        traffic[step, rank, 0] += (nodes == node).any(dim=1).sum()
                remote = destination[nodes != rank // local_world]
                traffic[step, :, 1] = torch.bincount(remote, minlength=world)
                peers = destination[destination != rank]
                traffic[step, :, 2] = torch.bincount(peers, minlength=world)
            traffic = traffic.cuda()
            dist.all_reduce(traffic)
            communication = dict(
                rows_per_step_rank=traffic[args.warmups:].cpu().tolist(),
                columns=["dispatch_rdma_rows", "backward_return_rdma_rows",
                         "off_rank_expert_rows"],
                dispatch_bytes_per_row=2 * args.hidden,
                forward_return_bytes_per_row=2 * args.hidden,
                backward_return_bytes_per_row=2 * args.hidden + 4)
        # Size both backends for the exact same trace, including skewed routes.
        # Do not assume received rows <= 2 * nominal tokens * top-k.
        incoming = torch.stack([
            torch.bincount(routes.flatten().long(), minlength=args.experts)
            for routes, _ in batches
        ]).cuda()
        dist.all_reduce(incoming, op=dist.ReduceOp.SUM)
        expert_rows = incoming.cpu()
        if communication is not None:
            communication["expert_rows_per_step"] = expert_rows[args.warmups:].tolist()
        incoming = expert_rows.reshape(len(batches), world, owned).sum(dim=-1)
        max_tokens = max(max(workload["tokens"]) for workload in workloads)
        window_padding = None
        if args.report_window_padding:
            local_world = int(os.environ.get("LOCAL_WORLD_SIZE", world))
            nodes = world // local_world
            if nodes == 1:
                padded = (expert_rows + 127) // 128 * 128
                padded = padded.reshape(len(batches), world, owned).sum(-1)
            else:
                windows = math.ceil(max_tokens / args.ring_tokens)
                counts = torch.zeros(len(batches), nodes, windows, args.experts, dtype=torch.int64)
                for step, (routes, _) in enumerate(batches):
                    for window, chunk in enumerate(routes.split(args.ring_tokens)):
                        counts[step, rank // local_world, window] = torch.bincount(
                            chunk.flatten().long(), minlength=args.experts)
                counts = counts.cuda()
                dist.all_reduce(counts)
                padded = ((counts + 127) // 128 * 128).reshape(
                    len(batches), nodes, windows, world, owned).sum((1, 2, 4))
                assert torch.equal(counts.sum((1, 2)).cpu(), expert_rows)
            window_padding = dict(actual_rows=incoming[args.warmups:].tolist(),
                                  scope="Route-derived estimates, not kernel counters: m128_rows is the former per-window policy; canonical_m128_rows is current training FWD/BWD",
                                  m128_rows=padded[args.warmups:].tolist(),
                                  canonical_m128_rows=(
                                      ((expert_rows + 127) // 128 * 128)
                                      .reshape(len(batches), world, owned)
                                      .sum(-1)[args.warmups:].tolist()))
        max_rows = int(incoming.max()) + owned * 128
        if args.backend == "megatron":
            from benchmarks.megatron_training_backend import MegatronTrainingBackend
            runtime = MegatronTrainingBackend(args, w1, w2)
        else:
            from weftmoe.runtime import TensorRuntime

            runtime = TensorRuntime(
                group=dist.group.WORLD, experts=args.experts, top_k=args.top_k,
                hidden=args.hidden, intermediate=args.intermediate, max_tokens=max_tokens,
                max_rows=max_rows, training=True, max_saved=2,
                precision=("nvfp4" if args.precision == "fp4" else "fp8" if blackwell and args.fp8 else None),
                batch_invariant=args.batch_invariant if blackwell else True,
                fp8_workspace=args.fp8 and os.environ.get("TEST_FP8_COMPACT", "1") == "1")
            if blackwell and args.numbered_domain_map:
                if not runtime.die_affinity:
                    parser.error("--numbered-domain-map requires working die affinity")
                owner = runtime.native if args.fp8 else runtime.native.buffer
                sm = torch.arange(owner.domains.numel(), device=owner.domains.device)
                owner.domains = ((sm // 2) % 2).to(torch.uint8)
            if args.stream_ordered:
                runtime.forward = runtime.forward_async
                runtime.backward = runtime.backward_async
            if args.fp8:
                from weftmoe.fp8 import prepare_fp8_weights
                fp8_weights = prepare_fp8_weights(w1, w2)

                def fp8_forward(x, routes, gates, _w1, _w2):
                    return runtime.forward_fp8(x, routes, gates, fp8_weights,
                                               synchronize=not args.stream_ordered,
                                               weight_grad_dtype=torch.bfloat16 if args.weight_grad_dtype == "bf16" else torch.float32)

                runtime.forward = fp8_forward
            if args.accumulate_main_grad:
                main_dw1 = torch.zeros_like(w1, dtype=torch.float32)
                main_dw2 = torch.zeros_like(w2, dtype=torch.float32)
                backward = runtime.backward

                def accumulate(tape, dy):
                    dx, dg, dw1, dw2 = backward(tape, dy)
                    for destinations, sources in ((main_dw1, dw1), (main_dw2, dw2)):
                        for destination, source in zip(destinations.unbind(), sources.unbind()):
                            destination.add_(source)
                    return dx, dg, main_dw1, main_dw2

                runtime.backward = accumulate
        resident = getattr(runtime, "die_affinity", False) or (blackwell and args.resident_nvfp4_weights)
        forward_weights = (runtime.prepare_training_weights(w1, w2) if resident and not args.fp8
                           else (w1, w2))
        if args.verify:
            from benchmarks.training_reference import verify_step
            for step, (cpu_routes, cpu_gates) in enumerate(batches):
                x, dy = rand(cpu_routes.shape[0], args.hidden), rand(cpu_routes.shape[0], args.hidden)
                probe = None
                if args.trace_kernels and step == 0:
                    probe = torch.profiler.profile(activities=[
                        torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA])
                    probe.start()
                if args.backward_identity:
                    tape = runtime.forward(x, cpu_routes.cuda(), cpu_gates.cuda(), *forward_weights)
                    dx, dg, dw1, dw2 = runtime.backward(tape, dy)
                    expected = (dy.float() * args.top_k).bfloat16()
                    torch.testing.assert_close(dx, expected, rtol=0, atol=0)
                    torch.testing.assert_close(dg, torch.zeros_like(dg), rtol=0, atol=0)
                    errors = {"identity_dx_exact": True, "identity_dgate_zero": True}
                    del tape, dx, dg, dw1, dw2
                else:
                    errors = verify_step(runtime, x, cpu_routes.cuda(), cpu_gates.cuda(), w1, w2, dy, prepared=forward_weights,
                                         fp8=args.fp8)
                if probe is not None:
                    probe.stop()
                    kernels = sorted({event.name for event in probe.events()
                                      if event.device_type == torch.autograd.DeviceType.CUDA})
                    print("TRAINING_KERNEL_JSON " + json.dumps(dict(
                        rank=rank, tokens=tokens, kernels=kernels)), flush=True)
                per_rank_errors = [None] * world
                dist.all_gather_object(per_rank_errors, errors)
                if rank == 0:
                    print("TRAINING_PARITY_JSON " + json.dumps(dict(
                        nominal_tokens_per_rank=tokens, step=step,
                        errors=per_rank_errors)), flush=True)
            runtime.close()
            continue
        if args.cuda_trace_dir:
            def traced_call(function, label):
                def call(*a, **kw):
                    with torch.profiler.record_function(label):
                        return function(*a, **kw)
                return call
            runtime.forward = traced_call(runtime.forward, "weftmoe.forward")
            runtime.backward = traced_call(runtime.backward, "weftmoe.backward")
        samples = []
        forward_samples = []
        forward_ready_samples = []
        backward_ready_samples = []
        stage_profiles = []
        checkpoint_layout = "routed BF16 X + BF16 FC1 gate/up"
        if blackwell and args.precision == "fp4" and args.backend == "weft":
            checkpoint_layout = "rowwise NVFP4 X + block scales + BF16 FC1 gate/up"
        if args.precision == "fp4" and args.backend == "megatron":
            checkpoint_layout = "Megatron TE NVFP4 grouped experts"
        measurement_intervals_ns = []
        priming_steps = len(batches) if args.prime_trace else 0
        input_rng_state = generator.get_state()
        compile_graphs_before = 0
        allocator_before = None
        kernel_probe = None
        for iteration, (cpu_routes, cpu_gates) in enumerate(batches * (2 if args.prime_trace else 1)):
            if args.prime_trace and iteration == priming_steps:
                generator.set_state(input_rng_state)
            if args.backend == "megatron" and iteration == priming_steps + args.warmups:
                compile_graphs_before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
            if (args.profile_stages or args.trace_stage_kernels or args.cuda_trace_dir) and iteration == priming_steps + args.warmups:
                allocator_before = torch.cuda.memory_stats()
                if args.trace_stage_kernels or args.cuda_trace_dir:
                    kernel_probe = torch.profiler.profile(
                        activities=([torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                                    if args.cuda_trace_dir else [torch.profiler.ProfilerActivity.CUDA]))
                    kernel_probe.start()
            routes, gates = cpu_routes.cuda(), cpu_gates.cuda()
            x, dy = rand(routes.shape[0], args.hidden), rand(routes.shape[0], args.hidden)
            if args.prequantized_inputs:
                from weftmoe.fp8 import quantize_fp8
                x = quantize_fp8(x)
                if torch.cuda.get_device_capability(x.data.device) != (10, 3):
                    dy = quantize_fp8(dy)
            dist.barrier()
            torch.cuda.synchronize()
            if args.backward_only:
                tape = runtime.forward(x, routes, gates, *forward_weights)
                torch.cuda.synchronize()
                # Every rank has a complete, current tape before BWD starts.
                dist.barrier()
                torch.cuda.synchronize()
            if args.sample_pause_ms:
                time.sleep(args.sample_pause_ms / 1000)
                dist.barrier()
                torch.cuda.synchronize()
            ncu_active = args.ncu_range and iteration >= priming_steps + args.warmups
            if ncu_active:
                torch.cuda.cudart().cudaProfilerStart()
            interval_start = time.time_ns()
            start = time.perf_counter_ns()
            if not args.backward_only:
                if args.prepared_weights:
                    runtime._check(x, routes, gates, w1, w2)
                    tape = runtime.native.forward(x, routes, gates, w1, w2, layer=0)
                else:
                    tape = runtime.forward(x, routes, gates, *forward_weights)
                if args.sync_forward:
                    torch.cuda.synchronize()
                forward_end = time.perf_counter_ns()
            # Backward consumes the native Forward handle. Inspect checkpoint
            # storage while the tape is still live, including BWD-only runs.
            if iteration == 0 and args.fp8 and getattr(tape, "saved_x_bytes", None) == 0:
                checkpoint_layout = ("rowwise FP8 X + row scales + BF16 FC1 gate/up" if blackwell else
                                     "row FP8 X + row FP8 FC1 gate/up; BWD column conversion once"
                                     if hasattr(tape, "tensor_bytes")
                                     else "column FP8 X + BF16 FC1 gate/up (legacy)")
            if args.forward_only:
                # Keep the checkpoint alive until it is usable by Backward.
                torch.cuda.synchronize()
                forward_ready_us = (time.perf_counter_ns() - start) / 1000
            else:
                gradients = runtime.backward(tape, dy)
                if args.backward_only:
                    torch.cuda.synchronize()
                    backward_ready_us = (time.perf_counter_ns() - start) / 1000
                if blackwell and iteration == 0 and priming_steps + args.warmups:
                    dx, dgates, dw1, dw2 = gradients
                    check_finite(tape.output, dx, dgates, *dw1, *dw2)
                del gradients
            if blackwell and args.forward_only and iteration == 0 and priming_steps + args.warmups:
                check_finite(tape.output)
            profile = tape.profile if args.profile_stages else None
            if not args.timeline_dir:
                del tape
            torch.cuda.synchronize()
            elapsed = (time.perf_counter_ns() - start) / 1000
            if ncu_active:
                torch.cuda.cudart().cudaProfilerStop()
            if iteration >= priming_steps + args.warmups:
                samples.append(elapsed)
                if not args.backward_only:
                    forward_samples.append((forward_end - start) / 1000)
                if args.forward_only:
                    forward_ready_samples.append(forward_ready_us)
                if args.backward_only:
                    backward_ready_samples.append(backward_ready_us)
                if args.profile_stages:
                    stage_profiles.append(profile)
                measurement_intervals_ns.append((interval_start, time.time_ns()))
            if args.timeline_dir:
                if iteration == len(batches) * (2 if args.prime_trace else 1) - 1:
                    args.timeline_dir.mkdir(parents=True, exist_ok=True)
                    snapshot = tape.timeline
                    (args.timeline_dir / f"t{tokens}.rank{rank}.json").write_text(json.dumps(snapshot))
                del tape
            del x, dy, routes, gates
        allocator_delta = None
        stage_kernels = None
        if kernel_probe is not None:
            kernel_probe.stop()
            if args.cuda_trace_dir:
                args.cuda_trace_dir.mkdir(parents=True, exist_ok=True)
                kernel_probe.export_chrome_trace(str(args.cuda_trace_dir / f"t{tokens}.rank{rank}.json"))
        if kernel_probe is not None and args.trace_stage_kernels:
            stage_kernels = {}
            local = world == int(os.environ.get("LOCAL_WORLD_SIZE", world))
            split_notify = runtime.native.usage().get("separate_forward_notify",
                bool(os.environ.get("WEFTMOE_TRAINING_SPLIT_NOTIFY")))
            for label, name in (("mini_notify", "training_count_notify_kernel"),
                                ("standalone_notify", "weftmoe_training::notify_kernel"),
                                ("weight_repack", "interleave_forward_w1_kernel"),
                                ("main", "weftmoe_training::local::kernel" if local
                                 else "weftmoe_training::network::kernel")):
                events = sorted((event for event in kernel_probe.events()
                                 if event.device_type == torch.autograd.DeviceType.CUDA
                                 and name in event.name), key=lambda event: event.time_range.start)
                expected = (0 if label == "weight_repack" and
                            (args.prepared_weights or args.fp8) else args.samples)
                if ((label == "mini_notify" and split_notify) or
                        (label == "standalone_notify" and not split_notify)):
                    expected = 0
                assert len(events) == expected, (label, len(events), expected)
                stage_kernels[label] = [event.time_range.elapsed_us() for event in events]
            quant_events = sorted((event for event in kernel_probe.events()
                                   if event.device_type == torch.autograd.DeviceType.CUDA
                                   and "fp8::prepare_source_x" in event.name),
                                  key=lambda event: event.time_range.start)
            stage_kernels["source_quantization"] = [event.time_range.elapsed_us() for event in quant_events]
            if quant_events:
                assert len(quant_events) == args.samples
                notify_events = sorted((event for event in kernel_probe.events()
                                        if event.device_type == torch.autograd.DeviceType.CUDA
                                        and "weftmoe_training::notify_kernel" in event.name),
                                       key=lambda event: event.time_range.start)
                assert len(notify_events) == len(quant_events)
                stage_kernels["quant_notify_overlap"] = [
                    max(0.0, min(q.time_range.end, n.time_range.end) -
                        max(q.time_range.start, n.time_range.start))
                    for q, n in zip(quant_events, notify_events)]
        if args.profile_stages:
            allocator_after = torch.cuda.memory_stats()
            allocator_delta = {key: allocator_after[key] - allocator_before[key]
                               for key in ("num_device_alloc", "num_device_free",
                                           "num_alloc_retries", "num_ooms")}
        per_rank = [None] * world
        dist.all_gather_object(per_rank, samples)
        forward_per_rank = [None] * world
        dist.all_gather_object(forward_per_rank, forward_samples)
        ready_per_rank = [None] * world
        dist.all_gather_object(ready_per_rank, forward_ready_samples)
        backward_ready_per_rank = [None] * world
        dist.all_gather_object(backward_ready_per_rank, backward_ready_samples)
        profiles_per_rank = [None] * world if args.profile_stages else None
        if args.profile_stages:
            dist.all_gather_object(profiles_per_rank, stage_profiles)
        allocator_per_rank = [None] * world if args.profile_stages else None
        if args.profile_stages:
            dist.all_gather_object(allocator_per_rank, allocator_delta)
        kernels_per_rank = [None] * world if args.trace_stage_kernels else None
        if args.trace_stage_kernels:
            dist.all_gather_object(kernels_per_rank, stage_kernels)
        intervals_per_rank = [None] * world
        dist.all_gather_object(intervals_per_rank, measurement_intervals_ns)
        compile_graphs = None
        if args.backend == "megatron":
            compile_graphs = [None] * world
            dist.all_gather_object(compile_graphs,
                torch._dynamo.utils.counters["stats"]["unique_graphs"] - compile_graphs_before)
            assert not any(compile_graphs), compile_graphs
        workspace = [None] * world
        dist.all_gather_object(workspace, runtime.native.usage() if args.backend != "megatron" else None)
        if rank == 0:
            slowest = [max(row[i] for row in per_rank) for i in range(args.samples)]
            measured_tokens = [workload["tokens"][args.warmups:] for workload in workloads]
            flat_tokens = [count for counts in measured_tokens for count in counts]
            impl = dict(getattr(runtime, "metadata", {}))
            if blackwell and args.backend == "weft":
                impl["weights_die_local"] = runtime.die_affinity
                impl["domain_map"] = "physical" if runtime.die_affinity and not args.numbered_domain_map else "numbered"
            if blackwell and args.backend == "weft" and args.fp8 and min(flat_tokens) == max(flat_tokens) and runtime.native.local_return:
                from weftmoe.blackwell_fp8 import TrainingTile
                rows = flat_tokens[0]
                default = TrainingTile(m=runtime.native.tile_m(rows))
                cfg = runtime.native.training_profile.get(rows, default)
                if args.weight_grad_dtype != "bf16":
                    cfg = cfg._replace(backward_k=default.backward_k, backward_stages=default.backward_stages)
                impl["training_tile"] = cfg._asdict()
            print("TRAINING_CYCLE_JSON " + json.dumps(dict(
                schema_version=3, workload=("captured_routes" if args.route_trace else
                                           f"variable_tokens_{args.route_distribution}_routes"),
                route_trace=args.route_trace,
                backend=args.backend, model=args.model, world=world,
                **({"batch_invariant": args.batch_invariant} if args.backend == "weft" else {}),
                local_world_size=int(os.environ.get("LOCAL_WORLD_SIZE", world)),
                nominal_tokens_per_rank=tokens,
                seed=args.seed, token_std_fraction=args.token_std_fraction,
                token_truncation_std=3, route_bias_std=args.route_bias_std,
                route_distribution=args.route_distribution,
                workload_sha256_per_rank=[workload["sha256"] for workload in workloads],
                per_rank_tokens=measured_tokens,
                per_rank_warmup_tokens=[workload["tokens"][:args.warmups]
                                       for workload in workloads],
                per_rank_received_rows=incoming[args.warmups:].T.tolist(),
                expert_rows_min_per_step=expert_rows[args.warmups:].min(dim=-1).values.tolist(),
                expert_rows_max_per_step=expert_rows[args.warmups:].max(dim=-1).values.tolist(),
                actual_tokens_min=min(flat_tokens), actual_tokens_max=max(flat_tokens),
                actual_tokens_mean=statistics.mean(flat_tokens),
                actual_tokens_std=statistics.pstdev(flat_tokens),
                max_tokens_capacity=max_tokens, max_rows_capacity=max_rows,
                input_tokens_per_second=sum(flat_tokens) * 1e6 / sum(slowest),
                experts=args.experts, top_k=args.top_k, hidden=args.hidden,
                intermediate=args.intermediate, warmups=args.warmups,
                priming_steps=priming_steps, compiled_graphs_during_measurement=compile_graphs,
                forward_only=args.forward_only, backward_only=args.backward_only,
                input_dtype="fp8_e4m3fn" if args.prequantized_inputs else "bf16",
                input_preparation_in_timing=not args.prequantized_inputs,
                source_packet_copy_in_timing=args.prequantized_inputs,
                compute_dtype=("fp8_e4m3fn" if args.fp8 else
                               "nvfp4" if args.precision == "fp4" else "bf16"),
                weight_grad_dtype=(args.weight_grad_dtype or "float32") if args.fp8 else "bf16",
                weights_prepared_once=resident or args.prepared_weights or args.fp8,
                weight_preparation_in_timing=(False if resident or args.fp8 or args.prepared_weights else
                                              True if args.precision == "fp4" and not args.backward_only
                                              else None),
                fp8_weight_preparation=(("block_quantize" if blackwell else "fused_quantize_transpose") if args.fp8 else None),
                cuda_trace_dir=str(args.cuda_trace_dir) if args.cuda_trace_dir else None,
                stream_ordered=args.stream_ordered,
                accumulate_main_grad=args.accumulate_main_grad,
                samples=args.samples, sample_pause_ms=args.sample_pause_ms,
                wall_slowest_rank_p50_us=statistics.median(slowest),
                forward_ready_slowest_rank_p50_us=(statistics.median(
                    map(max, zip(*ready_per_rank))) if args.forward_only else None),
                per_rank_forward_ready_us=ready_per_rank,
                backward_ready_slowest_rank_p50_us=(statistics.median(
                    map(max, zip(*backward_ready_per_rank))) if args.backward_only else None),
                per_rank_backward_ready_us=backward_ready_per_rank,
                per_rank_stage_profiles=profiles_per_rank,
                window_padding=window_padding,
                communication=communication,
                per_rank_allocator_delta=allocator_per_rank,
                per_rank_stage_kernel_us=kernels_per_rank,
                forward_ready_timing_scope=("eager training forward + device synchronize; checkpoint still live"
                                            if args.forward_only else None),
                backward_ready_timing_scope=(
                    "eager backward + device synchronize; fresh Forward tape prepared untimed; gradients still live"
                    if args.backward_only else None),
                forward_slowest_rank_p50_us=(None if args.backward_only else statistics.median(
                    max(row[i] for row in forward_per_rank) for i in range(args.samples))),
                backward_slowest_rank_p50_us=(statistics.median(slowest) if args.backward_only
                    else None if args.forward_only else statistics.median(
                    max(per_rank[r][i] - forward_per_rank[r][i] for r in range(world))
                    for i in range(args.samples))),
                wall_slowest_rank_samples_us=slowest, per_rank_wall_us=per_rank,
                measurement_intervals_ns_per_rank=intervals_per_rank,
                measurement_scope=("eager backward+release+device synchronize; fresh Forward and input preparation excluded"
                                   if args.backward_only else
                                   "eager training forward+release+device synchronize; input preparation excluded"
                                   if args.forward_only else
                                   "eager forward+backward+release+device synchronize; input preparation excluded"),
                forward_timing_scope=("eager training forward + device synchronize" if args.sync_forward else
                                      "host API boundary (not synchronized CUDA phase timing)"),
                checkpoint=checkpoint_layout + "; recompute gated SwiGLU in backward",
                implementation=impl,
                gpu=torch.cuda.get_device_name(),
                compute_capability=torch.cuda.get_device_capability(),
                per_rank_workspace=workspace,
                extension=os.environ.get("WEFTMOE_TENSOR_EXTENSION")
                          if args.backend != "megatron" else None)), flush=True)
        runtime.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
