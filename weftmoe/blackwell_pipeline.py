"""Overlap two independent token windows on the rails with serialized NVLink GEMMs."""

import weakref

import torch

from .blackwell import BlackwellRuntime
from .blackwell_backward import Tape
from .blackwell_gin import rail_compute_sms
from .blackwell_multinode import MultiNodeRuntime, NVFP4MultiNodeRuntime
from .nvfp4 import forward_weights


class PipelinedMultiNodeRuntime(BlackwellRuntime):
    def __init__(
        self,
        group,
        experts,
        top_k,
        hidden,
        intermediate,
        capacity,
        stream,
        training,
        max_saved,
        nodes,
        nvfp4=False,
    ):
        self.training, self.max_saved = training, max_saved
        self.strided_dy = training
        self.tapes = weakref.WeakSet()
        self.stream = (
            torch.cuda.Stream(device=stream.device)
            if not training and stream == torch.cuda.default_stream(stream.device)
            else stream
        )
        self.compute = torch.cuda.Stream(device=stream.device)
        compute_sms = rail_compute_sms(stream.device)
        self.split = (capacity + 1) // 2
        self.nvfp4 = nvfp4
        child_type = NVFP4MultiNodeRuntime if nvfp4 else MultiNodeRuntime
        self.windows = []
        for _ in range(2):
            worker = torch.cuda.Stream(device=stream.device)
            window = child_type(
                group, experts, top_k, hidden, intermediate, self.split, worker, training, max_saved, nodes,
                compute_sms=compute_sms,
            )
            window.rail.compact = True
            window.launch = self._serialize_compute(window.launch)
            self.windows.append(window)
        if training:
            self.buffer = self.windows[0].buffer
            self.peers = torch.cat([child.peers for child in self.windows])
            if nvfp4:
                self.dy_peers = torch.cat([child.dy_peers for child in self.windows])

    def _serialize_compute(self, launch):
        compute = self.compute

        def run(*args, **kwargs):
            transport = torch.cuda.current_stream()
            compute.wait_stream(transport)
            with torch.cuda.stream(compute):
                launch(*args, **kwargs)
            transport.wait_stream(compute)

        return run

    def _run(self, x, routes, gates, w1, w2, *, save=False, prepared=None, scales=None):
        if scales is None:
            scales = (self.scales.x, self.scales.intermediate) if self.nvfp4 else (1.0, 1.0)
        caller = torch.cuda.current_stream()
        if caller == self.stream:
            return self._run_windows(x, routes, gates, w1, w2, save, prepared, scales)
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            result = self._run_windows(x, routes, gates, w1, w2, save, prepared, scales)
        caller.wait_stream(self.stream)
        (result.output if save else result).record_stream(caller)
        return result

    def _run_windows(self, x, routes, gates, w1, w2, save, prepared, scales):
        caller = torch.cuda.current_stream()
        if save and len(self.tapes) >= self.max_saved:
            raise RuntimeError("Blackwell training tape capacity exhausted")
        if self.nvfp4 and prepared is None:
            prepared, w1, w2 = forward_weights(
                w1, w2, (self.scales.w1, self.scales.w2), self.windows[0].buffer.die_affinity, save,
            )
        first, second = self.windows
        sections = (slice(None, self.split), slice(self.split, None))
        keys, outputs, saved = [], [], []
        for child, rows in zip(self.windows, sections):
            child.stream.wait_stream(caller)
            with torch.cuda.stream(child.stream):
                keys.append(child.stage_packet(x[rows], routes[rows], gates[rows], scales[0]))
        with torch.cuda.stream(first.stream):
            first.dispatch_packet()

        def dispatch_second(ready):
            # Queue both operations from the same ready event. The compute
            # grid reserves SMs for the remote put and its signal progress.
            second.stream.wait_event(ready)
            with torch.cuda.stream(second.stream):
                second.dispatch_packet()

        for child, rows, ordered_keys in zip(self.windows, sections, keys):
            with torch.cuda.stream(child.stream):
                result = child._run(
                    x[rows],
                    routes[rows],
                    gates[rows],
                    w1,
                    w2,
                    save=save,
                    keys=ordered_keys,
                    prepared=prepared,
                    scales=scales,
                    on_launch=dispatch_second if child is first else None,
                )
                if save:
                    saved.append(result)
                    result = result.output
                outputs.append(result)
        for child, output in zip(self.windows, outputs):
            caller.wait_stream(child.stream)
            output.record_stream(caller)
        output = torch.cat(outputs)
        if save:
            tape = Tape(output, tuple(saved))
            self.tapes.add(tape)
            return tape
        return output

    def backward_async(self, tape, dy):
        if tape not in self.tapes or tape.state is None:
            raise RuntimeError("Backward requires a live training tape from this runtime")
        from .blackwell_cutlass import fused_backward

        if dy.shape != tape.output.shape or dy.dtype != torch.bfloat16 or dy.device != self.stream.device:
            raise ValueError("Backward requires BF16 dY matching the forward output")
        first, second = (part.state for part in tape.state)
        n = min(len(dy), self.split)
        windows = [
            child.gradient_window(state, rows, merge=True)
            for child, state, rows in zip(self.windows, (first, second), (n, len(dy) - n))
        ]
        total = len(first[3]) + len(second[3])
        merged = [t.new_empty((total, *t.shape[1:])) for t in first[3:7]]
        ends = torch.empty_like(first[7])
        result = fused_backward(self, *first[1:3], *merged, ends, dy=dy, windows=windows)
        for child, part in zip(self.windows, tape.state):
            # These tensors were allocated on the forward window stream; backward reads them on the caller.
            for tensor in (part.state[0], *part.state[3:]):
                tensor.record_stream(self.stream)
            part.state = None
            child.tapes.discard(part)
        tape.state = None
        self.tapes.discard(tape)
        return result

    def usage(self):
        return dict(
            notify_slots_in_use=len(self.tapes),
            symmetric_bytes=sum(child.usage()["symmetric_bytes"] for child in self.windows),
            gin_bytes=sum(child.usage()["gin_bytes"] for child in self.windows),
            gin_backend=self.windows[0].rail.backend,
        )

    def retire_peer_mappings(self):
        for child in self.windows:
            child.retire_peer_mappings()
