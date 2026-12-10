"""Hierarchical FP8 MoE: one row packet per rail, compact per-slot returns."""

import torch
import triton

from .blackwell_fp8 import BlockFP8Runtime
from .blackwell_gin import NodeTransport
from .blackwell_multinode import _packet, _unpack, _wire_row_bytes, return_output
from .fp8 import FP8Tensor, quantize_fp8


class MultiNodeFP8Runtime(NodeTransport, BlockFP8Runtime):
    local_return = False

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
        affinity,
        nodes,
    ):
        self.init_team(group, nodes)
        self.source_cap = max(1, capacity)
        super().__init__(
            self.local_group,
            experts // nodes,
            top_k,
            hidden,
            intermediate,
            self.source_cap * nodes,
            stream,
            training,
            max_saved,
            affinity,
        )
        self.return_stride = self.source_cap * top_k * (2 * hidden + (4 if training else 0))
        self.init_window(group, self.source_cap, _wire_row_bytes(hidden, False, True) + 8 * top_k,
                         self.return_stride, dy_row_bytes=hidden + triton.cdiv(hidden // 32, 16) * 16 if training else 0)

    def exchange(self, x, routes, gates):
        src = x if isinstance(x, FP8Tensor) else quantize_fp8(x)
        if src.data.data_ptr() % 16:
            raise ValueError("FP8 source must be 16-byte aligned")
        bh, bk = triton.next_power_of_2(self.h), triton.next_power_of_2(self.k)
        keys = torch.empty(routes.shape, dtype=torch.int32, device=routes.device)
        scales = src.scales if src.block_cols == 32 else src.scales.repeat_interleave(4, -1)
        _packet[(max(1, src.shape[0]),)](
            src.data.view(torch.uint8), routes, gates, self.rail.data[self.node * self.packet_stride:],
            keys, self.sizes, src.shape[0], 1.0, self.h, self.k, self.experts * self.nodes,
            self.nodes, self.node, bk, bh, False, scales,
        )
        self.dispatch_packet()
        from .fp8 import _storage

        packet = _storage((self.cap, self.h), 1, self.stream.device)
        q, s = packet.tensors()
        ids = torch.empty((self.cap, self.k), device=q.device, dtype=torch.int32)
        g = torch.empty_like(ids, dtype=torch.float32)
        _unpack[(self.source_cap, self.nodes)](
            self.rail.data,
            q.view(torch.uint8),
            s,
            ids,
            g,
            self.source_cap,
            self.h,
            self.k,
            self.experts,
            self.node,
            self.packet_stride,
            bk,
            bh,
            False,
            True,
        )
        return packet, ids, g, keys

    def forward_fp8(
        self, x, routes, gates, weights, synchronize=True, retain_backward_state=True, weight_grad_fp32=True
    ):
        local, ids, g, keys = self.exchange(x, routes, gates)
        self.source_routes = routes, keys
        try:
            tape = super().forward_fp8(
                local, ids, g, weights, synchronize, retain_backward_state, weight_grad_fp32
            )
            if tape.state is not None:
                keys, prefix, incoming = self.return_routes
                tape.return_routes = self.return_routes
                tape.windows = [self.backward_window(
                    stage=self.buffer, mail=self.buffer[self.out:], gates=self.buffer[self.dg:],
                    keys=keys, prefix=prefix, incoming=incoming, stride=self.return_stride,
                    cap=self.source_cap, rows=len(routes), experts=self.experts,
                )]
                tape.tensor_bytes += sum(v.nbytes for v in tape.return_routes)
                self.last_forward_tensor_bytes = tape.tensor_bytes
            return tape
        finally:
            self.source_routes = self.return_routes = None

    def backward_async(self, tape, dy):
        result = super().backward_async(tape, dy)
        tape.windows = tape.return_routes = None
        return result

    def combine(self, routes):
        self.barrier()
        src, keys = self.source_routes
        slots = self.source_cap * self.k
        prefix = (routes.view(self.nodes, slots) >= 0).cumsum(1, dtype=torch.int32)
        owners = src.flatten() // self.experts
        incoming = (owners == torch.arange(self.nodes, device=src.device)[:, None]).cumsum(1, dtype=torch.int32)
        self.return_routes = keys, prefix, incoming
        y = return_output(
            self, self.buffer[self.out:self.dg].view(torch.bfloat16), keys, prefix, incoming,
            cap=self.source_cap, bcap=0, rows=len(src), hidden=self.h, top_k=self.k, experts=self.experts,
        )
        self.barrier()
        return y, None
