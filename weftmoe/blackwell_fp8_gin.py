"""Hierarchical FP8 MoE: one row packet per rail, compact per-slot returns."""

import torch
import triton

from .blackwell_fp8 import BlockFP8Runtime
from .blackwell_gin import NodeTransport
from .blackwell_multinode import _packet, _unpack, _wire_row_bytes, return_output, route_prefix
from .fp8 import FP8Tensor, _storage, quantize_fp8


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
        *,
        ordered=False,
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
        self.return_stride = triton.cdiv(self.source_cap * top_k * (2 * hidden + (4 if training else 0)), 128) * 128
        self.compact_scales = ordered
        self.init_window(group, self.source_cap, _wire_row_bytes(hidden, False, True, ordered) + 8 * top_k,
                         self.return_stride, dy_row_bytes=hidden + triton.cdiv(hidden // 32, 16) * 16 if training else 0,
                         ordered=ordered)
        self.owner_ids = torch.arange(nodes, device=stream.device, dtype=torch.int32).view(nodes, 1)
        self.ordered_return = ordered and nodes == 2

    def exchange(self, x, routes, gates):
        if not self.compact_scales and not isinstance(x, FP8Tensor):
            x = quantize_fp8(x)
        external = isinstance(x, FP8Tensor)
        src = x.data.view(torch.uint8) if external else x
        if external and src.data_ptr() % 16:
            raise ValueError("FP8 source must be 16-byte aligned")
        bh, bk = triton.next_power_of_2(self.h), triton.next_power_of_2(self.k)
        keys = torch.empty(routes.shape, dtype=torch.int32, device=routes.device)
        scales = x.scales if external else None
        _packet[(max(1, src.shape[0]),)](
            src, routes, gates, self.rail.data[self.node * self.packet_stride:],
            keys, self.sizes, src.shape[0], 1.0, self.h, self.k, self.experts * self.nodes,
            self.nodes, self.node, bk, bh, False, scales, True, x.block_cols if external else 32,
            self.compact_scales, enable_fp_fusion=False,
        )
        self.dispatch_packet()
        if self.compact_scales:
            # Place the received bytes directly in the symmetric expert workspace.
            q = self.buffer[:self.sf]
            s = self.buffer[self.sf:self.g]
            ids = self.buffer[self.route_offset:self.route_offset + self.cap * self.k * 4].view(torch.int32).view(-1, self.k)
            g = self.buffer[self.g:self.route_offset].view(torch.float32).view(-1, self.k)
        else:
            x = _storage((self.cap, self.h), 1, self.stream.device)
            q, s = x.tensors()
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
            self.compact_scales,
        )
        return x, ids, g, keys

    def forward_fp8(
        self, x, routes, gates, weights, synchronize=True, retain_backward_state=True, weight_grad_fp32=True
    ):
        local, ids, g, keys = self.exchange(x, routes, gates)
        self.source_routes = routes, keys
        try:
            tape = super().forward_fp8(
                local, ids, g, weights, synchronize, retain_backward_state, weight_grad_fp32, staged=self.compact_scales
            )
            if tape.state is not None:
                keys, prefix, incoming = self.return_routes
                tape.return_routes = self.return_routes
                tape.ordered_gradient = self.ordered_return
                tape.relay_layout = self.pending_layout
                if tape.relay_layout is not None:
                    tape.tensor_bytes += sum(t.nbytes for t in tape.relay_layout)
                tape.windows = [self.backward_window(
                    stage=self.buffer, mail=self.buffer[self.out:], gates=self.buffer[self.dg:],
                    keys=keys, incoming=incoming, experts=self.experts,
                    prefix=None if tape.ordered_gradient else prefix, layout=tape.relay_layout,
                    stride=self.return_stride, cap=self.source_cap, rows=len(routes),
                )]
                tape.tensor_bytes += sum(v.nbytes for v in tape.return_routes)
                self.last_forward_tensor_bytes = tape.tensor_bytes
            return tape
        finally:
            self.source_routes = self.return_routes = self.pending_layout = None

    def backward_async(self, tape, dy):
        saved_ids = tape.state[0] if tape in self.tapes and tape.state is not None and tape.ordered_gradient else None
        result = super().backward_async(tape, dy)
        keys, prefix, incoming = tape.return_routes
        mail = self.buffer[self.out:self.dg].view(torch.bfloat16)
        gates = self.buffer[self.dg:self.dg + self.cap * self.k * 4].view(torch.float32)
        if tape.relay_layout is not None:
            from .blackwell_relay import relay_exchange

            relay_exchange(
                self, tape.relay_layout, mail, keys, result[0], self.source_cap, 0, self.k,
                self.experts, self.return_stride, grad=(gates, prefix, incoming, result[1]),
            )
            tape.relay_layout = None
        elif saved_ids is not None:
            from .blackwell_ordered import ordered_output

            ordered_output(self, mail, keys, prefix, incoming, cap=self.source_cap, bcap=0, rows=len(dy),
                           hidden=self.h, top_k=self.k, experts=self.experts,
                           gradient=(saved_ids, gates, *result[:2]))
        tape.windows = tape.return_routes = None
        return result

    def combine(self, routes):
        self.barrier()
        src, keys = self.source_routes
        slots = self.source_cap * self.k
        prefix = route_prefix(routes.view(self.nodes, slots) >= 0)
        owners = src.flatten() // self.experts
        incoming = route_prefix(owners == self.owner_ids)
        self.return_routes = keys, prefix, incoming
        self.pending_layout = None
        if self.relay:
            from .blackwell_relay import relay_plan

            self.pending_layout = relay_plan(self, self.source_cap, self.h, self.k, self.experts, True)
        y = return_output(
            self, self.buffer[self.out:self.dg].view(torch.bfloat16), keys, prefix, incoming,
            cap=self.source_cap, bcap=0, rows=len(src), hidden=self.h, top_k=self.k, experts=self.experts,
            layout=self.pending_layout,
        )
        self.barrier()
        return y, None
