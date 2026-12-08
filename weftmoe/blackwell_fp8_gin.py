"""Hierarchical FP8 MoE: one row packet per rail, compact per-slot returns."""

import torch
import triton
import triton.language as tl

from .blackwell_fp8 import BlockFP8Runtime, reduce_slots
from .blackwell_gin import RailWindow
from .blackwell_multinode import _local_team
from .fp8 import FP8Tensor, quantize_fp8


@triton.jit
def _packet(
    Q,
    S,
    Ids,
    G,
    Window,
    Sizes,
    n,
    H: tl.constexpr,
    K: tl.constexpr,
    NODE: tl.constexpr,
    STRIDE: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BACK: tl.constexpr,
):
    row = tl.program_id(0)
    width: tl.constexpr = H + H // 128 * 4 + (0 if BACK else 8 * K)
    buf = Window + NODE * STRIDE
    if row == 0:
        tl.store(buf.to(tl.pointer_type(tl.int32)), n)
        tl.store(Sizes + NODE, 16 + n.to(tl.int64) * width)
    if row < n:
        ptr = buf + 16 + row.to(tl.int64) * width
        c = tl.arange(0, BH)
        b = tl.arange(0, BH // 128)
        tl.store(ptr + c, tl.load(Q + row.to(tl.int64) * H + c, c < H, 0), c < H)
        tl.store(
            (ptr + H).to(tl.pointer_type(tl.float32)) + b,
            tl.load(S + row * (H // 128) + b, b < H // 128, 1.0),
            b < H // 128,
        )
        if not BACK:
            j = tl.arange(0, BK)
            r = (ptr + H + 4 * (H // 128)).to(tl.pointer_type(tl.int32))
            tl.store(r + j, tl.load(Ids + row * K + j, j < K, -1), j < K)
            tl.store((r + K).to(tl.pointer_type(tl.float32)) + j, tl.load(G + row * K + j, j < K, 0.0), j < K)


@triton.jit
def _unpack(
    P,
    Q,
    S,
    Ids,
    G,
    CAP: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    NODE: tl.constexpr,
    STRIDE: tl.constexpr,
    BH: tl.constexpr,
    BK: tl.constexpr,
    BACK: tl.constexpr,
):
    row, src = tl.program_id(0), tl.program_id(1)
    base = P + src.to(tl.int64) * STRIDE
    live = row < tl.load(base.to(tl.pointer_type(tl.int32)))
    width: tl.constexpr = H + H // 128 * 4 + (0 if BACK else 8 * K)
    ptr = base + 16 + row.to(tl.int64) * width
    r = src * CAP + row
    c = tl.arange(0, BH)
    b = tl.arange(0, BH // 128)
    tl.store(Q + r.to(tl.int64) * H + c, tl.load(ptr + c, live & (c < H), 0), c < H)
    sf = tl.load((ptr + H).to(tl.pointer_type(tl.float32)) + b, live & (b < H // 128), 1.0)
    tl.store(S + r * (H // 128) + b, sf, b < H // 128)
    if not BACK:
        j = tl.arange(0, BK)
        ids = (ptr + H + 4 * (H // 128)).to(tl.pointer_type(tl.int32))
        e = tl.load(ids + j, live & (j < K), -1) - NODE * E
        tl.store(Ids + r * K + j, tl.where((e >= 0) & (e < E), e, -1), j < K)
        tl.store(
            G + r * K + j, tl.load((ids + K).to(tl.pointer_type(tl.float32)) + j, live & (j < K), 0.0), j < K
        )


@triton.jit
def _pack_slots(
    Ids,
    Values,
    G,
    Prefix,
    Tx,
    SLOTS: tl.constexpr,
    H: tl.constexpr,
    NODE: tl.constexpr,
    STRIDE: tl.constexpr,
    BACK: tl.constexpr,
    B: tl.constexpr,
):
    slot, src = tl.program_id(0), tl.program_id(1)
    row = src * SLOTS + slot
    if src != NODE and tl.load(Ids + row) >= 0:
        pos = tl.load(Prefix + row) - 1
        ptr = Tx + src.to(tl.int64) * STRIDE + pos.to(tl.int64) * (2 * H + (4 if BACK else 0))
        c = tl.arange(0, B)
        tl.store(
            ptr.to(tl.pointer_type(tl.bfloat16)) + c,
            tl.load(Values + row.to(tl.int64) * H + c, c < H, 0.0),
            c < H,
        )
        if BACK:
            tl.store((ptr + 2 * H).to(tl.pointer_type(tl.float32)), tl.load(G + row))


@triton.jit
def _restore(
    Ids,
    Prefix,
    Rx,
    Values,
    G,
    slots,
    H: tl.constexpr,
    E: tl.constexpr,
    NODES: tl.constexpr,
    NODE: tl.constexpr,
    STRIDE: tl.constexpr,
    BACK: tl.constexpr,
    B: tl.constexpr,
):
    row = tl.program_id(0)
    expert = tl.load(Ids + row)
    owner = expert // E
    if expert >= 0 and owner < NODES and owner != NODE:
        pos = tl.load(Prefix + owner * slots + row) - 1
        ptr = Rx + owner.to(tl.int64) * STRIDE + pos.to(tl.int64) * (2 * H + (4 if BACK else 0))
        c = tl.arange(0, B)
        tl.store(
            Values + row.to(tl.int64) * H + c,
            tl.load(ptr.to(tl.pointer_type(tl.bfloat16)) + c, c < H, 0.0),
            c < H,
        )
        if BACK:
            tl.store(G + row, tl.load((ptr + 2 * H).to(tl.pointer_type(tl.float32))))


class MultiNodeFP8Runtime(BlockFP8Runtime):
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
        lanes = group.size() // nodes
        self.node, self.nodes = group.rank() // lanes, nodes
        self.source_cap = max(1, capacity)
        local = _local_team(group, lanes, self.node)
        super().__init__(
            local,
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
        self.packet_stride = (
            triton.cdiv(16 + self.source_cap * (hidden + hidden // 128 * 4 + 8 * top_k), 128) * 128
        )
        self.return_stride = self.source_cap * top_k * (2 * hidden + (4 if training else 0))
        self.tx = nodes * self.packet_stride
        self.rx = self.tx + nodes * self.return_stride
        self.rail = RailWindow(group, self.rx + nodes * self.return_stride, nodes)
        self.sizes = torch.empty(nodes, device=stream.device, dtype=torch.int64)

    def exchange(self, x, routes=None, gates=None):
        src = x if isinstance(x, FP8Tensor) else quantize_fp8(x)
        if src.data.data_ptr() % 16:
            raise ValueError("FP8 source must be 16-byte aligned")
        back = routes is None
        bh, bk = triton.next_power_of_2(self.h), triton.next_power_of_2(self.k)
        _packet[(max(1, src.shape[0]),)](
            src.data.view(torch.uint8),
            src.scales,
            routes,
            gates,
            self.rail.data,
            self.sizes,
            src.shape[0],
            self.h,
            self.k,
            self.node,
            self.packet_stride,
            bh,
            bk,
            back,
        )
        self.rail.exchange(0, 0, self.packet_stride, self.sizes, broadcast=True)
        from .fp8 import _storage

        packet = _storage((self.cap, self.h), 1, self.stream.device)
        q, s = packet.tensors()
        ids = None if back else torch.empty((self.cap, self.k), device=q.device, dtype=torch.int32)
        g = None if back else torch.empty_like(ids, dtype=torch.float32)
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
            bh,
            bk,
            back,
        )
        return packet, ids, g

    def forward_fp8(
        self, x, routes, gates, weights, synchronize=True, retain_backward_state=True, weight_grad_fp32=True
    ):
        local, ids, g = self.exchange(x, routes, gates)
        self.source_routes = routes
        try:
            tape = super().forward_fp8(
                local, ids, g, weights, synchronize, retain_backward_state, weight_grad_fp32
            )
            if tape.state is not None:
                tape.source_routes = routes.clone()
                tape.tensor_bytes += tape.source_routes.nbytes
                self.last_forward_tensor_bytes = tape.tensor_bytes
            return tape
        finally:
            self.source_routes = None

    def backward_async(self, tape, dy):
        if tape not in self.tapes or tuple(dy.shape) != tuple(tape.output.shape):
            raise ValueError("Backward requires a matching live FP8 tape")
        self.source_routes = tape.source_routes
        try:
            local, _, _ = self.exchange(dy)
            result = super().backward_async(tape, local)
            tape.source_routes = None
            return result
        finally:
            self.source_routes = None

    def combine(self, routes, backward=False):
        self.barrier()
        slots = self.source_cap * self.k
        src = self.source_routes
        values = self.buffer[self.out : self.dg].view(torch.bfloat16).view(self.nodes, slots, self.h)
        g = self.buffer[self.dg : self.return_end].view(torch.float32).view(self.nodes, slots)
        prefix = (routes.view(self.nodes, slots) >= 0).cumsum(1, dtype=torch.int32)
        sizes = prefix[:, -1].to(torch.int64) * (2 * self.h + (4 if backward else 0))
        width = triton.next_power_of_2(self.h)
        _pack_slots[(slots, self.nodes)](
            routes,
            values,
            g,
            prefix,
            self.rail.data[self.tx :],
            slots,
            self.h,
            self.node,
            self.return_stride,
            backward,
            width,
        )
        self.rail.exchange(self.tx, self.rx, self.return_stride, sizes, broadcast=False)
        if src.numel():
            owners = src.flatten() // self.experts
            incoming = (owners == torch.arange(self.nodes, device=src.device)[:, None]).cumsum(
                1, dtype=torch.int32
            )
            _restore[(src.numel(),)](
                src,
                incoming,
                self.rail.data[self.rx :],
                values[self.node],
                g[self.node],
                src.numel(),
                self.h,
                self.experts,
                self.nodes,
                self.node,
                self.return_stride,
                backward,
                width,
            )
        result = reduce_slots(
            src, values[self.node], g[self.node], self.experts * self.nodes, self.h, backward
        )
        self.barrier()
        return result

    def usage(self):
        return dict(**super().usage(), gin_bytes=self.rail.data.nbytes, gin_backend=self.rail.backend)

    def retire_peer_mappings(self):
        self.rail.close()
        super().retire_peer_mappings()
