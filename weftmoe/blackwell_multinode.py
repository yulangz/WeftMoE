"""Hierarchical Blackwell MoE. Each remote source row traverses the rail once.

NVLink delivers expert outputs into per-slot mailboxes. Pack only the slots
owned by this node for the return transfer, then reduce globally in expert order.
"""

import torch
import triton
import triton.language as tl

from .blackwell import BlackwellRuntime, _sorted_route_keys
from .nvfp4 import NVFP4Runtime, _encode_row, forward_weights
from .blackwell_gin import NodeTransport


@triton.constexpr_function
def _wire_row_bytes(hidden, nvfp4, fp8):
    if fp8:
        return hidden + hidden // 32 * 4
    return hidden // 2 + hidden // 16 if nvfp4 else hidden * 2


@triton.jit
def _packet(
    X,
    Routes,
    Gates,
    Packet,
    Keys,
    Sizes,
    n,
    layer_scale,
    H: tl.constexpr,
    K: tl.constexpr,
    E: tl.constexpr,
    NODES: tl.constexpr,
    NODE: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    NVFP4: tl.constexpr,
    FP8Scale=None,
):
    row = tl.program_id(0)
    payload: tl.constexpr = _wire_row_bytes(H, NVFP4, FP8Scale is not None)
    metadata: tl.constexpr = 0 if Routes is None else 8 * K
    if row == 0:
        tl.store(Packet.to(tl.pointer_type(tl.int32)), n)
        tl.store(Sizes + NODE, 16 + tl.cast(n, tl.int64) * (payload + metadata))
    if row < n:
        base = Packet + 16 + row.to(tl.int64) * (payload + metadata)
        col = tl.arange(0, BH)
        values = tl.load(X + row.to(tl.int64) * H + col, col < H, 0)
        if FP8Scale is not None:
            b = tl.arange(0, BH // 32)
            tl.store(base + col, values, col < H)
            tl.store((base + H).to(tl.pointer_type(tl.float32)) + b,
                     tl.load(FP8Scale + row * (H // 32) + b, b < H // 32, 1.0), b < H // 32)
        elif NVFP4:
            quantized, block_sf = _encode_row(values, layer_scale, BH)
            c = tl.arange(0, BH // 2)
            g = tl.arange(0, BH // 16)
            tl.store(base + c, quantized, c < H // 2)
            tl.store(base + H // 2 + g, block_sf, g < H // 16)
        else:
            tl.store(base.to(tl.pointer_type(tl.bfloat16)) + col, values, col < H)
        if Routes is not None:
            slot = tl.arange(0, BK)
            ids = tl.load(Routes + row * K + slot, slot < K, -1)
            weights = tl.load(Gates + row * K + slot, slot < K, 0.0)
            if Keys is not None:
                keys = _sorted_route_keys(ids, slot, E, BK)
                # The FP8 expert mailbox uses the original slot index.
                if FP8Scale is None:
                    ids = keys // BK
                    weights = tl.gather(weights, keys % BK, 0)
                tl.store(Keys + row * K + slot, keys, slot < K)
            tl.store((base + payload).to(tl.pointer_type(tl.int32)) + slot, ids, slot < K)
            tl.store((base + payload + 4 * K).to(tl.pointer_type(tl.float32)) + slot, weights, slot < K)


@triton.jit
def _unpack(
    Packet,
    X,
    SF,
    Ids,
    Gates,
    CAP: tl.constexpr,
    H: tl.constexpr,
    K: tl.constexpr,
    ELOCAL: tl.constexpr,
    NODE: tl.constexpr,
    STRIDE: tl.constexpr,
    BK: tl.constexpr,
    BH: tl.constexpr,
    NVFP4: tl.constexpr,
    FP8: tl.constexpr = False,
):
    row, source = tl.program_id(0), tl.program_id(1)
    payload: tl.constexpr = _wire_row_bytes(H, NVFP4, FP8)
    packet = Packet + source.to(tl.int64) * STRIDE
    n = tl.load(packet.to(tl.pointer_type(tl.int32)))
    metadata: tl.constexpr = 0 if Ids is None else 8 * K
    base = packet + 16 + row.to(tl.int64) * (payload + metadata)
    dest = source * CAP + row
    col, slot = tl.arange(0, BH), tl.arange(0, BK)
    if FP8:
        b = tl.arange(0, BH // 32)
        tl.store(X + dest.to(tl.int64) * H + col, tl.load(base + col, (row < n) & (col < H), 0), col < H)
        sf = tl.load((base + H).to(tl.pointer_type(tl.float32)) + b, (row < n) & (b < H // 32), 1.0)
        tl.store(SF + dest * (H // 32) + b, sf, b < H // 32)
    elif row < n:
        if NVFP4:
            c, g = tl.arange(0, BH // 2), tl.arange(0, BH // 16)
            tl.store(X + dest * (H // 2) + c, tl.load(base + c, c < H // 2, 0), c < H // 2)
            tl.store(SF + dest * (H // 16) + g, tl.load(base + H // 2 + g, g < H // 16, 0), g < H // 16)
        else:
            tl.store(
                X + dest.to(tl.int64) * H + col,
                tl.load(base.to(tl.pointer_type(tl.bfloat16)) + col, col < H, 0),
                col < H,
            )
    if Ids is not None:
        ids = tl.load((base + payload).to(tl.pointer_type(tl.int32)) + slot, (row < n) & (slot < K), -1)
        ids -= NODE * ELOCAL
        tl.store(Ids + dest * K + slot, tl.where((ids >= 0) & (ids < ELOCAL), ids, -1), slot < K)
        weights = tl.load(
            (base + payload + 4 * K).to(tl.pointer_type(tl.float32)) + slot, (row < n) & (slot < K), 0.0
        )
        tl.store(Gates + dest * K + slot, weights, slot < K)


@triton.jit
def _pack_slots(Values, Prefix, Tx, SLOTS: tl.constexpr, H: tl.constexpr, NODE: tl.constexpr,
                STRIDE: tl.constexpr, B: tl.constexpr, BCAP: tl.constexpr, K: tl.constexpr):
    slot, src = tl.program_id(0), tl.program_id(1)
    row = src * SLOTS + slot
    count = tl.load(Prefix + row)
    if src != NODE and count != tl.load(Prefix + row - 1, slot > 0, 0):
        packet = Tx + src.to(tl.int64) * STRIDE + (count - 1).to(tl.int64) * (2 * H)
        c = tl.arange(0, B)
        mailbox = (row % K * BCAP + row // K) if BCAP else row
        tl.store(packet.to(tl.pointer_type(tl.bfloat16)) + c,
                 tl.load(Values + mailbox.to(tl.int64) * H + c, c < H, 0.0), c < H)


@triton.jit
def _finish(Mail, Rx, Keys, RemotePrefix, Out, n, CAP: tl.constexpr, BCAP: tl.constexpr, H: tl.constexpr,
            K: tl.constexpr, NODE: tl.constexpr, NODES: tl.constexpr, LOCAL_E: tl.constexpr, BK: tl.constexpr,
            STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    cols = part * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for j in tl.static_range(K):
        key = tl.load(Keys + row * K + j)
        owner = key // (BK * LOCAL_E)
        slot = j if BCAP else key % BK
        if owner == NODE:
            token = NODE * CAP + row
            src = (slot * BCAP + token) if BCAP else (token * K + slot)
            acc += tl.load(Mail + src.to(tl.int64) * H + cols, cols < H, 0).to(tl.float32)
        elif owner < NODES:
            pos = tl.load(RemotePrefix + owner * n * K + row * K + slot) - 1
            packet = Rx + owner.to(tl.int64) * STRIDE + pos.to(tl.int64) * (2 * H)
            acc += tl.load(packet.to(tl.pointer_type(tl.bfloat16)) + cols, cols < H, 0).to(tl.float32)
    tl.store(Out + row * H + cols, acc, cols < H)


def return_output(rt, mail, keys, prefix, incoming, *, cap, bcap, rows, hidden, top_k, experts):
    data, stride = rt.rail.data, rt.return_stride
    sizes = prefix[:, -1].to(torch.int64) * (2 * hidden)
    _pack_slots[(cap * top_k, rt.nodes)](
        mail, prefix, data[rt.send_offset:], cap * top_k, hidden, rt.node, stride,
        triton.next_power_of_2(hidden), bcap, top_k,
    )
    rt.return_packet(stride, sizes)
    y = torch.empty((rows, hidden), device=mail.device, dtype=torch.bfloat16)
    if rows:
        _finish[(rows, triton.cdiv(hidden, 512))](
            mail, data[rt.recv_offset:], keys, incoming, y, rows, cap, bcap, hidden, top_k,
            rt.node, rt.nodes, experts, triton.next_power_of_2(top_k), stride, 512,
        )
    return y


class MultiNodeRuntime(NodeTransport, BlackwellRuntime):
    def __init__(
        self, group, experts, top_k, hidden, intermediate, capacity, stream, training, max_saved, nodes, *, compute_sms=None,
    ):
        self.init_team(group, nodes)
        self.cap = max(1, capacity)
        self.experts = experts
        super().__init__(
            self.local_group,
            experts // nodes,
            top_k,
            hidden,
            intermediate,
            self.cap * nodes,
            stream,
            training,
            max_saved,
            compute_sms=compute_sms,
            decode_max_tokens=0,  # The local team is part of a multi-node dispatch.
        )
        self.nvfp4 = self.buffer.fp4
        payload = _wire_row_bytes(hidden, self.nvfp4, False)
        self.return_stride = self.cap * top_k * hidden * 2
        self.grad_stride = self.cap * top_k * (hidden * 2 + 4)
        self.init_window(group, self.cap, payload + 8 * top_k,
                         self.grad_stride if training else self.return_stride, dy_row_bytes=2 * hidden if training else 0)
        self.owner_ids = torch.arange(nodes, device=stream.device, dtype=torch.int32).view(nodes, 1)
        self.dummy = torch.empty(self.cap * nodes, hidden, dtype=torch.bfloat16, device=stream.device)
        self.input_buffer = getattr(self, "dy_buffer", self.dummy) if self.nvfp4 else self.buffer.x
        self.stream.wait_stream(torch.cuda.current_stream())

    def stage_packet(self, x, routes, gates, x_scale=1 / 32):
        n, h = x.shape
        k = self.buffer.num_topk
        keys = torch.empty(n * k, device=x.device, dtype=torch.int32)
        _packet[(max(1, n),)](
            x,
            routes,
            gates,
            self.rail.data[self.node * self.packet_stride :],
            keys,
            self.sizes,
            n,
            x_scale,
            h,
            k,
            self.experts,
            self.nodes,
            self.node,
            triton.next_power_of_2(k),
            triton.next_power_of_2(h),
            self.nvfp4,
            num_warps=16 if self.nvfp4 else 4,
        )
        return keys

    def _run(
        self,
        x,
        routes,
        gates,
        w1,
        w2,
        *,
        save=False,
        keys=None,
        on_launch=None,
        prepared=None,
        scales=None,
    ):
        if scales is None:
            scales = (self.scales.x, self.scales.intermediate) if self.nvfp4 else (1.0, 1.0)
        caller = torch.cuda.current_stream()
        self.stream.wait_stream(caller)
        with torch.cuda.stream(self.stream):
            b, n, h, k = self.buffer, len(x), self.buffer.hidden, self.buffer.num_topk
            cap, nodes, node = self.cap, self.nodes, self.node
            data = self.rail.data
            bh, bk = triton.next_power_of_2(h), triton.next_power_of_2(k)
            if keys is None:
                keys = self.stage_packet(x, routes, gates, scales[0])
                self.dispatch_packet()
            _unpack[(cap, nodes)](
                data,
                b.x,
                b.x_sf.view(torch.uint8) if self.nvfp4 else b.x,
                b.topk_idx,
                b.topk_weights,
                cap,
                h,
                k,
                self.experts // nodes,
                node,
                self.packet_stride,
                bk,
                bh,
                self.nvfp4,
            )
            ids = b.topk_idx[: cap * nodes].view(nodes, cap * k)
            prefix = (ids >= 0).cumsum(1, dtype=torch.int32)
            owners = keys // (bk * (self.experts // nodes))
            remote_prefix = (owners[None, :] == self.owner_ids).cumsum(1, dtype=torch.int32)
            if save:
                from .blackwell_backward import Tape, checkpoint

                if len(self.tapes) >= self.max_saved:
                    raise RuntimeError("Blackwell training tape capacity exhausted")
                buffers, ends = checkpoint(b, cap * nodes, x.device, self.alignment)
            options = dict(saved=buffers if save else ())
            if self.nvfp4:
                if prepared is None:
                    prepared, w1, w2 = forward_weights(
                        w1, w2, (self.scales.w1, self.scales.w2), b.die_affinity, save,
                    )
                sx, sm = scales
                options["tensor_scales"] = (
                    sx * prepared.tensor_scales[0],
                    sm,
                    sm * prepared.tensor_scales[1],
                )
                a, c = prepared.fc1, prepared.fc2
            else:
                a, c = w1, w2
            ready = self.stream.record_event() if on_launch is not None else None
            self.launch(self.dummy, a, c, b, **options)
            if on_launch is not None:
                on_launch(ready)
            output = return_output(
                self, self.mailbox, keys, prefix, remote_prefix, cap=cap, bcap=b.num_max_tokens_per_rank,
                rows=n, hidden=h, top_k=k, experts=self.experts // nodes,
            )
            parameters = (*a, *c) if self.nvfp4 else (w1, w2)
            for tensor in (x, routes, gates, *parameters):
                tensor.record_stream(self.stream)
            output.record_stream(caller)
            if save:
                tape = Tape(output, (keys, w1, w2, *buffers[-4:], ends, prefix, remote_prefix))
                self.tapes.add(tape)
        caller.wait_stream(self.stream)
        return tape if save else output

    def backward_async(self, tape, dy):
        from .blackwell_cutlass import fused_backward

        if tape not in self.tapes or tape.state is None:
            raise RuntimeError("Backward requires a live training tape from this runtime")
        if dy.shape != tape.output.shape or dy.dtype != torch.bfloat16 or dy.device != self.stream.device:
            raise ValueError("Backward requires BF16 dY matching the forward output")
        _, w1, w2, x, ab, gates, origins, ends, _, _ = tape.state
        window = self.gradient_window(tape.state, len(dy))
        result = fused_backward(self, w1, w2, x, ab, gates, origins, ends, dy=dy, windows=[window])
        tape.state = None
        self.tapes.discard(tape)
        return result

    def gradient_window(self, state, rows, *, merge=False):
        keys, _, _, x, ab, gates, origins, ends, prefix, incoming = state
        b = self.buffer
        return self.backward_window(
            stage=self.input_buffer, mail=self.mailbox, gates=b.topk_weights, keys=keys, prefix=prefix, incoming=incoming,
            stride=self.grad_stride, cap=self.cap, rows=rows, experts=self.experts // self.nodes,
            saved=(x, ab, gates, origins, ends) if merge else (),
        )

    @property
    def mailbox(self):
        b = self.buffer
        return b.buffer[-b.num_max_tokens_per_rank * b.num_topk * b.hidden * 2:].view(torch.bfloat16)


class NVFP4MultiNodeRuntime(MultiNodeRuntime, NVFP4Runtime):
    """Use the NVFP4 local workspace and tensor cores with the GIN transport."""
