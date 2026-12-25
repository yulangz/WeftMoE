"""Choose a four-node reducer per row using the load of each sender.

All four rail members see identical route packets, so the assignment and
buffer bounds need no CPU synchronization or extra metadata exchange.
Other nodes ship their ordered BF16 slots, or an unrounded FP32 *initial*
prefix. The reducer reads all terms in global order, rounds once, then
forwards the completed BF16 row if the original owner is elsewhere.
"""

import torch
import triton
import triton.language as tl

from .blackwell import _sorted_route_keys
from .blackwell_multinode import _finish_gates, _wire_row_bytes


@triton.jit
def _pack_prefix(Mail, Tx, Desc, End, Base, Perm, CAP: tl.constexpr, BCAP: tl.constexpr,
                 NODE: tl.constexpr, STRIDE: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
                 BLOCK: tl.constexpr, Dest):
    row, src, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n = src * CAP + row
    peer = tl.load(Dest + n)
    if peer == NODE:
        return
    code = tl.load(Desc + n)
    first, count = code // 16, code % 16
    if count == 0:
        return
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    idx = peer * 4 * CAP + n
    start = tl.load(End + idx - 1, idx > 0, 0) - tl.load(Base + peer)
    dst = Tx + peer.to(tl.int64) * STRIDE + start.to(tl.int64) * (2 * H)
    merge = (first == 0) & (count > 2)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for i in range(count):
        j = first + i
        if BCAP:
            slot = j * BCAP + n
        else:
            slot = n * K + tl.load(Perm + n * K + j).to(tl.int32)
        value = tl.load(Mail + slot.to(tl.int64) * H + cols, cols < H, 0.)
        if merge:
            acc += value.to(tl.float32)
        else:
            tl.store(dst.to(tl.pointer_type(tl.bfloat16)) + i * H + cols, value, cols < H)
    if merge:
        if count == K:
            tl.store(dst.to(tl.pointer_type(tl.bfloat16)) + cols, acc, cols < H)
        else:
            tl.store(dst.to(tl.pointer_type(tl.float32)) + cols, acc, cols < H)


@triton.jit
def _count(Packet, Counts, Bound, Perm, CAP: tl.constexpr, STRIDE: tl.constexpr,
            LOCAL: tl.constexpr, H: tl.constexpr, K: tl.constexpr, BK: tl.constexpr,
            NV: tl.constexpr, FP8: tl.constexpr):
    row, src = tl.program_id(0), tl.program_id(1)
    n = src * CAP + row
    packet = Packet + src.to(tl.int64) * STRIDE
    rows = tl.load(packet.to(tl.pointer_type(tl.int32)))
    payload: tl.constexpr = _wire_row_bytes(H, NV, FP8, True)
    base = packet + 16 + row.to(tl.int64) * (payload + 8 * K) + payload
    slots = tl.arange(0, BK)
    ids = tl.load(base.to(tl.pointer_type(tl.int32)) + slots, (row < rows) & (slots < K), -1)
    if FP8:
        keys = _sorted_route_keys(ids, slots, 4 * LOCAL, BK)
        ids = keys // BK
        tl.store(Perm + n * K + slots, keys % BK, slots < K)
    owners = tl.where((ids >= 0) & (ids < 4 * LOCAL), ids // LOCAL, 4)
    packed, start = 0, 0
    for peer in tl.static_range(4):
        count = tl.sum(((owners == peer) & (slots < K)).to(tl.int32), 0)
        units = tl.where((start == 0) & (count > 2), tl.where(count == K, 1, 2), count)
        tl.store(Bound + peer * 4 * CAP + n, units)
        packed += count << (peer * 4)
        start += count
    tl.store(Counts + n, packed)


@triton.jit
def _price(Counts, Candidate, Bound, Loads, CAP: tl.constexpr, K: tl.constexpr,
           PENALTY: tl.constexpr, BLOCK: tl.constexpr):
    # Loads are the four logical senders' total BF16-equivalent units
    # before placement, summed across all four source packets on this rail.
    # No rank-dependent measurements enter an agreement decision.
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = tl.program_id(1)
    n = src * CAP + row
    packed = tl.load(Counts + n, row < CAP, 0)
    mass = tl.full((), 0, tl.int64)
    volume = tl.full((BLOCK,), 0, tl.int32)
    start = tl.full((BLOCK,), 0, tl.int32)
    lengths = ()
    for peer in tl.static_range(4):
        count = (packed >> (peer * 4)) & 15
        units = tl.where((start == 0) & (count > 2), tl.where(count == K, 1, 2), count)
        lengths += (units,)
        volume += units
        start += count
        mass += tl.load(Loads + peer).to(tl.int64)
    # Prefer removing a long contribution from a busy sender. Discount
    # a busy destination when it must ingest many *other* contributions.
    # Scale by four and use integers for deterministic decisions and ties.
    best = tl.full((BLOCK,), -1099511627776, tl.int64)
    dest = tl.full((BLOCK,), 0, tl.int32)
    for peer in tl.static_range(4):
        load = tl.load(Loads + peer).to(tl.int64)
        units = lengths[peer]
        score = 16 * load * units - 3 * (4 * load - mass) * (volume - units)
        score += tl.where(peer == src, (4 * PENALTY + 2) * mass, 0)
        dest = tl.where(score > best, peer, dest)
        best = tl.maximum(best, score)
    tl.store(Candidate + n, dest, row < CAP)
    bound = tl.full((BLOCK,), 0, tl.int32)
    for peer in tl.static_range(4):
        bound = tl.maximum(bound, tl.where(peer == dest, 0, lengths[peer]))
    for peer in tl.static_range(4):
        tl.store(Bound + peer * 4 * CAP + n, tl.where(dest == peer, bound, 0), row < CAP)


@triton.jit
def _lengths(Counts, Candidate, Fit, Dest, Desc, Length, Tail,
             CAP: tl.constexpr, K: tl.constexpr, NODE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    src = tl.program_id(1)
    n = src * CAP + row
    live = row < CAP
    reducer = tl.load(Candidate + n, live, 0)
    dest = tl.where(tl.load(Fit), reducer, src)
    tl.store(Dest + n, dest, live)
    packed = tl.load(Counts + n, live, 0)
    start = tl.full((BLOCK,), 0, tl.int32)
    mine = tl.full((BLOCK,), 0, tl.int32)
    for peer in tl.static_range(4):
        count = (packed >> (peer * 4)) & 15
        units = tl.where((start == 0) & (count > 2), tl.where(count == K, 1, 2), count)
        if peer == NODE:
            mine = units
            tl.store(Desc + n, start * 16 + count, live)
        tl.store(Length + (4 + peer) * 4 * CAP + n, tl.where(dest == NODE, units, 0), live)
        start += count
    for peer in tl.static_range(4):
        tl.store(Length + peer * 4 * CAP + n, tl.where((dest == peer) & (dest != NODE), mine, 0), live)
        if src == NODE:
            tl.store(Tail + (4 + peer) * CAP + row, ((dest == peer) & (dest != src)).to(tl.int32), live)
    tl.store(Tail + n, ((dest == NODE) & (dest != src)).to(tl.int32), live)


def _scan(lengths):
    end = lengths.flatten().cumsum(0, dtype=torch.int32).view_as(lengths)
    base = torch.cat((end.new_zeros(1), end[:-1, -1]))
    return end, base


def relay_plan(rt, cap, h, k, local, fp8):
    device = rt.rail.data.device

    def array(*shape):
        return torch.empty(shape, device=device, dtype=torch.int32)

    n = 4 * cap
    counts, candidate, bound = array(n), array(n), array(4, n)
    perm = torch.empty(n * k if fp8 else 0, dtype=torch.uint8, device=device)
    _count[(cap, 4)](rt.rail.data, counts, bound, perm, cap, rt.packet_stride,
                     local, h, k, triton.next_power_of_2(k), getattr(rt, "nvfp4", False), fp8, num_warps=1)
    load = bound.sum(1, dtype=torch.int32)
    _price[(triton.cdiv(cap, 256), 4)](counts, candidate, bound, load, cap, k, 2, 256)
    # Reserve one BF16 row per source token for the second pass. If any
    # pair could overflow, send directly. Direct rows need at most K-1
    # units since K terms from one owner collapse to a single BF16 row.
    fit = bound.sum(1, dtype=torch.int32).max() <= cap * (k - 1)
    dest, desc, lengths, tail = array(n), array(n), array(8, n), array(8, cap)
    _lengths[(triton.cdiv(cap, 256), 4)](counts, candidate, fit, dest, desc, lengths, tail, cap, k, rt.node, 256)
    return (counts, dest, desc, perm, *_scan(lengths), *_scan(tail))


@triton.jit
def _reduce_relay(Mail, Rx, Counts, Dest, Perm, End, Base, Tail, TailBase, Completed, Output, Rows,
                  CAP: tl.constexpr, BCAP: tl.constexpr, NODE: tl.constexpr, STRIDE: tl.constexpr,
                  H: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row, src, tile = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    n = src * CAP + row
    if tl.load(Dest + n) != NODE:
        return
    packed = tl.load(Counts + n)
    cols = tile * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    first = 0
    for p in tl.static_range(4):
        count = (packed >> (p * 4)) & 15
        if p == NODE:
            for i in range(count):
                j = first + i
                if BCAP:
                    slot = j * BCAP + n
                else:
                    slot = n * K + tl.load(Perm + n * K + j).to(tl.int32)
                value = tl.load(Mail + slot.to(tl.int64) * H + cols, cols < H, 0.)
                acc += value.to(tl.float32)
        else:
            idx = (4 + p) * 4 * CAP + n
            start = tl.load(End + idx - 1) - tl.load(Base + 4 + p)
            pkt = Rx + tl.full((), p, tl.int64) * STRIDE + start.to(tl.int64) * (2 * H)
            if (first == 0) & (count > 2) & (count < K):
                acc = tl.load(pkt.to(tl.pointer_type(tl.float32)) + cols, cols < H, 0.)
            else:
                for i in range(tl.where(count == K, 1, count)):
                    value = tl.load(pkt.to(tl.pointer_type(tl.bfloat16)) + i * H + cols, cols < H, 0.)
                    acc += value.to(tl.float32)
        first += count
    if src == NODE:
        if row < Rows:
            tl.store(Output + row * H + cols, acc, cols < H)
    else:
        pos = tl.load(Tail + n) - tl.load(TailBase + src) - 1
        target = Completed + src.to(tl.int64) * (CAP * 2 * H) + pos.to(tl.int64) * (2 * H)
        tl.store(target.to(tl.pointer_type(tl.bfloat16)) + cols, acc, cols < H)


@triton.jit
def _collect_relay(Completed, Dest, Tail, TailBase, Out, CAP: tl.constexpr, NODE: tl.constexpr,
                   STRIDE: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    peer = tl.load(Dest + NODE * CAP + row)
    if peer != NODE:
        pos = tl.load(Tail + (4 + peer) * CAP + row) - tl.load(TailBase + 4 + peer) - 1
        ptr = Completed + peer.to(tl.int64) * STRIDE + pos.to(tl.int64) * (2 * H)
        cols = tl.arange(0, BLOCK)
        values = tl.load(ptr.to(tl.pointer_type(tl.bfloat16)) + cols, cols < H, 0.)
        tl.store(Out + row * H + cols, values, cols < H)


def relay_exchange(rt, layout, mail, keys, out, cap, bcap, k, local, stride, grad=None):
    counts, dest, desc, perm, end, base, tail, tailbase = layout
    rows, h = out.shape
    tail_stride = cap * (2 * h)
    stride = stride - tail_stride
    data = rt.rail.data
    tx, rx = data[rt.send_offset:], data[rt.recv_offset:]
    totals = end[:, -1] - base
    # Backward sends this wave in the fused kernel, including dGate.
    if grad is None:
        sizes = totals[:4].long() * (2 * h)
        _pack_prefix[(cap, 4, triton.cdiv(h, 1024))](
            mail, tx, desc, end, base, perm, cap, bcap, rt.node, stride, h, k, 1024, dest, enable_fp_fusion=False)
        rt.return_packet(stride, sizes)
    offset = 4 * stride
    sizes = (tail[:4, -1] - tailbase[:4]).long() * (2 * h)
    _reduce_relay[(cap, 4, triton.cdiv(h, 1024))](
        mail, rx, counts, dest, perm, end, base, tail, tailbase, tx[offset:], out, rows,
        cap, bcap, rt.node, stride, h, k, 1024, enable_fp_fusion=False)
    rt.rail.exchange(rt.send_offset + offset, rt.recv_offset + offset, tail_stride, sizes, broadcast=False)
    if rows:
        _collect_relay[(rows,)](rx[offset:], dest, tail, tailbase, out, cap, rt.node, tail_stride, h,
                                triton.next_power_of_2(h))
        if grad is not None:
            gates, _, incoming, dg = grad
            _finish_gates[(triton.cdiv(rows * k, 256),)](
                gates, rx, keys, incoming, dg, rows, cap, bool(bcap), h, k,
                rt.node, 4, local, triton.next_power_of_2(k), stride, 256, totals[4:])
    return out
