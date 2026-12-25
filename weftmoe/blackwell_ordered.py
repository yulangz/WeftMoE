"""Two-node return that preserves the global per-expert FP32 addition order.

Node 0 owns a prefix of the sorted expert ids. It sends that FP32 prefix to
node 1 for every node-1 source and for dense node-0 suffixes. Node 1 adds its
own terms in order and sends completed BF16 rows back for dense suffixes.
Short suffixes instead use individual BF16 slots in the opposite direction.
The two phases use disjoint slices of the existing rail window. The FP8
backward reuses the same layout and sends dGate in an aligned header. Its
peer permutation must come from the saved tape, not the current workspace.
"""

import torch
import triton
import triton.language as tl

from .blackwell import _sorted_route_keys


@triton.jit
def _select(Prefix, Flags, Rows, CAP: tl.constexpr, K: tl.constexpr,
            LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    end = tl.load(Prefix + (row + 1) * K - 1, row < Rows, 0)
    begin = tl.load(Prefix + row * K - 1, (row > 0) & (row < Rows), 0)
    count = end - begin
    large = count > LIMIT
    tl.store(Flags + row, large.to(tl.int32), row < CAP)
    tl.store(Flags + CAP + row, tl.where(large, 0, count), row < CAP)
    tl.store(Flags + 2 * CAP + row, (count == LIMIT).to(tl.int32), row < CAP)
    tl.store(Flags + 3 * CAP + row, (count == LIMIT + 1).to(tl.int32), row < CAP)


@triton.jit
def _match(Prefix, Map, CAP: tl.constexpr, LIMIT: tl.constexpr, BLOCK: tl.constexpr):
    """Move boundary rows between the two paths to equalize total bytes per direction."""
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    dense = tl.load(Prefix + CAP - 1)
    short_end = tl.load(Prefix + 2 * CAP - 1)
    low_end = tl.load(Prefix + 3 * CAP - 1)
    slack = 2 * CAP + dense - (short_end - dense)
    fewer = (tl.maximum(slack, 0) + (LIMIT + 2) // 2) // (LIMIT + 2)
    more = (tl.maximum(-slack, 0) + (LIMIT + 1) // 2) // (LIMIT + 1)
    moved_out = tl.minimum(fewer, tl.load(Prefix + 3 * CAP + row, row < CAP, 0) - low_end)
    moved_in = tl.minimum(more, tl.load(Prefix + 2 * CAP + row, row < CAP, 0) - short_end)
    large = tl.load(Prefix + row, row < CAP, 0) - moved_out + moved_in
    small = tl.load(Prefix + CAP + row, row < CAP, 0) - dense + (LIMIT + 1) * moved_out - LIMIT * moved_in
    tl.store(Map + row, large, row < CAP)
    tl.store(Map + CAP + row, small, row < CAP)


@triton.jit
def _permutation(Ids, Keys, K: tl.constexpr, E: tl.constexpr, BK: tl.constexpr, ORDERED: tl.constexpr):
    row = tl.program_id(0)
    slots = tl.arange(0, BK)
    ids = tl.load(Ids + row * K + slots, slots < K, -1)
    if ORDERED:
        ordered = tl.where(ids >= 0, slots, slots + E * BK)
    else:
        ordered = _sorted_route_keys(ids, slots, E, BK)
    tl.store(Keys + row * K + slots, ordered, slots < K)


@triton.jit
def _split(Map, CAP: tl.constexpr):
    return CAP - tl.load(Map + CAP - 1) // 2


@triton.jit
def _sizes(Map, Sizes, NODE: tl.constexpr, CAP: tl.constexpr, H: tl.constexpr,
           HEADER: tl.constexpr):
    large = tl.load(Map + CAP - 1).to(tl.int64)
    small = tl.load(Map + CAP * 2 - 1).to(tl.int64)
    if NODE == 0:
        split = _split(Map, CAP)
        tl.store(Sizes + 1, HEADER + (large + split) * (4 * H))
        tl.store(Sizes + 3, (tl.full((), CAP, tl.int64) - split) * (4 * H))
    else:
        tl.store(Sizes, HEADER + small * (2 * H))
        tl.store(Sizes + 2, large * (2 * H))


@triton.jit
def _row_sum(Mail, Keys, row, cols, acc, CAP: tl.constexpr, BCAP: tl.constexpr, H: tl.constexpr,
             K: tl.constexpr, BK: tl.constexpr, OWNER: tl.constexpr, SOURCE: tl.constexpr, E: tl.constexpr):
    for rank in tl.static_range(K):
        key = tl.load(Keys + row * K + rank)
        if key // (BK * E) == OWNER:
            token = SOURCE * CAP + row
            pos = (rank * BCAP + token) if BCAP else (token * K + key % BK)
            acc += tl.load(Mail + pos.to(tl.int64) * H + cols).to(tl.float32)
    return acc


@triton.jit
def _partial(Mail, Peer, Keys, Map, Tx0, Tx1, CAP: tl.constexpr, BCAP: tl.constexpr,
             H: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = _row_sum(Mail, Peer, row, cols, tl.full((BLOCK,), 0, tl.float32), CAP, BCAP, H, K, BK, 0, 1, E)
    split = _split(Map, CAP)
    if row < split:
        tl.store(Tx0 + row.to(tl.int64) * H + cols, acc)
    else:
        tl.store(Tx1 + (row - split).to(tl.int64) * H + cols, acc)
    idx = tl.load(Map + row)
    if idx != tl.load(Map + row - 1, row > 0, 0):
        own = _row_sum(Mail, Keys, row, cols, tl.full((BLOCK,), 0, tl.float32), CAP, BCAP, H, K, BK, 0, 0, E)
        tl.store(Tx0 + (split + idx - 1).to(tl.int64) * H + cols, own)


@triton.jit
def _short(Mail, Prefix, Map, Tx, CAP: tl.constexpr, BCAP: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
           BLOCK: tl.constexpr):
    slot = tl.program_id(0)
    row = slot // K
    end = tl.load(Map + CAP + row)
    if end != tl.load(Map + CAP + row - 1, row > 0, 0):
        pos = tl.load(Prefix + slot)
        if pos != tl.load(Prefix + slot - 1, slot > 0, 0):
            dest = pos - tl.load(Prefix + (row + 1) * K - 1) + end - 1
            src = (slot % K * BCAP + row) if BCAP else slot
            cols = tl.arange(0, BLOCK)
            tl.store(Tx + dest.to(tl.int64) * H + cols, tl.load(Mail + src.to(tl.int64) * H + cols, cols < H, 0), cols < H)


@triton.jit
def _long(Mail, Peer, Map, Rx, Tx, CAP: tl.constexpr, BCAP: tl.constexpr, H: tl.constexpr,
          K: tl.constexpr, BK: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    idx = tl.load(Map + row)
    if idx != tl.load(Map + row - 1, row > 0, 0):
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        split = _split(Map, CAP)
        start = tl.load(Rx + (split + idx - 1).to(tl.int64) * H + cols)
        result = _row_sum(Mail, Peer, row, cols, start, CAP, BCAP, H, K, BK, 0, 0, E)
        tl.store(Tx + (idx - 1).to(tl.int64) * H + cols, result)


@triton.jit
def _merge(Mail, Keys, Incoming, Map, Rx0, Rx1, Out, NODE: tl.constexpr, CAP: tl.constexpr,
           BCAP: tl.constexpr, H: tl.constexpr, K: tl.constexpr, BK: tl.constexpr, E: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    if NODE == 1:
        split = _split(Map, CAP)
        if row < split:
            acc = tl.load(Rx0 + row.to(tl.int64) * H + cols)
        else:
            acc = tl.load(Rx1 + (row - split).to(tl.int64) * H + cols)
        result = _row_sum(Mail, Keys, row, cols, acc, CAP, BCAP, H, K, BK, 1, 1, E)
        tl.store(Out + row.to(tl.int64) * H + cols, result)
    else:
        idx = tl.load(Map + row)
        if idx != tl.load(Map + row - 1, row > 0, 0):
            tl.store(Out + row.to(tl.int64) * H + cols, tl.load(Rx1 + (idx - 1).to(tl.int64) * H + cols))
        else:
            adjust = tl.load(Map + CAP + row) - tl.load(Incoming + (row + 1) * K - 1)
            total = tl.full((BLOCK,), 0.0, tl.float32)
            for rank in tl.static_range(K):
                key = tl.load(Keys + row * K + rank)
                slot = rank if BCAP else key % BK
                if key // (BK * E) == 0:
                    pos = (rank * BCAP + row) if BCAP else (row * K + slot)
                    total += tl.load(Mail + pos.to(tl.int64) * H + cols).to(tl.float32)
                elif key // (BK * E) == 1:
                    ordinal = tl.load(Incoming + row * K + slot) + adjust - 1
                    total += tl.load(Rx0 + ordinal.to(tl.int64) * H + cols).to(tl.float32)
            tl.store(Out + row.to(tl.int64) * H + cols, total)


@triton.jit
def _send_gates(Gates, Prefix, Header, SLOTS: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    end = tl.load(Prefix + index, index < SLOTS, 0)
    begin = tl.load(Prefix + index - 1, (index > 0) & (index < SLOTS), 0)
    value = tl.load(Gates + index, end != begin, 0.)
    tl.store(Header + index, value, index < WORDS)


@triton.jit
def _receive_gates(Local, Header, Keys, Out, rows, CAP: tl.constexpr, K: tl.constexpr, NODE: tl.constexpr,
                   E: tl.constexpr, BK: tl.constexpr, BLOCK: tl.constexpr, SORTED: tl.constexpr = False):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < rows * K
    key = tl.load(Keys + index, mask, 0)
    owner = key // (BK * E)
    slot = (index // K) * K + key % BK
    position = index if SORTED else slot
    local = tl.load(Local + NODE * CAP * K + position, mask & (owner == NODE), 0.)
    remote = tl.load(Header + position, mask & (owner == 1 - NODE), 0.)
    tl.store(Out + slot, tl.where(owner == NODE, local, remote), mask)


def prefix_layout(before, rows, cap, top_k):
    limit = top_k // 2
    flags = torch.empty((4, cap), dtype=torch.int32, device=before.device)
    grid = (triton.cdiv(cap, 256),)
    _select[grid](before, flags, rows, cap, top_k, limit, 256)
    prefix = flags.flatten().cumsum(0, dtype=torch.int32)
    layout = torch.empty_like(flags[:2])
    _match[grid](prefix, layout, cap, limit, 256)
    return layout


def finish_ordered_gradients(rt, keys, incoming, layout, dx, dg):
    """Consume the sorted BF16 dX slots and dense dGate header sent inside the backward kernel."""
    rows, hidden = dx.shape
    if not rows:
        return
    top_k, cap, peer = dg.shape[1], rt.cap, 1 - rt.node
    experts, bk = rt.experts // 2, triton.next_power_of_2(top_k)
    slot_bytes = cap * hidden * 2
    stride = slot_bytes * (top_k - 1)
    header = triton.cdiv(cap * top_k * 4, 128) * 128
    start = rt.recv_offset
    packet = rt.rail.data[start + slot_bytes * 2 + peer * stride:][:stride]
    tail = rt.rail.data[start + peer * slot_bytes:][:slot_bytes]
    view = torch.float32 if rt.node else torch.bfloat16
    tile = 1024
    _merge[(rows, hidden // tile)](
        rt.mailbox, keys, incoming[1], layout, packet[header:].view(view), tail.view(view), dx,
        rt.node, cap, rt.buffer.num_max_tokens_per_rank, hidden, top_k, bk, experts, tile,
    )
    _receive_gates[(triton.cdiv(rows * top_k, 256),)](
        rt.buffer.topk_weights, packet.view(torch.float32), keys, dg, rows, cap, top_k,
        rt.node, experts, bk, 256, True,
    )


def ordered_output(rt, mail, keys, prefix, incoming, *, cap, bcap, rows, hidden, top_k, experts, gradient=None):
    assert rt.nodes == 2 and hidden % 512 == 0 and top_k in (8, 10)
    slot_bytes = cap * hidden * 2
    stride = slot_bytes * (top_k - 1)
    data = rt.rail.data
    tx = rt.send_offset
    rx = rt.recv_offset
    peer = 1 - rt.node
    tx_first = data[tx + slot_bytes * 2 + peer * stride:][:stride]
    tx_tail = data[tx + peer * slot_bytes:][:slot_bytes]
    rx_first = data[rx + slot_bytes * 2 + peer * stride:][:stride]
    rx_tail = data[rx + peer * slot_bytes:][:slot_bytes]
    header = 0 if gradient is None else triton.cdiv(cap * top_k * 4, 128) * 128
    tx_main, rx_main = tx_first[header:], rx_first[header:]
    view = torch.float32 if rt.node else torch.bfloat16
    before = prefix[0] if rt.node else incoming[1]
    tile = 1024
    layout = prefix_layout(before, cap if rt.node else rows, cap, top_k)
    bk = triton.next_power_of_2(top_k)
    sizes = torch.zeros((2, 2), device=mail.device, dtype=torch.int64)
    _sizes[(1,)](layout, sizes, rt.node, cap, hidden, header)
    opened = torch.empty((cap, top_k), device=mail.device, dtype=torch.int32)
    if gradient is not None:
        assert not bcap
        ids, gates, out, dg = gradient
        slots = cap * top_k
        _send_gates[(triton.cdiv(slots, 256),)](
            gates[peer * slots:], prefix[peer], tx_first.view(torch.float32), slots, header // 4, 256,
        )
    elif bcap:
        ids = rt.buffer.topk_idx
    else:
        ids = rt.buffer[rt.route_offset:rt.route_offset + rt.cap * top_k * 4].view(torch.int32).view(-1, top_k)
    _permutation[(cap,)](ids[cap * peer:], opened, top_k, experts, bk, bcap != 0)
    grid = (cap, hidden // tile)
    options = (cap, bcap, hidden, top_k, bk, experts, tile)
    if not rt.node:
        _partial[grid](mail, opened, keys, layout, tx_main.view(torch.float32), tx_tail.view(torch.float32), *options)
    else:
        _short[(cap * top_k,)](mail, before, layout, tx_main.view(torch.bfloat16), cap, bcap, hidden,
                               top_k, triton.next_power_of_2(hidden))
    rt.rail.exchange(tx + slot_bytes * 2, rx + slot_bytes * 2, stride, sizes[0], broadcast=False)
    if rt.node:
        _long[grid](mail, opened, layout, rx_main.view(torch.float32), tx_tail.view(torch.bfloat16), *options)
    rt.rail.exchange(tx, rx, slot_bytes, sizes[1], broadcast=False)
    if gradient is None:
        out = torch.empty((rows, hidden), device=mail.device, dtype=torch.bfloat16)
    if rows:
        _merge[(rows, hidden // tile)](mail, keys, before, layout, rx_main.view(view), rx_tail.view(view), out,
                                      rt.node, *options)
        if gradient is not None:
            _receive_gates[(triton.cdiv(rows * top_k, 256),)](
                gates, rx_first.view(torch.float32), keys, dg, rows, cap, top_k, rt.node, experts, bk, 256,
            )
    return out
