"""Training EPLB kernels. No host readback or all-to-all split lists."""

import triton
import triton.language as tl


@triton.jit
def histogram(Routes, Counts, n, E: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ids = tl.load(Routes + j, j < n, -1)
    bins = tl.histogram(ids.to(tl.int32), E, mask=(ids >= 0) & (ids < E))
    tl.atomic_add(Counts + tl.arange(0, E), bins, sem="relaxed")


@triton.jit
def plan(Peers, Placement, Moved, Counts, Remote, UNIT: tl.constexpr, OFFSET: tl.constexpr, W: tl.constexpr,
         L: tl.constexpr, M: tl.constexpr, MIN_GAIN: tl.constexpr):
    # Every participant sees the same counts after the stream-ordered barrier.
    # One CTA per rank. Opposite ends in stable load order form disjoint pairs.
    rank = tl.program_id(0)
    ranks = tl.arange(0, W)
    src = tl.load(Peers + ranks).to(tl.pointer_type(tl.int32))
    ids = tl.arange(0, W * L)
    counts = tl.sum(tl.load(src[:, None] + OFFSET + ids[None, :]), 0)
    if rank == 0:
        tl.store(Counts + ids, counts)
    loads = tl.sum(tl.reshape(counts, (W, L)), 1)
    before = (loads[None, :] > loads[:, None]) | (
        (loads[None, :] == loads[:, None]) & (ranks[None, :] < ranks[:, None]))
    order = tl.sum(before.to(tl.int32), 1)
    pos = tl.sum(tl.where(ranks == rank, order, 0), 0)
    peer = tl.sum(tl.where(order == W - 1 - pos, ranks, 0), 0)
    heavy = tl.where(pos < W // 2, rank, peer)
    light = tl.where(pos < W // 2, peer, rank)
    rows = tl.arange(0, L)
    a = tl.gather(counts, heavy * L + rows, 0)
    b = tl.gather(counts, light * L + rows, 0)
    delta = tl.sum(a - b, 0)
    dest = rank * L + rows
    mailbox = tl.full((L,), 0, tl.int64)
    remote = tl.load(Peers + peer)
    for j in tl.static_range(M):
        # Strict improvement in the higher of the two loads. Do not use a
        # slot twice. argmin breaks ties by the original expert numbers.
        diff = a[:, None] - b[None, :]
        scores = tl.where((a[:, None] >= 0) & (b[None, :] >= 0),
                          tl.abs(delta - 2 * diff), 0x7fffffff)
        key = tl.argmin(tl.reshape(scores, (L * L,)), 0)
        x, y = key // L, key % L
        new_delta = delta - 2 * (tl.sum(tl.where(rows == x, a, 0), 0) -
                                 tl.sum(tl.where(rows == y, b, 0), 0))
        keep = tl.abs(delta) - tl.abs(new_delta) >= 2 * MIN_GAIN
        own, other = tl.where(rank == heavy, x, y), tl.where(rank == heavy, y, x)
        dest = tl.where(keep & (rows == own), peer * L + other, dest)
        mailbox = tl.where(keep & (rows == own), remote + j * (6 * UNIT), mailbox)
        tl.store(Moved + rank * M + j, tl.where(keep, own, -1))
        delta = tl.where(keep, new_delta, delta)
        a = tl.where(keep & (rows == x), -1, a)
        b = tl.where(keep & (rows == y), -1, b)
    tl.store(Placement + rank * L + rows, dest)
    tl.store(Remote + rank * L + rows, mailbox)


@triton.jit
def exchange(A, B, C, D, Peers, Staging, Placement, Moved, rank, L: tl.constexpr,
             M: tl.constexpr, UNIT: tl.constexpr, PUSH: tl.constexpr, BLOCK: tl.constexpr,
             OFFSET: tl.constexpr = 0):
    # Two opposite CTAs agree on the swap number j. Both matrices are sent
    # into just M slots. Weights use physical die halves, gradients are dense.
    j = tl.program_id(1)
    slot = tl.load(Moved + rank * M + j)
    if slot >= 0:
        offset = tl.program_id(0) * BLOCK
        if D is not None:
            base = tl.where(offset < UNIT, A, B)
            base = tl.where(offset < 2 * UNIT, base, tl.where(offset < 5 * UNIT // 2, C, D))
            size = tl.where(offset < 2 * UNIT, UNIT, UNIT // 2)
            local = base + slot * size + offset % size
        else:
            local = tl.where(offset < 2 * UNIT, A + slot * (2 * UNIT) + offset,
                             B + slot * UNIT + offset - 2 * UNIT)
        idx = tl.arange(0, BLOCK)
        if PUSH:
            peer = tl.load(Placement + rank * L + slot) // L
            remote = tl.load(Peers + peer).to(tl.pointer_type(tl.bfloat16))
            buf = remote + OFFSET + j * (3 * UNIT) + offset
            tl.store(tl.multiple_of(buf, 8) + idx, tl.load(tl.multiple_of(local, 8) + idx))
        else:
            buf = Staging + OFFSET + j * (3 * UNIT) + offset
            tl.store(tl.multiple_of(local, 8) + idx, tl.load(buf + idx))


@triton.jit
def accumulate(Staging, Addresses, Moved, rank, L: tl.constexpr, M: tl.constexpr,
               UNIT: tl.constexpr, FP32: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(1)
    slot = tl.load(Moved + rank * M + j)
    if slot >= 0:
        offset = tl.program_id(0) * BLOCK
        second = offset >= 2 * UNIT
        address = tl.load(Addresses + slot + tl.where(second, L, 0))
        base = address.to(tl.pointer_type(tl.float32 if FP32 else tl.bfloat16))
        idx = tl.arange(0, BLOCK)
        out = tl.multiple_of(base + tl.where(second, offset - 2 * UNIT, offset), 4 if FP32 else 8) + idx
        values = tl.load(Staging + j * (3 * UNIT) + offset + idx)
        tl.store(out, tl.load(out).to(tl.float32) + values.to(tl.float32))


@triton.jit(do_not_specialize=["serial", "layer", "version", "backward"],
            do_not_specialize_on_alignment=["serial", "layer", "version", "backward"])
def stamp(Control, serial, layer, version, backward):
    tl.store(Control, serial)
    tl.store(Control + 1, layer)
    tl.store(Control + 2, version)
    tl.store(Control + 3, backward)


@triton.jit(debug=True)
def verify(Peers, Control, OFFSET: tl.constexpr, W: tl.constexpr):
    peers = tl.load(Peers + tl.arange(0, W)).to(tl.pointer_type(tl.int64))
    fields = tl.arange(0, 4)
    remote = tl.load(peers[:, None] + OFFSET + fields[None, :])
    valid = remote == tl.load(Control + fields)[None, :]
    tl.device_assert(valid, "EPLB operation, layer, weight version or ticket mismatch")
