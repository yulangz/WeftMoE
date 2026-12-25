"""Reassign whole experts inside each NVLink team without changing the rail packets."""

from math import gcd

import torch
from torch.distributed import _symmetric_memory as symm
import triton
import triton.language as tl

from . import _eplb_kernels as kernels


@triton.jit
def _remap(Ids, Physical, Map, n, E: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(Ids + index, index < n, -1)
    slot = tl.load(Map + logical, (logical >= 0) & (logical < E), -1)
    tl.store(Physical + index, slot, index < n)


def remap(ids, placement):
    physical = torch.empty_like(ids)
    _remap[(triton.cdiv(ids.numel(), 512),)](ids, physical, placement, ids.numel(), len(placement), 512)
    return physical


@triton.jit
def _nv_panel(Panels, slot, offset, WIDTHS: tl.constexpr):
    # All panels are expert-major, including the unequal die partitions of WT.
    # Use integer words throughout so every E2M1 code and E4M3 scale survives.
    ptr = Panels[0].to(tl.pointer_type(tl.int32)) + slot * WIDTHS[0] + offset
    start = WIDTHS[0]
    for i in tl.static_range(1, len(WIDTHS)):
        base = Panels[i].to(tl.pointer_type(tl.int32))
        ptr = tl.where(offset >= start, base + slot * WIDTHS[i] + (offset - start), ptr)
        start += WIDTHS[i]
    return tl.multiple_of(ptr, 4)


@triton.jit
def _nv_push(Source, Peers, Placement, Moved, rank, L: tl.constexpr, M: tl.constexpr,
             WIDTHS: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    j = tl.program_id(1)
    slot = tl.load(Moved + rank * M + j)
    if slot >= 0:
        peer = tl.load(Placement + rank * L + slot) // L
        target = tl.load(Peers + peer).to(tl.pointer_type(tl.int32))
        offset = tl.program_id(0) * BLOCK
        src = _nv_panel(Source, slot, offset, WIDTHS)
        idx = tl.arange(0, BLOCK)
        tl.store(tl.multiple_of(target, 4) + j * WORDS + offset + idx, tl.load(src + idx))


@triton.jit
def _nv_install(Source, Image, Staging, Moved, rank, M: tl.constexpr,
                WIDTHS: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    # Populate each slot once, from either the current optimizer version or
    # its peer's mailbox. Each slot occurs in at most one round.
    slot = tl.program_id(1)
    rounds = tl.arange(0, M)
    moved = tl.load(Moved + rank * M + rounds)
    j = tl.max(tl.where(moved == slot, rounds, -1), 0)
    offset = tl.program_id(0) * BLOCK
    local = _nv_panel(Source, slot, offset, WIDTHS)
    src = tl.where(j >= 0, Staging + j * WORDS + offset, local)
    dst = _nv_panel(Image, slot, offset, WIDTHS)
    idx = tl.arange(0, BLOCK)
    tl.store(dst + idx, tl.load(tl.multiple_of(src, 4) + idx))


@triton.jit
def _rematch(Counts, Previous, Placement, Moved, W: tl.constexpr, L: tl.constexpr, MIN_GAIN: tl.constexpr):
    # Read an immutable round. Each new pair picks two still-local experts,
    # so their slots and mailboxes remain disjoint from all earlier rounds.
    rank = tl.program_id(0)
    ranks = tl.arange(0, W)
    slots = tl.arange(0, W * L)
    prior = tl.load(Previous + slots)
    totals = tl.sum(tl.reshape(tl.load(Counts + prior), (W, L)), 1)
    before = (totals[None, :] > totals[:, None]) | (
        (totals[None, :] == totals[:, None]) & (ranks[None, :] < ranks[:, None]))
    order = tl.sum(before.to(tl.int32), 1)
    pos = tl.sum(tl.where(ranks == rank, order, 0), 0)
    peer = tl.sum(tl.where(order == W - 1 - pos, ranks, 0), 0)
    heavy = tl.where(pos < W // 2, rank, peer)
    light = tl.where(pos < W // 2, peer, rank)
    delta = tl.sum(tl.where(ranks == heavy, totals, 0), 0) - tl.sum(tl.where(ranks == light, totals, 0), 0)
    rows = tl.arange(0, L)
    left = heavy * L + rows
    right = light * L + rows
    free_a = tl.load(Previous + left) == left
    free_b = tl.load(Previous + right) == right
    a = tl.load(Counts + left)
    b = tl.load(Counts + right)
    scores = tl.where(free_a[:, None] & free_b[None, :],
                      tl.abs(delta - 2 * (a[:, None] - b[None, :])), 0x7fffffff)
    flat = tl.reshape(scores, (L * L,))
    key = tl.argmin(flat, 0)
    keep = tl.min(flat, 0) <= delta - 2 * MIN_GAIN
    x, y = key // L, key % L
    own, other = tl.where(rank == heavy, x, y), tl.where(rank == heavy, y, x)
    old = tl.load(Previous + rank * L + rows)
    tl.store(Placement + rank * L + rows, tl.where(keep & (rows == own), peer * L + other, old))
    tl.store(Moved + rank, tl.where(keep, own, -1))


class LocalExchange:
    """Use local sources as a routing hint. A wrong hint can cost time but cannot drop an expert."""

    def __init__(self, rt):
        self.part = rt.native
        self.swaps = 4
        self.device = rt.stream.device
        self.group = self.part.local_group
        self.rank, self.lanes = self.group.rank(), self.group.size()
        self.unit = rt.hidden * rt.intermediate
        self.local = rt.experts // rt.world
        self.count = self.lanes * self.local
        self.start = self.part.node * self.count
        self.nv_scales = (rt.nvfp4_scales.w1, rt.nvfp4_scales.w2)
        self.nv_spare = None
        # NVFP4 W and WT with both scales take 2 * (1/2 + 1/16) bytes per
        # parameter. Reuse the larger BF16 dW mailbox between phases.
        self.words = 3 * self.unit * self.swaps
        size = self.words + 2 * self.count
        first = self.part
        # Publication finishes before launch. Neither the ignored output
        # nor the dY buffer belongs to a saved tape.
        first.dummy = first.dy_buffer[:len(first.dummy)]
        if first.dy_buffer.numel() >= size:
            # The mailbox + histogram occupy the start of the same symmetric
            # allocation. The install completes before dummy is written. dY
            # is staged anew in backward and all remote reads finish before
            # the first dW exchange barrier. Keep the original peer bases.
            self.arena = first.dy_buffer.view(-1)[:size]
            self.handle, self.peers = first.dy_handle, first.dy_peers
        else:
            self.arena = symm.empty(size, dtype=torch.bfloat16, device=self.device)
            self.handle = symm.rendezvous(self.arena, group=self.group)
            self.peers = torch.tensor(self.handle.buffer_ptrs, device=self.device, dtype=torch.int64)
        self.last_moves = None
        self.publish_stream = torch.cuda.Stream(device=self.device)
        self.fence = (torch.zeros(1, device=self.device, dtype=torch.int32)
                      if symm.get_backend("cuda") == "NCCL" else None)

    def barrier(self):
        if self.fence is not None:
            torch.distributed.all_reduce(self.fence, group=self.group, async_op=True).wait()
        else:
            self.handle.barrier(channel=0, timeout_ms=120000)

    def plan(self, routes):
        hist = self.arena[self.words:].view(torch.int32)
        hist.zero_()
        if routes.numel():
            ids = routes - self.start
            kernels.histogram[(triton.cdiv(ids.numel(), 1024),)](ids, hist, ids.numel(), self.count, 1024)
        self.barrier()
        placement, counts = torch.empty_like(hist), torch.empty_like(hist)
        moved = hist.new_empty(self.swaps * self.lanes)
        pointers = hist.new_empty(self.count, dtype=torch.int64)
        kernels.plan[(self.lanes,)](self.peers, placement, moved, counts, pointers, self.unit, self.words // 2,
                                    self.lanes, self.local, 1, 128)
        for index in range(1, self.swaps):
            previous = placement
            placement = torch.empty_like(previous)
            _rematch[(self.lanes,)](counts, previous, placement, moved[index * self.lanes:],
                                    self.lanes, self.local, 128)
        moved = moved.view(self.swaps, self.lanes).T.contiguous().flatten()
        self.last_moves = moved
        return placement, moved

    def exchange_gradients(self, plan, dw1, dw2):
        assert dw1.dtype == dw2.dtype == torch.bfloat16
        placement, moved = plan
        grid = (3 * self.unit // 4096, self.swaps)
        # Do not overwrite another rank's mailbox before its last read,
        # even when consuming multiple outstanding tapes in reverse order.
        for push in (True, False):
            self.barrier()
            kernels.exchange[grid](dw1, dw2, None, None, self.peers, self.arena, placement, moved,
                                   self.rank, self.local, self.swaps, self.unit, push, 4096)

    def _publish_nvfp4(self, plan, weights, retain_backward_state):
        from .nvfp4 import _training_storage

        if tuple(w.scale for w in weights) != self.nv_scales:
            raise ValueError("Prepared NVFP4 training scales differ from the runtime")
        # Keep one spare allocation across steps. A live tape owns its image
        # until backward, so concurrent forwards get distinct storage.
        image, self.nv_spare = self.nv_spare, None
        if image is None:
            image = tuple(_training_storage(w, w.scale, True) for w in weights)
        src = tuple(t for w in weights for t in w.local_panels(retain_backward_state))
        dst = tuple(t for w in image for t in w.local_panels(retain_backward_state))
        if len(src) != len(dst) or any(
            a.shape != b.shape or a.dtype != b.dtype or a.device != b.device
            or not a.is_contiguous() or a.data_ptr() % 16
            for a, b in zip(src, dst)
        ):
            raise ValueError("Expected die-local packed NVFP4 training weights and block scales")
        # A CTA cannot straddle a panel boundary. Every supported panel
        # has a multiple of 16 bytes per expert, even a partial WT die.
        widths = tuple(t.nbytes // (4 * self.local) for t in dst)
        words = sum(widths)
        block = gcd(2048, *widths)
        assert block >= 4 and 2 * words * self.swaps <= self.words
        placement, moved = plan
        self.barrier()
        _nv_push[(words // block, self.swaps)](
            src, self.peers, placement, moved, self.rank, self.local, self.swaps, widths, words, block)
        self.barrier()
        _nv_install[(words // block, self.local)](
            src, dst, self.arena.view(torch.int32), moved, self.rank, self.swaps, widths, words, block)
        return image

    @torch.no_grad()
    def publish(self, routes, weights, retain_backward_state=True):
        plan = self.plan(routes)
        return plan, self._publish_nvfp4(plan, weights, retain_backward_state)

    def forward(self, routes, weights, call, *, retain_backward_state=True):
        # The ID histogram and local exchanges use only the local routes
        # and weights. Dispatch the original packet before waiting on them.
        stream = self.publish_stream
        caller = torch.cuda.current_stream(self.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                plan, image = self.publish(routes, weights, retain_backward_state)
                ready = stream.record_event()
            for tensor in (*plan, *image):
                tensor.record_stream(caller)
            self.part.worker_map = plan[0]
            self.part.worker_ready = ready
            tape = call(image)
        finally:
            # Inputs may be released as soon as the caller resumes.
            caller.wait_stream(stream)
            self.part.worker_map = self.part.worker_ready = None
        if tape.state is not None:
            tape.local_swap = plan
            tape.nv_image = image
        else:
            self.nv_spare = image
        return tape

    def finish(self, tape, result):
        plan = getattr(tape, 'local_swap', None)
        if plan is not None:
            self.exchange_gradients(plan, *result[2:4])
            tape.local_swap = None
            self.nv_spare, tape.nv_image = tape.nv_image, None
        return result
