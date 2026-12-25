"""Four-node ordered return. Every peer sees the same four route packets."""

import torch

from .blackwell_gin import extension
from .blackwell_multinode import _wire_row_bytes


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
    ops = extension()
    stream = torch.cuda.current_stream().cuda_stream
    geometry = (cap, 0, 0, h, k, local, rt.node, rt.packet_stride)
    payload = _wire_row_bytes(h, getattr(rt, "nvfp4", False), fp8, True)
    ops.relay_count(geometry, rt.rail.data.data_ptr(), payload, counts.data_ptr(), bound.data_ptr(),
                    perm.data_ptr() if fp8 else 0, stream)
    load = bound.sum(1, dtype=torch.int32)
    ops.relay_choose(geometry, bound.data_ptr(), load.data_ptr(), candidate.data_ptr(), stream)
    # Reserve one BF16 row for the second pass. On overflow all four peers
    # agree to reduce at the token source without a host size read.
    fit = bound.sum(1, dtype=torch.int32).max() <= cap * (k - 1)
    dest, desc, lengths, tail = array(n), array(n), array(8, n), array(8, cap)
    ops.relay_lengths(geometry, counts.data_ptr(), candidate.data_ptr(), fit.data_ptr(), dest.data_ptr(),
                      desc.data_ptr(), lengths.data_ptr(), tail.data_ptr(), stream)
    return (counts, dest, desc, perm, *_scan(lengths), *_scan(tail))


def relay_exchange(rt, layout, mail, keys, out, cap, bcap, k, local, stride, grad=None):
    end, base, tail, tailbase = layout[4:]
    rows, h = out.shape
    tail_stride = cap * (2 * h)
    stride -= tail_stride
    data = rt.rail.data
    tx, rx = data[rt.send_offset:], data[rt.recv_offset:]
    totals = end[:, -1] - base
    ops = extension()
    stream = torch.cuda.current_stream().cuda_stream
    geometry = (cap, bcap, rows, h, k, local, rt.node, stride)
    pointers = tuple(t.data_ptr() for t in layout)
    # Backward sends the first wave, including the dGate trailer, inside the fused kernel.
    if grad is None:
        sizes = totals[:4].long() * (2 * h)
        ops.relay_pack(geometry, pointers, mail.data_ptr(), tx.data_ptr(), stream)
        rt.return_packet(stride, sizes)
    offset = 4 * stride
    sizes = (tail[:4, -1] - tailbase[:4]).long() * (2 * h)
    ops.relay_reduce(geometry, pointers, mail.data_ptr(), rx.data_ptr(), tx[offset:].data_ptr(), out.data_ptr(), stream)
    rt.rail.exchange(rt.send_offset + offset, rt.recv_offset + offset, tail_stride, sizes, broadcast=False)
    if rows:
        ops.relay_collect(geometry, pointers, rx[offset:].data_ptr(), out.data_ptr(), stream)
        if grad is not None:
            gates, _, incoming, dg = grad
            ops.return_gates(geometry, keys.data_ptr(), gates.data_ptr(), rx.data_ptr(), dg.data_ptr(),
                             incoming.data_ptr(), totals[4:].data_ptr(), stream)
    return out
