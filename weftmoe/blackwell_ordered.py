"""Two-node ordered return with a first FP32 prefix and a separate BF16 suffix."""

import torch

from .blackwell_gin import extension


def prefix_layout(before, rows, cap, top_k):
    flags = torch.empty((4, cap), dtype=torch.int32, device=before.device)
    stream = torch.cuda.current_stream().cuda_stream
    extension().prefix_flags(before.data_ptr(), flags.data_ptr(), rows, cap, top_k, stream)
    prefix = flags.flatten().cumsum(0, dtype=torch.int32)
    layout = torch.empty_like(flags[:2])
    extension().prefix_match(prefix.data_ptr(), layout.data_ptr(), cap, top_k, stream)
    return layout


def _header(cap, top_k):
    return (cap * top_k * 4 + 127) // 128 * 128


def finish_ordered_gradients(rt, keys, incoming, layout, dx, dg):
    """NVFP4 sent both dX waves and the gate header inside the backward kernel."""
    rows, hidden = dx.shape
    if not rows:
        return
    k, cap, peer = dg.shape[1], rt.cap, 1 - rt.node
    slot = cap * hidden * 2
    stride = slot * (k - 1)
    data = rt.rail.data[rt.recv_offset:]
    packet = data[slot * 2 + peer * stride:]
    tail = data[peer * slot:]
    stream = torch.cuda.current_stream().cuda_stream
    geometry = (cap, rt.buffer.num_max_tokens_per_rank, rows, hidden, k, rt.experts // 2, rt.node, stride)
    pointers = (keys.data_ptr(), 0, incoming[1].data_ptr(), layout.data_ptr(), rt.mailbox.data_ptr(),
                packet[_header(cap, k):].data_ptr(), tail.data_ptr())
    extension().prefix_merge(geometry, pointers, dx.data_ptr(), stream)
    extension().return_gates(geometry, keys.data_ptr(), rt.buffer.topk_weights.data_ptr(), packet.data_ptr(),
                             dg.data_ptr(), 0, 0, stream)


def ordered_output(rt, mail, keys, prefix, incoming, *, cap, bcap, rows, hidden, top_k, experts, gradient=None):
    slot = cap * hidden * 2
    stride = slot * (top_k - 1)
    data = rt.rail.data
    tx, rx = rt.send_offset, rt.recv_offset
    peer = 1 - rt.node
    tx_first = data[tx + slot * 2 + peer * stride:]
    tx_tail = data[tx + peer * slot:]
    rx_first = data[rx + slot * 2 + peer * stride:]
    rx_tail = data[rx + peer * slot:]
    before = prefix[0] if rt.node else incoming[1]
    layout = prefix_layout(before, cap if rt.node else rows, cap, top_k)
    sizes = torch.zeros((2, 2), device=mail.device, dtype=torch.int64)
    opened = torch.empty((cap, top_k), device=mail.device, dtype=torch.int32)
    header = remote_gates = 0
    if gradient is not None:
        # FP8 backward uses this tape's IDs, even after another forward.
        ids, gates, out, dg = gradient
        header = _header(cap, top_k)
        remote_gates = gates[peer * cap * top_k:].data_ptr()
    else:
        out = torch.empty((rows, hidden), device=mail.device, dtype=torch.bfloat16)
        if bcap:
            ids = rt.buffer.topk_idx
        else:
            ids = rt.buffer[rt.route_offset:rt.route_offset + rt.cap * top_k * 4].view(torch.int32).view(-1, top_k)
    ops = extension()
    stream = torch.cuda.current_stream().cuda_stream
    geometry = (cap, bcap, rows, hidden, top_k, experts, rt.node, stride)
    pointers = (keys.data_ptr(), opened.data_ptr(), before.data_ptr(), layout.data_ptr(),
                mail.data_ptr(), rx_first[header:].data_ptr(), rx_tail.data_ptr())
    ops.prefix_keys(geometry, ids[cap * peer:].data_ptr(), opened.data_ptr(), layout.data_ptr(),
                    sizes.data_ptr(), header, remote_gates, prefix[peer].data_ptr(), tx_first.data_ptr(), stream)
    ops.prefix_send(geometry, pointers, tx_first[header:].data_ptr(), tx_tail.data_ptr(), stream)
    rt.rail.exchange(tx + slot * 2, rx + slot * 2, stride, sizes[0], broadcast=False)
    if rt.node:
        ops.prefix_complete(geometry, pointers, tx_tail.data_ptr(), stream)
    rt.rail.exchange(tx, rx, slot, sizes[1], broadcast=False)
    if rows:
        ops.prefix_merge(geometry, pointers, out.data_ptr(), stream)
        if gradient is not None:
            ops.return_gates(geometry, keys.data_ptr(), gates.data_ptr(), rx_first.data_ptr(), dg.data_ptr(), 0, 0, stream)
    return out
