"""Check asymmetric cross-segment GIN writes and canaries on all EP16/32 rails."""

import argparse
import os
from datetime import timedelta

import torch
import torch.distributed as dist

from weftmoe.blackwell_gin import RailWindow


def synchronize():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()


def exchange(rail, iteration, send, receive, stride, payloads):
    rank = dist.get_rank()
    node = rank // 8
    nodes = rail.nodes
    receive += (nodes - 2) * stride
    assert send + nodes * stride <= receive and receive + nodes * stride <= rail.data.numel()
    sizes = [payloads[(node + peer // 2) % 2] for peer in range(nodes)]
    lengths = torch.tensor(sizes, dtype=torch.int64, device='cuda')
    buffers = []
    for peer in range(nodes):
        if peer == node:
            continue
        incoming = payloads[(peer + node // 2) % 2]
        source = rail.data[send + peer * stride:][:sizes[peer]].view(torch.int32)
        target = rail.data[receive + peer * stride - 256:][:incoming + 512]
        start = iteration * 1000000 + rank * 10000 + peer * 1000
        expected = iteration * 1000000 + (peer * 8 + rank % 8) * 10000 + node * 1000
        torch.arange(start, start + len(source), out=source)
        target.fill_(0xee)
        buffers.append((source, target, start, expected))
    synchronize()
    rail.exchange(send, receive, stride, lengths, broadcast=False)
    synchronize()
    counts = torch.zeros(4, dtype=torch.int64, device='cuda')
    for source, target, start, expected in buffers:
        changed = source != torch.arange(start, start + len(source), dtype=torch.int32, device='cuda')
        received = target[256:-256].view(torch.int32)
        different = received != torch.arange(expected, expected + len(received), dtype=torch.int32, device='cuda')
        counts += torch.stack([changed.sum(), different.sum(), (target[:256] != 0xee).sum(),
                               (target[-256:] != 0xee).sum()])
    dist.all_reduce(counts)
    return dict(send=send, receive=receive, stride=stride, sizes=sizes, errors=counts.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeat', type=int, default=8)
    args = parser.parse_args()
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=10))
    assert dist.get_world_size() in (16, 32) and dist.get_rank() % 8 == device.index
    segment = 2**31
    nodes = dist.get_world_size() // 8
    small = 1 << 22
    tests = [
        (541065472, 4838129920, segment, (1104330752, 1048436736)),
        (541065472, 4838129920, segment + 1048576, (1104869976, 1048948668)),
        (segment - 8796872, 3 * segment - 23068716, 67108864, (43621992, 41943580)),
        (2 * segment - 2457600, 4 * segment - 12304156, 67108864, (56710980, 54123768)),
        (256, 2 * segment - 128, 4096, (0, 3580)),
        # On either topology the 0 -> 1 transfer crosses its source
        # registration at byte 384 and destination at 960. Both cuts
        # fall in the first stripe, so one arrival needs three puts.
        (segment - small - 384, 3 * segment - (nodes - 2) * small - 960, small, (1048576, 786432)),
    ]
    extent = 9135194368 + 2 * (nodes - 2) * (segment + 1048576)
    for iteration in range(args.repeat):
        rail = RailWindow(dist.group.WORLD, extent, nodes)
        rail.compact = bool(iteration % 2)
        assert rail.handle.segments == (extent + segment - 1) // segment
        cases = [exchange(rail, iteration, *config) for config in tests]
        synchronize()
        rail.close()
        assert not any(any(case['errors']) for case in cases), cases
        if not dist.get_rank():
            print('PASS', iteration, flush=True)
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
