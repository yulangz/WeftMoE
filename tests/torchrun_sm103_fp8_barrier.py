"""Single-node FP8 peer visibility with NCCL symmetric memory.

Run on B300 with torchrun --standalone --nproc-per-node=8 tests/torchrun_sm103_fp8_barrier.py.
"""

import os

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm

from weftmoe.blackwell_fp8 import BlockFP8Runtime
from weftmoe.runtime import _apply_training_symm_backend


def check_peers(group):
    rank, world = group.rank(), group.size()
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        runtime = BlockFP8Runtime(group, 256, 8, 2048, 512, 128, stream, True, 1, False)
        try:
            peers = [runtime.handle.get_buffer(i, (256,), torch.uint8) for i in range(world)]
            expected = torch.arange(world, device=stream.device, dtype=torch.uint8)[:, None]
            checks = []
            for step in range(3 * world):
                # Rotate the late writer to exercise both sides of the stream dependency.
                if step % world == rank:
                    torch.cuda._sleep(2_000_000)
                runtime.buffer[:256].fill_(step * world + rank)
                runtime.buffer[runtime.directory : runtime.directory + runtime.control_bytes].zero_()
                runtime.barrier()
                checks.append((torch.stack(peers) == expected + step * world).all())
                runtime.barrier()  # All readers must finish before the next overwrite.
            assert torch.stack(checks).all().item(), f"stale FP8 peer data on rank {rank}"
        finally:
            stream.synchronize()
            runtime.retire_peer_mappings()


if __name__ == "__main__":
    torch.cuda.set_device(0 if torch.cuda.device_count() == 1 else int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    world = dist.get_world_size()
    assert world in (2, 4, 8) and world == int(os.environ["LOCAL_WORLD_SIZE"])
    ep = dist.new_group(list(range(world)), backend="nccl")
    try:
        _apply_training_symm_backend("NCCL", ep, world)
        assert symm.get_backend("cuda") == "NCCL"
        check_peers(ep)
        dist.barrier(group=ep)
        if ep.rank() == 0:
            print(f"FP8 NCCL symmetric memory peer checks passed on {world} ranks")
    finally:
        dist.destroy_process_group(ep)
        dist.destroy_process_group()
