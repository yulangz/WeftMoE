"""Device-initiated inter-node slices across NCCL's rail team."""

import ctypes
import hashlib
import weakref
from functools import cache
from pathlib import Path

import torch
import torch.distributed as dist


@cache
def nccl_library():
    # Resolve the SONAME binding. PyTorch can additionally dlopen its wheel's
    # absolute filename even when a matching NCCL was preloaded by the caller.
    class DlInfo(ctypes.Structure):
        _fields_ = [
            ("path", ctypes.c_char_p),
            ("base", ctypes.c_void_p),
            ("symbol", ctypes.c_char_p),
            ("address", ctypes.c_void_p),
        ]

    info = DlInfo()
    symbol = ctypes.CDLL("libnccl.so.2").ncclGetVersion
    if not ctypes.CDLL(None).dladdr(ctypes.cast(symbol, ctypes.c_void_p), ctypes.byref(info)):
        raise RuntimeError("Cannot resolve the loaded NCCL SONAME")
    lib = Path(info.path.decode()).resolve()
    include = lib.parent.parent / "include"
    if not (include / "nccl_device.h").exists():
        raise RuntimeError(f"Missing NCCL device headers in {include}")
    return lib, include


@cache
def extension():
    from ._blackwell_cache import load_extension
    from .blackwell_cutlass import _toolchain
    from .jit import source_root

    lib, include = nccl_library()
    major, minor = torch.cuda.get_device_capability()
    _, cuda, _, version = _toolchain()
    digest = hashlib.sha256(version.encode())
    for header in sorted(include.rglob("*.h")):
        digest.update(header.read_bytes())
    info = lib.stat()
    digest.update(f"{info.st_size}:{info.st_mtime_ns}".encode())
    return load_extension(
        name=f"weftmoe_gin_{major}{minor}_{digest.hexdigest()[:24]}",
        sources=[str(source_root() / "src/cuda/blackwell/gin.cu")],
        extra_include_paths=[str(include)],
        extra_cuda_cflags=["-std=c++17", f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"],
        extra_ldflags=[str(lib), f"-L{cuda}/lib64/stubs", "-lcuda"],
        verbose=False,
    )


class RailWindow:
    def __init__(self, group, size, nodes, stripes=16):
        device = torch.cuda.current_device()
        backend = group._get_backend(torch.device("cuda", device))
        self.group = group
        self.nodes = nodes
        self.compact = False
        try:
            module = extension()
            comm = backend._comm_ptr()
            status = module.rail_backend(comm, nodes)
        except (ImportError, OSError, RuntimeError) as exc:
            status = str(exc)
        statuses = [None] * group.size()
        dist.all_gather_object(statuses, status, group=group)
        if status not in (2, 3) or any(peer != status for peer in statuses):
            raise RuntimeError(
                f"EP ranks require matching NCCL rail GIN support. Set cuMem, HCA selection "
                f"and NIC merging before creating the communicator. Ranks reported {statuses}"
            )
        self.backend = "GDAKI" if status == 3 else "IB_PROXY"
        self.handle = module.RailWindow(comm, size, nodes, stripes)
        # The handle owns the NCCL VMM allocation until collective close.
        self.__cuda_array_interface__ = dict(
            shape=(size,), strides=None, typestr="|u1", data=(self.handle.address, False), version=3
        )
        self.data = torch.as_tensor(self, device=torch.device("cuda", device))

    def exchange(self, source, destination, stride, sizes, *, broadcast):
        if (
            sizes.dtype != torch.int64
            or sizes.shape != (self.nodes,)
            or not sizes.is_contiguous()
            or sizes.device != self.data.device
        ):
            raise ValueError("GIN requires one contiguous device int64 byte count per node")
        self.handle.exchange(
            source,
            destination,
            stride,
            sizes.data_ptr(),
            broadcast,
            torch.cuda.current_stream().cuda_stream,
            self.compact,
        )

    def close(self):
        self.data = None
        self.handle.close()


_local_groups = weakref.WeakKeyDictionary()


def _local_team(group, lanes, node):
    # A single local team belongs to the parent EP group and can serve many
    # workspaces. Recreating hashed c10d subgroups after destroy can read the
    # previous NCCL bootstrap ID from a long-lived store.
    if group not in _local_groups:
        ranks = dist.get_process_group_ranks(group)
        _local_groups[group] = dist.new_group(
            ranks[node * lanes : (node + 1) * lanes], backend="nccl", use_local_synchronization=True
        )
    return _local_groups[group]


def rail_compute_sms(device):
    # The pipelined forward leaves space for dispatch on the other window.
    return (torch.cuda.get_device_properties(device).multi_processor_count - 4) // 4 * 4


class NodeTransport:
    """Node-local EP team and the GIN dispatch/return window shared by all precisions."""

    def init_team(self, group, nodes):
        lanes = group.size() // nodes
        self.nodes, self.node = nodes, group.rank() // lanes
        self.local_group = _local_team(group, lanes, self.node)

    def init_window(self, group, capacity, row_bytes, return_bytes, *, dy_row_bytes=0):
        self.packet_stride = (16 + capacity * row_bytes + 127) // 128 * 128
        # The rail buffer also stages backward packets, whose row size depends on precision.
        self.send_offset = self.nodes * max(self.packet_stride, capacity * dy_row_bytes)
        self.recv_offset = self.send_offset + self.nodes * return_bytes
        self.rail = RailWindow(group, self.recv_offset + self.nodes * return_bytes, self.nodes)
        self.sizes = torch.empty(self.nodes, dtype=torch.int64, device=self.stream.device)

    def backward_window(self, *, stage, mail, gates, keys, prefix, incoming, stride, cap, rows, experts, saved=()):
        # Keep the launch descriptor on the host. The forward tape owns its device operands.
        return [
            self.rail.handle.connection, self.rail.data.data_ptr(), stage.data_ptr(), mail.data_ptr(), gates.data_ptr(),
            keys.data_ptr(), prefix.data_ptr(), incoming.data_ptr(), self.send_offset, self.recv_offset,
            stride, cap, rows, self.node, self.nodes, experts,
            *([v.data_ptr() for v in saved] + [len(saved[0])] if saved else [0] * 6),
        ]

    def dispatch_packet(self):
        self.rail.exchange(0, 0, self.packet_stride, self.sizes, broadcast=True)

    def return_packet(self, stride, sizes):
        self.rail.exchange(self.send_offset, self.recv_offset, stride, sizes, broadcast=False)

    def usage(self):
        return dict(**super().usage(), gin_bytes=self.rail.data.nbytes, gin_backend=self.rail.backend)

    def retire_peer_mappings(self):
        self.stream.synchronize()
        self.rail.close()
        super().retire_peer_mappings()
        self.local_group = None
