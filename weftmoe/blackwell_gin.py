"""Device-initiated inter-node slices across NCCL's rail team."""

import ctypes
import hashlib
import weakref
from functools import cache
from pathlib import Path
from typing import NamedTuple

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
    root = source_root() / "src/cuda/blackwell"
    for header in (*sorted(root.glob("gin_*.cuh")), root / "fused/comm/gin.cuh"):
        digest.update(header.read_bytes())
    for header in sorted(include.rglob("*.h")):
        digest.update(header.read_bytes())
    info = lib.stat()
    digest.update(f"{info.st_size}:{info.st_mtime_ns}".encode())
    return load_extension(
        name=f"weftmoe_gin_{major}{minor}_{digest.hexdigest()[:24]}",
        sources=[str(root / "gin.cu")],
        extra_include_paths=[str(include)],
        extra_cuda_cflags=["-std=c++17", f"-gencode=arch=compute_{major}{minor},code=sm_{major}{minor}"],
        extra_ldflags=[str(lib), f"-L{cuda}/lib64/stubs", "-lcuda"],
        verbose=False,
    )


def match_pipeline_rows(buffer, cap, x, ab, gates, origins, ends):
    """Restore direct GIN's window order before column-oriented quantization."""
    rows, experts, h = len(origins), len(ends), buffer.hidden
    saved = x, ab, gates, origins, ends
    if (not x.is_cuda or any(t.device != x.device or not t.is_contiguous() or t.data_ptr() % 16 for t in saved)
            or x.dtype != torch.uint8 or x.shape != (rows, h // 16 * 9)
            or ab.dtype != torch.bfloat16 or ab.ndim != 2 or ab.size(0) != rows or ab.size(1) % 256
            or gates.dtype != torch.float32 or gates.shape != (rows,)
            or origins.dtype != torch.int32 or origins.ndim != 1 or ends.dtype != torch.int32 or ends.ndim != 1):
        raise ValueError("Invalid NVFP4 training panels")
    # Splitting a padded expert into two padded halves adds at most one
    # 128-row tile, including empty experts. Only ends determine active rows.
    capacity = rows + 128 * experts
    result = tuple(t.new_empty((capacity, *t.shape[1:])) for t in saved[:-1]) + (torch.empty_like(ends),)
    # Local positions, 16 counts per warp and per expert, two window starts
    # per expert, then a source row for each output row.
    words = rows + 16 * (rows // 32 + experts) + 2 * experts + capacity
    scratch = origins.new_empty(words)
    with torch.cuda.device(x.device):
        extension().pipeline_rows(tuple(t.data_ptr() for t in saved), tuple(t.data_ptr() for t in result),
                                  scratch.data_ptr(), words, rows, experts, cap, buffer.num_max_tokens_per_rank,
                                  buffer.num_topk, h, ab.size(1) // 2, torch.cuda.current_stream().cuda_stream)
    return result


def dy_exact_stride(capacity, hidden):
    """Maximum DYX1 packet, including every possible raw block and descriptor."""
    blocks = capacity * (hidden // 128)
    if hidden % 128 or min(capacity, hidden) <= 0 or blocks > 0x7fffffff:
        raise ValueError("Invalid shape for exact BF16 dY transport")
    return (16 + blocks * 260 + 127) // 128 * 128


class BackwardWindow(NamedTuple):
    """One 64-bit word per field, in fused/layout/backward_rail.h order."""

    connection: int
    buffer: int
    stage: int
    mail: int
    gates: int
    keys: int
    prefix: int
    incoming: int
    send: int
    recv: int
    stride: int
    cap: int
    rows: int
    node: int
    nodes: int
    experts: int
    saved_x: int
    saved_ab: int
    saved_gates: int
    saved_origins: int
    ends: int
    saved_rows: int
    dest: int
    end: int
    base: int
    perm: int
    desc: int
    live: int
    live_stride: int
    ordered: int


class RailWindow:
    def __init__(self, group, size, nodes, stripes=16, *, drain=0):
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
        config = status, size, nodes, stripes, drain
        dist.all_gather_object(statuses, config, group=group)
        if status not in (2, 3) or any(peer != config for peer in statuses):
            raise RuntimeError(
                f"EP ranks require matching NCCL rail GIN support and window settings. Set cuMem, HCA selection "
                f"and NIC merging before creating the communicator. Ranks reported {statuses}"
            )
        self.backend = "GDAKI" if status == 3 else "IB_PROXY"
        self.handle = module.RailWindow(comm, size, nodes, stripes, drain)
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

    def init_window(self, group, capacity, row_bytes, return_bytes, *, dy_row_bytes=0, ordered=False, nvfp4=False):
        self.packet_stride = (16 + capacity * row_bytes + 127) // 128 * 128
        # The rail buffer also stages backward packets, whose row size depends on precision.
        self.relay = ordered and self.nodes == 4
        self.dy_exact_stride = dy_exact_stride(capacity, dy_row_bytes // 2) if self.relay and nvfp4 else 0
        self.dy_active = bool(self.dy_exact_stride and capacity >= 32768)
        self.send_offset = self.nodes * max(self.packet_stride, capacity * dy_row_bytes, self.dy_exact_stride)
        self.recv_offset = self.send_offset + self.nodes * return_bytes
        size = self.recv_offset + self.nodes * return_bytes
        # Drain after every peer in the fused kernel (bit 1). For smaller
        # packets also drain in the standalone dispatch/return kernel (bit 0).
        drain = (2 if capacity >= 32768 else 3) if self.relay else 0
        self.rail = RailWindow(group, size, self.nodes, 8 if ordered else 16, drain=drain)
        self.sizes = torch.empty(self.nodes, dtype=torch.int64, device=self.stream.device)

    def backward_window(self, *, stage, mail, gates, keys, prefix, incoming, stride, cap, rows, experts,
                        saved=(), ordered=None, live=None, live_stride=0, layout=None):
        pointers = [0] * 5
        if layout is not None:
            _, dest, desc, perm, end, base, _, _ = layout
            pointers = [t.data_ptr() for t in (dest, end, base, perm, desc)]
        # Keep the launch descriptor on the host. The forward tape owns its device operands.
        return BackwardWindow(
            self.rail.handle.connection, self.rail.data.data_ptr(), stage.data_ptr(), mail.data_ptr(), gates.data_ptr(),
            keys.data_ptr(), prefix.data_ptr() if prefix is not None else 0, incoming.data_ptr(),
            self.send_offset, self.recv_offset, stride, cap, rows, self.node, self.nodes, experts,
            *([v.data_ptr() for v in saved] + [len(saved[0])] if saved else [0] * 6),
            *pointers, live.data_ptr() if live is not None else 0, live_stride,
            ordered.data_ptr() if ordered is not None else 0,
        )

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
