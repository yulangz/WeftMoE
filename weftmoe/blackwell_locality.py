"""SM103 weight placement, SM topology probing and domain scheduling on CUDA 13.4."""

import ctypes
import hashlib
import os
import re
import subprocess
import tempfile
import warnings
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
import triton
import triton.language as tl


def requested():
    value = os.environ.get("WEFTMOE_SM103_DIE_AFFINITY", "1")
    if value not in ("0", "1"):
        raise ValueError("WEFTMOE_SM103_DIE_AFFINITY must be 0 or 1")
    return value == "1"


def _driver_description(driver):
    # Resolve the symbol in this process. The CUDA toolkit and the host's
    # nvidia-smi can both differ from the user-mode driver loaded by PyTorch.
    class DlInfo(ctypes.Structure):
        _fields_ = [("path", ctypes.c_char_p), ("base", ctypes.c_void_p),
                    ("symbol", ctypes.c_char_p), ("address", ctypes.c_void_p)]

    path = "libcuda.so.1"
    if not hasattr(driver, "cuDriverGetVersion"):
        return f"{path} (missing cuDriverGetVersion)"
    info = DlInfo()
    try:
        symbol = ctypes.cast(driver.cuDriverGetVersion, ctypes.c_void_p)
        if ctypes.CDLL(None).dladdr(symbol, ctypes.byref(info)) and info.path:
            path = os.path.realpath(os.fsdecode(info.path))
    except (AttributeError, OSError, ctypes.ArgumentError):
        pass
    version = ctypes.c_int()
    rc = driver.cuDriverGetVersion(ctypes.byref(version))
    if rc:
        return f"{path} (cuDriverGetVersion failed with CUDA error {rc})"
    return f"{path} (CUDA Driver API {version.value // 1000}.{version.value % 1000 // 10})"


def _check_driver(driver, device):
    # Stable CUdevice_attribute values from cuda.h. Query the actual feature
    # before JIT, even when installed headers or Python bindings predate it.
    for attr, name, expected in (
        (149, "CU_DEVICE_ATTRIBUTE_LOCALITY_DOMAIN_COUNT", 2),
        (115, "CU_DEVICE_ATTRIBUTE_MEMORY_POOLS_SUPPORTED", 1),
    ):
        value = ctypes.c_int()
        rc = driver.cuDeviceGetAttribute(ctypes.byref(value), attr, device)
        if rc:
            error = ctypes.c_char_p()
            driver.cuGetErrorName(rc, ctypes.byref(error))
            status = error.value.decode() if error.value else "CUDA error"
            raise RuntimeError(
                f"cuDeviceGetAttribute({name}) returned {status} ({rc}). "
                "Check LD_LIBRARY_PATH and load a libcuda.so.1 with CUDA 13.4 locality-domain support"
            )
        if value.value != expected:
            raise RuntimeError(f"{name}={value.value}, required {expected}")


@cache
def _probe_failure(device):
    # A cached SM map can survive a change of user-mode driver. Verify the
    # actual PyTorch allocator and both locality ordinals even on a cache hit.
    stage = "CUDA device check"
    driver = None
    try:
        if device is None or torch.cuda.get_device_capability(device) != (10, 3):
            raise RuntimeError("requires an SM103 CUDA device")
        for api in ("CUDAPluggableAllocator", "MemPool", "use_mem_pool"):
            if not callable(getattr(torch.cuda, api, None)):
                raise RuntimeError(f"requires torch.cuda.{api}")
        stage = "CUDA driver locality check"
        driver = ctypes.CDLL("libcuda.so.1")
        _check_driver(driver, device)
        stage = "CUDA locality extension"
        native = _native()
        for domain in range(2):
            stage = f"locality pool allocation on die {domain} (cuMemPoolCreate / cuMemAllocFromPoolAsync)"
            sample = empty((1,), torch.uint8, device, domain)
            stage = "cuPointerGetAttribute(CU_POINTER_ATTRIBUTE_LOCALITY_DOMAIN_ORDINAL)"
            actual = native.ordinal(sample.data_ptr())
            if actual != domain:
                raise RuntimeError(f"allocation on die {domain} reported locality domain {actual}")
        stage = "SM topology probe"
        mapping(device)
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, ImportError, OSError, AttributeError, TypeError, subprocess.SubprocessError) as exc:
        reason = f"{stage} failed on device {device}: {exc}"
        if driver is not None and stage != "SM topology probe":
            reason += f". Loaded {_driver_description(driver)}"
        warnings.warn(f"WeftMoE SM103 die affinity disabled: {reason}", RuntimeWarning, stacklevel=3)
        return reason
    return None


_peer_disabled = {}


def disable_for_peer(device, ranks, reason):
    # Weight preparation and workspace construction can happen outside the
    # runtime. Keep subsequent calls on this device on the same layout.
    cause = f"EP ranks {ranks} could not enable it. First failure on rank {ranks[0]}: {reason}"
    _peer_disabled[device] = cause
    warnings.warn(f"WeftMoE SM103 die affinity disabled on device {device}: {cause}",
                  RuntimeWarning, stacklevel=2)


def status(device=None):
    """Return effective affinity and the reason for an automatic fallback, if any."""
    if not requested():
        return False, None
    if isinstance(device, torch.device):
        device = device.index
    if device is None and torch.cuda.is_available():
        device = torch.cuda.current_device()
    # The default applies only to SM103. An explicit request on other GPUs
    # still goes through the check so the caller sees why it was declined.
    if "WEFTMOE_SM103_DIE_AFFINITY" not in os.environ and (
        device is None or torch.cuda.get_device_capability(device) != (10, 3)
    ):
        return False, None
    if device in _peer_disabled:
        return False, _peer_disabled[device]
    reason = _probe_failure(device)
    return reason is None, reason


def enabled(device=None):
    return status(device)[0]


@cache
def _native():
    from ._blackwell_cache import load_extension
    from .blackwell_cutlass import _toolchain

    src, cuda, _, digest = _toolchain()
    header = cuda / "include/cuda.h"
    version = re.search(
        r"^#define CUDA_VERSION\s+(\d+)", header.read_text(), re.MULTILINE
    )
    if version is None or int(version[1]) < 13040:
        raise RuntimeError(
            "SM103 die affinity requires CUDA 13.4+ headers in CUDA_HOME. "
            f"Found CUDA_VERSION={version[1] if version else 'unknown'} in {header}"
        )
    return load_extension(
        name=f"weft_locality_{digest}",
        sources=[str(src / "locality.cu")],
        extra_ldflags=[f"-L{cuda}/lib64/stubs", "-lcuda"],
        extra_cuda_cflags=[
            "-include",
            str(header),
            "-gencode=arch=compute_103,code=sm_103",
        ],
    )


@cache
def _allocator(domain):
    return torch.cuda.CUDAPluggableAllocator(
        _native().__file__, f"weft_alloc{domain}", "weft_free"
    )


@cache
def _pools(device):
    return {}


def release_pools(device):
    # Dropping the MemPool owners lets PyTorch release inactive segments.
    # Keep the pluggable allocators alive for any outstanding tensor or graph.
    with torch.cuda.device(device):
        _pools(torch.cuda.current_device()).clear()


def empty(shape, dtype, device, domain):
    with torch.cuda.device(device):
        pools = _pools(torch.cuda.current_device())
        if domain not in pools:
            pools[domain] = torch.cuda.MemPool(_allocator(domain).allocator())
        with torch.cuda.use_mem_pool(pools[domain], device):
            return torch.empty(shape, dtype=dtype, device=device)


def _probe(device, count):
    chain = torch.zeros(1024, device=device, dtype=torch.int32)
    chain[::32] = ((torch.arange(32, device=device) + 7) % 32) * 32
    src = [empty((count, 8, 1024), torch.int32, device, d) for d in range(2)]
    for d, block in enumerate(src):
        if _native().ordinal(block.data_ptr()) != d:
            raise RuntimeError("Unexpected CUDA memory locality domain")
        block.copy_(chain)
    samples = torch.empty((2, count, 8), device=device, dtype=torch.int32)
    flush = torch.empty(256 << 20, device=device, dtype=torch.uint8)
    for _ in range(5):
        samples.zero_()
        flush.zero_()
        for d, block in enumerate(src):
            _native().probe(
                block.data_ptr(),
                samples[d].data_ptr(),
                count,
                torch.cuda.current_stream(device).cuda_stream,
            )
        near, far = samples.median(2).values.cpu()
        raw = (far < near).byte()
        valid = (torch.minimum(near, far) > 0) & (
            4 * torch.maximum(near, far) >= 5 * torch.minimum(near, far)
        )
        if (
            valid.all()
            and torch.equal(raw[::2], raw[1::2])
            and raw.unique().numel() == 2
        ):
            return bytes(raw.tolist())
    raise RuntimeError("Cannot identify two stable SM locality domains")


def _cache_file(directory, uuid, count):
    # Hostnames alone can be reused. A reboot invalidates the map in case the
    # driver's enumeration of SMs changes; CUDA_VISIBLE_DEVICES may reorder GPUs.
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    host = os.uname().nodename
    key = hashlib.sha256(f"v1/{host}/{boot}/{uuid}/{count}".encode()).hexdigest()
    return Path(directory).expanduser() / f"{key}.smid"


@cache
def _mapping(uuid, device, directory):
    count = torch.cuda.get_device_properties(device).multi_processor_count
    path = _cache_file(directory, uuid, count) if directory else None
    raw = None
    if path is not None:
        try:
            candidate = path.read_bytes()
        except FileNotFoundError:
            pass
        else:
            if (
                len(candidate) == count
                and set(candidate) == {0, 1}
                and candidate[::2] == candidate[1::2]
            ):
                raw = candidate
    if raw is None:
        with torch.cuda.device(device):
            raw = _probe(device, count)
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                tmp.write(raw)
            os.replace(tmp.name, path)
    # Balance whole TPCs. Keep as many assignments physical as possible.
    tpc = torch.tensor(list(raw[::2]), dtype=torch.uint8)
    larger = int(tpc.sum() > len(tpc) // 2)
    idx = torch.where(tpc == larger)[0]
    tpc[idx[(len(tpc) + 1) // 2 :]] = 1 - larger
    return tpc.repeat_interleave(2).to(device)


def mapping(device):
    uuid = str(torch.cuda.get_device_properties(device).uuid)
    return _mapping(uuid, device, os.environ.get("WEFTMOE_SM103_TOPOLOGY_CACHE"))


@triton.jit
def weight_row_ptr(lo, hi, e, rows, width: tl.constexpr, height: tl.constexpr, gate: tl.constexpr):
    if hi is None:
        return lo + (e.to(tl.int64) * height + rows) * width
    else:
        span: tl.constexpr = height // (4 if gate else 2)
        side = (rows // span) % 2
        local_row = rows // (2 * span) * span + rows % span
        return tl.where(side == 0, lo, hi) + (e.to(tl.int64) * (height // 2) + local_row) * width


@triton.jit
def _write_rows(X, Low, High, N: tl.constexpr, K: tl.constexpr, GATE: tl.constexpr, B: tl.constexpr):
    expert = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0)
    cols = tl.program_id(2) * B + tl.arange(0, B)
    values = tl.load(X + (expert * N + row) * K + cols, cols < K, 0)
    target = weight_row_ptr(Low, High, expert, row, K, N, GATE)
    tl.store(target + cols, values, cols < K)


@dataclass(frozen=True)
class LocalRows:
    """Two row-major allocations, one per die. FC1 splits gate and up identically."""

    halves: tuple
    shape: tuple

    @classmethod
    def allocate(cls, shape, dtype, device):
        e, n, k = shape
        return cls(tuple(empty((e, n // 2, k), dtype, device, d) for d in range(2)), tuple(shape))

    def write(self, src, gate, expert=None):
        n, k = self.shape[1:]
        dst = self.halves if expert is None else tuple(w[expert] for w in self.halves)
        count = self.shape[0] if expert is None else 1
        block = min(2048, triton.next_power_of_2(k))
        with torch.cuda.device(self.device):
            _write_rows[(n, count, triton.cdiv(k, block))](src, *dst, n, k, gate, block)

    @property
    def device(self):
        return self.halves[0].device

    @property
    def dtype(self):
        return self.halves[0].dtype

    @property
    def is_cuda(self):
        return self.halves[0].is_cuda

    def is_contiguous(self):
        return all(t.is_contiguous() for t in self.halves)

    def record_stream(self, stream):
        for t in self.halves:
            t.record_stream(stream)


def place_rows(weights, scratch=None):
    result = []
    for index, weight in enumerate(weights):
        if isinstance(weight, LocalRows):
            result.append(weight)
            continue
        local = scratch[index] if scratch is not None else None
        if local is None:
            local = LocalRows.allocate(weight.shape, weight.dtype, weight.device.index)
            if scratch is not None:
                scratch[index] = local
        local.write(weight, gate=index == 0)
        result.append(local)
    return tuple(result)
