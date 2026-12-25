"""WeftMoE's CUTLASS/CuTe routed forward, specialization cache and NVLink workspace."""

import hashlib
import json
import math
import os
import subprocess
from contextlib import contextmanager
from contextvars import ContextVar
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch

from ._blackwell_cache import artifact, binary_root, load_extension, read_profile, report
from .jit import source_root
from .tuning import cache_root


def cutlass_include():
    path = Path(os.environ.get("CUTLASS_INCLUDE_DIR", source_root() / "third_party/cutlass/include"))
    if not (path / "cute/tensor.hpp").is_file():
        raise RuntimeError(
            "Initialize third_party/cutlass or set CUTLASS_INCLUDE_DIR to its include directory"
        )
    return path.resolve()


@cache
def _toolchain():
    from torch.utils.cpp_extension import CUDA_HOME

    cuda_home = CUDA_HOME or os.environ.get("CUDA_HOME")
    if not cuda_home:
        raise RuntimeError("CUDA_HOME must point to a CUDA toolkit with nvcc")
    cuda = Path(cuda_home)
    src = source_root() / "src/cuda/blackwell"
    include = cutlass_include()
    version = subprocess.check_output([cuda / "bin/nvcc", "--version"])
    digest = hashlib.sha256(version)
    for root in (src, include):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                digest.update(os.fsencode(path.relative_to(root)))
                digest.update(path.read_bytes())
    return src, cuda, include, digest.hexdigest()[:24]


@cache
def native():
    src, cuda, include, version = _toolchain()
    return load_extension(
        name=f"weft_cutlass_host_{version}",
        sources=[str(src / "fused_host.cpp")],
        extra_include_paths=[str(include), str(src), str(cuda / "include"), str(cuda / "include/cccl")],
        extra_ldflags=[f"-L{cuda}/lib64/stubs", "-lcuda"],
        extra_cflags=["-O2", "-std=c++20"],
    )


@cache
def quantize_extension(major, minor):
    src, _, include, version = _toolchain()
    arch = f"{major}{minor}a"
    return load_extension(
        name=f"weftmoe_nvfp4_quantize_sm{arch}_{version}",
        sources=[str(src / "nvfp4_quantize.cu")],
        extra_include_paths=[str(include), str(src)],
        extra_cuda_cflags=[
            "--expt-relaxed-constexpr",
            "-std=c++17",
            "-O3",
            f"-gencode=arch=compute_{arch},code=sm_{arch}",
        ],
    )


FORWARD_TILES = (16, 32, 64, 128, 192, 240)


def check_routed_width(hidden, intermediate):
    # Limit the new BF16/NVFP4 shapes to the range covered by the kernels.
    if intermediate > 16384:
        raise ValueError("Blackwell BF16/NVFP4 supports intermediate <= 16384")
    # The training mailbox offset in backward.cuh is a signed int expression.
    if intermediate > 4096 and 2 * intermediate * hidden >= 1 << 31:
        raise ValueError("Wide Blackwell experts require 2 * intermediate * hidden to fit int32")


class DecodePlan:
    """One collective protocol decision across all possible local M choices."""

    def __init__(self, ranks, topk, owned, blocks, requested, automatic):
        # Invert worst_case_blocks. Until every expert has a slot, one
        # additional route may require a whole new block.
        def capacity(m, count):
            routes = count if count < owned else (count - owned + 1) * m + owned - 1
            return routes // (ranks * topk)

        fit = min(capacity(m, count) for m, count in blocks.items())
        self.limit = min(requested, fit)
        self._bound = ContextVar("weftmoe_decode_bound", default=requested if automatic else 0)

    @contextmanager
    def batch(self, max_local_rows):
        token = self._bound.set(max_local_rows)
        try:
            yield
        finally:
            self._bound.reset(token)

    def capacity(self, rows=0):
        bound = self._bound.get()
        if not 0 < bound <= self.limit:
            return 0
        if rows > bound:
            raise ValueError("MoE rows exceed the collective decode bound")
        # Keep the JIT key stable across buckets using the same dispatch.
        return self.limit


def combine_groups(tokens, hidden):
    """Striped inference reduction. Zero selects the native long-batch path."""
    if not 0 < tokens <= 128 or hidden % 256:
        return 0
    return min(16 if tokens <= 64 else 8, hidden // 256)


def tile_m(ranks, experts, rows, topk):
    expected = rows * ranks * topk / experts
    if expected <= 24:
        return 16 if expected <= 10 else 32
    covered = expected + math.sqrt(expected)
    blocks = math.ceil(covered / 240)
    if blocks == 1 and covered > 192 and experts // ranks < 14:
        blocks = 2
    return next(m for m in FORWARD_TILES[2:] if blocks * m >= covered)


def forward_profile_path():
    path = os.environ.get("WEFTMOE_SM103_FORWARD_PROFILE")
    return Path(path).expanduser() if path else cache_root() / "sm103-forward.json"


def sm103_key(sms, ranks, experts, hidden, intermediate, topk, precision):
    return f"sm103-{sms}-ep{ranks}-e{experts}-h{hidden}-i{intermediate}-k{topk}-{precision}"


@cache
def _kernel(device, fp4, cap, h, i, experts, topk, ranks, ring, sf_ring, sms, m, save, exact, forward_wave_blocks=0,
            die_affinity=False, decode_capacity=0, groups=0, bounded=False, active_ring=0, shared_mode=0):
    k = (256 if i % 256 == 0 else 128) if fp4 else 64
    store = 8 if m == 16 else 16 if m <= 64 else 32 if m <= 192 else 24 if fp4 else 40
    store2 = 8 if fp4 and m == 240 else store
    sf = 128 * math.ceil(m / 128)
    pull = h // 2 if fp4 else 2 * h
    while pull > (8192 if fp4 else 4096):
        pull //= 2

    def align_smem(n):
        return (n + 1023) // 1024 * 1024

    # Match the persistent kernel's SharedStorage. Four dispatch warps and two epilogue
    # warpgroups share staging space across FC1 and FC2. Barriers and task slots are fixed.
    dispatch = align_smem(experts * 4) + align_smem(pull * 4)
    epilogue = align_smem(max(2 * store * 64 * 2 * (1 if fp4 else 2), 2 * store2 * 128 * 2))
    fixed = dispatch + epilogue + (store * 8 * 4 if fp4 else 0) + 28 * 8 + 2 * native().task_bytes + 4
    # One pipeline stage holds half the A tile, one B tile, and the full/empty barriers.
    stage = align_smem(m // 2 * k // 2 if fp4 else m * k) + (128 * k // 2 if fp4 else 256 * k) + 16
    if fp4:
        stage += (sf + 128) * (k // 16)
    stages = (232448 - fixed) // stage
    if stages < 2:
        raise ValueError("Insufficient shared memory for the requested MoE shape")
    smem = fixed + stages * stage
    name = "routed_nvfp4" if fp4 else "routed_bf16"
    args = [cap, h, i, experts, topk, m, 128, k, store]
    if fp4:
        args.extend([store2, sf, 128])
    args.extend(
        [
            ring,
            *([sf_ring] if fp4 else []),
            stages,
            pull,
            128,
            128,
            256,
            sms,
            ranks,
            "__builtin_inff()",
            "false" if fp4 else "true",
        ]
    )
    args.append(int(save))
    if fp4:
        args.append(int(exact))
    args.extend([decode_capacity, 0, 0, forward_wave_blocks, int(die_affinity), groups, int(bounded), active_ring or ring])
    if shared_mode:
        if shared_mode == 4 and (fp4 or i not in (512, 1024)):
            raise ValueError("Mode 4 requires BF16 routed weights and I=512 or 1024")
        if (fp4 and k != 256) or decode_capacity or groups or shared_mode not in (1, 2, 3, 4, 5, 6):
            raise ValueError("Shared expert requires BF16 or K256 NVFP4 training")
        args.append(shared_mode)
    code = (
        f'#include "fused/impls/{name}.cuh"\n'
        f"void instantiate() {{ [[maybe_unused]] auto kernel = &weftmoe::sm100::{name}<{','.join(map(str, args))}>; }}\n"
    )
    return _compile(code, device, smem, sms), k, store


# The offline prewarmer requests the identical specialization without loading
# a driver module, touching a device, or constructing a process group.
OFFLINE_SM103 = object()


def _compile(code, device, smem, sms, *, gin=False):
    src, cuda, include, version = _toolchain()
    arch = "103a" if device is OFFLINE_SM103 else "".join(map(str, torch.cuda.get_device_capability(device))) + "a"
    gin_flags = []
    if gin:
        from .blackwell_gin import nccl_library
        _, headers = nccl_library()
        digest = hashlib.sha256()
        for header in sorted(headers.rglob("*.h")):
            digest.update(header.read_bytes())
        code = "#define WEFT_USE_GIN 1\n// " + digest.hexdigest() + "\n" + code
        gin_flags = ["-I", str(headers)]
    flags = [f"-arch=sm_{arch}", "-std=c++20", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-O3"]
    overrides = [os.getenv(k, "") for k in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")]
    key = hashlib.sha256(json.dumps([flags, overrides, code]).encode()).hexdigest()
    target = binary_root() / version / arch / (key + ".cubin")

    def build(tmp):
        # Older caches used the same source, NVCC, CUTLASS and architecture
        # fingerprints but no checksum. Let the driver validate the image first.
        legacy = cache_root() / "blackwell" / version / arch / (hashlib.sha256(code.encode()).hexdigest() + ".cubin")
        if device is not OFFLINE_SM103 and not any(overrides) and legacy.is_file() and legacy.stat().st_size:
            try:
                native().Kernel(str(legacy), smem, sms, device)
            except RuntimeError:
                report("legacy image rejected %s", legacy)
            else:
                report("reusing legacy cubin %s", legacy)
                return legacy, None
        cu = tmp / "kernel.cu"
        cu.write_text(code)
        binary = cu.with_suffix(".cubin")
        subprocess.run([cuda / "bin/nvcc", "--cubin", *flags, "-I", include, "-I", src,
                        *gin_flags, cu, "-o", binary], check=True)
        return binary, None

    artifact(target, build)
    if device is OFFLINE_SM103:
        return target
    return native().Kernel(str(target), smem, sms, device)


@cache
def _backward_kernel(device, fp4, experts, h, i, sms, ranks, affinity, fc2_left, fc1_left, gin=False,
                     grad_bytes=0, *, ordered=False, relay=False, exact=False, sparse=False):
    m, k = (128, 128) if fp4 else (256, 64)
    if fp4:
        stage_bytes = (m // 2 + 128) * (k // 2) + 16 * k + 16
        fixed = 2048 + m * 128 * 2 + 24 * 1024 + 2 * 16 * 136 * (2 + 2 + 4)
        stages = (232448 - fixed) // stage_bytes
        smem = fixed + stages * stage_bytes
    else:
        # The four dGrad stages share storage with the five-stage BF16
        # weight-gradient tile. backward.cuh checks the complete allocation.
        stages, smem = 4, 232448
    code = (
        '#include "fused/impls/backward.cuh"\n'
        f"void instantiate() {{ [[maybe_unused]] auto fn = &weftmoe::sm100::backward<"
        f"{int(fp4)},{h},{i},{experts},{sms},{m},{k},{stages},{ranks},{int(affinity)},{fc2_left},{fc1_left},{grad_bytes}>; }}\n"
    )
    if ordered:
        assert gin and not relay
        code = "#define WEFT_ORDERED_GRADIENT 4\n" + code
    if relay:
        assert gin
        code = "#define WEFT_GIN_FUSED_RETURN 1\n" + code
    if fp4 and (ordered or relay):
        # Two BF16 panels share the existing nine-stage GEMM allocation.
        assert stages == 9
        smem = 232448
        code = "#define WEFT_GIN_DY_PIPE 1\n" + code
    if exact:
        assert fp4 and relay
        code = "#define WEFT_GIN_DY_EXACT 1\n" + code
    if sparse:
        assert exact
        code = "#define WEFT_GIN_DY_ACTIVE 1\n" + code
    return _compile(code, device, smem, sms, gin=gin), m, k


def fused_backward(rt, w1, w2, x, ab, gates, origins, ends, *, dy, routes=None, windows=(), placement=None, remote_dw=None, main_grads=None, overwrite=False):
    """Dispatch dY, compute expert gradients and combine source slots in one launch."""
    b = rt.buffer
    rows, h = len(x), b.hidden
    i, cap, topk = b.intermediate_hidden, b.num_max_tokens_per_rank, b.num_topk
    device, experts = x.device, len(ends)

    def ptrs(tensors):
        return [t.data_ptr() if t is not None else 0 for t in tensors]

    def pack(cols):
        return tuple(torch.empty((rows, cols // d), device=device, dtype=torch.uint8) for d in (2, 16))

    recv = u = dab = dr = sr = None
    operands = [0] * 8
    high = [0] * 4
    left = (i, h)
    scales = (1.0,) * 6
    if b.fp4:
        scales = rt.scales
        x_t = pack(h)
        dyr, dy_t, u_t, dab_t = pack(h), pack(h), pack(i), pack(2 * i)
        dr, sr = pack(2 * i)
        operands = ptrs((*dyr, *dy_t, *u_t, *dab_t))
        fc2 = (dyr[0], w2.transposed[0], dyr[1], w2.transposed[1])
        fc1 = (dr, w1.transposed[0], sr, w1.transposed[1])
        grad2 = (dy_t[0], u_t[0], dy_t[1], u_t[1])
        grad1 = (dab_t[0], x_t[0], dab_t[1], x_t[1])
        high = ptrs((*w2.transposed_high, *w1.transposed_high))
        # Each low WT allocation stores the same number of output columns per expert.
        left = (w2.transposed[0].shape[0] // experts, w1.transposed[0].shape[0] // experts)
    else:
        recv, u, dab = torch.empty_like(x), x.new_empty((rows, i)), torch.empty_like(ab)
        if b.die_affinity:
            (w2, hi2), (w1, hi1) = w2.halves, w1.halves
            high = ptrs((hi2, None, hi1, None))
        fc2, fc1 = (recv, w2, None, None), (dab, w1, None, None)
        grad2, grad1 = (recv, u, None, None), (dab, x, None, None)
    grad_bytes, targets = 0, [0]
    if main_grads is None:
        if overwrite:
            raise ValueError("overwrite requires main_grads")
        dw1, dw2 = ab.new_empty((experts, 2 * i, h)), ab.new_empty((experts, h, i))
    else:
        from .gradient_add import destinations
        if windows:
            raise ValueError("Direct dW accumulation requires single-node training")
        grad_bytes, targets = destinations(main_grads, experts, h, i, device, overwrite)
        dw1, dw2 = None, None
    partial = gates.new_empty((rows, i // 128))
    counters = torch.empty(5 + (4 if b.fp4 else 2) * (rows // 128), device=device, dtype=torch.int32)
    dx = dy.new_empty(dy.shape)
    dg = gates.new_empty((len(dy), topk))
    base = b.buffer.data_ptr()
    offset = b.buffer.nbytes - cap * topk * h * 2
    io = ptrs(
        (
            rt.peers,
            getattr(rt, "dy_peers", rt.peers),
            dy,
            x,
            recv,
            dx,
            dg,
            origins,
            routes if routes is not None and routes.dtype == torch.int64 else None,
            routes if routes is not None and routes.dtype == torch.int32 else None,
        )
    )
    io += [
        0 if b.fp4 else b.x.data_ptr() - base,
        offset,
        b.topk_weights.data_ptr() - base,
        b.group.rank(),
        cap,
        topk,
        *(dy.stride() if dy is not None else (0, 0)),
        placement.data_ptr() if placement is not None else 0,
        remote_dw.data_ptr() if remote_dw is not None else 0,
    ]
    with torch.cuda.device(device):
        sms = torch.cuda.get_device_properties(device).multi_processor_count if windows else b.sms
        ordered = any(w.ordered for w in windows)
        relay = any(w.desc for w in windows)
        if (ordered or relay) and len(windows) != 1:
            raise ValueError("Pre-combined gradients require a single GIN window")
        exact_stride = getattr(rt, "dy_exact_stride", 0)
        sparse = bool(exact_stride and rt.dy_active)
        if exact_stride:
            from .blackwell_gin import dy_exact_stride

            if not b.fp4 or not relay or ordered:
                raise ValueError("Exact dY requires a four-node NVFP4 relay")
            w = windows[0]
            if (w.nodes != 4 or not 0 <= w.node < 4 or w.buffer == w.stage or w.send < 4 * exact_stride
                    or w.rows != len(dy) or not 0 <= w.rows <= w.cap or 4 * w.cap > cap
                    or exact_stride != dy_exact_stride(w.cap, h) or bool(w.live) != sparse):
                raise ValueError("Inconsistent exact dY window or capacity")
            if sparse and (w.live_stride < 4 * exact_stride or w.live_stride != w.stride - w.cap * h * 2
                           or w.recv - w.send < 4 * w.stride or w.live_stride % 128):
                raise ValueError("Insufficient space for sparse dY in the local dX slice")
        kernel, m, k = _backward_kernel(
            device.index, b.fp4, experts, h, i, sms, b.group.size(), b.die_affinity, *left,
            bool(windows), grad_bytes, ordered=ordered, relay=relay, exact=bool(exact_stride), sparse=sparse,
        )
        kernel.backward(
            b.fp4,
            rows,
            experts,
            h,
            i,
            m,
            k,
            ptrs(fc2),
            ptrs(fc1),
            ptrs((ab, gates, u, dab, partial, dr, sr)),
            ends.data_ptr(),
            counters.data_ptr(),
            torch.cuda.current_stream(device).cuda_stream,
            len(dy),
            io,
            ptrs((*grad2, dw2)),
            ptrs((*grad1, dw1)),
            operands,
            scales,
            high,
            left,
            b.domains.data_ptr() if b.die_affinity else 0,
            windows,
            targets,
        )
        if main_grads is not None:
            torch.autograd.graph.increment_version(main_grads)
    return dx, dg, dw1, dw2


class ForwardSchedule:
    def __init__(self, shape, rings, die_affinity, *, automatic=True):
        self._shape, self._rings = shape, rings
        self.die_affinity = die_affinity
        self.forward_tuning = {}
        self._wave_sources = {}
        self._reported = set()
        self.forward_wave_blocks = None
        self._explicit_profile = bool(os.environ.get("WEFTMOE_SM103_FORWARD_PROFILE"))
        width = os.environ.get("WEFTMOE_SM103_FORWARD_WAVE_BLOCKS")
        if width is not None:
            self.forward_wave_blocks = int(width)
            if self.forward_wave_blocks < 0:
                raise ValueError("WEFTMOE_SM103_FORWARD_WAVE_BLOCKS must be nonnegative")
            return
        if self._explicit_profile:
            profiles = [("explicit", forward_profile_path())]
        elif automatic and not die_affinity:
            profiles = [("bundled", source_root() / "configs/profiles/sm103_forward.json"),
                        ("tuned", forward_profile_path())]
        else:
            return
        for origin, path in profiles:
            entries = read_profile(path)
            for save in (False, True):
                key = self.forward_profile_key(save)
                for rows, wave in entries.get(key, {}).items():
                    if type(wave) is not int or wave < 0:
                        raise ValueError(f"Invalid forward wave width for {key}: {wave}")
                    self.forward_tuning[save, int(rows)] = wave
                    self._wave_sources[save, int(rows)] = origin

    def forward_wave(self, rows, save, *, shared=False, active_ring=None):
        if self.die_affinity:
            wave, origin = 0, "die affinity"
        elif self.forward_wave_blocks is not None:
            wave, origin = self.forward_wave_blocks, "forced"
        elif active_ring is not None and active_ring != self._rings[save]:
            # A collective decode context can change the live ring after setup.
            wave, origin = 0, "changed ring"
        elif shared and not self._explicit_profile:
            # Bundled and offline measurements cover the routed-only schedule.
            wave, origin = 0, "shared expert"
        else:
            wave = self.forward_tuning.get((save, rows), 0)
            origin = self._wave_sources.get((save, rows), "dynamic")
        if (save, origin) not in self._reported:
            self._reported.add((save, origin))
            report("forward %s rows=%s wave=%s (%s)", self.forward_profile_key(save), rows, wave, origin)
        return wave

    def forward_profile_key(self, save):
        return f"{self._shape}-ring{self._rings[save]}-save{int(save)}"


class ExpertWorkspace(ForwardSchedule):
    def __init__(
        self,
        group,
        experts,
        capacity,
        topk,
        hidden,
        intermediate,
        *,
        fp4=False,
        compute_sms=None,
        decode_max_tokens=None,
        single_node=True,
    ):
        import torch.distributed._symmetric_memory as symm

        self.group, self.num_experts, self.num_topk = group, experts, topk
        self.hidden, self.intermediate_hidden = hidden, intermediate
        self.fp4 = fp4
        self.device = torch.cuda.current_device()
        device_sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        self.sms = device_sms if compute_sms is None else compute_sms
        from . import blackwell_locality as locality
        self.die_affinity = locality.enabled()
        # With one CTA per SM and a TPC-balanced map, a larger resident grid
        # must span both queues even if CUDA places the first CTAs on one die.
        largest_domain_sms = 2 * ((device_sms // 2 + 1) // 2)
        if self.die_affinity and self.sms <= largest_domain_sms:
            raise ValueError(
                f"Die affinity requires compute_sms > {largest_domain_sms} to cover both domains. "
                "For smaller grids set WEFTMOE_SM103_DIE_AFFINITY=0 on all ranks before preparing weights."
            )
        layout = self.layout = native().Workspace(
            group.size(), experts, capacity, topk, hidden, intermediate, self.sms, fp4, 0, self.die_affinity,
            -1 if decode_max_tokens is None else decode_max_tokens,
        )
        self.decode_plan = DecodePlan(
            group.size(), topk, experts // group.size(), {m: layout.ring // m for m in FORWARD_TILES},
            capacity if decode_max_tokens is None else decode_max_tokens, decode_max_tokens is None and layout.full,
        )
        self.logical_capacity = capacity
        cap = self.num_max_tokens_per_rank = layout.capacity
        shape = sm103_key(self.sms, group.size(), experts, hidden, intermediate, topk, "nvfp4" if fp4 else "bf16")
        super().__init__(shape, (self.ring_rows(False), self.ring_rows(True)), self.die_affinity,
                         automatic=single_node and torch.cuda.get_device_capability(self.device) == (10, 3))
        allocator = torch if group.size() == 1 else symm
        self.buffer = allocator.empty(layout.bytes, dtype=torch.int8, device=self.device)
        self.handle = (
            SimpleNamespace(buffer_ptrs=[self.buffer.data_ptr()])
            if group.size() == 1
            else symm.rendezvous(self.buffer, group=group)
        )
        self.buffer.zero_()
        # Non-localized weights use a balanced two-domain assignment per pair of SMs.
        self.domains = (locality.mapping(self.device) if self.die_affinity else
                        ((torch.arange(device_sms, device=self.device) // 2) % 2).to(torch.uint8))
        group.barrier().wait()
        torch.cuda.synchronize(self.device)

        def view(idx, dtype, cols):
            offset = layout.offsets[idx]
            size = dtype.itemsize * cap * cols
            return self.buffer[offset : offset + size].view(dtype).view(cap, cols)

        self.x = view(0, torch.uint8, hidden // 2) if fp4 else view(0, torch.bfloat16, hidden)
        self.x_sf = view(1, torch.int32, hidden // 64) if fp4 else None
        self.topk_idx = view(2, torch.int64, topk)
        self.topk_weights = view(3, torch.float32, topk)
        self.peers = self.handle.buffer_ptrs

    def ring_rows(self, save):
        return self.layout.ring if not save and self.decode_plan.capacity() else self.layout.active_ring

    def destroy(self):
        self.handle = self.buffer = self.x = self.x_sf = self.topk_idx = self.topk_weights = None


def launch(y, first, second, workspace, *, saved=(), tensor_scales=(1.0, 1.0, 1.0), shared=None, shared_x=None):
    b = workspace
    rows = y.size(0)
    if rows > b.logical_capacity:
        raise ValueError("Submitted more rows than the prepared MoE capacity")
    # All ranks agree on the dispatch protocol even if they select different
    # M tiles. Combine is local and can use the actual submitted row count.
    decode_capacity = 0 if saved else b.decode_plan.capacity(rows)
    active_ring = b.ring_rows(bool(saved))
    m = tile_m(b.group.size(), b.num_experts, rows, b.num_topk)
    wave = b.forward_wave(rows, bool(saved), shared=shared is not None, active_ring=active_ring)
    local = None
    if b.die_affinity:
        data = (first[0], second[0]) if b.fp4 else (first, second)
        local = [w.halves for w in data]
    kernel, k, store = _kernel(
        b.device,
        b.fp4,
        b.num_max_tokens_per_rank,
        b.hidden,
        b.intermediate_hidden,
        b.num_experts,
        b.num_topk,
        b.group.size(),
        b.layout.ring,
        b.layout.sf_ring,
        b.sms,
        m,
        bool(saved),
        b.fp4,
        min(wave, active_ring // m) if wave else 0, b.die_affinity,
        decode_capacity, 0 if saved or shared is not None else combine_groups(rows, b.hidden),
        b.layout.bounded and not decode_capacity, active_ring,
        *(() if shared is None else (shared.kernel_mode,)),
    )
    extra = [0, 0]
    if local:
        weights = [local[0][0].data_ptr(), 0, local[1][0].data_ptr(), 0]
        extra = [pair[1].data_ptr() for pair in local]
        if b.fp4:
            weights[1], weights[3] = first[1].data_ptr(), second[1].data_ptr()
    else:
        if not isinstance(first[0] if b.fp4 else first, torch.Tensor) or not isinstance(second[0] if b.fp4 else second, torch.Tensor):
            raise ValueError("Die-local weight snapshots require a die-affinity runtime")
        weights = ([v.data_ptr() for v in (*first, *second)] if b.fp4
                   else [first.data_ptr(), 0, second.data_ptr(), 0])
    saved_ptrs = [t.data_ptr() for t in saved] if saved else [0] * 7
    saved_ptrs.append(saved_ptrs[3] + len(saved[3]) * (b.hidden // 2) if b.fp4 and saved else 0)
    shared_ptrs = [] if shared is None else shared.pointers(b, rows, m, bool(saved))
    if shared is not None and b.fp4:
        # Unlike BF16, the symmetric workspace holds only packed X and scales.
        shared_ptrs.append(shared_x.data_ptr())
    kernel.run(
        b.layout,
        b.peers,
        b.group.rank(),
        rows,
        m,
        k,
        store,
        y.data_ptr(),
        weights, extra,
        [first[1].stride(-1), second[1].stride(-1)] if b.fp4 else [0, 0],
        saved_ptrs,
        b.domains.data_ptr(),
        tensor_scales,
        torch.cuda.current_stream(b.device).cuda_stream,
        len(saved[3]) if saved else 0,
        shared_ptrs,
    )
