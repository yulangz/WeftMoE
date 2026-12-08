"""WeftMoE's CUTLASS/CuTe routed forward, specialization cache and NVLink workspace."""

import fcntl
import hashlib
import json
import math
import os
import subprocess
import tempfile
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import torch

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

    if not CUDA_HOME:
        raise RuntimeError("CUDA_HOME must point to a CUDA toolkit with nvcc")
    cuda = Path(CUDA_HOME)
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
    from torch.utils.cpp_extension import load

    src, cuda, include, version = _toolchain()
    return load(
        name=f"weft_cutlass_host_{version}",
        sources=[str(src / "fused_host.cpp")],
        extra_include_paths=[str(include), str(src), str(cuda / "include"), str(cuda / "include/cccl")],
        extra_ldflags=[f"-L{cuda}/lib64/stubs", "-lcuda"],
        extra_cflags=["-O2", "-std=c++20"],
    )


@cache
def quantize_extension(major, minor):
    from torch.utils.cpp_extension import load

    src, _, include, version = _toolchain()
    arch = f"{major}{minor}a"
    return load(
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


def tile_m(ranks, experts, rows, topk):
    expected = rows * ranks * topk / experts
    if expected <= 24:
        return 16 if expected <= 10 else 32
    covered = expected + math.sqrt(expected)
    blocks = math.ceil(covered / 240)
    if blocks == 1 and covered > 192 and experts // ranks < 14:
        blocks = 2
    return next(m for m in FORWARD_TILES[2:] if blocks * m >= covered)


DECODE_TILES = FORWARD_TILES


def sm103_key(sms, ranks, experts, hidden, intermediate, topk, precision):
    return f"sm103-{sms}-ep{ranks}-e{experts}-h{hidden}-i{intermediate}-k{topk}-{precision}"


def decode_key(sms, ranks, experts, hidden, intermediate, topk, precision, *, die_affinity=False):
    key = sm103_key(sms, ranks, experts, hidden, intermediate, topk, precision)
    return key + "-die" if die_affinity else key


def load_decode_plan(key, override=None):
    if override is None:
        with (source_root() / "configs/profiles/sm103_decode.json").open() as file:
            override = json.load(file).get(key.removesuffix("-die"), {})
        extra = os.environ.get("WEFTMOE_SM103_DECODE_PROFILE")
        if extra:
            with open(extra) as file:
                entries = json.load(file)
                override.update(entries.get(key.removesuffix("-die"), {}))
                if key.endswith("-die"):
                    override.update(entries.get(key, {}))
    plan = {}
    for rows, (m, static) in override.items():
        if (str(int(rows)) != str(rows) or int(rows) < 1 or type(m) is not int
                or m not in DECODE_TILES or type(static) is not bool):
            raise ValueError(f"Invalid decode tuning for {rows} tokens: {(m, static)}")
        plan[int(rows)] = (m, static and not key.endswith("-die"))
    return plan


def decode_config(ranks, experts, rows, topk):
    return tile_m(ranks, experts, rows, topk), rows * ranks * topk <= 24 * experts


def max_decode_tile(ranks, experts, capacity, topk, plan):
    # tile_m may decrease when an additional block becomes necessary.
    largest = max((m for n, (m, _) in plan.items() if n <= capacity), default=0)
    for rows in range(1, capacity + 1):
        largest = max(largest, tile_m(ranks, experts, rows, topk))
        if largest == DECODE_TILES[-1]:
            break
    return largest


@cache
def _kernel(device, fp4, cap, h, i, experts, topk, ranks, ring, sf_ring, sms, m, save, exact, decode_capacity, single_cta, static_raster, forward_wave_blocks=0, die_affinity=False):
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
        stage += (sf + 128) * (k // 16) + (16 if save else 0)
        fixed += 0 if save else 16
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
            "true",
        ]
    )
    args.append(int(save))
    if fp4:
        args.append(int(exact))
    args.extend([decode_capacity, int(single_cta), int(static_raster), forward_wave_blocks, int(die_affinity)])
    code = (
        f'#include "fused/impls/{name}.cuh"\n'
        f"void instantiate() {{ [[maybe_unused]] auto kernel = &weftmoe::sm100::{name}<{','.join(map(str, args))}>; }}\n"
    )
    return _compile(code, device, smem, sms), k, store


def _compile(code, device, smem, sms):
    src, cuda, include, version = _toolchain()
    arch = "".join(map(str, torch.cuda.get_device_capability(device))) + "a"
    directory = cache_root() / "blackwell" / version / arch
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / (hashlib.sha256(code.encode()).hexdigest() + ".cubin")
    if not target.exists():
        with target.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not target.exists():
                with tempfile.TemporaryDirectory(dir=directory) as tmp:
                    cu = Path(tmp) / "kernel.cu"
                    cu.write_text(code)
                    binary = cu.with_suffix(".cubin")
                    subprocess.run(
                        [
                            cuda / "bin/nvcc",
                            "--cubin",
                            f"-arch=sm_{arch}",
                            "-std=c++20",
                            "--expt-relaxed-constexpr",
                            "--expt-extended-lambda",
                            "-O3",
                            "-I",
                            include,
                            "-I",
                            src,
                            cu,
                            "-o",
                            binary,
                        ],
                        check=True,
                    )
                    os.replace(binary, target)
    return native().Kernel(str(target), smem, sms, device)


@cache
def _backward_kernel(device, fp4, experts, h, i, sms, ranks, affinity, fc2_left, fc1_left):
    m, k = (128, 128) if fp4 else (256, 64)
    stage_bytes = (m // 2 + 128) * (k // 2 if fp4 else 2 * k) + (16 * k if fp4 else 8) + 16
    fixed = 2048 + m * 128 * 2
    if fp4:
        fixed += 24 * 1024 + 2 * 16 * 136 * (2 + 2 + 4)
    else:
        fixed += 8 * (1024 if h % 1024 == 0 else 512 if h % 512 == 0 else 256)
    stages = (232448 - fixed) // stage_bytes
    code = (
        '#include "fused/impls/backward.cuh"\n'
        f"void instantiate() {{ [[maybe_unused]] auto fn = &weftmoe::sm100::backward<"
        f"{int(fp4)},{h},{i},{experts},{sms},{m},{k},{stages},{ranks},{int(affinity)},{fc2_left},{fc1_left}>; }}\n"
    )
    return _compile(code, device, fixed + stages * stage_bytes, sms), m, k


def fused_backward(rt, w1, w2, x, ab, gates, origins, ends, *, dy=None, routes=None):
    """Run the owner backward. With pre-staged dY, GIN consumes the returned source slots."""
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
        from .nvfp4 import saved_x_panels

        scales = rt.scales
        x_t = saved_x_panels(x, h)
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
    dw1, dw2 = ab.new_empty((experts, 2 * i, h)), ab.new_empty((experts, h, i))
    partial = gates.new_empty((rows, i // 128))
    counters = torch.empty(5 + 2 * (rows // 128) + int(b.fp4), device=device, dtype=torch.int32)
    dx = dy.new_empty(dy.shape) if dy is not None else None
    dg = gates.new_empty(routes.shape) if routes is not None else None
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
    ]
    with torch.cuda.device(device):
        kernel, m, k = _backward_kernel(
            device.index, b.fp4, experts, h, i, b.sms, b.group.size(), b.die_affinity, *left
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
            len(dy) if dy is not None else -1,
            io,
            ptrs((*grad2, dw2)),
            ptrs((*grad1, dw1)),
            operands,
            scales,
            high,
            left,
            b.domains.data_ptr() if b.die_affinity else 0,
        )
    return dx, dg, dw1, dw2


class ExpertWorkspace:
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
        decode_only=False,
        decode_plan=None,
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
            raise ValueError(f"Die affinity requires compute_sms > {largest_domain_sms} to cover both domains")
        self.decode_capacity = capacity if decode_only else 0
        self.decode_tuning = decode_plan or {}
        self.max_decode_m = 0
        if decode_only:
            # All ranks allocate the same single-window layout. Each owner can
            # select a smaller M on replay, even when the source lengths differ.
            self.max_decode_m = max_decode_tile(group.size(), experts, capacity, topk, self.decode_tuning)
        layout = self.layout = native().Workspace(
            group.size(), experts, capacity, topk, hidden, intermediate, self.sms, fp4, self.max_decode_m
        )
        cap = self.num_max_tokens_per_rank = layout.capacity
        self.forward_tuning = {}
        self.forward_wave_blocks = None
        if not decode_only:
            width = os.environ.get("WEFTMOE_SM103_FORWARD_WAVE_BLOCKS")
            if width is not None:
                self.forward_wave_blocks = int(width)
                if self.forward_wave_blocks < 0:
                    raise ValueError("WEFTMOE_SM103_FORWARD_WAVE_BLOCKS must be nonnegative")
            elif profile := os.environ.get("WEFTMOE_SM103_FORWARD_PROFILE"):
                with open(profile) as file:
                    entries = json.load(file)
                for save in (False, True):
                    key = self.forward_profile_key(save)
                    for rows, wave in entries.get(key, {}).items():
                        if type(wave) is not int or wave < 0:
                            raise ValueError(f"Invalid forward wave width for {key}: {wave}")
                        self.forward_tuning[save, int(rows)] = wave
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

    def forward_wave(self, rows, save):
        if self.forward_wave_blocks is not None:
            return self.forward_wave_blocks
        return self.forward_tuning.get((save, rows), 0)

    def forward_profile_key(self, save):
        shape = sm103_key(self.sms, self.group.size(), self.num_experts, self.hidden,
                          self.intermediate_hidden, self.num_topk, "nvfp4" if self.fp4 else "bf16")
        return f"{shape}-ring{self.layout.ring}-save{int(save)}"

    def destroy(self):
        self.handle = self.buffer = self.x = self.x_sf = self.topk_idx = self.topk_weights = None


def launch(y, first, second, workspace, *, saved=(), tensor_scales=(1.0, 1.0, 1.0)):
    b = workspace
    rows = y.size(0)
    if b.decode_capacity:
        config = b.decode_tuning.get(rows) or decode_config(b.group.size(), b.num_experts, rows, b.num_topk)
        m, static_raster = config
        if m > b.max_decode_m:
            raise ValueError(f"Decode tile {m} exceeds the allocated workspace bound {b.max_decode_m}")
    else:
        m = tile_m(b.group.size(), b.num_experts, rows, b.num_topk)
        static_raster = False
    wave = b.forward_wave(rows, bool(saved))
    local = None
    if b.die_affinity:
        data = (first[0], second[0]) if b.fp4 else (first, second)
        local = [w.halves for w in data]
        # Both forward and the specialized decode kernel use domain queues.
        static_raster, wave = False, 0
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
        b.fp4 and math.frexp(tensor_scales[1])[0] != 0.5,
        b.decode_capacity,
        bool(b.decode_capacity and rows * b.num_topk <= 128),
        static_raster,
        min(wave, b.layout.ring // m) if wave else 0, b.die_affinity,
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
    )
