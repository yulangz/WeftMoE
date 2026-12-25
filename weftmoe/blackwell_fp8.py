"""Block-scaled E4M3 expert GEMMs and NVLink dispatch on SM103.

Routes identify source slots in stable rank/token order. Each owner pads its
expert rows to K128 panels. A training tape retains routed rowwise FP8 X, its scales,
and the BF16 gate/up values needed to reproduce the forward SwiGLU.
"""

from functools import cache
import os
from pathlib import Path
from typing import NamedTuple
import weakref

import torch
import triton
import triton.language as tl

from ._blackwell_cache import read_profile, report
from .blackwell_backward import Tape, checkpoint_routes
from .blackwell_locality import weight_row_ptr


@triton.jit
def _scale(amax_bits):
    # Positive FP32 bit patterns sort by magnitude, with Inf/NaN above every finite value.
    # Both the quantization scale and its reciprocal are exact normal powers of two.
    bits = amax_bits.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) - 8 + ((bits & 0x7FFFFF) > 0x600000)
    exponent = tl.where(bits == 0, 127, tl.maximum(exponent, 1))
    finite = bits < 0x7F800000
    scale = (exponent << 23).to(tl.float32, bitcast=True)
    inverse = ((254 - exponent) << 23).to(tl.float32, bitcast=True)
    return tl.where(finite, scale, float("nan")), tl.where(finite, inverse, float("nan"))


def pack_weight_scales(scales, *, gate=False):
    """Four K32 exponents per word, four N32 words per MMA tile."""
    e, n, k = scales.shape
    exponents = (scales.contiguous().view(torch.int32) >> 23).to(torch.uint8)
    if gate:
        # Each CTA loads two gate and two up groups for the same 64 channels.
        exponents = exponents.reshape(e, 2, n // 4, 2, k).transpose(1, 2)
    words = exponents.reshape(e, n // 4, 4, k // 4, 4).transpose(2, 3).contiguous().view(torch.int32)
    # Gate and up share a CTA. TMA broadcasts their two distinct lane vectors.
    return words.repeat_interleave(2, dim=3) if gate else words


@triton.jit
def _stage_rows(X, Q, S, XS, N: tl.constexpr, ROWS, RS, CS, EXTERNAL: tl.constexpr,
                R: tl.constexpr, C: tl.constexpr):
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.program_id(1) * C + tl.arange(0, C)
    mask = (r[:, None] < ROWS) & (c[None, :] < N)
    x = tl.load(X + r[:, None].to(tl.int64) * RS + c[None, :] * CS, mask, 0)
    g = tl.program_id(1) * (C // 32) + tl.arange(0, C // 32)
    if EXTERNAL:
        sf = tl.load(XS + r[:, None].to(tl.int64) * (N // EXTERNAL) + g[None, :] // (EXTERNAL // 32),
                     (r[:, None] < ROWS) & (g[None, :] < N // 32), 1.)
        q = x
    else:
        v = x.to(tl.float32).reshape(R, C // 32, 32)
        sf, inv = _scale(tl.max(v.to(tl.uint32, bitcast=True) & 0x7fffffff, 2))
        q = (v * inv[:, :, None]).reshape(R, C)
    tl.store(Q + r[:, None].to(tl.int64) * N + c[None, :], q, mask)
    tl.store(S + r[:, None].to(tl.int64) * (N // 32) + g[None, :],
             sf.to(tl.uint32, bitcast=True) >> 23, (r[:, None] < ROWS) & (g[None, :] < N // 32))


@triton.jit
def _import_weight_blocks(Lo, Hi, S, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, GATE: tl.constexpr):
    m, k, e = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    ptr = S + (e.to(tl.int64) * (HEIGHT // 32) + m) * (WIDTH // 32) + k
    sf = tl.load(ptr)
    bits = sf.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) + ((bits & 0x7fffff) != 0)
    scale = (tl.maximum(1, tl.minimum(254, exponent)) << 23).to(tl.float32, bitcast=True)
    if sf != scale:
        ratio = tl.div_rn(sf, scale)
        rows = weight_row_ptr(Lo, Hi, e, m * 32 + tl.arange(0, 32), WIDTH, HEIGHT, GATE)
        tile = rows[:, None] + (k * 32 + tl.arange(0, 32))[None, :]
        q = tl.load(tile).to(tl.float32)
        tl.store(tile, q * ratio)
        tl.store(ptr, scale)


def normalize_imported_weight(weight):
    from .fp8 import LocalFP8Weight

    e, n, k = weight.shape
    lo, hi = weight.halves if isinstance(weight, LocalFP8Weight) else (weight.data, None)
    _import_weight_blocks[(n // 32, k // 32, e)](
        lo, hi, weight.scales, n, k, getattr(weight, "gate", False)
    )


@triton.jit
def _quant(
    X,
    Q,
    High,
    S,
    M,
    N: tl.constexpr,
    LOCAL_N: tl.constexpr,
    GATE: tl.constexpr,
    TRANS: tl.constexpr,
    GROUP: tl.constexpr,
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    m, n = (N, M) if TRANS else (M, N)
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    batch = tl.program_id(2).to(tl.int64)
    if TRANS:
        off = c[None, :].to(tl.int64) * N + r[:, None]
    else:
        off = r[:, None].to(tl.int64) * N + c[None, :]
    value = tl.load(X + batch * M * N + off, (r[:, None] < m) & (c[None, :] < n), 0).to(tl.float32)
    maxval = tl.max(value.to(tl.uint32, bitcast=True) & 0x7FFFFFFF, 1)
    cols = tl.cdiv(n, GROUP)
    if BLOCK:
        sf, inverse = _scale(tl.max(maxval, 0))
        tl.store(S + (batch * tl.cdiv(m, R) + tl.program_id(0)) * cols + tl.program_id(1), sf)
        scaled = value * inverse
    else:
        sf, inverse = _scale(maxval)
        tl.store(S + (batch * m + r) * cols + tl.program_id(1), sf, r < m)
        scaled = value * inverse[:, None]
    if High is None:
        dst = Q + (batch * m + r) * tl.cdiv(n, 128) * 128
    else:
        dst = weight_row_ptr(Q, High, batch, r, N, LOCAL_N, GATE)
    tl.store(dst[:, None] + c[None, :], scaled, r[:, None] < m)


def quantize_into(x, result, transpose=False):
    m, n = result.shape[-2:]
    if not x.numel():
        return
    rows = result.block_rows if result.block_rows != 1 else 8
    group = result.block_cols
    from .fp8 import LocalFP8Weight

    lo, hi = result.halves if isinstance(result, LocalFP8Weight) else (result.data, None)
    _quant[(triton.cdiv(m, rows), triton.cdiv(n, group), x.numel() // (m * n))](
        x,
        lo,
        hi,
        result.scales,
        x.shape[-2],
        x.shape[-1],
        x.shape[-2] if hi is not None else 0,
        getattr(result, "gate", False),
        transpose,
        group,
        result.block_rows != 1,
        rows,
        enable_fp_fusion=False,
    )
    if n % 128:
        result.data[..., n:].zero_()


@triton.jit
def _diagnostic(
    A, SA, B, SB, C, M, N, K: tl.constexpr, GA: tl.constexpr, GB: tl.constexpr, RA: tl.constexpr, RB: tl.constexpr, ADD: tl.constexpr
):
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    group: tl.constexpr = min(GA, GB)
    k = tl.arange(0, group)
    acc = tl.full((64, 64), 0, tl.float32)
    for block in range(tl.cdiv(K, group)):
        col = block * group + k[None, :]
        stride = tl.cdiv(K, 128) * 128
        a = tl.load(A + r[:, None].to(tl.int64) * stride + col, (r[:, None] < M) & (col < K), 0.0)
        b = tl.load(B + n[:, None].to(tl.int64) * stride + col, (n[:, None] < N) & (col < K), 0.0)
        sa = tl.load(SA + r // RA * tl.cdiv(K, GA) + block * group // GA, r < M, 0.0)
        sb = tl.load(SB + n // RB * tl.cdiv(K, GB) + block * group // GB, n < N, 0.0)
        acc = tl.fma(tl.dot(a, tl.trans(b)), sa[:, None] * sb[None, :], acc)
    ptr = C + r[:, None].to(tl.int64) * N + n[None, :]
    live = (r[:, None] < M) & (n[None, :] < N)
    if ADD:
        acc += tl.load(ptr, live, 0)
    tl.store(ptr, acc, live)


def diagnostic_gemm(a, b, out, accumulate):
    if out.numel():
        _diagnostic[(triton.cdiv(out.size(0), 64), triton.cdiv(out.size(1), 64))](
            a.data,
            a.scales,
            b.data,
            b.scales,
            out,
            *out.shape,
            a.shape[1], a.block_cols, b.block_cols,
            a.block_rows,
            b.block_rows,
            accumulate,
        )


class TrainingTile(NamedTuple):
    m: int = 0
    forward_k: int = 128
    backward_k: int = 128
    backward_stages: int = 4


def training_profile_path():
    from .tuning import cache_root

    return Path(os.environ.get("WEFTMOE_SM103_FP8_PROFILE") or cache_root() / "sm103-fp8-training.json")


def training_tiles(sms, world, experts, hidden, intermediate, top_k, die_affinity):
    from .blackwell_cutlass import FORWARD_TILES, sm103_key, _toolchain

    shape = sm103_key(sms, world, experts, hidden, intermediate, top_k, "fp8")
    key = f"{shape}-aff{int(die_affinity)}-{_toolchain()[3]}"
    tiles = {}
    entries = read_profile(training_profile_path())
    for rows, values in entries.get(key, {}).items():
        config = TrainingTile(**values)
        if (any(type(v) is not int for v in config)
                or config.m not in (*FORWARD_TILES, 256) or config.forward_k not in (128, 256)
                or config.backward_k not in (128, 256) or config.backward_stages < 2
                or config.backward_stages * (config.backward_k // 128) > 5):
            raise ValueError(f"Invalid SM103 FP8 training profile entry: {values}")
        tiles[int(rows)] = config
    return key, tiles


@cache
def _cluster_kernel(device, sms, h, i, experts, top, world, back, dw_float, affinity, ring, m, save, gin=False,
                    k=128, depth=0, decode_capacity=0, groups=1, bounded=False, grad_bytes=0, shared_mode=0, fuse_return=False):
    from .blackwell_cutlass import _compile

    spec = ",".join(
        str(int(v)) for v in (h, i, experts, top, world, back, dw_float, affinity, sms, ring, m, save,
                              k // 128, depth, decode_capacity, groups, bounded, grad_bytes, shared_mode)
    )
    code = (
        '#include "fused/impls/block_fp8.cuh"\n'
        f"void instantiate() {{ [[maybe_unused]] auto fn = &weftmoe::sm100::block_fp8::routed_block_fp8<{spec}>; }}"
    )
    if fuse_return:
        assert gin and back
        code = "#define WEFT_GIN_FUSED_RETURN 1\n" + code
    if back:
        code += ('\nextern "C" __device__ __constant__ int weft_shared_bytes = '
                 f'sizeof(weftmoe::sm100::block_fp8::Storage<128, true, {k // 128}, {depth}>);')
    return _compile(code, device, 0 if back else 229376, sms, gin=gin)


class BlockFP8Runtime:
    """Source packets and return slots are peer mapped. Expert parameters stay local."""

    local_return = True
    strided_dy = True

    def __init__(
        self, group, experts, top_k, hidden, intermediate, capacity, stream, training, max_saved, die_affinity,
        *, decode_max_tokens=None,
    ):
        import torch.distributed._symmetric_memory as symm

        self.group, self.rank, self.world = group, group.rank(), group.size()
        self.experts, self.owned = experts, experts // self.world
        self.h, self.i, self.k = hidden, intermediate, top_k
        self.cap = max(1, capacity)
        self.training, self.stream, self.max_saved = training, stream, max_saved
        from .blackwell_locality import mapping

        self.domains = mapping(stream.device.index) if die_affinity else None
        self.die_affinity = die_affinity
        self.tapes = weakref.WeakSet()
        self.last_forward_tensor_bytes = 0
        self.graph_inputs = {}
        slots = self.cap * top_k
        # Every source could route to this owner. Only origins need worst-case
        # capacity; eager activations use the observed, per-expert padded extent.
        # Match the routing alignment across ranks, including ranks with zero local tokens.
        from .blackwell_cutlass import DecodePlan, FORWARD_TILES, native

        max_blocks = {m: triton.cdiv(self.world * slots, m) + self.owned for m in (*FORWARD_TILES, 256)}
        if any(blocks * m >= 2**31 for m, blocks in max_blocks.items()):
            raise ValueError("FP8 routing indices exceed int32 range")
        self.sf = self.cap * hidden
        self.g = self.cap * (hidden + triton.cdiv(hidden // 32, 16) * 16)
        self.route_offset = self.g + slots * 4
        self.out = triton.cdiv(self.route_offset + slots * 4, 128) * 128
        self.dg = self.out + slots * hidden * 2
        device = stream.device
        allocator = symm if self.world > 1 else torch
        self.return_end = self.dg + slots * 4
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        if training or not self.local_return or self.owned > 512:
            decode_max_tokens = 0
        plan = {
            m: native().fp8_ring(self.world, experts, self.cap, top_k, hidden, intermediate, self.sms, die_affinity,
                                 m, -1 if decode_max_tokens is None else decode_max_tokens)
            for m in max_blocks
        }
        self.rings = {m: blocks for m, (blocks, _, _, _) in plan.items()}
        self.active_rings = {m: active for m, (_, _, _, active) in plan.items()}
        self.bounded = {m for m, (_, bounded, _, _) in plan.items() if bounded}
        self.decode_plan = DecodePlan(
            self.world, top_k, self.owned, self.rings, self.cap if decode_max_tokens is None else decode_max_tokens,
            decode_max_tokens is None and all(full for _, _, full, _ in plan.values()),
        )
        self.training_profile = {}
        self._reported_tiles = set()
        if training and self.local_return:
            self.profile_key, self.training_profile = training_tiles(
                self.sms, self.world, experts, hidden, intermediate, top_k, die_affinity)
        self.control_bytes = native().dispatch_signal_bytes
        self.directory = triton.cdiv(self.return_end, 128) * 128
        directory_bytes = native().signal_bytes + experts * slots * 4
        self.buffer = allocator.empty(self.directory + directory_bytes, dtype=torch.uint8, device=device)
        self.buffer[self.directory : self.directory + self.control_bytes].zero_()
        self.handle = symm.rendezvous(self.buffer, group=group) if self.world > 1 else None
        # NCCL symmetric memory exposes peer pointers but lacks handle.barrier().
        self._ep_fence = (
            torch.zeros(1, dtype=torch.int32, device=device)
            if training and self.handle is not None and symm.get_backend("cuda") == "NCCL"
            else None
        )
        self.peers = torch.tensor(
            self.handle.buffer_ptrs if self.handle else [self.buffer.data_ptr()],
            dtype=torch.int64,
            device=device,
        )

    def barrier(self):
        if self._ep_fence is not None:
            # Order packet writes and signal reset before peer reads on the caller stream.
            torch.distributed.all_reduce(self._ep_fence, group=self.group, async_op=True).wait()
        elif self.handle is not None:
            self.handle.barrier()

    def stage(self, x):
        from .fp8 import FP8Tensor

        if isinstance(x, FP8Tensor) and x.data.data_ptr() % 16:
            raise ValueError("FP8 source must be 16-byte aligned")
        data = x.data if isinstance(x, FP8Tensor) else x
        n, h = data.shape
        q = self.buffer[: n * h].view(torch.float8_e4m3fn).view(n, h)
        sf = self.buffer[self.sf : self.sf + n * (h // 32)]
        if n:
            external = isinstance(x, FP8Tensor)
            _stage_rows[(triton.cdiv(n, 8), triton.cdiv(h, 256))](
                data.view(torch.uint8) if external else data, q.view(torch.uint8) if external else q,
                sf, x.scales if external else None,
                h, n, *data.stride(), x.block_cols if external else 0, 8, 256,
            )

    def training_tile(self, rows):
        tile = self.training_profile.get(rows)
        if (tile is None) not in self._reported_tiles:
            self._reported_tiles.add(tile is None)
            report("FP8 rows=%s %s", rows, tile or "dynamic")
        return tile or TrainingTile()

    def tile_m(self, rows):
        from .blackwell_cutlass import tile_m

        if rows * self.world * self.k >= 256 * self.experts:
            return 256
        return tile_m(self.world, self.experts, rows, self.k)

    def panels(self, rows, width, *, columns=False, sf_rows=None):
        device = self.stream.device
        shape = (rows // 128, width, 128) if columns else (rows, width)
        scales = (rows // 128, width) if columns else (rows if sf_rows is None else sf_rows, width // 128)
        return (
            torch.empty(shape, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(scales, dtype=torch.int32, device=device),
        )

    def compute(
        self,
        weights,
        origins,
        ends,
        q,
        sf,
        gate,
        ab,
        routes,
        *,
        grad_dtype=None,
        ordinals=None,
        bounds=None,
        m=128,
        saved_x_sf=None,
        derivative=None,
        windows=(),
        tuning=TrainingTile(),
        main_grads=None,
        overwrite=False,
        remote_dw=None,
        placement=None,
        shared=None,
        shared_x=None,
    ):
        back = grad_dtype is not None
        if placement is not None:
            if not back or windows or not self.local_return:
                raise ValueError("Physical worker waits require single-node backward")
            if (placement.device != q.device or placement.dtype != torch.int32
                    or placement.shape != (self.experts,) or not placement.is_contiguous()
                    or not placement.data_ptr()):
                raise ValueError("Expected one physical slot per logical expert")
        grad_bytes, targets = 0, [0]
        if main_grads is not None:
            from .gradient_add import destinations

            if not back or windows:
                raise ValueError("Direct dW accumulation requires single-node training")
            grad_bytes, targets = destinations(main_grads, self.owned, self.h, self.i, q.device, overwrite)
            if remote_dw is not None:
                if grad_dtype != torch.bfloat16:
                    raise ValueError("Expert exchange mailboxes require BF16 dW contributions")
                if (remote_dw.device != q.device or remote_dw.dtype != torch.int64
                        or remote_dw.shape != (self.owned,) or not remote_dw.is_contiguous()
                        or not remote_dw.data_ptr()):
                    raise ValueError("Expected one resident mailbox address per local expert")
        elif overwrite or remote_dw is not None:
            raise ValueError("overwrite and direct mailboxes require main_grads")
        if back:
            blocks = len(origins) // 128
        elif bounds is None:
            blocks = len(origins) // m
        else:
            blocks = triton.cdiv(len(origins), m) + self.owned
        decode_capacity = self.decode_plan.capacity(len(routes)) if not back and bounds is None else 0
        ring = self.rings[m] if decode_capacity else self.active_rings[m]
        sf_rows = triton.cdiv(m, 128) * 128
        sf_blocks = len(origins) // 128 if back else len(sf) // sf_rows
        mid, smid = self.panels(len(q), self.i * 2 if back else self.i, sf_rows=len(sf))
        # Per-panel FC1/FC2 dependencies, dispatch counters, per-expert dW
        # readiness, two domain counts, CTA registration, return publication and dW cursor.
        signal_words = (4 if back else 3) * blocks + 7
        if not back and self.i <= 4096:
            signal_words += 2 * blocks  # FC2 K128 readiness mask (uint64).
        if not back and bounds is None:
            signal_words += 2 * ring
        ready = (torch.empty if back else torch.zeros)(signal_words, dtype=torch.int32, device=q.device)
        dy = sy = xt = sxt = dyt = sdyt = ut = sut = dat = sdat = partial = dw1 = dw2 = None
        if back:
            dy, sy = self.panels(len(q), self.h)
            xt, sxt = self.panels(len(q), self.h, columns=True)
            dyt, sdyt = self.panels(blocks * 128, self.h, columns=True)
            ut, sut = self.panels(blocks * 128, self.i, columns=True)
            dat, sdat = self.panels(blocks * 128, 2 * self.i, columns=True)
            partial = torch.empty((blocks * 128, self.i // 128), dtype=torch.float32, device=q.device)
            if main_grads is None:
                dw1 = torch.empty(weights.w1.shape, dtype=grad_dtype, device=q.device)
                dw2 = torch.empty(weights.w2.shape, dtype=grad_dtype, device=q.device)
        tokens = len(derivative) if back else len(routes)

        def spans(w, index):
            from .fp8 import LocalFP8Weight

            if isinstance(w, LocalFP8Weight) != self.die_affinity:
                raise ValueError("Prepared FP8 weight placement differs from the runtime")
            lo, hi = w.halves if self.die_affinity else (w.data, None)
            return lo, hi, weights._mma_scales[index + 2 * back]

        y = torch.empty((tokens, self.h), device=q.device, dtype=torch.bfloat16) if back or self.local_return else None
        dg = torch.empty((tokens, self.k), device=q.device, dtype=torch.float32) if back else None
        if blocks or back or self.local_return:
            from .blackwell_cutlass import combine_groups

            inference = not back and bounds is None
            groups = combine_groups(tokens, self.h) if inference and self.local_return else 0
            kernel = _cluster_kernel(
                q.device.index,
                self.sms,
                self.h,
                self.i,
                self.owned,
                self.k,
                self.world,
                back,
                grad_dtype == torch.float32,
                self.die_affinity,
                ring,
                m,
                bounds is not None,
                bool(windows),
                tuning.backward_k if back else tuning.forward_k,
                tuning.backward_stages if back else 0,
                decode_capacity,
                groups or 1,
                inference and not decode_capacity and m in self.bounded,
                grad_bytes,
                shared.kernel_mode if shared is not None else 0,
                back and bool(windows) and bool(windows[0].desc),
            )
            shared_ptrs = []
            if shared is not None:
                shared_ptrs = shared.pointers(self, tokens, m, bounds is not None)
                if shared.kernel_mode != 4:
                    shared_ptrs.append(shared_x.data_ptr())
            buffers = (
                q,
                sf,
                *spans(weights.w1, 0),
                *spans(weights.w2, 1),
                gate,
                ab,
                mid,
                smid,
                origins,
                ordinals,
                self.peers,
                ready,
                self.domains,
                dy,
                sy,
                xt,
                sxt,
                dyt,
                sdyt,
                ut,
                sut,
                dat,
                sdat,
                partial,
                ends,
                dw1,
                dw2,
                routes,
                y,
                dg,
                bounds,
                derivative,
                saved_x_sf,
            )
            sizes = [
                self.cap * self.k,
                self.out,
                self.dg,
                self.sf,
                self.g,
                int(self.local_return),
                tokens,
                blocks,
                self.rank,
                self.directory,
                m,
                sf_blocks,
                int(grad_dtype == torch.float32),
                *(derivative.stride() if back else (0, 0)),
            ]
            kernel.block_fp8(
                [x.data_ptr() if x is not None else 0 for x in buffers],
                sizes,
                self.h,
                self.i,
                self.owned,
                len(q),
                back,
                torch.cuda.current_stream(q.device).cuda_stream,
                windows,
                targets,
                remote_dw.data_ptr() if remote_dw is not None else 0,
                placement.data_ptr() if placement is not None else 0,
                shared_ptrs,
            )
            if main_grads is not None:
                torch.autograd.graph.increment_version(main_grads)
        if not self.local_return and not back:
            y, dg = self.combine(routes)
        return y, dg, dw1, dw2

    def forward_fp8(
        self, x, routes, gates, weights, synchronize=True, retain_backward_state=True, weight_grad_fp32=True,
        *, placement=None, shared=None, staged=False,
    ):
        if len(routes) > self.cap:
            raise ValueError("Submitted more rows than the prepared MoE capacity")
        save = self.training and retain_backward_state
        if save and len(self.tapes) >= self.max_saved:
            raise RuntimeError("Blackwell training tape capacity exhausted")
        if torch.cuda.is_current_stream_capturing():
            weights._validate_version(training=save)
        else:
            weights.wait(training=save)
        if not staged:
            self.stage(x)
        staged_gates = self.buffer[self.g : self.g + gates.numel() * 4].view(torch.float32).view_as(gates)
        if self.local_return:
            from .blackwell import _stage_routes

            staged_routes = (
                self.buffer[self.route_offset : self.route_offset + routes.numel() * 4]
                .view(torch.int32)
                .view_as(routes)
            )
            if len(routes):
                _stage_routes[(len(routes),)](
                    routes,
                    gates,
                    staged_routes,
                    staged_gates,
                    self.experts,
                    self.k,
                    triton.next_power_of_2(self.k),
                    placement,
                )
        else:
            if not staged:
                staged_gates.copy_(gates)
            staged_routes = routes
        tuning = self.training_tile(len(routes)) if save else TrainingTile()
        m = tuning.m or self.tile_m(len(routes))
        sf_rows = triton.cdiv(m, 128) * 128
        if save:
            ordinals, bounds, _, _, ends = checkpoint_routes(staged_routes, self.group, self.experts, 128)
            rows = int(ends[-1])
            sf_blocks = triton.cdiv(rows, m) + self.owned
        else:
            ordinals = bounds = ends = None
            rows = (triton.cdiv(self.world * self.cap * self.k, m) + self.owned) * m
            sf_blocks = (self.rings if self.decode_plan.capacity(len(routes)) else self.active_rings)[m]
        origins = torch.empty(rows, device=routes.device, dtype=torch.int32)
        self.buffer[self.directory : self.directory + self.control_bytes].zero_()
        self.barrier()
        q, sf = self.panels(rows if save else sf_blocks * m, self.h, sf_rows=sf_blocks * sf_rows)
        saved_x_sf = torch.empty((rows, self.h // 128), device=q.device, dtype=torch.int32) if save else None
        gate = torch.empty(len(origins), dtype=torch.float32, device=origins.device)
        ab = torch.empty((len(q), 2 * self.i), dtype=torch.bfloat16, device=q.device) if save else None
        y, _, _, _ = self.compute(
            weights,
            origins,
            ends,
            q,
            sf,
            gate,
            ab,
            staged_routes,
            ordinals=ordinals,
            bounds=bounds,
            m=m,
            saved_x_sf=saved_x_sf,
            tuning=tuning,
            shared=shared,
            shared_x=x,
        )
        tape = Tape(y, placement=placement)
        if save:
            tape.state = (
                routes.clone(),
                weights,
                origins,
                ends,
                q, saved_x_sf,
                gate,
                ab,
                weight_grad_fp32,
            )
            tape.saved_x_bytes = 0  # No separate BF16 X checkpoint.
            tape.tensor_bytes = sum(
                t.nbytes for t in (tape.state[0], origins, ends, q, saved_x_sf, gate, ab)
            )
            self.last_forward_tensor_bytes = tape.tensor_bytes
            self.tapes.add(tape)
        if synchronize:
            self.stream.synchronize()
        return tape

    def backward_async(self, tape, dy, *, main_grads=None, overwrite=False):
        if tape not in self.tapes or tape.state is None:
            raise ValueError("Backward requires a live FP8 tape from this runtime")
        routes, weights, origins, ends, x, sx, gate, ab, fp32 = tape.state
        if not isinstance(dy, torch.Tensor) or dy.dtype != torch.bfloat16:
            raise ValueError("B300 backward requires BF16 dY")
        if dy.shape != tape.output.shape or dy.device != tape.output.device:
            raise ValueError("dY must match forward output shape and device")
        weights.wait(training=True)
        windows = getattr(tape, "windows", ())
        dtype = torch.float32 if fp32 else torch.bfloat16
        # Ordinary dW is exchanged by the caller after the launch.
        transfer = tape.transfer if main_grads is not None else None
        dx, dg, dw1, dw2 = self.compute(
            weights, origins, ends, x, sx, gate, ab, routes, grad_dtype=dtype,
            derivative=dy, windows=windows,
            main_grads=main_grads, overwrite=overwrite,
            remote_dw=transfer._mailboxes if transfer is not None else None,
            placement=getattr(tape, "placement", None),
            tuning=self.training_tile(len(dy)) if not fp32 else TrainingTile(),
        )
        tape.state = None
        self.tapes.discard(tape)
        return dx, dg, dw1, dw2

    def backward(self, tape, dy):
        result = self.backward_async(tape, dy)
        self.stream.synchronize()
        return result

    def usage(self):
        return dict(
            notify_slots_in_use=len(self.tapes),
            symmetric_bytes=self.buffer.numel(),
            last_forward_tensor_bytes=self.last_forward_tensor_bytes,
        )

    def session(self):
        return None

    def drain_training(self):
        self.stream.synchronize()

    drain_eager_inference = drain_training

    def retire_peer_mappings(self):
        self.handle = self.buffer = None

    def check_graph_inputs(self, layer, x, routes, gates, weights):
        from .fp8 import FP8Tensor

        prequantized = isinstance(x, FP8Tensor)
        key = (layer, len(routes), prequantized)
        tensors = (*x.tensors(), routes, gates) if prequantized else (x, routes, gates)
        addresses = tuple(t.data_ptr() for t in tensors)
        weight_key = (weights.version, *(t.data_ptr() for t in weights._tensors()))
        previous = self.graph_inputs.get(key)
        if previous is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm the FP8 layer before CUDA Graph capture")
            self.graph_inputs[key] = (addresses, weight_key, tensors, weights)
        elif previous[0] != addresses:
            raise RuntimeError("FP8 graph input addresses changed")
        elif previous[1] != weight_key:
            raise RuntimeError("Weight format/version changed")

    def invalidate_inference_layer(self, layer, stream):
        self.stream.synchronize()
        self.graph_inputs = {k: v for k, v in self.graph_inputs.items() if k[0] != layer}
