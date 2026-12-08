"""Block-scaled E4M3 expert GEMMs and NVLink dispatch on SM103.

Routes identify source slots in stable rank/token order. Each owner pads its
expert rows to a multiple of its token tile. A training tape retains those rows, their FP8 X/scales,
and the BF16 gate/up values needed to reproduce the forward SwiGLU.
"""

from functools import cache
import weakref

import torch
import triton
import triton.language as tl

from .blackwell_backward import Tape, checkpoint_routes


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


@triton.jit
def _import_weight_blocks(Lo, Hi, S, HEIGHT: tl.constexpr, WIDTH: tl.constexpr, GATE: tl.constexpr):
    m, k, e = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    ptr = S + (e.to(tl.int64) * (HEIGHT // 128) + m) * (WIDTH // 128) + k
    sf = tl.load(ptr)
    bits = sf.to(tl.int32, bitcast=True)
    exponent = (bits >> 23) + ((bits & 0x7fffff) != 0)
    scale = (tl.maximum(1, tl.minimum(254, exponent)) << 23).to(tl.float32, bitcast=True)
    if sf != scale:
        ratio = tl.div_rn(sf, scale)
        rows = _weight_rows(Lo, Hi, e, m * 128 + tl.arange(0, 128), WIDTH, HEIGHT, GATE)
        tile = rows[:, None] + (k * 128 + tl.arange(0, 128))[None, :]
        q = tl.load(tile).to(tl.float32)
        tl.store(tile, q * ratio)
        tl.store(ptr, scale)


def normalize_imported_weight(weight):
    from .fp8 import LocalFP8Weight

    e, n, k = weight.shape
    lo, hi = weight.halves if isinstance(weight, LocalFP8Weight) else (weight.data, None)
    _import_weight_blocks[(n // 128, k // 128, e)](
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
    BLOCK: tl.constexpr,
    R: tl.constexpr,
):
    m, n = (N, M) if TRANS else (M, N)
    r = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.program_id(1) * 128 + tl.arange(0, 128)
    batch = tl.program_id(2).to(tl.int64)
    if TRANS:
        off = c[None, :].to(tl.int64) * N + r[:, None]
    else:
        off = r[:, None].to(tl.int64) * N + c[None, :]
    value = tl.load(X + batch * M * N + off, (r[:, None] < m) & (c[None, :] < n), 0).to(tl.float32)
    maxval = tl.max(value.to(tl.uint32, bitcast=True) & 0x7FFFFFFF, 1)
    cols = tl.cdiv(n, 128)
    if BLOCK:
        sf, inverse = _scale(tl.max(maxval, 0))
        tl.store(S + (batch * tl.cdiv(m, R) + tl.program_id(0)) * cols + tl.program_id(1), sf)
        scaled = value * inverse
    else:
        sf, inverse = _scale(maxval)
        tl.store(S + (batch * m + r) * cols + tl.program_id(1), sf, r < m)
        scaled = value * inverse[:, None]
    if High is None:
        dst = Q + (batch * m + r) * cols * 128
    else:
        dst = _weight_rows(Q, High, batch, r, N, LOCAL_N, GATE)
    tl.store(dst[:, None] + c[None, :], scaled, r[:, None] < m)


def quantize_into(x, result, transpose=False):
    m, n = result.shape[-2:]
    if not x.numel():
        return
    rows = 128 if result.block_rows == 128 else 8
    from .fp8 import LocalFP8Weight

    lo, hi = result.halves if isinstance(result, LocalFP8Weight) else (result.data, None)
    _quant[(triton.cdiv(m, rows), triton.cdiv(n, 128), x.numel() // (m * n))](
        x,
        lo,
        hi,
        result.scales,
        x.shape[-2],
        x.shape[-1],
        x.shape[-2] if hi is not None else 0,
        getattr(result, "gate", False),
        transpose,
        result.block_rows == 128,
        rows,
        enable_fp_fusion=False,
    )


@triton.jit
def _diagnostic(
    A, SA, B, SB, C, M, N, BLOCKS: tl.constexpr, RA: tl.constexpr, RB: tl.constexpr, ADD: tl.constexpr
):
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    n = tl.program_id(1) * 64 + tl.arange(0, 64)
    k = tl.arange(0, 128)
    acc = tl.full((64, 64), 0, tl.float32)
    for block in range(BLOCKS):
        a = tl.load(
            A + r[:, None].to(tl.int64) * BLOCKS * 128 + block * 128 + k[None, :], r[:, None] < M, 0.0
        )
        b = tl.load(
            B + n[:, None].to(tl.int64) * BLOCKS * 128 + block * 128 + k[None, :], n[:, None] < N, 0.0
        )
        sa = tl.load(SA + r // RA * BLOCKS + block, r < M, 0.0)
        sb = tl.load(SB + n // RB * BLOCKS + block, n < N, 0.0)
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
            a.data.size(1) // 128,
            a.block_rows,
            b.block_rows,
            accumulate,
        )


@triton.jit
def _weight_rows(lo, hi, e, rows, width: tl.constexpr, height: tl.constexpr, gate: tl.constexpr):
    if hi is None:
        return lo + (e.to(tl.int64) * height + rows) * width
    else:
        span: tl.constexpr = height // (4 if gate else 2)
        side = (rows // span) % 2
        local_row = rows // (2 * span) * span + rows % span
        return tl.where(side == 0, lo, hi) + (e.to(tl.int64) * (height // 2) + local_row) * width


@triton.jit
def _reduce_tile(
    Values,
    G,
    Ids,
    Y,
    DG,
    task,
    tokens,
    K: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    BACK: tl.constexpr,
    BK: tl.constexpr,
    B: tl.constexpr,
):
    row = task // tl.cdiv(H, B) * 8 + tl.arange(0, 8)
    cols = task % tl.cdiv(H, B) * B + tl.arange(0, B)
    slots = tl.arange(0, BK)
    ids = tl.load(Ids + row[:, None] * K + slots[None, :], (row[:, None] < tokens) & (slots[None, :] < K), -1)
    order = tl.sort(tl.where((ids >= 0) & (ids < E), ids, E).to(tl.int64) * BK + slots[None, :])
    total = tl.full((8, B), 0, tl.float32)
    for j in tl.static_range(K):
        item = tl.sum(tl.where(slots[None, :] == j, order, 0), 1)
        ptr = (row.to(tl.int64) * K + item % BK) * H
        total += tl.load(
            Values + ptr[:, None] + cols[None, :], (cols[None, :] < H) & (item[:, None] // BK < E), 0.0
        ).to(tl.float32)
    tl.store(
        Y + row[:, None].to(tl.int64) * H + cols[None, :],
        total,
        (row[:, None] < tokens) & (cols[None, :] < H),
    )
    if BACK and task % tl.cdiv(H, B) == 0:
        gates = tl.load(G + row[:, None] * K + slots[None, :], (ids >= 0) & (ids < E), 0.0)
        tl.store(
            DG + row[:, None] * K + slots[None, :], gates, (row[:, None] < tokens) & (slots[None, :] < K)
        )


@triton.jit
def _combine(
    Values,
    G,
    Ids,
    Y,
    DG,
    tokens,
    K: tl.constexpr,
    H: tl.constexpr,
    E: tl.constexpr,
    BACK: tl.constexpr,
    BK: tl.constexpr,
    B: tl.constexpr,
):
    _reduce_tile(Values, G, Ids, Y, DG, tl.program_id(0), tokens, K, H, E, BACK, BK, B)


def reduce_slots(routes, values, gates, experts, hidden, backward):
    n, k = routes.shape
    y = torch.empty((n, hidden), device=routes.device, dtype=torch.bfloat16)
    dg = torch.empty_like(routes, dtype=torch.float32) if backward else None
    if n:
        _combine[(triton.cdiv(n, 8) * triton.cdiv(hidden, 512),)](
            values, gates, routes, y, dg, n, k, hidden, experts, backward, triton.next_power_of_2(k), 512
        )
    return y, dg


@cache
def _cluster_kernel(device, sms, h, i, experts, top, world, back, dw_float, affinity, ring, m):
    from .blackwell_cutlass import _compile

    spec = ",".join(
        str(int(v)) for v in (h, i, experts, top, world, back, dw_float, affinity, sms, ring, m)
    )
    code = (
        '#include "fused/impls/block_fp8.cuh"\n'
        f"void instantiate() {{ [[maybe_unused]] auto fn = &weftmoe::sm100::block_fp8::routed_block_fp8<{spec}>; }}"
    )
    return _compile(code, device, 229376, sms)


class BlockFP8Runtime:
    """Source packets and return slots are peer mapped. Expert parameters stay local."""

    local_return = True

    def __init__(
        self, group, experts, top_k, hidden, intermediate, capacity, stream, training, max_saved, die_affinity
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
        from .blackwell_cutlass import FORWARD_TILES, native

        max_blocks = {m: triton.cdiv(self.world * slots, m) + self.owned for m in FORWARD_TILES}
        if any(blocks * m >= 2**31 for m, blocks in max_blocks.items()):
            raise ValueError("FP8 routing indices exceed int32 range")
        self.sf = self.cap * hidden
        self.g = self.sf + self.cap * (hidden // 128) * 4
        self.route_offset = self.g + slots * 4
        self.out = triton.cdiv(self.route_offset + slots * 4, 128) * 128
        self.dg = self.out + slots * hidden * 2
        device = stream.device
        allocator = symm if self.world > 1 else torch
        self.return_end = self.dg + slots * 4
        self.sms = torch.cuda.get_device_properties(device).multi_processor_count
        unit = 512 if die_affinity and 2 * intermediate > 256 and hidden > 256 else 256
        self.rings = {
            m: native().live_pool_blocks(
                blocks,
                self.sms,
                triton.cdiv(hidden, unit) * unit,
                triton.cdiv(2 * intermediate, unit) * unit // 2,
            )
            for m, blocks in max_blocks.items()
        }
        self.control_bytes = native().dispatch_signal_bytes
        self.directory = triton.cdiv(self.return_end, 128) * 128
        directory_bytes = native().signal_bytes + experts * slots * 4
        self.buffer = allocator.empty(self.directory + directory_bytes, dtype=torch.uint8, device=device)
        self.buffer[self.directory : self.directory + self.control_bytes].zero_()
        self.handle = symm.rendezvous(self.buffer, group=group) if self.world > 1 else None
        self.peers = torch.tensor(
            self.handle.buffer_ptrs if self.handle else [self.buffer.data_ptr()],
            dtype=torch.int64,
            device=device,
        )

    def barrier(self):
        if self.handle is not None:
            self.handle.barrier()

    def stage(self, x):
        from .fp8 import FP8Tensor

        if isinstance(x, FP8Tensor) and x.data.data_ptr() % 16:
            raise ValueError("FP8 source must be 16-byte aligned")
        data = x.data if isinstance(x, FP8Tensor) else x
        n, h = data.shape
        q = self.buffer[: n * h].view(torch.float8_e4m3fn).view(n, h)
        sf = self.buffer[self.sf : self.sf + n * (h // 128) * 4].view(torch.float32).view(n, h // 128)
        if isinstance(x, FP8Tensor):
            q.copy_(x.data)
            sf.copy_(x.scales)
        else:
            quantize_into(data, FP8Tensor(q, sf, (n, h)))

    def tile_m(self, rows):
        from .blackwell_cutlass import tile_m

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
        grad=None,
        ordinals=None,
        bounds=None,
        m=128,
        checkpoint_sf=None,
    ):
        back = grad is not None
        if back:
            blocks = len(origins) // 128
        elif bounds is None:
            blocks = len(origins) // m
        else:
            blocks = triton.cdiv(len(origins), m) + self.owned
        ring = self.rings[m]
        sf_rows = triton.cdiv(m, 128) * 128
        sf_blocks = len(sf) // sf_rows
        mid, smid = self.panels(q.shape[0], self.i * 2 if back else self.i, sf_rows=len(sf))
        # Per-panel FC1/FC2 dependencies, dispatch counters, per-expert dW
        # readiness, two domain counts, CTA registration, return publication and dW cursor.
        signal_words = (4 if back else 3) * blocks + 7
        if not back and self.i <= 4096:
            signal_words += 2 * blocks  # FC2 K128 readiness mask (uint64).
        if not back and bounds is None:
            signal_words += 2 * ring
        ready = torch.zeros(signal_words, dtype=torch.int32, device=q.device)
        dy = sy = xt = sxt = dyt = sdyt = ut = sut = dat = sdat = partial = dw1 = dw2 = None
        if back:
            dy, sy, dtype = grad
            xt, sxt = self.panels(blocks * 128, self.h, columns=True)
            dyt, sdyt = self.panels(blocks * 128, self.h, columns=True)
            ut, sut = self.panels(blocks * 128, self.i, columns=True)
            dat, sdat = self.panels(blocks * 128, 2 * self.i, columns=True)
            partial = torch.empty((blocks * 128, self.i // 128), dtype=torch.float32, device=q.device)
            dw1 = torch.empty(weights.w1.shape, dtype=dtype, device=q.device)
            dw2 = torch.empty(weights.w2.shape, dtype=dtype, device=q.device)
        sms = self.sms

        def spans(w):
            from .fp8 import LocalFP8Weight

            if isinstance(w, LocalFP8Weight) != self.die_affinity:
                raise ValueError("Prepared FP8 weight placement differs from the runtime")
            lo, hi = w.halves if self.die_affinity else (w.data, None)
            return lo, hi, w.scales

        y = (
            torch.empty((len(routes), self.h), device=q.device, dtype=torch.bfloat16)
            if self.local_return
            else None
        )
        dg = torch.empty_like(routes, dtype=torch.float32) if back and self.local_return else None
        if blocks or back or self.local_return:
            kernel = _cluster_kernel(
                q.device.index,
                sms,
                self.h,
                self.i,
                self.owned,
                self.k,
                self.world,
                back,
                back and dtype == torch.float32,
                self.die_affinity,
                ring,
                m,
            )
            buffers = (
                q,
                sf,
                *spans(weights.w1),
                *spans(weights.w2),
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
                checkpoint_sf,
            )
            sizes = [
                self.cap * self.k,
                self.out,
                self.dg,
                self.sf,
                self.g,
                int(self.local_return),
                len(routes),
                blocks,
                self.rank,
                self.directory,
                m,
                sf_blocks,
                int(back and dtype == torch.float32),
            ]
            kernel.block_fp8(
                [x.data_ptr() if x is not None else 0 for x in buffers],
                sizes,
                self.h,
                self.i,
                self.owned,
                q.size(0),
                back,
                torch.cuda.current_stream(q.device).cuda_stream,
            )
        if not self.local_return:
            y, dg = self.combine(routes, back)
        return y, dg, dw1, dw2

    def forward_fp8(
        self, x, routes, gates, weights, synchronize=True, retain_backward_state=True, weight_grad_fp32=True
    ):
        save = self.training and retain_backward_state
        if save and len(self.tapes) >= self.max_saved:
            raise RuntimeError("Blackwell training tape capacity exhausted")
        if torch.cuda.is_current_stream_capturing():
            weights._validate_version(training=save)
        else:
            weights.wait(training=save)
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
                )
        else:
            staged_gates.copy_(gates)
            staged_routes = routes
        m = self.tile_m(len(routes))
        sf_rows = triton.cdiv(m, 128) * 128
        if save:
            ordinals, bounds, _, _, ends = checkpoint_routes(staged_routes, self.group, self.experts, 128)
            rows = int(ends[-1])
            sf_blocks = triton.cdiv(rows, m) + self.owned
        else:
            ordinals = bounds = ends = None
            rows = (triton.cdiv(self.world * self.cap * self.k, m) + self.owned) * m
            sf_blocks = self.rings[m]
        origins = torch.empty(rows, device=routes.device, dtype=torch.int32)
        self.buffer[self.directory : self.directory + self.control_bytes].zero_()
        self.barrier()
        q, sf = self.panels(rows if save else self.rings[m] * m, self.h, sf_rows=sf_blocks * sf_rows)
        checkpoint_sf = (
            torch.empty((rows, self.h // 128), device=q.device, dtype=torch.int32) if save else None
        )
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
            checkpoint_sf=checkpoint_sf,
        )
        tape = Tape(y)
        if save:
            tape.state = (
                routes.clone(),
                weights,
                origins,
                ends,
                q,
                checkpoint_sf,
                gate,
                ab,
                weight_grad_fp32,
            )
            tape.saved_x_bytes = 0  # No separate BF16 X checkpoint.
            tape.tensor_bytes = sum(
                t.nbytes for t in (tape.state[0], origins, ends, q, checkpoint_sf, gate, ab)
            )
            self.last_forward_tensor_bytes = tape.tensor_bytes
            self.tapes.add(tape)
        if synchronize:
            self.stream.synchronize()
        return tape

    def backward_async(self, tape, dy):
        if tape not in self.tapes or tape.state is None:
            raise ValueError("Backward requires a live FP8 tape from this runtime")
        routes, weights, origins, ends, x, sx, gate, ab, fp32 = tape.state
        if tuple(dy.shape) != (len(routes), self.h):
            raise ValueError("dY must match forward output shape")
        weights.wait(training=True)
        self.stage(dy)
        self.barrier()
        q, sy = self.panels(len(origins), self.h)
        dtype = torch.float32 if fp32 else torch.bfloat16
        dx, dg, dw1, dw2 = self.compute(weights, origins, ends, x, sx, gate, ab, routes, grad=(q, sy, dtype))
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
