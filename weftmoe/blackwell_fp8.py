"""Block-scaled E4M3 expert GEMMs and NVLink dispatch on SM103.

Routes identify source slots in stable rank/token order. Each owner pads its
expert rows to 128. A training tape retains those rows, their FP8 X/scales,
and the BF16 gate/up values needed to reproduce the forward SwiGLU.
"""

import weakref

import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from .blackwell_backward import Tape, _source_ordinals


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
def _plan_routes(
    Counts, Starts, Prefix, Ends, rank, OWN: tl.constexpr, W: tl.constexpr, BW: tl.constexpr, BE: tl.constexpr
):
    owner = tl.program_id(0)
    src = tl.arange(0, BW)
    offset = 0
    for first in range(0, OWN, BE):
        e = first + tl.arange(0, BE)
        expert = owner * OWN + e
        rows = tl.load(
            Counts + src[:, None] * (W * OWN) + expert[None, :], (src[:, None] < W) & (e[None, :] < OWN), 0
        )
        total = tl.sum(rows, 0)
        padded = tl.cdiv(total, 128) * 128
        ends = offset + tl.cumsum(padded, 0)
        tl.store(Starts + expert, ends - padded, e < OWN)
        tl.store(Prefix + expert, tl.sum(tl.where(src[:, None] < rank, rows, 0), 0), e < OWN)
        if owner == rank:
            tl.store(Ends + e, ends, e < OWN)
        offset += tl.sum(padded, 0)


@triton.jit
def _route(
    Ids,
    Ord,
    Start,
    Prefix,
    Peers,
    slots,
    E: tl.constexpr,
    OWN: tl.constexpr,
    ORIGIN: tl.constexpr,
    SOURCE: tl.constexpr,
    B: tl.constexpr,
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    e = tl.load(Ids + i, i < slots, -1)
    live = (e >= 0) & (e < E)
    peer = tl.load(Peers + e // OWN, live, 0)
    row = tl.load(Start + e, live, 0) + tl.load(Prefix + e, live, 0) + tl.load(Ord + i, i < slots, 0)
    tl.store((peer + ORIGIN).to(tl.pointer_type(tl.int32)) + row, SOURCE + i, live)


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
def _operands(
    A, W, Upper, e, r, n, k, N: tl.constexpr, K: tl.constexpr, TRANS: tl.constexpr, GATE: tl.constexpr
):
    a = tl.load(A + r[:, None].to(tl.int64) * K + k[None, :], cache_modifier=".cg")
    if TRANS:
        row = _weight_rows(W, Upper, e, k, N, K, GATE)
        b = tl.load(row[:, None] + n[None, :])
    else:
        row = _weight_rows(W, Upper, e, n, K, N, GATE)
        b = tl.trans(tl.load(row[:, None] + k[None, :]))
    return a, b


@triton.jit
def _read_weight(Low, High, e, row, col, height: tl.constexpr, width: tl.constexpr, gate: tl.constexpr):
    if High is None:
        return Low.load([e * height + row, col])
    else:
        span: tl.constexpr = height // (4 if gate else 2)
        if span % 128:
            r = row + tl.arange(0, 128)
            c = col + tl.arange(0, 128)
            ptr = _weight_rows(Low, High, e, r, width, height, gate)
            return tl.load(ptr[:, None] + c[None, :])
        else:
            local = e * (height // 2) + row // (2 * span) * span + row % span
            # Select the map before the TMA operation so the K loop can pipeline the load.
            if row // span % 2 == 0:
                selected = Low
            else:
                selected = High
            return selected.load([local, col])


@triton.jit
def _mm(
    RawA,
    A,
    SA,
    weight_args,
    e,
    r,
    n,
    N: tl.constexpr,
    K: tl.constexpr,
    TRANS: tl.constexpr,
    GATE: tl.constexpr,
    POWER2: tl.constexpr,
    PAIR: tl.constexpr = False,
):
    RawW, RawHigh, W, Upper, SW = weight_args
    sw = SW + e.to(tl.int64) * (N // 128) * (K // 128)
    acc = tl.full((128, 128), 0, tl.float32)
    row = tl.min(r, 0)
    if PAIR:
        up = tl.full((128, 128), 0, tl.float32)
    base_col = tl.min(n, 0)
    # Each TMA tile is exactly one quantization group. Keep the accumulator in TMEM.
    for b in tl.range(K // 128, num_stages=3):
        sa = tl.load(SA + r.to(tl.int64) * (K // 128) + b, cache_modifier=".cg")
        if POWER2:
            a = A.load([row, b * 128])
        # FC1 gate/up share the same activation tile, with independent weight scales.
        for half in tl.static_range(2 if PAIR else 1):
            col = base_col + half * (N // 2)
            if half == 0:
                previous = acc
            else:
                previous = up
            if TRANS:
                scale = tl.load(sw + b * (N // 128) + col // 128)
            else:
                scale = tl.load(sw + (col // 128) * (K // 128) + b)
            # Locally quantized weights have a power-of-two scale. Imported
            # checkpoints may have an arbitrary FP32 multiplier per block.
            bits = scale.to(tl.uint32, bitcast=True)
            if POWER2 or (bits & 0x7FFFFF) == 0:
                if not POWER2:
                    a = A.load([row, b * 128])
                if TRANS:
                    weights = _read_weight(W, Upper, e, b * 128, col, K, N, GATE)
                else:
                    weights = tl.trans(_read_weight(W, Upper, e, col, b * 128, N, K, GATE))
                ea = (sa.to(tl.uint32, bitcast=True) >> 23).to(tl.uint8)
                eb = (bits >> 23).to(tl.uint8)
                updated = tl.dot_scaled(
                    a,
                    tl.broadcast_to(ea[:, None], (128, 4)),
                    "e4m3",
                    weights,
                    tl.full((128, 4), 1, tl.uint8) * eb,
                    "e4m3",
                    previous,
                )
            else:
                # Arbitrary FP32 block scales require a full-precision promotion per K128.
                k = b * 128 + tl.arange(0, 128)
                aa, ww = _operands(RawA, RawW, RawHigh, e, r, n + half * (N // 2), k, N, K, TRANS, GATE)
                partial = tl.dot(aa, ww, out_dtype=tl.float32)
                updated = tl.fma(partial, (sa * scale)[:, None], previous)
            if half == 0:
                acc = updated
            else:
                up = updated
    if PAIR:
        return acc, up
    else:
        return acc


@triton.jit
def _row_quant(x):
    sf, inverse = _scale(tl.max(x.to(tl.uint32, bitcast=True) & 0x7FFFFFFF, 1))
    return (x * inverse[:, None]).to(tl.float8e4nv), sf


@triton.jit
def _store_rows(Q, SF, r, n, x, N: tl.constexpr):
    data, s = _row_quant(x)
    tl.store(Q + r[:, None].to(tl.int64) * N + n[None, :], data)
    tl.store(SF + r * (N // 128) + tl.min(n, 0) // 128, s)


@triton.jit
def _store_cols(Q, SF, m, n, x, N: tl.constexpr):
    data, s = _row_quant(tl.trans(x))
    base = m.to(tl.int64) * N + n
    tl.store(Q + base[:, None] * 128 + tl.arange(0, 128)[None, :], data)
    tl.store(SF + base, s)


@triton.jit
def _swiglu(a, b, gate):
    sig = tl.sigmoid(a)
    silu = a * sig
    raw = silu * b
    return sig, silu, raw, (raw * gate[:, None]).to(tl.bfloat16).to(tl.float32)


@triton.jit
def _async_fence():
    # Publish generic stores to the TMA async proxy before signaling the consumer.
    tl.inline_asm_elementwise(
        "fence.proxy.async.global; mov.u32 $0, 0;", "=r", [], dtype=tl.int32, is_pure=False, pack=1
    )


@triton.jit
def _wait(P, target):
    count = tl.inline_asm_elementwise(
        "ld.acquire.gpu.global.u32 $0, [$1];", "=r,l", [P], dtype=tl.int32, is_pure=False, pack=1
    )
    while count < target:
        count = tl.inline_asm_elementwise(
            "ld.acquire.gpu.global.u32 $0, [$1];", "=r,l", [P], dtype=tl.int32, is_pure=False, pack=1
        )


@triton.constexpr_function
def _dw_cols(channels):
    return 256 if channels % 256 == 0 else 128


@triton.jit
def _expert_tiles(
    X,
    SX,
    RawW1,
    RawHigh1,
    W1,
    High1,
    S1,
    RawW2,
    RawHigh2,
    W2,
    High2,
    S2,
    Gate,
    AB,
    Mid,
    SMid,
    Origins,
    Experts,
    Peers,
    Ready,
    Domains,
    DY,
    SDY,
    XT,
    SXT,
    DYT,
    SDYT,
    UT,
    SUT,
    DAT,
    SDAT,
    Partial,
    Ends,
    DW1,
    DW2,
    Blocks,
    E: tl.constexpr,
    H: tl.constexpr,
    INTER: tl.constexpr,
    CAP: tl.constexpr,
    OUT: tl.constexpr,
    DG: tl.constexpr,
    SF_OFF: tl.constexpr,
    G_OFF: tl.constexpr,
    TOP: tl.constexpr,
    BACK: tl.constexpr,
    SAVE: tl.constexpr,
    WAVE: tl.constexpr,
    POWER2: tl.constexpr,
    Routes,
    Y,
    DGate,
    FirstA,
    SecondA,
    Tokens,
    Rank: tl.constexpr,
    World: tl.constexpr,
    SIGNAL: tl.constexpr,
    MASKS: tl.constexpr,
):
    # A wave issues all producer tiles before consumer tiles; later CTAs can
    # start FC2 (FC1 dGrad in backward) once their own token tile is ready.
    # A cooperative grid makes every CTA eligible to progress while peers wait.
    fc1 = (RawW1, RawHigh1, W1, High1, S1)
    fc2 = (RawW2, RawHigh2, W2, High2, S2)
    first: tl.constexpr = INTER // 128
    second: tl.constexpr = H // 128
    if Blocks is None:
        # Graph buffers allow all routes to land here. Schedule only live panels.
        Blocks = tl.load(Ends + E - 1) // 128
    grid_size = tl.num_programs(0)
    ij = tl.arange(0, 128)
    nmath = Blocks * (first + second)
    # Pull compact row packets over NVLink. Publish each M128 panel when
    # every channel block is resident. In BWD, the same loads feed dW's
    # separate per-channel, 128-token quantization.
    pulls = Blocks * second
    for ticket in range(tl.program_id(0), pulls, grid_size):
        m = ticket // second
        r = m * 128 + ij
        n = ticket % second * 128 + ij
        orig = tl.load(Origins + r)
        peer = tl.load(Peers + tl.maximum(orig, 0) // CAP)
        slot = tl.maximum(orig, 0) % CAP
        tok = slot // TOP
        src = peer.to(tl.pointer_type(tl.uint8)) + tok.to(tl.int64) * H
        data = tl.load(src[:, None] + n[None, :], orig[:, None] >= 0, 0).to(tl.float8e4nv, bitcast=True)
        sf = tl.load(
            (peer + SF_OFF).to(tl.pointer_type(tl.float32)) + tok * second + ticket % second, orig >= 0, 1.0
        )
        off = r[:, None].to(tl.int64) * H + n[None, :]
        idx = r * second + ticket % second
        if BACK:
            tl.store(DY + off, data)
            tl.store(SDY + idx, sf)
            _store_cols(DYT, SDYT, m, n, data.to(tl.float32) * sf[:, None], H)
            x = tl.load(X + off).to(tl.float32) * tl.load(SX + idx)[:, None]
            _store_cols(XT, SXT, m, n, x, H)
        else:
            tl.store(X + off, data)
            tl.store(SX + idx, sf)
            if ticket % second == 0:
                g = tl.load((peer + G_OFF).to(tl.pointer_type(tl.float32)) + slot, orig >= 0, 0.0)
                tl.store(Gate + r, g)
        _async_fence()
        tl.debug_barrier()
        tl.atomic_add(Ready + Blocks + m, 1, sem="acq_rel", scope="gpu")
    if Domains is None:
        lane = (tl.program_id(0) - pulls % grid_size + grid_size) % grid_size
        width = grid_size
        f, s, fo, so = first, second, 0, 0
    else:
        # Number the resident CTAs by their actual SM's balanced die group.
        # Counting the launched CTAs also handles partial occupancy on a die.
        sm = tl.inline_asm_elementwise("mov.u32 $0, %smid;", "=r", [], dtype=tl.uint32, is_pure=True, pack=1)
        home = tl.load(Domains + sm).to(tl.int32)
        group_counts = Ready + 2 * Blocks + E
        lane = tl.atomic_add(group_counts + home, 1, sem="relaxed")
        tl.atomic_add(group_counts + 2, 1, sem="acq_rel")
        _wait(group_counts + 2, grid_size)
        width = tl.load(group_counts + home, volatile=True)
        split = width != grid_size
        flo: tl.constexpr = (first + 1) // 2
        slo: tl.constexpr = (second + 1) // 2
        fo = tl.where(split & (home != 0), flo, 0)
        so = tl.where(split & (home != 0), slo, 0)
        f = tl.where(split, tl.where(home == 0, flo, first - flo), first)
        s = tl.where(split, tl.where(home == 0, slo, second - slo), second)
    wave_tasks = WAVE * (f + s)
    for ticket in range(lane, Blocks * (f + s), width):
        wave = ticket // tl.maximum(1, wave_tasks) * WAVE
        live = tl.minimum(Blocks - wave, WAVE)
        local = ticket % tl.maximum(1, wave_tasks)
        if Domains is None:
            idx = local
        else:
            consume = local - live * f
            idx = tl.where(
                local < live * f,
                local // tl.maximum(1, f) * first + fo + local % tl.maximum(1, f),
                live * first + consume // tl.maximum(1, s) * second + so + consume % tl.maximum(1, s),
            )
        if idx < live * first:
            m = wave + idx // first
            r = m * 128 + ij
            n = idx % first * 128 + ij
            e = tl.load(Experts + m)
            _wait(Ready + Blocks + m, second)
            g = tl.load(Gate + r, cache_modifier=".cg")
            aboff = r[:, None].to(tl.int64) * (2 * INTER) + n[None, :]
            if BACK:
                du = (
                    _mm(DY, FirstA, SDY, fc2, e, r, n, INTER, H, True, False, POWER2)
                    .to(tl.bfloat16)
                    .to(tl.float32)
                )
                a = tl.load(AB + aboff).to(tl.float32)
                b = tl.load(AB + aboff + INTER).to(tl.float32)
            else:
                a, b = _mm(X, FirstA, SX, fc1, e, r, n, 2 * INTER, H, False, True, POWER2, True)
                a = a.to(tl.bfloat16).to(tl.float32)
                b = b.to(tl.bfloat16).to(tl.float32)
                if SAVE:
                    tl.store(AB + aboff, a)
                    tl.store(AB + aboff + INTER, b)
            sig, silu, raw, u = _swiglu(a, b, g)
            if BACK:
                da = ((du * g[:, None] * b) * (sig * (1.0 + a * (1.0 - sig)))).to(tl.bfloat16).to(tl.float32)
                db = (du * g[:, None] * silu).to(tl.bfloat16).to(tl.float32)
                _store_rows(Mid, SMid, r, n, da, 2 * INTER)
                _store_rows(Mid, SMid, r, n + INTER, db, 2 * INTER)
                _store_cols(DAT, SDAT, m, n, da, 2 * INTER)
                _store_cols(DAT, SDAT, m, n + INTER, db, 2 * INTER)
                _store_cols(UT, SUT, m, n, u, INTER)
                tl.store(Partial + r * (INTER // 128) + idx % first, tl.sum(du * raw, 1))
            else:
                _store_rows(Mid, SMid, r, n, u, INTER)
            _async_fence()
            tl.debug_barrier()
            tl.atomic_add(Ready + m, 1, sem="acq_rel", scope="gpu")
            if BACK:
                tl.atomic_add(Ready + 2 * Blocks + e, 1, sem="acq_rel", scope="gpu")
        else:
            cidx = idx - live * first
            m = wave + cidx // second
            r = m * 128 + ij
            n = cidx % second * 128 + ij
            e = tl.load(Experts + m)
            _wait(Ready + m, first)
            if BACK:
                val = _mm(Mid, SecondA, SMid, fc1, e, r, n, H, 2 * INTER, True, True, POWER2)
            else:
                val = _mm(Mid, SecondA, SMid, fc2, e, r, n, H, INTER, False, False, POWER2)
            orig = tl.load(Origins + r)
            peer = tl.load(Peers + tl.maximum(orig, 0) // CAP)
            if BACK and cidx % second == 0:
                j = tl.arange(0, MASKS[0])
                g = tl.sum(tl.load(Partial + r[:, None] * first + j[None, :], j[None, :] < first, 0), 1)
                tl.store((peer + DG).to(tl.pointer_type(tl.float32)) + orig % CAP, g, orig >= 0)
            dst = (peer + OUT).to(tl.pointer_type(tl.bfloat16)) + (orig % CAP).to(tl.int64) * H
            tl.store(dst[:, None] + n[None, :], val, orig[:, None] >= 0)
    if Y is not None:
        # All writes to remote return slots (including dGate) precede the
        # last CTA's system-scope publication to each source rank.
        tl.debug_barrier()
        last = tl.atomic_add(Ready + 2 * Blocks + E + 3, 1, sem="acq_rel", scope="sys")
        if last == grid_size - 1:
            dst = tl.arange(0, MASKS[1])
            peer = tl.load(Peers + dst, dst < World, 0)
            tl.atomic_xchg(
                (peer + SIGNAL).to(tl.pointer_type(tl.int32)) + Rank,
                1,
                dst < World,
                sem="release",
                scope="sys",
            )
        workers = tl.maximum(1, grid_size // 4) if BACK else grid_size
        if tl.program_id(0) < workers:
            local = tl.load(Peers + Rank)
            for peer in tl.static_range(World):
                flag = (local + SIGNAL).to(tl.pointer_type(tl.int32)) + peer
                while tl.atomic_add(flag, 0, sem="acquire", scope="sys") == 0:
                    pass
            for task in range(tl.program_id(0), tl.cdiv(Tokens, 8) * tl.cdiv(H, 512), workers):
                _reduce_tile(
                    (local + OUT).to(tl.pointer_type(tl.bfloat16)),
                    (local + DG).to(tl.pointer_type(tl.float32)),
                    Routes,
                    Y,
                    DGate,
                    task,
                    Tokens,
                    TOP,
                    H,
                    E * World,
                    BACK,
                    MASKS[2],
                    512,
                )
    if BACK:
        # Continue the same raster with dW2 then dW1. Each dW waits only for
        # the producer rows contributing to its expert's K reduction.
        ntwo: tl.constexpr = (H // 128) * (INTER // _dw_cols(INTER))
        none: tl.constexpr = (2 * INTER // 128) * (H // _dw_cols(H))
        start = (tl.program_id(0) - (pulls + nmath) % grid_size + grid_size) % grid_size
        for task in range(start, E * (ntwo + none), grid_size):
            if task < E * ntwo:
                e = task // ntwo
                _dw_tile(DYT, SDYT, UT, SUT, Ends, DW2, Ready + 2 * Blocks, e, task % ntwo, H, INTER, first)
            else:
                idx = task - E * ntwo
                e = idx // none
                _dw_tile(
                    DAT, SDAT, XT, SXT, Ends, DW1, Ready + 2 * Blocks, e, idx % none, 2 * INTER, H, first
                )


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


@triton.jit
def _dw_tile(
    A, SA, B, SB, Ends, Out, Ready, e, tile, N: tl.constexpr, K: tl.constexpr, required: tl.constexpr
):
    BM: tl.constexpr = 128
    BN: tl.constexpr = _dw_cols(K)
    begin = tl.load(Ends + e - 1, e > 0, 0) // 128
    end = tl.load(Ends + e) // 128
    m = tile // (K // BN) * BM + tl.arange(0, BM)
    n = tile % (K // BN) * BN + tl.arange(0, BN)
    k = tl.arange(0, 256)
    scale_group = tl.arange(0, 8) // 4
    acc = tl.full((BM, BN), 0, tl.float32)
    _wait(Ready + e, (end - begin) * required)
    for block in tl.range(begin, end, 2, num_stages=2):
        x = block.to(tl.int64) + k // 128
        a = tl.load(A + (x[None, :] * N + m[:, None]) * 128 + k[None, :] % 128, x[None, :] < end, 0.0)
        b = tl.load(B + (x[None, :] * K + n[:, None]) * 128 + k[None, :] % 128, x[None, :] < end, 0.0)
        z = block.to(tl.int64) + scale_group
        sa = (
            tl.load(SA + z[None, :] * N + m[:, None], z[None, :] < end, 1.0).to(tl.uint32, bitcast=True) >> 23
        ).to(tl.uint8)
        sb = (
            tl.load(SB + z[None, :] * K + n[:, None], z[None, :] < end, 1.0).to(tl.uint32, bitcast=True) >> 23
        ).to(tl.uint8)
        acc = tl.dot_scaled(a, sa, "e4m3", tl.trans(b), sb, "e4m3", acc)
    tl.store(Out + (e.to(tl.int64) * N + m[:, None]) * K + n[None, :], acc)


def reduce_slots(routes, values, gates, experts, hidden, backward):
    n, k = routes.shape
    y = torch.empty((n, hidden), device=routes.device, dtype=torch.bfloat16)
    dg = torch.empty_like(routes, dtype=torch.float32) if backward else None
    if n:
        _combine[(triton.cdiv(n, 8) * triton.cdiv(hidden, 512),)](
            values, gates, routes, y, dg, n, k, hidden, experts, backward, triton.next_power_of_2(k), 512
        )
    return y, dg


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
        self.max_rows = triton.cdiv(self.world * slots + self.owned * 127, 128) * 128
        if self.world * slots >= 2**31 or self.max_rows >= 2**31:
            raise ValueError("FP8 routing indices exceed int32 range")
        self.sf = self.cap * hidden
        self.g = self.sf + self.cap * (hidden // 128) * 4
        self.origin = self.g + slots * 4
        self.out = triton.cdiv(self.origin + self.max_rows * 4, 128) * 128
        self.dg = self.out + slots * hidden * 2
        device = stream.device
        allocator = symm if self.world > 1 else torch
        self.flag = self.dg + slots * 4
        self.buffer = allocator.empty(self.flag + self.world * 4, dtype=torch.uint8, device=device)
        self.handle = symm.rendezvous(self.buffer, group=group) if self.world > 1 else None
        self.peers = torch.tensor(
            self.handle.buffer_ptrs if self.handle else [self.buffer.data_ptr()],
            dtype=torch.int64,
            device=device,
        )
        self.origins = self.buffer[self.origin : self.origin + self.max_rows * 4].view(torch.int32)

    def barrier(self):
        if self.handle is not None:
            self.handle.barrier()

    def route(self, routes):
        ordinals, bounds = _source_ordinals(routes, self.experts)
        counts = torch.empty((self.world, self.experts), device=routes.device, dtype=torch.int32)
        dist.all_gather_into_tensor(counts.view(-1), bounds.diff(), group=self.group)
        starts, prefix = torch.empty((2, self.experts), dtype=torch.int32, device=routes.device).unbind()
        ends = torch.empty(self.owned, dtype=torch.int32, device=routes.device)
        _plan_routes[(self.world,)](
            counts,
            starts,
            prefix,
            ends,
            self.rank,
            self.owned,
            self.world,
            triton.next_power_of_2(self.world),
            min(128, triton.next_power_of_2(self.owned)),
        )
        rows = self.max_rows if torch.cuda.is_current_stream_capturing() else int(ends[-1])
        self.origins[:rows].fill_(-1)
        self.barrier()
        if routes.numel():
            _route[(triton.cdiv(routes.numel(), 256),)](
                routes,
                ordinals,
                starts,
                prefix,
                self.peers,
                routes.numel(),
                self.experts,
                self.owned,
                self.origin,
                self.rank * self.cap * self.k,
                256,
            )
        self.barrier()
        blocks = torch.arange(rows // 128, device=routes.device, dtype=torch.int32) * 128
        experts = torch.searchsorted(ends, blocks, right=True, out_int32=True).clamp_max_(self.owned - 1)
        return self.origins[:rows].clone(), ends, experts

    def stage(self, x):
        from .fp8 import FP8Tensor

        if isinstance(x, FP8Tensor) and x.data.data_ptr() % 16:
            raise ValueError("FP8 source must be 16-byte aligned")
        data = x.data if isinstance(x, FP8Tensor) else x
        n, h = data.shape
        if self.local_return:
            self.buffer[self.flag :].zero_()
        q = self.buffer[: n * h].view(torch.float8_e4m3fn).view(n, h)
        sf = self.buffer[self.sf : self.sf + n * (h // 128) * 4].view(torch.float32).view(n, h // 128)
        if isinstance(x, FP8Tensor):
            q.copy_(x.data)
            sf.copy_(x.scales)
        else:
            quantize_into(data, FP8Tensor(q, sf, (n, h)))

    def panels(self, rows, width, *, columns=False):
        device = self.stream.device
        shape = (rows // 128, width, 128) if columns else (rows, width)
        scales = (rows // 128, width) if columns else (rows, width // 128)
        return (
            torch.empty(shape, dtype=torch.float8_e4m3fn, device=device),
            torch.empty(scales, dtype=torch.float32, device=device),
        )

    def compute(self, weights, origins, ends, experts, q, sf, gate, ab, routes, *, grad=None):
        blocks = len(experts)
        back = grad is not None
        mid, smid = self.panels(blocks * 128, self.i * 2 if back else self.i)
        # Per-panel FC1/FC2 dependencies, dispatch counters, per-expert dW
        # readiness, then two domain counts, CTA registration and final publication.
        ready = torch.zeros(2 * blocks + self.owned + 4, dtype=torch.int32, device=q.device)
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
        sms = torch.cuda.get_device_properties(q.device).multi_processor_count
        wave = triton.cdiv(sms * 2, self.i // 128)

        def descriptor(matrix):
            width = matrix.shape[-1]
            rows = matrix.numel() // width
            base = matrix if rows else self.buffer[:128].view(torch.float8_e4m3fn)
            # A zero-token rank still participates in the cooperative grid.
            return TensorDescriptor(base, [max(1, rows), width], [width, 1], [128, 128])

        def spans(w):
            from .fp8 import LocalFP8Weight

            if isinstance(w, LocalFP8Weight) != self.die_affinity:
                raise ValueError("Prepared FP8 weight placement differs from the runtime")
            if self.die_affinity:
                lo, hi = w.halves
                # A straddling tile gathers rows from both mappings.
                if w.shape[-2] % (512 if w.gate else 256):
                    return lo, hi, lo, hi, w.scales
                return lo, hi, descriptor(lo), descriptor(hi), w.scales
            return w.data, None, descriptor(w.data), None, w.scales

        y = (
            torch.empty((len(routes), self.h), device=q.device, dtype=torch.bfloat16)
            if self.local_return
            else None
        )
        dg = torch.empty_like(routes, dtype=torch.float32) if back and self.local_return else None
        if blocks or back or self.local_return:
            _expert_tiles[(sms,)](
                q,
                sf,
                *spans(weights.w1),
                *spans(weights.w2),
                gate,
                ab,
                mid,
                smid,
                origins,
                experts,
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
                None if torch.cuda.is_current_stream_capturing() else blocks,
                self.owned,
                self.h,
                self.i,
                self.cap * self.k,
                self.out,
                self.dg,
                self.sf,
                self.g,
                self.k,
                back,
                ab is not None,
                wave,
                weights._power2,
                routes,
                y,
                dg,
                descriptor(dy if back else q),
                descriptor(mid),
                len(routes),
                self.rank,
                self.world,
                self.flag,
                (
                    triton.next_power_of_2(self.i // 128),
                    triton.next_power_of_2(self.world),
                    triton.next_power_of_2(self.k),
                ),
                launch_cooperative_grid=True,
                num_warps=8,
                num_stages=2,
                enable_fp_fusion=False,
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
        self.buffer[self.g : self.g + gates.numel() * 4].view(torch.float32).copy_(gates.flatten())
        origins, ends, experts = self.route(routes)
        q, sf = self.panels(len(origins), self.h)
        gate = torch.empty(len(origins), dtype=torch.float32, device=origins.device)
        ab = torch.empty((len(q), 2 * self.i), dtype=torch.bfloat16, device=q.device) if save else None
        y, _, _, _ = self.compute(weights, origins, ends, experts, q, sf, gate, ab, routes)
        tape = Tape(y)
        if save:
            tape.state = (routes.clone(), weights, origins, ends, experts, q, sf, gate, ab, weight_grad_fp32)
            tape.saved_x_bytes = 0  # No separate BF16 X checkpoint.
            tape.tensor_bytes = sum(
                t.nbytes for t in (tape.state[0], origins, ends, experts, q, sf, gate, ab)
            )
            self.last_forward_tensor_bytes = tape.tensor_bytes
            self.tapes.add(tape)
        if synchronize:
            self.stream.synchronize()
        return tape

    def backward_async(self, tape, dy):
        if tape not in self.tapes or tape.state is None:
            raise ValueError("Backward requires a live FP8 tape from this runtime")
        routes, weights, origins, ends, experts, x, sx, gate, ab, fp32 = tape.state
        if tuple(dy.shape) != (len(routes), self.h):
            raise ValueError("dY must match forward output shape")
        weights.wait(training=True)
        self.stage(dy)
        self.barrier()
        q, sy = self.panels(len(origins), self.h)
        dtype = torch.float32 if fp32 else torch.bfloat16
        dx, dg, dw1, dw2 = self.compute(
            weights, origins, ends, experts, x, sx, gate, ab, routes, grad=(q, sy, dtype)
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
        self.origins = self.handle = self.buffer = None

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
