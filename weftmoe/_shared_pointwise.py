"""Pointwise work for the local BF16 shared branch."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _linear(X, W, Y, rows, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
            BK: tl.constexpr):
    row = tl.program_id(0) * BM + tl.arange(0, BM)
    col = tl.program_id(1) * BN + tl.arange(0, BN)
    inner = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, BK):
        left = tl.load(X + row[:, None].to(tl.int64) * K + start + inner[None, :], row[:, None] < rows, 0.)
        right = tl.load(W + col[:, None] * K + start + inner[None, :])
        acc = tl.dot(left, tl.trans(right), acc)
    tl.store(Y + row[:, None].to(tl.int64) * N + col[None, :], acc, row[:, None] < rows)


@triton.jit
def _gate_score(X, W, Y, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    data = tl.load(X + row * H + col, col < H, 0.).to(tl.float32)
    weights = tl.load(W + col, col < H, 0.).to(tl.float32)
    tl.store(Y + row, tl.sum(data * weights, 0))


class InvariantLinear(torch.autograd.Function):
    """Fixed-K reduction for dense TP1 projections, including single-token decode."""

    @staticmethod
    def forward(ctx, hidden, weight):
        rows, width = hidden.shape
        out = weight.shape[0]
        ctx.save_for_backward(hidden, weight)
        result = hidden.new_empty(rows, out)
        if rows and out == 1:
            _gate_score[(rows,)](hidden, weight, result, width, triton.next_power_of_2(width))
        elif rows:
            _linear[(triton.cdiv(rows, 128), out // 128)](hidden, weight, result, rows, out, width, 128, 128, 64,
                                                           num_warps=4, num_stages=3)
        return result

    @staticmethod
    def backward(ctx, grad):
        hidden, weight = ctx.saved_tensors
        return grad @ weight, grad.T @ hidden


@triton.jit
def _gated(R, S, Score, Y, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, B)
    off = row.to(tl.int64) * H + cols
    r = tl.load(R + off, cols < H, 0).to(tl.float32)
    s = tl.load(S + off, cols < H, 0).to(tl.float32)
    score = tl.load(Score + row).to(tl.float32)
    # The reference rounds the product before adding it to the routed result.
    tl.store(Y + off, r + (s * score).to(tl.bfloat16).to(tl.float32), cols < H)


@triton.jit
def _gate_grad(DY, S, Score, DS, DScore, stride, inner, H: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, B)
    off = row * H + cols
    dy = tl.load(DY + row * stride + cols * inner, cols < H, 0).to(tl.float32)
    s = tl.load(S + off, cols < H, 0).to(tl.float32)
    score = tl.load(Score + row).to(tl.float32)
    tl.store(DS + off, dy * score, cols < H)
    product = (dy * s).to(tl.bfloat16).to(tl.float32)
    tl.store(DScore + row, tl.sum(product, 0))


class GatedMerge(torch.autograd.Function):
    @staticmethod
    def forward(ctx, routed, shared, score):
        n, h = routed.shape
        y = torch.empty_like(routed)
        _gated[(n,)](routed, shared, score, y, h, triton.next_power_of_2(h), enable_fp_fusion=False)
        ctx.save_for_backward(shared, score)
        return y

    @staticmethod
    def backward(ctx, dy):
        shared, score = ctx.saved_tensors
        n, h = shared.shape
        ds, dscore = torch.empty_like(shared), torch.empty_like(score)
        _gate_grad[(n,)](dy, shared, score, ds, dscore, *dy.stride(), h, triton.next_power_of_2(h))
        return dy, ds, dscore


class MegatronGatedMerge(GatedMerge):
    @staticmethod
    def backward(ctx, dy):
        # Match the ATen sum-to-size tree for the replicated gate parameter.
        # Even one BF16 ULP of dscore can change an upstream top-k after Muon.
        shared, score = ctx.saved_tensors
        return dy, dy * score, (dy * shared).sum(-1, keepdim=True)


@triton.jit
def _activation_grad(AB, DU, DAB, WIDTH: tl.constexpr, B: tl.constexpr, FUSED: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, B)
    off = row * (2 * WIDTH) + col
    a = tl.load(AB + off, col < WIDTH, 0).to(tl.float32)
    b = tl.load(AB + off + WIDTH, col < WIDTH, 0).to(tl.float32)
    du = tl.load(DU + row * WIDTH + col, col < WIDTH, 0).to(tl.float32)
    sigmoid = tl.sigmoid(a)
    if FUSED:
        silu = a / (1.0 + libdevice.exp(-a))
        da = du * sigmoid * (1.0 + a * (1.0 - sigmoid)) * b
    else:
        silu = (a * sigmoid).to(tl.bfloat16).to(tl.float32)
        da = (du * b).to(tl.bfloat16).to(tl.float32) * sigmoid * (1.0 + a * (1.0 - sigmoid))
    tl.store(DAB + off, da, col < WIDTH)
    tl.store(DAB + off + WIDTH, du * silu, col < WIDTH)


def activation_grad(ab, du, *, fused_activation=False):
    n, width = du.shape
    dab = torch.empty_like(ab)
    _activation_grad[(n,)](ab, du, dab, width, triton.next_power_of_2(width), fused_activation)
    return dab
