"""Pointwise work for the local BF16 shared branch."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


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
