"""Single-B300 GLM FC1 gate/up comparison. Run with python -m benchmarks.sm100.block_fp8_gemm."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from weftmoe.blackwell_fp8 import _mm


@triton.jit
def _fc1(A, RawA, SA, W, RawW, SW, Out, H: tl.constexpr, I: tl.constexpr,
         PANELS: tl.constexpr, E: tl.constexpr, FP8: tl.constexpr):
    lane = tl.arange(0, 128)
    for tile in range(tl.program_id(0), E * PANELS * (I // 128), tl.num_programs(0)):
        panel = tile // (I // 128)
        row, col = panel * 128, tile % (I // 128) * 128
        expert = panel // PANELS
        if FP8:
            gate, up = _mm(RawA, A, SA, (RawW, None, W, None, SW), expert, row + lane,
                           col + lane, 2 * I, H, False, True, True, True)
        else:
            gate = tl.full((128, 128), 0, tl.float32)
            up = tl.full((128, 128), 0, tl.float32)
            for block in tl.range(H // 128, num_stages=2):
                x = A.load([row, block * 128])
                w_gate = W.load([expert * 2 * I + col, block * 128])
                w_up = W.load([expert * 2 * I + I + col, block * 128])
                gate = tl.dot(x, tl.trans(w_gate), gate)
                up = tl.dot(x, tl.trans(w_up), up)
        dst = Out + (row + lane[:, None]).to(tl.int64) * 2 * I + col + lane[None, :]
        tl.store(dst, gate)
        tl.store(dst + I, up)


def main():
    torch.manual_seed(192)
    experts, panels, hidden, intermediate = 36, 15, 4096, 2048
    rows = experts * panels * 128
    # Small integers and power-of-two scales give exactly representable BF16
    # inputs. Vary both scale axes and gate/up without changing any operand
    # between implementations.
    x = torch.randint(-8, 9, (rows, hidden), device="cuda", dtype=torch.int8)
    w = torch.randint(-8, 9, (experts, 2 * intermediate, hidden), device="cuda", dtype=torch.int8)
    groups = hidden // 128
    ax = torch.randint(-1, 2, (128, groups), device="cuda", dtype=torch.int32)
    aw = torch.randint(-1, 2, (experts, 2 * intermediate // 128, groups), device="cuda", dtype=torch.int32)
    sx = torch.exp2(ax.float()).T.contiguous().repeat(rows // 128, 1)
    sw = torch.exp2(aw.float())
    xb = x.bfloat16()
    xb.view(-1, 128, groups, 128).mul_(torch.exp2(ax.float()).bfloat16()[None, :, :, None])
    wb = w.bfloat16()
    wb.view(experts, -1, 128, groups, 128).mul_(sw.bfloat16()[:, :, None, :, None])
    out = torch.empty((rows, 2 * intermediate), device="cuda", dtype=torch.bfloat16)
    ends = torch.arange(1, experts + 1, device="cuda", dtype=torch.int32) * (panels * 128)
    probes = []
    for expert in (0, experts - 1):
        start = expert * panels * 128 + 129
        for col in (0, intermediate):
            reference = xb[start:start + 16].float() @ wb[expert, col:col + 32].float().T
            probes.append((start, col, reference.bfloat16()))
    sms = torch.cuda.get_device_properties(x.device).multi_processor_count

    def descriptor(t):
        return TensorDescriptor(t, [t.numel() // hidden, hidden], [hidden, 1], [128, 128])

    for label in ("Weft FP8", "same-raster BF16", "PyTorch grouped BF16", "PyTorch grouped MXFP8"):
        fp8 = label in ("Weft FP8", "PyTorch grouped MXFP8")
        a, b = (x.to(torch.float8_e4m3fn), w.to(torch.float8_e4m3fn)) if fp8 else (xb, wb)
        if label == "PyTorch grouped MXFP8":
            # Native MXFP8 consumes a 32x4x4 swizzle within each M128/K128
            # scale tile. Repeat the logical K128 exponent across four K32s.
            def pack(exps):
                tile = (exps + 127).to(torch.uint8).reshape(-1, 4, 32, groups)
                return tile.permute(0, 3, 2, 1).unsqueeze(-1).expand(-1, -1, -1, -1, 4).contiguous()

            sa = pack(ax).repeat(rows // 128 + experts, 1, 1, 1, 1).view(-1, hidden // 32)
            sb = pack(aw.repeat_interleave(128, dim=1)).view(experts, -1)
            sa, sb = sa.view(torch.float8_e8m0fnu), sb.view(torch.float8_e8m0fnu)

            def run():
                return torch._scaled_grouped_mm(a, b.mT, sa, sb, offs=ends, out_dtype=torch.bfloat16)
        elif label == "PyTorch grouped BF16":
            def run():
                return torch._grouped_mm(a, b.mT, offs=ends, out_dtype=torch.bfloat16)
        else:
            a_map, b_map = descriptor(a), descriptor(b)

            def run():
                _fc1[(sms,)](a_map, a, sx, b_map, b, sw, out, hidden, intermediate, panels, experts,
                             fp8, num_warps=8, enable_fp_fusion=False)
                return out

        result = run()
        for start, col, reference in probes:
            torch.testing.assert_close(result[start:start + 16, col:col + 32], reference, atol=0, rtol=0)
        torch.cuda.synchronize()
        ms = triton.testing.do_bench_cudagraph(run, rep=40, return_mode="median")
        print(f"{label:22s} {ms:.3f} ms  {4 * rows * intermediate * hidden / ms / 1e9:.0f} TFLOP/s")


if __name__ == "__main__":
    main()
