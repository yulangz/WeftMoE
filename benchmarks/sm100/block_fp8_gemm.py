"""Single-B300 GLM FC1 gate/up comparison. Run with python -m benchmarks.sm100.block_fp8_gemm."""

import torch
import triton
import triton.language as tl
from triton.tools.tensor_descriptor import TensorDescriptor

from weftmoe.blackwell_cutlass import _compile


def _fp8_fc1(a, b, sa, sb, out, experts, panels, hidden, intermediate, sms):
    # Exercise the routed kernel's 2-SM tile, including both 64-channel gate/up loads.
    code = """
#include "fused/impls/block_fp8.cuh"
using namespace weftmoe::sm100;
using namespace weftmoe::sm100::block_fp8;
using Tile = Storage<128, false>;
constexpr int stages = Tile::stages;
struct BenchSchedule {
    using task_info_t = sched::TaskInfo;
    int next = blockIdx.x / 2;
    __device__ bool get_next_task(task_info_t &t) {
        constexpr int cols = NUM_I / 128;
        if (next >= NUM_E * NUM_P * cols)
            return false;
        unsigned m = next / cols;
        t = {sched::BlockPhase::Linear1,
             m / NUM_P,
             m % NUM_P,
             unsigned(next % cols),
             m,
             128,
             2 * NUM_I,
             NUM_H};
        next += gridDim.x / 2;
        return true;
    }
};
extern "C" __global__ __launch_bounds__(512, 1) void fc1(Args a, Sizes z, const __grid_constant__ Maps maps) {
    extern __shared__ __align__(1024) unsigned char buf[];
    auto &s = *reinterpret_cast<Tile *>(buf);
    unsigned tid = threadIdx.x, warp = tid / 32;
    if (tid < stages) {
        s.full_barriers[tid].init(4);
        s.empty_barriers[tid].init(1);
    }
    if (tid < 2) {
        s.tmem_full_barriers[tid].init(1);
        s.tmem_empty_barriers[tid].init(512);
    }
    cutlass::arch::fence_barrier_init();
    cute::cluster_sync();
    if (warp == 8)
        cute::TMEM::Allocator2Sm().allocate(512, &s.tmem);
    cute::cluster_sync();
    BenchSchedule sched;
    BenchSchedule::task_info_t t;
    if (warp == 4 || warp == 5) {
        unsigned stage = 0, phase = 0;
        while (sched.get_next_task(t))
            for (int k = 0; k < NUM_H / 128; ++k) {
                s.empty_barriers[stage].wait(phase ^ 1);
                load<false, NUM_H, NUM_I>(s, maps, a, t, k, stage, warp == 5, t.pool_block_idx * 128,
                                          t.pool_block_idx);
                __syncwarp();
                if (++stage == stages) {
                    stage = 0;
                    phase ^= 1;
                }
            }
    } else if (warp == 6 && !side()) {
        expert_gemm<ExpertFormat::BlockFP8, 128, 128, stages>(sched, s, s);
    } else if (warp >= 8) {
        unsigned iter = 0;
        while (sched.get_next_task(t)) {
            unsigned acc = iter % 2;
            s.tmem_full_barriers[acc].wait((iter++ / 2) & 1);
            ptx::tcgen05_after_thread_sync();
            read_gradient_tile<false, 128>(s.output, acc, 64, warp % 4, tid % 32, 1.f, (warp - 8) / 4 * 64);
            ptx::tcgen05_before_thread_sync();
            s.tmem_empty_barriers[acc].arrive(0u);
            ptx::sync_aligned(256, 1);
            for (int j = tid - 256; j < 16384; j += 256) {
                int r = j / 128, c = j % 128;
                a.ab[(int64_t(t.pool_block_idx) * 128 + r) * 2 * NUM_I + t.n_cluster_idx * 128 + side() * 64 +
                     (c / 16) * 8 + c % 8 + ((c % 16) / 8) * NUM_I] =
                    *reinterpret_cast<const BF *>(s.output + expert_output_offset<128>(r, c));
            }
            ptx::sync_aligned(256, 1);
        }
    }
    cute::cluster_sync();
    if (warp == 8)
        cute::TMEM::Allocator2Sm().free(s.tmem, 512);
}
"""
    for key, value in zip(("NUM_E", "NUM_P", "NUM_H", "NUM_I"), (experts, panels, hidden, intermediate)):
        code = code.replace(key, str(value))
    kernel = _compile(code, a.device.index, 229376, sms)
    ptrs = [0] * 36
    for idx, tensor in ((0, a), (1, sa), (2, b), (4, sb), (9, out)):
        ptrs[idx] = tensor.data_ptr()

    def run():
        kernel.block_fp8(ptrs, [0] * 10 + [128, len(a) // 128, 0], hidden, intermediate, experts, len(a), False,
                         torch.cuda.current_stream(a.device).cuda_stream)
        return out
    return run


@triton.jit
def _bf16_fc1(A, W, Out, H: tl.constexpr, I: tl.constexpr, PANELS: tl.constexpr, E: tl.constexpr):
    lane = tl.arange(0, 128)
    for tile in range(tl.program_id(0), E * PANELS * (I // 128), tl.num_programs(0)):
        panel = tile // (I // 128)
        row, col = panel * 128, tile % (I // 128) * 128
        expert = panel // PANELS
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

    for label in ("Weft FP8", "Triton BF16 M128/N128", "PyTorch grouped BF16", "PyTorch grouped MXFP8"):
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
        elif label == "Weft FP8":
            sf = (ax.T.contiguous().reshape(groups, 4, 32).transpose(1, 2) + 127) * 0x01010101
            packed_sx = sf.contiguous().repeat(rows // 128, 1, 1)
            run = _fp8_fc1(a, b, packed_sx, sw, out, experts, panels, hidden, intermediate, sms)
        else:
            a_map, b_map = descriptor(a), descriptor(b)

            def run():
                _bf16_fc1[(sms,)](a_map, b_map, out, hidden, intermediate, panels, experts,
                                  num_warps=8, enable_fp_fusion=False)
                return out

        result = run()
        for start, col, reference in probes:
            torch.testing.assert_close(result[start:start + 16, col:col + 32], reference, atol=0, rtol=0)
        torch.cuda.synchronize()
        ms = triton.testing.do_bench_cudagraph(run, rep=40, return_mode="median")
        print(f"{label:22s} {ms:.3f} ms  {4 * rows * intermediate * hidden / ms / 1e9:.0f} TFLOP/s")


if __name__ == "__main__":
    main()
