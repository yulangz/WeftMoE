"""Single-node SM103 routed dW comparison against the original materialized outputs."""

import argparse
import os
from types import SimpleNamespace

import torch
import torch.distributed as dist

from weftmoe.gradient_add import UnsupportedDestinations
from weftmoe.runtime import TensorRuntime


@torch.no_grad()
def check(precision, h, dw_dtype):
    world, rank = dist.get_world_size(), dist.get_rank()
    n, k, owned, i = 253, 2, 4, 384
    rt = TensorRuntime(group=dist.group.WORLD, experts=world * owned, top_k=k, hidden=h, intermediate=i,
                       max_tokens=n, max_rows=n * k * world + owned * 128, max_saved=1, training=True,
                       precision=precision, fp8_workspace=precision == "fp8")
    torch.manual_seed(271 + rank)

    def mat(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * .03

    weights = rt.prepare_training_weights(mat(owned, 2 * i, h), mat(owned, h, i))
    x, dy = mat(n, h), mat(n, h)
    # Each source sends to the next rank. Expert 1 receives a full tile and a tail.
    ids = torch.tensor([1, 0], dtype=torch.int32, device="cuda").repeat(n, 1)
    ids += ((rank + 1) % world) * owned
    ids[::3, 1] = -1
    gates = torch.rand(n, k, device="cuda").softmax(-1)

    if precision == "fp8" and h % 256 == 0:
        from weftmoe import shared_expert as se
        from weftmoe.blackwell_cutlass import combine_groups

        # Checkpoint's first pass has no tape. The FP8 combine warps can
        # stripe the routed output while the shared FC2 finishes separately.
        rows = 17
        args = x[:rows], ids[:rows], gates[:rows], weights
        routed = rt.forward_fp8(*args, retain_backward_state=False).output
        pair = mat(2 * i, h), mat(h, i)
        trace = torch.zeros(se.trace_size(rt.native, rows, rt.native.tile_m(rows)),
                            device=x.device, dtype=torch.int64)
        shared = se.SharedBuffers(rt, x[:rows], pair, retain=False, trace=trace)
        tape = rt.forward_fp8(*args, retain_backward_state=False, shared=shared)
        assert tape.state is None and trace[4].item() == combine_groups(rows, h) > 1
        torch.testing.assert_close(tape.output, routed, rtol=0, atol=0)
        expected = se.dense(x[:rows], *pair).float()
        error = (shared.output.float() - expected).norm() / expected.norm().clamp_min(1e-20)
        dist.all_reduce(error, op=dist.ReduceOp.MAX)
        assert error <= .025, error

    def forward():
        if precision == "fp8":
            return rt.forward_fp8(x, ids, gates, weights, synchronize=False, weight_grad_dtype=dw_dtype)
        return rt.forward_async(x, ids, gates, *weights)

    ref_x, ref_g, w1, w2 = rt.native.backward_async(forward(), dy)
    assert w1.dtype == w2.dtype == dw_dtype
    grads = (*w1.unbind(), *w2.unbind())
    for dtype in (torch.float32, torch.bfloat16):
        stores = [torch.full((owned, rows * cols + 32), 13., device="cuda", dtype=dtype)
                  for rows, cols in ((2 * i, h), (h, i))]
        views = [t[j, 16:-16].view(-1, width) for t, width in zip(stores, (h, i)) for j in reversed(range(owned))]
        expected = [v.clone() for v in views]
        cases = [(False, False), (True, False), (False, False)]
        if dw_dtype == torch.bfloat16:
            cases.extend([(False, True), (True, True)])
        for step, (overwrite, remote) in enumerate(cases):
            tape = forward()
            if step == 0:
                try:
                    rt.native.backward_async(tape, dy, main_grads=views[:-1])
                except UnsupportedDestinations:
                    assert tape.state is not None
                else:
                    raise AssertionError("Missing target accepted")
            if remote:
                # Simulate the owner with local storage. The sender must never add
                # the current contribution to either the mailbox or its own view.
                mailbox = torch.full((3 * h * i + 32,), 17., device="cuda", dtype=torch.bfloat16)
                payload = mailbox[16:-16]
                table = torch.tensor([0, payload.data_ptr(), 0, 0], device="cuda", dtype=torch.int64)
                tape.transfer = SimpleNamespace(_mailboxes=table)
            versions = [v._version for v in views]
            dx, dg, a, b = rt.native.backward_async(tape, dy, main_grads=views, overwrite=overwrite)
            assert a is b is None and tape.state is None
            assert all(v._version > old for v, old in zip(views, versions))
            for j, (ref, grad) in enumerate(zip(expected, grads, strict=True)):
                if remote and j % owned == 1:
                    continue
                ref.copy_(grad) if overwrite else ref.add_(grad)
            pairs = [(dx, ref_x), (dg, ref_g), *zip(views, expected)]
            if remote:
                pairs.extend([(payload[:2 * h * i].view_as(w1[1]), w1[1]),
                              (payload[2 * h * i:].view_as(w2[1]), w2[1])])
            errors = [((actual != ref) | ~torch.isfinite(ref)).sum() for actual, ref in pairs]
            errors.extend((t[:, :16] != 13).sum() + (t[:, -16:] != 13).sum() for t in stores)
            errors.extend((w[1] == 0).all().long() for w in (w1, w2))
            if remote:
                errors.append((mailbox[:16] != 17).sum() + (mailbox[-16:] != 17).sum())
            errors = torch.stack(errors)
            dist.all_reduce(errors)
            assert not errors.any(), (precision, h, dw_dtype, dtype, step, errors.cpu().tolist())
        if rank == 0:
            print("LOWP_GRADIENT_ADD_PASS", world, precision, h, dw_dtype, dtype, flush=True)
    rt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--precision", choices=("fp8", "nvfp4"), required=True)
    parser.add_argument("--narrow", action="store_true", help="FP8 H=1920 instead of H=2048")
    parser.add_argument("--fp32-dw", action="store_true", help="Retain FP32 FP8 contributions")
    args = parser.parse_args()
    if args.precision != "fp8" and (args.narrow or args.fp32_dw):
        parser.error("--narrow and --fp32-dw require fp8")
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    try:
        check(args.precision, 1920 if args.narrow else 2048, torch.float32 if args.fp32_dw else torch.bfloat16)
    finally:
        dist.destroy_process_group()
