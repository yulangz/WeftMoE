"""EP1 or EP8 backward verification with disjoint, padded and reversed main_grad views."""

import os

import torch
import torch.distributed as dist

from weftmoe.runtime import TensorRuntime


@torch.no_grad()
def check(h, i):
    world, rank = dist.get_world_size(), dist.get_rank()
    n, k, owned = 253, 4, 4
    rt = TensorRuntime(group=dist.group.WORLD, experts=world * owned, top_k=k, hidden=h, intermediate=i,
                       max_tokens=n, max_rows=n * k * world + owned * 128, max_saved=2,
                       training=True, precision="bf16", batch_invariant=True)
    torch.manual_seed(271 + rank)

    def mat(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda") * .03

    prepared = rt.prepare_training_weights(mat(owned, 2 * i, h), mat(owned, h, i))
    for dtype in (torch.float32, torch.bfloat16):
        # A guard on both sides detects writes to padding and the odd 128-column tail.
        storage = [torch.full((owned, rows * cols + 32), 13., device="cuda", dtype=dtype)
                   for rows, cols in ((2 * i, h), (h, i))]
        views = [t[j, 16:-16].view(-1, width) for t, width in zip(storage, (h, i)) for j in reversed(range(owned))]
        expected = [v.clone() for v in views]
        for step, overwrite in enumerate((False, False, True, False, False)):
            if step == 4:
                for target in (*views, *expected):
                    target.zero_()
            x, dy = mat(n, h), mat(h, n).T
            ids = (torch.arange(k, device="cuda", dtype=torch.int32) + (step % world) * owned).repeat(n, 1)
            ids[::3, 0] = -1
            if step == 1:
                ids.fill_(-1)
            g = torch.rand(n, k, device="cuda").softmax(-1)

            def run(**kwargs):
                return rt.backward_async(rt.forward_async(x, ids, g, *prepared), dy, **kwargs)

            ref_x, ref_g, w1, w2 = run()
            for ref, grad in zip(expected, (*w1.unbind(), *w2.unbind()), strict=True):
                ref.copy_(grad) if overwrite else ref.add_(grad)
            versions = [v._version for v in views]
            dx, dg, a, b = run(main_grads=views, overwrite=overwrite)
            assert a is None and b is None and all(v._version > j for v, j in zip(views, versions))
            errors = [torch.count_nonzero(x != y) for x, y in zip([dx, dg, *views], [ref_x, ref_g, *expected])]
            errors.extend((t[:, :16] != 13).sum() + (t[:, -16:] != 13).sum() for t in storage)
            errors = torch.stack(errors)
            dist.all_reduce(errors)
            assert not errors.any(), (dtype, step, errors.cpu().tolist())
            assert not rt.native.usage()["notify_slots_in_use"]
        if rank == 0:
            print("GRADIENT_ADD_PASS", world, dtype, h, i, flush=True)
    rt.close()


if __name__ == "__main__":
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=device)
    check(2048, 512)
    if os.getenv("TEST_ODD_TILE"):
        check(2048, 384)
    dist.destroy_process_group()
