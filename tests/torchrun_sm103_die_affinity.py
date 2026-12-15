"""Compare both SM103 locality modes on the same routes, weights and gradients."""

import os
import warnings

import torch
import torch.distributed as dist

from torchrun_sm100_training_invariance import batch, different_bits, forward
from weftmoe.blackwell import prepare_bf16_weights
from weftmoe.blackwell_locality import _native, enabled, mapping
from weftmoe.fp8 import prepare_fp8_weights
from weftmoe.nvfp4 import prepare_nvfp4_weights
from weftmoe.runtime import TensorRuntime, moe


def supported_on_all_ranks():
    ready = torch.tensor(int(enabled()), device="cuda")
    dist.all_reduce(ready, op=dist.ReduceOp.MIN)
    if not ready.item():
        if not dist.get_rank():
            print("SKIP: requires working SM103 locality domains on every rank")
        return False
    return True


def inject_peer_failure():
    """Simulate one unavailable GPU after verifying the rest can use affinity."""
    from weftmoe import blackwell_locality

    if dist.get_world_size() < 2:
        print("SKIP: peer failure requires multiple ranks")
        return False
    os.environ.pop("WEFTMOE_SM103_DIE_AFFINITY", None)
    if not supported_on_all_ranks():
        return False
    if dist.get_rank() == dist.get_world_size() - 1:
        def fail(device):
            raise RuntimeError("injected SM topology failure")

        blackwell_locality._probe_failure.cache_clear()
        blackwell_locality.mapping = fail
    return True


def check_peer_fallback(weights, data, experts):
    from weftmoe import blackwell_locality
    from weftmoe.fp8 import FP8Tensor

    x, routes, _, dy = data

    def run(precision):
        rt = TensorRuntime(
            group=dist.group.WORLD, experts=experts, top_k=routes.size(1),
            hidden=x.size(1), intermediate=weights[1].size(2),
            max_tokens=len(x), max_rows=routes.numel() * dist.get_world_size(),
            training=True, precision=precision,
        )
        assert not rt.die_affinity and not enabled()
        packed = rt.prepare_training_weights(*weights)
        if precision == "fp8":
            assert isinstance(packed.w1, FP8Tensor) and not rt.native.die_affinity
        else:
            assert not rt.native.buffer.die_affinity
            assert all(isinstance(w.forward[0] if precision == "nvfp4" else w, torch.Tensor) for w in packed)
        tape = forward(rt, data, weights, packed)
        values = tuple(t.clone() for t in (tape.output, *rt.backward(tape, dy)))
        rt.close()
        return values

    os.environ["WEFTMOE_SM103_DIE_AFFINITY"] = "0"
    expected = {p: run(p) for p in ("bf16", "fp8", "nvfp4")}
    if not inject_peer_failure():
        raise AssertionError("SM103 locality unavailable before fault injection")
    for precision, reference in expected.items():
        # Exercise the first negotiation independently for every precision.
        blackwell_locality._peer_disabled.clear()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            actual = run(precision)
        if dist.get_rank() != dist.get_world_size() - 1:
            # The local probe succeeded. The warning must explain the remote failure.
            assert any("injected SM topology failure" in str(w.message) for w in caught)
        for a, b in zip(actual, reference, strict=True):
            assert torch.isfinite(a).all() and different_bits(a, b).item() == 0
        if not dist.get_rank():
            print(f"{precision}: peer fallback matches opt-out for output and four gradients", flush=True)


def check_refresh(weights):
    from weftmoe._sglang_bf16 import _ExpertWeights

    layer = torch.nn.Module()
    layer.w13_weight, layer.w2_weight = [
        torch.nn.Parameter(w.clone(), requires_grad=False) for w in weights
    ]
    holder = _ExpertWeights(layer)
    holder.publish(layer)
    addresses = [[t.data_ptr() for t in local.halves] for local in holder.local_weights]
    holder.invalidate()
    layer.w13_weight.add_(1)
    layer.w2_weight = torch.nn.Parameter(-layer.w2_weight, requires_grad=False)
    expected = (layer.w13_weight.clone(), layer.w2_weight.clone())
    holder.publish(layer)
    for got, want in zip(holder.canonical_copy(), expected):
        assert torch.equal(got, want)
    for old, got, want in zip(
        addresses, holder.local_weights, prepare_bf16_weights(*expected)
    ):
        assert [t.data_ptr() for t in got.halves] == old
        assert all(torch.equal(a, b) for a, b in zip(got.halves, want.halves))


def check_captured_update(rt, data, weights):
    if rt.precision == "bf16":
        params = prepare_bf16_weights(*weights)
        down = params[1]

        def infer():
            return rt.inference(0, *data[:3], *params)
    else:
        packed = prepare_nvfp4_weights(*weights)
        down = packed.fc2[0]

        def infer():
            return rt.inference_nvfp4(0, *data[:3], packed)

    assert infer().count_nonzero()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = infer()
    for half in down.halves:
        half.zero_()
    graph.replay()
    assert out.count_nonzero() == 0


@torch.enable_grad()
def check_strided_dy(rt, data, weights, ready):
    x, routes, gates, dy = data
    x, gates, w1, w2 = (t.detach().requires_grad_() for t in (x, gates, *weights))
    # Transposed storage exercises a non-unit inner stride; sum supplies (0, 0).
    for upstream in (dy.T.contiguous().T, None):
        expected_dy = torch.ones_like(x) if upstream is None else upstream.contiguous()
        expected = rt.backward(rt.forward(x, routes, gates, *ready), expected_dy)
        y = moe(rt, x, routes, gates, w1, w2, prepared_weights=ready)
        if upstream is None:
            y.sum().backward()
        else:
            assert upstream.stride(1) != 1
            y.backward(upstream)
        for t, want in zip((x, gates, w1, w2), expected):
            assert different_bits(t.grad, want).item() == 0
            t.grad = None


@torch.no_grad()
def main():
    device = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", device_id=torch.device("cuda", device))
    world = dist.group.WORLD
    e, h, i, k, n = world.size() * 5, 768, 384, 4, 24
    torch.manual_seed(2306 + world.rank())
    from weftmoe.blackwell_cutlass import ExpertWorkspace
    os.environ.pop("WEFTMOE_SM103_DIE_AFFINITY", None)
    if not supported_on_all_ranks():
        dist.destroy_process_group()
        return
    try:
        ExpertWorkspace(world, e, n, k, h, i, compute_sms=2)
    except ValueError as exc:
        assert "cover both domains" in str(exc)
    else:
        raise AssertionError("An undersized physical-domain grid was accepted")
    data = batch(n, h, e, k, device)
    # Leave the last expert empty and one token completely unrouted.
    data[1].clamp_max_(e - 2)
    data[1][0].fill_(-1)
    weights = tuple(
        torch.randn(shape, device=device, dtype=torch.bfloat16) * 0.02
        for shape in ((5, 2 * i, h), (5, h, i))
    )
    for precision in ("bf16", "nvfp4"):
        expected = {}
        for affinity in (0, 1):
            if affinity:
                os.environ.pop("WEFTMOE_SM103_DIE_AFFINITY", None)
            else:
                os.environ["WEFTMOE_SM103_DIE_AFFINITY"] = "0"
            if affinity:
                domains = mapping(device)
                assert mapping(device) is domains
                assert torch.equal(domains[::2], domains[1::2])
                assert (domains.bincount().diff().abs() <= 2).all()
            packed = (
                prepare_bf16_weights(*weights)
                if precision == "bf16"
                else prepare_nvfp4_weights(*weights)
            )
            if affinity:
                matrices = (
                    packed if precision == "bf16" else (packed.fc1[0], packed.fc2[0])
                )
                for matrix in matrices:
                    assert [_native().ordinal(t.data_ptr()) for t in matrix.halves] == [
                        0,
                        1,
                    ]
            for mode in ("training", "prefill", "decode"):
                rt = TensorRuntime(
                    group=world,
                    experts=e,
                    top_k=k,
                    hidden=h,
                    intermediate=i,
                    max_tokens=n,
                    max_rows=n * k * world.size(),
                    training=mode == "training",
                    precision=precision,
                    decode_only=mode == "decode",
                )
                assert rt.die_affinity == bool(affinity)
                if affinity and mode == "training":
                    try:
                        rt.forward(*data[:3], *weights)
                    except ValueError as exc:
                        assert "resident weights" in str(exc)
                    else:
                        raise AssertionError("Raw parameters accepted with affinity enabled")
                ready = rt.prepare_training_weights(*weights) if rt.training else packed
                if affinity and rt.training and precision == "nvfp4":
                    for matrix in ready:
                        for domain, pair in enumerate((matrix.transposed, matrix.transposed_high)):
                            assert all(t is not None and _native().ordinal(t.data_ptr()) == domain for t in pair)
                result = forward(rt, data, weights, ready)
                if rt.training:
                    counts = torch.bincount(data[1][data[1] >= 0].long(), minlength=e)
                    dist.all_reduce(counts)
                    local = counts.chunk(world.size())[world.rank()]
                    sx, ab, gates, origins, ends = result.state[3:8]
                    row = torch.arange(len(sx), device=sx.device)
                    expert = torch.bucketize(row, ends, right=True)
                    starts = torch.nn.functional.pad(ends[:-1], (1, 0))
                    tail = row >= (starts + local)[expert]
                    assert torch.equal(origins < 0, tail)
                    if precision == "nvfp4":
                        from weftmoe.nvfp4 import saved_x_panels

                        codes, scales = saved_x_panels(sx, h)
                        assert torch.count_nonzero(codes[tail]) == 0
                        assert torch.count_nonzero(scales[tail]) == 0
                    else:
                        assert torch.count_nonzero(sx[tail]) == 0
                    for saved in (ab, gates):
                        assert torch.count_nonzero(saved[tail]) == 0
                tensors = (
                    (result.output, *rt.backward(result, data[3]))
                    if rt.training
                    else (result,)
                )
                for j, actual in enumerate(tensors):
                    if affinity:
                        assert different_bits(actual, expected[mode, j]).item() == 0, (
                            mode,
                            j,
                        )
                    else:
                        expected[mode, j] = actual.clone()
                if affinity and rt.training:
                    check_strided_dy(rt, data, weights, ready)
                if affinity and mode == "decode":
                    check_captured_update(rt, data, weights)
                rt.close()
        if not world.rank():
            print(
                f"{precision}: FWD, prefill, decode and all four gradients match with affinity on/off",
                flush=True,
            )
    # An odd number of cluster tiles exercises both a straddling weight read
    # and the unused scheduler ticket. dGrad must reuse the two forward halves.
    outputs = {}
    for affinity in (0, 1):
        os.environ["WEFTMOE_SM103_DIE_AFFINITY"] = str(affinity)
        for training in (False, True):
            rt = TensorRuntime(group=world, experts=e, top_k=k, hidden=h, intermediate=i,
                               max_tokens=n, max_rows=n * k * world.size(), training=training,
                               precision="fp8")
            packed = prepare_fp8_weights(*weights, training=training)
            assert packed.w1_t is None and packed.w2_t is None
            if affinity:
                for w in (packed.w1, packed.w2):
                    assert [_native().ordinal(t.data_ptr()) for t in w.halves] == [0, 1]
            result = forward(rt, data, weights, packed)
            got = result.output if training else result
            if affinity:
                assert not different_bits(got, outputs[training]).item()
            else:
                outputs[training] = got.clone()
            if training:
                grads = rt.backward(result, data[3])
                replay = rt.backward(forward(rt, data, weights, packed), data[3])
                assert all(not different_bits(a, b).item() for a, b in zip(grads, replay, strict=True))
            rt.close()
    if not world.rank():
        print("fp8: odd-width training/prefill match with affinity on/off; backward replay matches", flush=True)
    check_refresh(weights)
    if world.size() > 1:
        check_peer_fallback(weights, data, e)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
