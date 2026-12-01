"""EP2 local prefill parity for ring reuse, skew, and more than 32 owned experts.

Exercise three FC2 column tiles with the default N256 profile:
    PYTHONPATH=. TEST_HIDDEN=768 torchrun --standalone --nproc-per-node=2 tests/torchrun_hopper_prefill.py
"""

import os

import torch
import torch.distributed as dist

from benchmarks.fp8_validation import global_diff, passes
from torchrun_tensor_runtime import reference_moe
from weftmoe.fp8 import prepare_fp8_weights
from weftmoe.runtime import TensorRuntime


@torch.no_grad()
def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 2
    hidden, intermediate = int(os.environ.get("TEST_HIDDEN", 2048)), 512
    os.environ["WEFTMOE_STATIC_RING_TOKENS"] = "16"
    for experts, tokens in ((4, 2049), (130, 193)):
        torch.manual_seed(773)
        w1 = torch.randn(experts, 2 * intermediate, hidden, device="cuda", dtype=torch.bfloat16) * 0.03
        w2 = torch.randn(experts, hidden, intermediate, device="cuda", dtype=torch.bfloat16) * 0.03
        local_w1, local_w2 = w1.chunk(2)[rank], w2.chunk(2)[rank]
        weights = prepare_fp8_weights(local_w1, local_w2, version=0, training=False)
        torch.manual_seed(123 + rank)
        x = torch.randn(tokens, hidden, device="cuda", dtype=torch.bfloat16) * 0.1
        routes = torch.empty(tokens, 2, device="cuda", dtype=torch.int32)
        routes[:, 0], routes[:, 1] = experts - 1, experts - 2
        if experts > 4:
            # A long empty span between local experts 32 and 63 gives equal
            # prefixes. Finding expert 63 takes two warp lookup rounds.
            routes[::3, 1] = experts // 2 + 31
            routes[1::3, 1] = experts // 2 + 32
        gates = torch.randn(tokens, 2, device="cuda").softmax(1)
        reference = reference_moe(x, routes, gates, w1, w2)
        for fp8 in (False, True):
            rt = TensorRuntime(group=dist.group.WORLD, experts=experts, top_k=2,
                               hidden=hidden, intermediate=intermediate, max_tokens=tokens,
                               max_rows=tokens * 4 + experts * 128, training=False, fp8_workspace=fp8,
                               allow_unvalidated_shape=(hidden == 768))

            def forward():
                if fp8:
                    return rt.inference_fp8(0, x, routes, gates, weights)
                return rt.inference(0, x, routes, gates, local_w1, local_w2)

            actual = forward().clone()
            if fp8:
                for tile in range(0, hidden, 256):
                    diff = global_diff(actual[:, tile:tile + 256], reference[:, tile:tile + 256])
                    assert passes(diff, "y"), (rank, tile, diff)
            else:
                torch.testing.assert_close(actual.float(), reference.float(), rtol=0.02, atol=2e-4)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = forward()
            for _ in range(3):
                graph.replay()
                torch.testing.assert_close(output, actual, atol=0, rtol=0)
            rt.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
