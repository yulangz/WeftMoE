# Ordered GIN training on SM103

Use `gin_policy` on `weftmoe.runtime.TensorRuntime` when preparing a training group. Every rank must request the same configuration. The runtime checks agreement before constructing the GIN window. Close it collectively before changing policy.

| Policy | Return path | Local expert assignment |
| --- | --- | --- |
| `default` | Direct slots. Keeps the existing FP8 single window and automatic BF16/NVFP4 window selection. | Static |
| `ordered` | One window. Two-node prefix or four-node relay. | Static |
| `balanced` | Same as `ordered` | NVFP4 only. Up to four whole-expert swaps per rank within each node. |

The two opt-in policies require two or four contiguous teams of eight SM103 GPUs, DP inputs, FP8 or NVFP4 training, top-k 8 or 10, hidden width 2048, 3072 or 4096, and per-rank capacity 4096 through 32768. Two nodes require `max_tokens * hidden >= 2**24`. The usual expert shape constraints still apply. FP8 requires `WEFTMOE_EXPERIMENTAL_SM103_FP8_GIN=1` on every rank. Configure the [NCCL rail transport](blackwell.md) before creating the process group.

For `balanced`, use 8, 16, 32 or 64 experts per rank and keep `6 * local_experts * hidden * intermediate < 2**31`. If any peer cannot use die-local weights the group falls back to `ordered`. Read `runtime.gin_policy` for the effective choice. Use `default` to disable both optimizations. These options do not change the configuration of the inference runtime.

## Training example

Use BF16 master weights in global logical expert order, sharded contiguously over `ep_group`. Local routes contain global expert IDs. Invalid routes are dropped. All ranks must enter the same sequence of training calls, including ranks with zero rows.

```python
from weftmoe.nvfp4 import NVFP4Scales
from weftmoe.runtime import TensorRuntime, moe

runtime = TensorRuntime(
    group=ep_group, experts=256, top_k=8, hidden=2048, intermediate=512,
    max_tokens=8192, max_rows=8192 * ep_group.size() * 8,
    training=True, precision="nvfp4", nvfp4_scales=NVFP4Scales(),
    gin_policy="balanced",
)
try:
    weights = runtime.prepare_training_weights(w1, w2)
    y = moe(runtime, x, routes, gates, w1, w2, prepared_weights=weights)
    y.backward(dy)
finally:
    runtime.close()
```

Republish the packed weights after each optimizer update. For FP8 select `precision="fp8", gin_policy="ordered"` and omit `nvfp4_scales`. To include a local TP1 BF16 shared expert, pass `shared_weights=(s1, s2), invariant_shared=True` to `moe`. Use `weftmoe.shared_expert.invariant_dense` with the same weights and optional gate for its decode contribution. This path fixes the forward reduction tile and uses ordinary matrix products in the shared backward. The two input widths must be multiples of 128. Shared traces require the existing fused path.

## Numerical and transport contracts

* Route order is ascending logical expert ID, with the original slot breaking ties. Start each output or dX accumulator at FP32 zero. Only a leading run may travel as a partial sum. Continue the FP32 addition sequence on the receiving rank. dGate always retains its own FP32 slot.
* With two nodes the first node can ship a prefix to the second. For sparse suffixes the second node sends individual BF16 terms instead. Both ranks derive the same split from the route counts. The NVFP4 backward packs four slices while prior slices are in flight.
* With four nodes every rank on a rail derives the reducer from the same dispatch packets. The score uses integer loads and deterministic tie breaking. A leading run of more than two slots costs two BF16 rows in FP32, or one BF16 row if it covers all K slots. Other terms keep their BF16 values. Reserve one BF16 row per token for a possible second hop. If the per-peer bound fails, all four ranks on that rail reduce at the token source. Gate bytes have separate space even if dX moves to a different reducer.
* The NVFP4 dW reduction uses the same row groups as direct GIN. Direct dispatch splits at `ceil(max_tokens / 2)`. Within each expert and window, it visits the eight local source ranks in round-robin order, skipping exhausted ranks. Each window is padded separately to a multiple of 128 rows, with at least one tile per expert. The two windows form one reduction. A single-window dispatch otherwise changes which tokens share a 16-value scale. This can change both weight gradients even when the output, dX and dGate are identical.
* Ordered and balanced NVFP4 use CUDA kernels to reconstruct that order from the saved source addresses at the end of training forward. Only the reordered copy survives into backward. The addresses still refer to the original single-window packets. For `R` saved rows and `E` local experts, the temporary copy needs up to `(R + 128 * E) * (9 * hidden / 16 + 4 * intermediate + 8)` bytes plus index storage. The GEMM scheduler consumes only the two padded intervals of each expert. Unused storage after the last expert is cleared and excluded from the reduction. No extra collective is needed.
* NVFP4 dGrad and dW consume independently quantized views of the original BF16 dY. Two 64 by 128 panels overlap the next fetch with conversion. On four nodes, blocks of 128 BF16 values carry sign and fraction bytes plus four-bit exponent codes. An out-of-range block uses a literal suffix. Space covers the all-literal case, which can exceed the raw length. At capacity 32768 each peer receives only its active rows. A zero-row remote packet still carries a header.
* The NVFP4 balancer uses local route histograms as a hint, never moves tokens across a new node boundary, and leaves logical slot order intact. It moves both orientations and scales as bytes. Each retained tape owns its placement and compute weights until dW returns to the original owners. Budget up to 1.125 extra bytes per expert parameter per live compute image. A single spare image is reused. The dY allocation doubles as scratch when large enough.
* Ordered FP8 packs one biased exponent per power-of-two row scale. The default keeps the full scale format. A large rail window uses separate registrations of at most 2 GiB each and one contiguous CUDA VMM alias. Each stripe splits at both source and destination boundaries. Every put contributes a positive increment to the data signal. The increments sum to a fixed target derived from the common stride, including for empty stripes. A receiver waits for the full target even when the final fragment arrives first. Credit and data signals use distinct indices. This requires NCCL device GIN, cuMem-backed allocations and CUDA VMM support.
* All policies share the NVFP4 rounding fix. The forward and rematerialized SwiGLU now use the same FP32 reciprocal and multiply. Float activation blocks use exact division during encoding, including power-of-two layer scales. Values at quantization boundaries can differ from older builds. Compare training and decode from the same revision.

## Validation

Run the host and interpreter checks from the checkout after installing the project dependencies.

```bash
python -m pytest -q tests/test_ordered_gin.py tests/test_gin_nvfp4_balance.py tests/test_sm103_gin_dy_exact.py
```

On a single SM103 GPU with the GIN build dependencies installed, run `PYTHONPATH=. python tests/test_sm103_gin_rows.py` to check the CUDA permutation against an independent source-order model. This includes empty experts, odd capacities and poisoned rows beyond the last expert. The low-level test covers sizes outside the policy range without enabling them in the runtime.

For a hardware check, set `NNODES` to 2 or 4 and launch the same command on every node with the usual torchrun rendezvous variables. The example uses synthetic inputs. Run each case separately.

```bash
export WEFTMOE_EXPERIMENTAL_SM103_FP8_GIN=1
launch=(torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node=8
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
"${launch[@]}" tests/torchrun_sm103_ordered_gin.py --precision nvfp4 --policy balanced --cross-split
"${launch[@]}" tests/torchrun_sm103_ordered_gin.py --precision fp8 --policy ordered
"${launch[@]}" tests/torchrun_gin_rail.py --repeat 1
```

The first two checks compare complete per-rank outputs, input, gate, expert and shared gradients, updated expert weights, and independent EP8 decode before and after one update. The balanced check requires a nonempty swap. With `--cross-split`, the NVFP4 check includes a short, nonuniform second window, dropped routes, experts with no hits in one or both windows, and a hot expert with a partial quantization group on each side of the split. Omit the flag to exercise an empty second window. Use `--precision nvfp4 --policy ordered` to test static placement. Add `--capacity 32768` on four nodes to exercise the sparse dY path. This increases reserved memory even for the small synthetic batch. The rail check separately exercises asymmetric segment crossings, empty slices and guard bytes.

Host tests and offline compilation cannot validate NIC ordering, CUDA barrier progress, GPU numerical parity or end-to-end speed. Benchmark representative routing and batch sizes before enabling a policy. Sparse repacking, the second hop and expert movement can cost more than the traffic they save.
