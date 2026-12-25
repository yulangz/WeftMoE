# Ordered GIN training on SM103

`TensorRuntime` selects ordered returns automatically for eligible distributed training groups. Omit the preview `gin_policy` keyword. All ranks must pass the same configuration and close the runtime collectively.

| Group | Training return | Expert placement |
| --- | --- | --- |
| Two nodes | Single window with a leading FP32 prefix and a separate suffix | Static for FP8. Eligible NVFP4 groups exchange experts within each node. |
| Four nodes | Single window with a per-row relay | Same as two nodes |
| Outside these limits | Existing transport and window selection | Existing placement |

Eligibility requires two or four contiguous teams of eight SM103 GPUs, DP inputs, FP8 or NVFP4 training, top-k 8 or 10, hidden width 2048, 3072 or 4096, and per-rank capacity 4096 through 32768. Two nodes also require `max_tokens * hidden >= 2**24`. Usual shape constraints still apply. FP8 still requires `WEFTMOE_EXPERIMENTAL_SM103_FP8_GIN=1` on every rank. Configure the [NCCL rail transport](blackwell.md) before creating the process group. Single-node, inference and BF16 paths keep their prior schedules.

NVFP4 exchange requires die-local weight placement on every peer, 8, 16, 32 or 64 local experts and `6 * local_experts * hidden * intermediate < 2**31`. Otherwise ordered returns keep static ownership. The exchange uses a node-local hint, so a uniform batch can result in zero moves. No placement or optimizer state migrates across nodes. The single-node Megatron load balancer has a different optimizer and replica lifecycle and remains independent.

The GIN extension builds the ordered return and local exchange kernels from CUDA sources. Existing packet staging, quantization and other library paths still need the usual project dependencies, including Triton.

## Training example

Use BF16 master weights in global logical expert order, sharded contiguously over `ep_group`. Local routes contain global expert IDs. Invalid routes are dropped. All ranks must enter the same sequence of training calls, including ranks with zero rows.

```python
from weftmoe.nvfp4 import NVFP4Scales
from weftmoe.runtime import TensorRuntime, moe

runtime = TensorRuntime(
    group=ep_group, experts=256, top_k=8, hidden=2048, intermediate=512,
    max_tokens=8192, max_rows=8192 * ep_group.size() * 8,
    training=True, precision="nvfp4", nvfp4_scales=NVFP4Scales(),
)
try:
    weights = runtime.prepare_training_weights(w1, w2)
    y = moe(runtime, x, routes, gates, w1, w2, prepared_weights=weights)
    y.backward(dy)
finally:
    runtime.close()
```

Republish the packed weights after each optimizer update. For FP8 select `precision="fp8"` and omit `nvfp4_scales`. To include a local TP1 BF16 shared expert, pass `shared_weights=(s1, s2), invariant_shared=True` to `moe`. Use `weftmoe.shared_expert.invariant_dense` with the same weights and optional gate for its decode contribution. This path fixes the forward reduction tile and uses ordinary matrix products in the shared backward. The two input widths must be multiples of 128. Shared traces require the existing fused path.

## What remains invariant

Keep a token's input bytes, weights, scales, logical route IDs and gate weights fixed. The ordered training forward preserves its same-precision EP8 decode result when other rows, their order or their owners change. Include the same shared branch on both sides if enabled. This contract starts after routing. A new routing decision changes the operation.

For the **same full batch**, compare outputs, gradients, updated weights and decode before and after an update against direct-slot training. Changing the batch changes column quantization groups, dW reductions and shared gradients. It can change dX, dGate and the next optimizer state as well.

## Numerical and transport contracts

* Route order is ascending logical expert ID, with the original slot breaking ties. Start each output or dX accumulator at FP32 zero. Only a leading run may travel as a partial sum. Continue the FP32 addition sequence on the receiving rank. dGate always retains its own FP32 slot.
* With two nodes the first node can ship a prefix to the second. For sparse suffixes the second node sends individual BF16 terms instead. Both ranks derive the same split from the route counts. The NVFP4 backward packs four slices while prior slices are in flight.
* With four nodes every rank on a rail derives the reducer from the same dispatch packets. The score uses integer loads and deterministic tie breaking. A leading run of more than two slots costs two BF16 rows in FP32, or one BF16 row if it covers all K slots. Other terms keep their BF16 values. Reserve one BF16 row per token for a possible second hop. If the per-peer bound fails, all four ranks on that rail reduce at the token source. Gate bytes have separate space even if dX moves to a different reducer.
* The NVFP4 dW reduction uses the same row groups as direct GIN. Direct dispatch splits at `ceil(max_tokens / 2)`. Within each expert and window, it visits the eight local source ranks in round-robin order, skipping exhausted ranks. Each window is padded separately to a multiple of 128 rows, with at least one tile per expert. The two windows form one reduction. A single-window dispatch otherwise changes which tokens share a 16-value scale. This can change both weight gradients even when the output, dX and dGate are identical.
* Ordered NVFP4 uses CUDA kernels to reconstruct that order from the saved source addresses at the end of training forward. Only the reordered copy survives into backward. The addresses still refer to the original single-window packets. For `R` saved rows and `E` local experts, the temporary copy needs up to `(R + 128 * E) * (9 * hidden / 16 + 4 * intermediate + 8)` bytes plus index storage. The GEMM scheduler consumes only the two padded intervals of each expert. Unused storage after the last expert is cleared and excluded from the reduction. No extra collective is needed.
* NVFP4 dGrad and dW consume independently quantized views of the original BF16 dY. Two 64 by 128 panels overlap the next fetch with conversion. On four nodes, blocks of 128 BF16 values carry sign and fraction bytes plus four-bit exponent codes. An out-of-range block uses a literal suffix. Space covers the all-literal case, which can exceed the raw length. At capacity 32768 each peer receives only its active rows. A zero-row remote packet still carries a header.
* The NVFP4 balancer matches opposite ranks in stable load order for four rounds. A trade must lower the estimated pair peak by at least 128 hits. Each slot moves at most once. It uses local route histograms as a hint, never moves tokens across a new node boundary, and leaves logical slot order intact. It moves both orientations and scales as bytes. Each retained tape owns its placement and compute weights until dW returns to the original owners. Budget up to 1.125 extra bytes per expert parameter per live compute image. A single spare image is reused. The dY allocation doubles as scratch when large enough.
* Ordered FP8 packs one biased exponent per power-of-two row scale. Direct-slot fallback keeps full scales. A large rail window uses separate registrations of at most 2 GiB each and one contiguous CUDA VMM alias. Each stripe splits at both source and destination boundaries. Every put contributes a positive increment to the data signal. The increments sum to a fixed target derived from the common stride, including for empty stripes. A receiver waits for the full target even when the final fragment arrives first. Credit and data signals use distinct indices. This requires NCCL device GIN, cuMem-backed allocations and CUDA VMM support.
* All NVFP4 paths share the rounding fix. The forward and rematerialized SwiGLU now use the same FP32 reciprocal and multiply. Float activation blocks use exact division during encoding, including power-of-two layer scales. Values at quantization boundaries can differ from older builds. Compare training and decode from the same revision.

## Admission and rollback

Eligible groups have one schedule. Turning off die affinity keeps ordered returns with static placement. The private test override is only for comparison. There is no live switch to direct returns.

Before rollout, stage matching application code, Python packages, native extensions and separate JIT caches for both revisions. Check the build ID on every rank. The configuration and NCCL rail handshakes do not verify binary identity or reserve memory. Test each build with the full group under representative routing skew, shared work and maximum intended tape concurrency. Check per-rank device memory including non-allocator use, step P95 and outliers. Reject the rollout for the whole group if any rank lacks headroom. The previous build can use more memory.

### Per-rank sizing

Let `C = max_tokens`, `H = hidden`, `I = intermediate`, `K = top_k`, `E = local experts`, `N = nodes` and `A(x)` round bytes up to 128. The ordered training rail reserves `N * (max(P, D) + 2 * G)` logical bytes, with `G = A(C * K * (2 * H + 4))`.

| Precision | Dispatch stride P | Maximum dY stride D |
| --- | --- | --- |
| FP8 | `A(16 + C * (H + H/32 + 8*K))` | `C * (H + H/32)` |
| NVFP4 | `A(16 + C * (9*H/16 + 8*K))` | Two nodes use `2*C*H`. Four use `A(16 + 260*C*H/128)`. |

For NVFP4, budget the reordered panels above while the originals are still live. Use the allocated source row count `R` on the busiest rank, including padding. For `U = R + 128*E`, add `4*E` bytes for ends and `4 * (R + 16*(R/32 + E) + 2*E + U)` temporary index bytes. With exchange, allow `1.125 * 3*E*H*I` bytes per live image and room for one reusable spare. The mailbox needs another `24*H*I + 32*E` bytes only when the dY buffer cannot hold it.

For example, four nodes with NVFP4, `C=32768, H=4096, I=1280, K=8, E=16` reserve 17.02 GiB of logical rail space per rank. The all-literal dY allowance accounts for 16 MiB plus 512 bytes above raw BF16 across the four slices. Each expert image costs 270 MiB. These components have different lifetimes. Allow separately for allocation granularity, workspaces, model state and fragmentation.

### Reverting the whole group

The pre-change `main` commit is `768b8a006fc67e28e0b0c04dca52342fe6b9fe30`. Qualify its matching build and caller **before** rollout. A squash merge need not retain intermediate review commits such as `69984f9` on `main`.

* That baseline lacks the NVFP4 SwiGLU and quantization rounding fixes. Outputs, weight gradients and subsequent updates can differ. It also lacks the invariant shared-expert API. Do not assume bitwise continuity across versions.
* It uses a single registration per rail window and lacks the FP8 GIN fence for NCCL symmetric memory. Verify the window sizes and backend on the target cluster. If the workload requires these fixes or exact numerical continuity, block rollout until a compatible recovery build is archived and tested.

1. For a healthy group, stop admitting batches. Finish all outstanding backward passes and collectives, release all tapes, and call `runtime.close()` collectively at the same step boundary in the same order on all ranks. The example above assumes every rank can participate.
2. Stop all affected processes. If a rank failed or a collective stalled, use the job supervisor to stop the whole group instead of relying on collective close. Recovery may require replay or lose work since the last consistent application state.
3. Restart **every rank** with the same qualified build and caller. For the pre-change baseline, omit `gin_policy` and `invariant_shared`. If using shared experts, restore the matching shared path for training and decode, including any gate. That build has no `invariant_dense`. Keep the FP8 opt-in when using FP8. This baseline uses direct FP8 returns and two NVFP4 windows for the eligible training shapes above.
4. Recreate process groups and runtimes. Restore weights, optimizer state and the data cursor from the same consistent step. Reuse the calibrated scales and republish packed weights. Discard prior tapes and captured graphs. Check a known batch through backward, update and decode, then recheck memory and latency before resuming.

## Validation

Run the host checks from the checkout with PyTorch, pytest, a C++17 compiler and Python development headers. The CPU tests use the pybind11 and BF16 headers shipped with PyTorch. No CUDA toolkit, GPU or GIN library is required. Install the usual Triton package to import the runtime for the full in-memory replay.

```bash
python -m pytest -q tests/test_ordered_gin.py tests/test_gin_nvfp4_balance.py tests/test_sm103_gin_dy_exact.py
```

The host adapter runs the production prefix and relay kernels serially on CPU buffers. It checks the two-node split, four-node reservation fallback and, with the runtime importable, both precisions through the forward and backward rail fixture. An independent PyTorch reference computes expert pairings from the peak load, including ties and the 128-row threshold. The GPU exchange test compares the real placement and move table to this reference. The host adapter does not emulate warp collectives, device barriers or the network.

On a single SM103 GPU with the GIN build dependencies installed, run `PYTHONPATH=. python tests/test_sm103_gin_rows.py` to check the CUDA permutation against an independent source-order model. This includes empty experts, odd capacities and poisoned rows beyond the last expert. The low-level test covers sizes outside the automatic range without enabling them in the runtime.

Run the local native rail and placement checks on one such device. The rail fixture replays exact packet lengths and does not require a network.

```bash
WEFTMOE_TEST_SM103_GIN_ROWS=1 python -m pytest -q tests/test_ordered_gin.py tests/test_gin_nvfp4_balance.py tests/test_sm103_gin_rows.py
```

For a hardware check, set `NNODES` to 2 or 4 and launch the same command on every node with the usual torchrun rendezvous variables. The example uses synthetic inputs. Run each case separately.

```bash
export WEFTMOE_EXPERIMENTAL_SM103_FP8_GIN=1
launch=(torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node=8
        --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT")
"${launch[@]}" tests/torchrun_sm103_ordered_gin.py --precision nvfp4 --cross-split
"${launch[@]}" tests/torchrun_sm103_ordered_gin.py --precision fp8
"${launch[@]}" tests/torchrun_gin_rail.py --repeat 1
```

The first two checks compare complete per-rank outputs, input, gate, expert and shared gradients, updated expert weights, and independent EP8 decode before and after one update. The reference forces the out-of-range transport in the test only. The candidate also moves a token to a different node and position with a different surrounding batch. When NVFP4 exchange is active, the skewed case requires at least one swap. With `--cross-split`, the NVFP4 check includes a short, nonuniform second window, dropped routes, experts with no hits in one or both windows, and a hot expert with a partial quantization group on each side of the split. Omit the flag to exercise an empty second window. Set `WEFTMOE_SM103_DIE_AFFINITY=0` on all ranks to check the static fallback. Add `--capacity 32768` on four nodes to exercise the sparse dY path. This increases reserved memory even for the small synthetic batch. The rail check separately exercises asymmetric segment crossings, empty slices and guard bytes.

Host tests and offline compilation cannot validate NIC ordering, CUDA barrier progress, GPU numerical parity or end-to-end speed. Benchmark the routing and batch sizes used in production. Sparse repacking, the second hop and expert movement can cost more than the traffic they save.
