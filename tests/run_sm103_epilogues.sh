#!/usr/bin/env bash
# Single-node B300 regression matrix. Run from a configured source checkout.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python -c 'import torch; assert torch.cuda.get_device_capability() == (10, 3)'
python -m pytest -q tests/test_sm103_fp8_dab.py
# Both dX variants, including direct tape reads (K128 x 5) and staged K256 x 2.
for width in 512 768; do
    TEST_SM103_EPILOGUES=1 TEST_TOKENS=257 TEST_ROW_SCALES=1 TEST_ZERO_RANK=1 \
        TEST_HIDDEN=2048 TEST_INTERMEDIATE=$width \
        torchrun --standalone --nproc-per-node=8 tests/torchrun_fp8.py
done
# With skew, each active expert gets 4340 tokens (34 K128 panels).
# Exercise the second warp pass over readiness flags, a partial N tile,
# and both dW schedules, including H not divisible by 256.
for hidden in 1024 1152; do
    TEST_SM103_EPILOGUES=1 TEST_TOKENS=641 TEST_ZERO_RANK=1 \
        TEST_HIDDEN=$hidden TEST_INTERMEDIATE=384 \
        torchrun --standalone --nproc-per-node=8 tests/torchrun_fp8.py
done
# BF16 M256 reuses 64 rows of scratch four times. Replay after an intervening batch.
torchrun --standalone --nproc-per-node=8 tests/torchrun_sm100_training_invariance.py \
    --precision bf16 --hidden 1024 --intermediate 512 --experts 32
# Check BF16 row offsets against autograd. Each expert gets 465 rows padded
# to two M256 tiles. The last 64-row chunk has 17 live rows and 47 padding rows.
TEST_SM103_EPILOGUES=1 TEST_TOKENS=465 TEST_EXPERTS=32 TEST_TOP_K=4 \
    TEST_HIDDEN=1024 TEST_INTERMEDIATE=512 TEST_ROUTE_SKEW=0 \
    torchrun --standalone --nproc-per-node=8 tests/torchrun_tensor_runtime.py
# Exercise a partial dW2 column pair and a 256-byte dY gather
# before the CTA reuses that scratch for the five-stage dW ring.
TEST_SM103_EPILOGUES=1 TEST_TOKENS=465 TEST_EXPERTS=32 TEST_TOP_K=4 \
    TEST_HIDDEN=768 TEST_INTERMEDIATE=384 TEST_ROUTE_SKEW=0 \
    torchrun --standalone --nproc-per-node=8 tests/torchrun_tensor_runtime.py
# NVFP4 reuses the transpose buffer. Check each gradient against rounded FP32 GEMMs.
torchrun --standalone --nproc-per-node=8 tests/torchrun_sm100_nvfp4_backward.py --tokens 257
# Force multiple ring generations in dynamic scheduling, with one and two domains.
for affinity in 0 1; do
    WEFTMOE_SM103_DIE_AFFINITY=$affinity WEFTMOE_SM103_FORWARD_WAVE_BLOCKS=0 \
        torchrun --standalone --nproc-per-node=8 tests/torchrun_sm103_bounded_ring.py
done
