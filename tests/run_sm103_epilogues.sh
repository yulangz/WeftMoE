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
# BF16 M256 reuses 64 rows of scratch four times. Replay after an intervening batch.
torchrun --standalone --nproc-per-node=8 tests/torchrun_sm100_training_invariance.py \
    --precision bf16 --hidden 1024 --intermediate 512 --experts 32
# NVFP4 reuses the transpose buffer. Check each gradient against rounded FP32 GEMMs.
torchrun --standalone --nproc-per-node=8 tests/torchrun_sm100_nvfp4_backward.py --tokens 257
