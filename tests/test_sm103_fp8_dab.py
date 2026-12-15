"""Run with CUDA_HOME pointing to either side of the CUDA 13.2 conversion change."""

import subprocess
from pathlib import Path

import pytest
import torch


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 3),
    reason="requires SM103",
)
def test_paired_dab_quantization(tmp_path):
    from weftmoe.blackwell_cutlass import _toolchain

    src, cuda, include, _ = _toolchain()
    test = Path(__file__).parent / "cuda" / "sm103_fp8_dab.cu"
    binary = tmp_path / "sm103_fp8_dab"
    subprocess.run(
        [
            cuda / "bin/nvcc", "-gencode=arch=compute_103a,code=sm_103a", "-std=c++20", "-O3",
            "--expt-relaxed-constexpr", "--expt-extended-lambda",
            "-I", include, "-I", src, "-I", cuda / "include/cccl",
            test, "-o", binary,
        ],
        check=True,
    )
    subprocess.run([binary], check=True)
