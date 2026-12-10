"""CUDA kernels, compiled on first use with the PyTorch JIT extension loader."""

from functools import cache
from pathlib import Path

import torch

CSRC = Path(__file__).resolve().parents[1] / "csrc"


@cache
def _ext():
    from torch.utils.cpp_extension import load

    return load(
        name="tiny_kernels_cuda",
        sources=[str(CSRC / "softmax.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Return softmax of x over its last dimension."""
    return _ext().softmax(x)
