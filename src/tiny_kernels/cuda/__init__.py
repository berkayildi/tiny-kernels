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
        sources=[str(CSRC / f) for f in ("bindings.cpp", "softmax.cu", "layernorm.cu", "matmul.cu")],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
    )


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Return softmax of x over its last dimension."""
    return _ext().softmax(x)


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Return LayerNorm of x over its last dimension."""
    return _ext().layer_norm(x, weight, bias, eps)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return a @ b for 2-D a and b."""
    return _ext().matmul(a, b)
