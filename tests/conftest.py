import os

import pytest
import torch

# With no GPU, run Triton kernels on the CPU interpreter. Set before triton loads.
if not torch.cuda.is_available():
    os.environ.setdefault("TRITON_INTERPRET", "1")

HAS_CUDA = torch.cuda.is_available()
DEVICE = "cuda" if HAS_CUDA else "cpu"

# Tolerances against the PyTorch reference, per output dtype.
TOL = {
    torch.float32: {"atol": 1e-6, "rtol": 1e-5},
    torch.float16: {"atol": 1e-3, "rtol": 1e-3},
    torch.bfloat16: {"atol": 8e-3, "rtol": 1.6e-2},
}

requires_cuda = pytest.mark.skipif(not HAS_CUDA, reason="needs a CUDA GPU")
