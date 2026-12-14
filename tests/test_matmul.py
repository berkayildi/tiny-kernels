import math

import pytest
import torch
from conftest import DEVICE, HAS_CUDA, TOL, requires_cuda

from tiny_kernels import triton as tk_triton

# Shapes are (M, K, N). They cover partial tiles, K < BLOCK_K and a partial last row group.
SHAPES = [(1, 1, 1), (7, 13, 5), (64, 64, 64), (100, 300, 200), (33, 1000, 17), (520, 64, 200)]
# The CPU interpreter uses NumPy, which has no bfloat16. The T4 (sm_75) has no native bfloat16.
HAS_BF16 = HAS_CUDA and torch.cuda.get_device_capability() >= (8, 0)
DTYPES = [torch.float32, torch.float16] + ([torch.bfloat16] if HAS_BF16 else [])
# Inputs scale by 1/sqrt(K), so outputs are O(1). The fp32 sum order differs from PyTorch.
MM_TOL = {**TOL, torch.float32: {"atol": 1e-4, "rtol": 1e-4}}


def _impls():
    impls = [pytest.param(tk_triton.matmul, id="triton")]
    if HAS_CUDA:
        from tiny_kernels import cuda as tk_cuda

        impls.append(pytest.param(tk_cuda.matmul, id="cuda", marks=requires_cuda))
    return impls


def _reference(a, b):
    return (a.double() @ b.double()).to(a.dtype)


def _inputs(m, k, n, dtype=torch.float32):
    torch.manual_seed(0)
    scale = 1 / math.sqrt(k)
    a = (torch.randn(m, k, device=DEVICE) * scale).to(dtype)
    b = torch.randn(k, n, device=DEVICE).to(dtype)
    return a, b


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_matches_pytorch(impl, dtype, shape):
    a, b = _inputs(*shape, dtype)
    torch.testing.assert_close(impl(a, b), _reference(a, b), **MM_TOL[dtype])


@pytest.mark.parametrize("impl", _impls())
def test_accumulates_in_fp32(impl):
    # An fp16 sum stops at 2048, because 2048 + 1 rounds to 2048 in fp16.
    a = torch.ones(16, 4096, device=DEVICE, dtype=torch.float16)
    b = torch.ones(4096, 16, device=DEVICE, dtype=torch.float16)
    assert (impl(a, b) == 4096).all()


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("transpose", ["a", "b", "both"])
def test_non_contiguous_input(impl, transpose):
    a, b = _inputs(96, 80, 72)
    if transpose in ("a", "both"):
        a = a.t().contiguous().t()
    if transpose in ("b", "both"):
        b = b.t().contiguous().t()
    torch.testing.assert_close(impl(a, b), _reference(a, b), **MM_TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
def test_identity(impl):
    a, _ = _inputs(40, 70, 1)
    eye = torch.eye(70, device=DEVICE)
    assert torch.equal(impl(a, eye), a)


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("shapes", [((0, 8), (8, 4)), ((4, 8), (8, 0)), ((4, 0), (0, 5))], ids=str)
def test_empty_input(impl, shapes):
    a = torch.randn(shapes[0], device=DEVICE)
    b = torch.randn(shapes[1], device=DEVICE)
    c = impl(a, b)
    assert c.shape == (shapes[0][0], shapes[1][1])
    assert (c == 0).all()


@pytest.mark.parametrize("impl", _impls())
def test_rejects_shape_mismatch(impl):
    with pytest.raises((ValueError, RuntimeError)):
        impl(torch.randn(4, 8, device=DEVICE), torch.randn(7, 4, device=DEVICE))


@pytest.mark.parametrize("impl", _impls())
def test_rejects_dtype_mismatch(impl):
    a = torch.randn(4, 8, device=DEVICE)
    with pytest.raises((TypeError, RuntimeError)):
        impl(a, torch.randn(8, 4, device=DEVICE, dtype=torch.float16))


@pytest.mark.parametrize("impl", _impls())
def test_rejects_float64(impl):
    a = torch.randn(4, 8, device=DEVICE, dtype=torch.float64)
    with pytest.raises((TypeError, RuntimeError)):
        impl(a, torch.randn(8, 4, device=DEVICE, dtype=torch.float64))


@pytest.mark.parametrize("impl", _impls())
def test_rejects_3d_input(impl):
    with pytest.raises((ValueError, RuntimeError)):
        impl(torch.randn(2, 4, 8, device=DEVICE), torch.randn(8, 4, device=DEVICE))
