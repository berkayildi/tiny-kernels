import pytest
import torch
from conftest import DEVICE, HAS_CUDA, TOL, requires_cuda

from tiny_kernels import triton as tk_triton

SHAPES = [(1, 1), (3, 7), (16, 128), (8, 1000), (4, 4096), (2, 8192), (2, 20000), (2, 3, 257)]
# The CPU interpreter uses NumPy, which has no bfloat16. The T4 (sm_75) has no native bfloat16.
HAS_BF16 = HAS_CUDA and torch.cuda.get_device_capability() >= (8, 0)
DTYPES = [torch.float32, torch.float16] + ([torch.bfloat16] if HAS_BF16 else [])


def _impls():
    impls = [pytest.param(tk_triton.softmax, id="triton")]
    if HAS_CUDA:
        from tiny_kernels import cuda as tk_cuda

        impls.append(pytest.param(tk_cuda.softmax, id="cuda", marks=requires_cuda))
    return impls


def _reference(x):
    return torch.softmax(x.float(), dim=-1).to(x.dtype)


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_matches_pytorch(impl, dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE, dtype=dtype) * 3
    torch.testing.assert_close(impl(x), _reference(x), **TOL[dtype])


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("n_cols", [512, 20000])
def test_large_values_are_stable(impl, n_cols):
    x = torch.full((2, n_cols), 1e4, device=DEVICE)
    x[:, 0] = 1e4 + 5
    y = impl(x)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, _reference(x), **TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("n_cols", [512, 20000])
def test_masked_inf_columns(impl, n_cols):
    torch.manual_seed(0)
    x = torch.randn(4, n_cols, device=DEVICE)
    x[:, n_cols // 2 :] = -float("inf")
    torch.testing.assert_close(impl(x), _reference(x), **TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("n_cols", [512, 10000])
def test_leading_inf_and_very_negative_values(impl, n_cols):
    x = torch.full((2, n_cols), -100.0, device=DEVICE)
    x[:, : n_cols * 4 // 5] = -float("inf")
    y = impl(x)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, _reference(x), **TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
def test_rejects_float64(impl):
    with pytest.raises((TypeError, RuntimeError)):
        impl(torch.randn(4, 8, device=DEVICE, dtype=torch.float64))


@pytest.mark.parametrize("impl", _impls())
def test_non_contiguous_input(impl):
    torch.manual_seed(0)
    x = torch.randn(300, 64, device=DEVICE).t()
    torch.testing.assert_close(impl(x), _reference(x), **TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
def test_rows_sum_to_one(impl):
    torch.manual_seed(0)
    y = impl(torch.randn(32, 3000, device=DEVICE))
    torch.testing.assert_close(y.sum(-1), torch.ones(32, device=DEVICE))
