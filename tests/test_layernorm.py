import pytest
import torch
import torch.nn.functional as F
from conftest import DEVICE, HAS_CUDA, TOL, requires_cuda

from tiny_kernels import triton as tk_triton

SHAPES = [(1, 1), (3, 7), (16, 128), (8, 1000), (4, 4096), (2, 8192), (2, 20000), (2, 3, 257)]
# The CPU interpreter uses NumPy, which has no bfloat16. The T4 (sm_75) has no native bfloat16.
HAS_BF16 = HAS_CUDA and torch.cuda.get_device_capability() >= (8, 0)
DTYPES = [torch.float32, torch.float16] + ([torch.bfloat16] if HAS_BF16 else [])
# Outputs are O(1-10) and GPU sqrt and divide are approximate, so fp32 needs a wider atol.
LN_TOL = {**TOL, torch.float32: {"atol": 1e-5, "rtol": 1e-5}}


def _impls():
    impls = [pytest.param(tk_triton.layer_norm, id="triton")]
    if HAS_CUDA:
        from tiny_kernels import cuda as tk_cuda

        impls.append(pytest.param(tk_cuda.layer_norm, id="cuda", marks=requires_cuda))
    return impls


def _reference(x, weight=None, bias=None, eps=1e-5):
    w = None if weight is None else weight.float()
    b = None if bias is None else bias.float()
    return F.layer_norm(x.float(), (x.shape[-1],), w, b, eps).to(x.dtype)


def _params(n, dtype):
    torch.manual_seed(1)
    w = torch.randn(n, device=DEVICE, dtype=dtype)
    b = torch.randn(n, device=DEVICE, dtype=dtype)
    return w, b


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_matches_pytorch(impl, dtype, shape):
    torch.manual_seed(0)
    x = torch.randn(shape, device=DEVICE, dtype=dtype) * 3 + 1
    w, b = _params(shape[-1], dtype)
    torch.testing.assert_close(impl(x, w, b), _reference(x, w, b), **LN_TOL[dtype])


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("affine", ["none", "weight", "bias"])
@pytest.mark.parametrize("n_cols", [1000, 20000])
def test_optional_weight_and_bias(impl, affine, n_cols):
    torch.manual_seed(0)
    x = torch.randn(4, n_cols, device=DEVICE)
    w, b = _params(n_cols, torch.float32)
    w = w if affine == "weight" else None
    b = b if affine == "bias" else None
    torch.testing.assert_close(impl(x, w, b), _reference(x, w, b), **LN_TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("n_cols", [1000, 20000])
def test_large_offset_is_stable(impl, n_cols):
    # E[x^2] - E[x]^2 loses all precision here; a centred variance does not.
    torch.manual_seed(0)
    x = torch.randn(4, n_cols, device=DEVICE) + 1e3
    torch.testing.assert_close(impl(x), _reference(x), atol=1e-3, rtol=1e-3)


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("n_cols", [512, 20000])
def test_constant_rows_give_bias(impl, n_cols):
    x = torch.full((2, n_cols), 7.0, device=DEVICE)
    w, b = _params(n_cols, torch.float32)
    y = impl(x, w, b)
    assert torch.isfinite(y).all()
    torch.testing.assert_close(y, b.expand_as(y), **LN_TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
def test_custom_eps(impl):
    torch.manual_seed(0)
    x = torch.randn(8, 300, device=DEVICE) * 1e-2
    torch.testing.assert_close(impl(x, eps=1e-2), _reference(x, eps=1e-2), **LN_TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
def test_non_contiguous_input(impl):
    torch.manual_seed(0)
    x = torch.randn(300, 64, device=DEVICE).t()
    torch.testing.assert_close(impl(x), _reference(x), **LN_TOL[torch.float32])


@pytest.mark.parametrize("impl", _impls())
def test_rows_have_zero_mean_unit_variance(impl):
    torch.manual_seed(0)
    y = impl(torch.randn(32, 3000, device=DEVICE) * 5 + 2)
    torch.testing.assert_close(y.mean(-1), torch.zeros(32, device=DEVICE), atol=1e-5, rtol=0)
    var = y.var(-1, unbiased=False)
    torch.testing.assert_close(var, torch.ones(32, device=DEVICE), atol=1e-4, rtol=0)


@pytest.mark.parametrize("impl", _impls())
def test_rejects_float64(impl):
    with pytest.raises((TypeError, RuntimeError)):
        impl(torch.randn(4, 8, device=DEVICE, dtype=torch.float64))


@pytest.mark.parametrize("impl", _impls())
def test_rejects_wrong_weight_shape(impl):
    x = torch.randn(4, 8, device=DEVICE)
    with pytest.raises((ValueError, RuntimeError)):
        impl(x, torch.ones(7, device=DEVICE))


@pytest.mark.parametrize("impl", _impls())
@pytest.mark.parametrize("shape", [(4, 0), (0, 8)], ids=str)
def test_empty_input(impl, shape):
    x = torch.randn(shape, device=DEVICE)
    assert impl(x).shape == shape
