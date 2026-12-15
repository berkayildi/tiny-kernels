import pytest
import torch
import torch.nn.functional as F
from conftest import DEVICE, HAS_CUDA, TOL

from tiny_kernels import triton as tk_triton

# Shapes are (batch, heads, n_q, n_kv, head_dim). They cover partial tiles, n_q != n_kv and
# head_dim that is not a power of 2.
SHAPES = [
    (1, 1, 1, 1, 16), (2, 3, 17, 17, 32), (1, 2, 64, 64, 64), (1, 1, 100, 37, 24),
    (1, 2, 33, 130, 64), (1, 1, 70, 70, 128), (1, 1, 5, 9, 1),
]
# The CPU interpreter uses NumPy, which has no bfloat16. The T4 (sm_75) has no native bfloat16.
HAS_BF16 = HAS_CUDA and torch.cuda.get_device_capability() >= (8, 0)
DTYPES = [torch.float32, torch.float16] + ([torch.bfloat16] if HAS_BF16 else [])
# On sm_80 and up, P goes to fp16 or bf16 before P @ V, as in flash-attention.
ATTN_TOL = {
    **TOL,
    torch.float32: {"atol": 2e-5, "rtol": 2e-5},
    torch.float16: {"atol": 2e-3, "rtol": 2e-3},
}


def _reference(q, k, v, causal=False, scale=None):
    out = F.scaled_dot_product_attention(
        q.double(), k.double(), v.double(), is_causal=causal, scale=scale
    )
    return out.to(q.dtype)


def _inputs(b, h, n_q, n_kv, d, dtype=torch.float32):
    torch.manual_seed(0)
    q = torch.randn(b, h, n_q, d, device=DEVICE).to(dtype)
    k = torch.randn(b, h, n_kv, d, device=DEVICE).to(dtype)
    v = torch.randn(b, h, n_kv, d, device=DEVICE).to(dtype)
    return q, k, v


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
@pytest.mark.parametrize("dtype", DTYPES, ids=str)
@pytest.mark.parametrize("shape", SHAPES, ids=str)
def test_matches_sdpa(shape, dtype, causal):
    q, k, v = _inputs(*shape, dtype)
    out = tk_triton.attention(q, k, v, causal=causal)
    torch.testing.assert_close(out, _reference(q, k, v, causal), **ATTN_TOL[dtype])


@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_custom_scale(causal):
    q, k, v = _inputs(1, 2, 40, 50, 32)
    out = tk_triton.attention(q, k, v, causal=causal, scale=0.3)
    torch.testing.assert_close(out, _reference(q, k, v, causal, 0.3), **ATTN_TOL[torch.float32])


def test_non_contiguous_input():
    # (batch, seq, heads, head_dim) layout, viewed as (batch, heads, seq, head_dim).
    q, k, v = (t.transpose(1, 2).contiguous().transpose(1, 2) for t in _inputs(2, 3, 45, 60, 32))
    assert not q.is_contiguous()
    out = tk_triton.attention(q, k, v)
    torch.testing.assert_close(out, _reference(q, k, v), **ATTN_TOL[torch.float32])


def test_large_logits_are_stable():
    # Logits near 1e3 overflow exp() without the running max.
    q, k, v = _inputs(1, 1, 64, 96, 32)
    q = q * 200
    out = tk_triton.attention(q, k, v)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, _reference(q, k, v), atol=1e-3, rtol=1e-3)


def test_single_key_returns_value():
    q, k, v = _inputs(2, 2, 37, 1, 16)
    out = tk_triton.attention(q, k, v)
    assert torch.equal(out, v.expand_as(out))


def test_causal_first_row_returns_first_value():
    q, k, v = _inputs(1, 2, 50, 50, 32)
    out = tk_triton.attention(q, k, v, causal=True)
    assert torch.equal(out[:, :, 0], v[:, :, 0])


def test_empty_query():
    q, k, v = _inputs(1, 2, 0, 8, 16)
    assert tk_triton.attention(q, k, v).shape == (1, 2, 0, 16)


def test_rejects_empty_keys():
    q, k, v = _inputs(1, 2, 8, 0, 16)
    with pytest.raises(ValueError):
        tk_triton.attention(q, k, v)


def test_rejects_large_head_dim():
    q, k, v = _inputs(1, 1, 4, 4, tk_triton.MAX_HEAD_DIM + 1)
    with pytest.raises(ValueError):
        tk_triton.attention(q, k, v)


def test_rejects_shape_mismatch():
    q, k, v = _inputs(1, 2, 8, 8, 16)
    with pytest.raises(ValueError):
        tk_triton.attention(q, k[..., :8], v[..., :8])
    with pytest.raises(ValueError):
        tk_triton.attention(q, k, v[:, :, :4])


def test_rejects_dtype_mismatch():
    q, k, v = _inputs(1, 1, 8, 8, 16)
    with pytest.raises(TypeError):
        tk_triton.attention(q, k.half(), v)


def test_rejects_float64():
    q, k, v = (t.double() for t in _inputs(1, 1, 8, 8, 16))
    with pytest.raises(TypeError):
        tk_triton.attention(q, k, v)


def test_rejects_3d_input():
    q, k, v = (t[0] for t in _inputs(1, 1, 8, 8, 16))
    with pytest.raises(ValueError):
        tk_triton.attention(q, k, v)
