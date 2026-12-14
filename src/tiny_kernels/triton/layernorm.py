"""LayerNorm over the last dimension in Triton."""

import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

MAX_FUSED_BLOCK = 8192


@triton.jit
def _affine(y, w_ptr, b_ptr, cols, mask, HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr):
    if HAS_WEIGHT:
        y = y * tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    if HAS_BIAS:
        y = y + tl.load(b_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    return y


@triton.jit
def _layernorm_fused_kernel(
    out_ptr, in_ptr, w_ptr, b_ptr, in_row_stride, out_row_stride, n_cols, n_cols_f, eps,
    HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    # The whole row fits in one block: one read and one write per element.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=0.0).to(tl.float32)
    # Exact division: rstd can be about 1/sqrt(eps), so a mean error of 1 ulp shows.
    mean = tl.math.div_rn(tl.sum(x, axis=0), n_cols_f)
    xc = tl.where(mask, x - mean, 0.0)
    var = tl.sum(xc * xc, axis=0) / n_cols
    y = _affine(xc / tl.sqrt(var + eps), w_ptr, b_ptr, cols, mask, HAS_WEIGHT, HAS_BIAS)
    tl.store(out_ptr + row * out_row_stride + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _layernorm_looped_kernel(
    out_ptr, in_ptr, w_ptr, b_ptr, in_row_stride, out_row_stride, n_cols, n_cols_f, eps,
    HAS_WEIGHT: tl.constexpr, HAS_BIAS: tl.constexpr, BLOCK_SIZE: tl.constexpr,
):
    # Long rows: pass 1 finds the mean, pass 2 the centred variance, pass 3 writes.
    row = tl.program_id(0).to(tl.int64)
    in_row = in_ptr + row * in_row_stride
    out_row = out_ptr + row * out_row_stride
    acc = tl.zeros([BLOCK_SIZE], tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        acc += tl.load(in_row + cols, mask=cols < n_cols, other=0.0).to(tl.float32)
    mean = tl.math.div_rn(tl.sum(acc, axis=0), n_cols_f)
    acc = tl.zeros([BLOCK_SIZE], tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(in_row + cols, mask=mask, other=0.0).to(tl.float32)
        xc = tl.where(mask, x - mean, 0.0)
        acc += xc * xc
    rstd = 1.0 / tl.sqrt(tl.sum(acc, axis=0) / n_cols + eps)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(in_row + cols, mask=mask, other=0.0).to(tl.float32)
        y = _affine((x - mean) * rstd, w_ptr, b_ptr, cols, mask, HAS_WEIGHT, HAS_BIAS)
        tl.store(out_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _num_warps(block_size: int) -> int:
    if block_size >= 4096:
        return 16
    if block_size >= 2048:
        return 8
    return 4


def _check_param(name, p, x, n_cols):
    if p is None:
        return None
    if p.shape != (n_cols,) or p.dtype != x.dtype or p.device != x.device:
        raise ValueError(
            f"layer_norm: {name} must be a 1-D {x.dtype} tensor of size {n_cols} on {x.device}"
        )
    return p.contiguous()


def layer_norm(
    x: torch.Tensor,
    weight: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Return LayerNorm of x over its last dimension."""
    if x.dim() == 0:
        raise ValueError("layer_norm: input must have at least one dimension")
    if not x.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError("layer_norm: input must be a CUDA tensor")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(f"layer_norm: unsupported dtype {x.dtype}")
    n_cols = x.shape[-1]
    weight = _check_param("weight", weight, x, n_cols)
    bias = _check_param("bias", bias, x, n_cols)
    if x.stride(-1) != 1:
        x = x.contiguous()
    n_rows = x.numel() // n_cols if n_cols else 0
    if n_rows == 0:
        return torch.empty_like(x)
    x2d = x.reshape(n_rows, n_cols)
    out = torch.empty_like(x2d)
    block = triton.next_power_of_2(n_cols)
    if block <= MAX_FUSED_BLOCK:
        kernel = _layernorm_fused_kernel
    else:
        kernel, block = _layernorm_looped_kernel, MAX_FUSED_BLOCK
    with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
        # An absent weight or bias gets x as a dummy pointer; the kernel does not read it.
        kernel[(n_rows,)](
            out, x2d,
            x2d if weight is None else weight,
            x2d if bias is None else bias,
            x2d.stride(0), out.stride(0), n_cols, float(n_cols), eps,
            HAS_WEIGHT=weight is not None, HAS_BIAS=bias is not None,
            BLOCK_SIZE=block, num_warps=_num_warps(block),
        )
    return out.reshape(x.shape)
