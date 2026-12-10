"""Row-wise softmax over the last dimension in Triton."""

import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

MAX_FUSED_BLOCK = 8192


@triton.jit
def _softmax_fused_kernel(
    out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr
):
    # The whole row fits in one block: one read and one write per element.
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    x = tl.load(in_ptr + row * in_row_stride + cols, mask=mask, other=-float("inf"))
    x = x.to(tl.float32)
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    y = num / tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit
def _softmax_online_kernel(
    out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols, BLOCK_SIZE: tl.constexpr
):
    # Long rows: pass 1 keeps a running max and sum, pass 2 writes the output.
    row = tl.program_id(0).to(tl.int64)
    in_row = in_ptr + row * in_row_stride
    out_row = out_ptr + row * out_row_stride
    m = tl.full([BLOCK_SIZE], -float("inf"), tl.float32)
    s = tl.zeros([BLOCK_SIZE], tl.float32)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        x = tl.load(in_row + cols, mask=cols < n_cols, other=-float("inf")).to(tl.float32)
        m_new = tl.maximum(m, x)
        # Guard lanes that saw only -inf, so that -inf - -inf does not give NaN.
        m_safe = tl.where(m_new == -float("inf"), 0.0, m_new)
        s = s * tl.exp(m - m_safe) + tl.exp(x - m_safe)
        m = m_new
    row_max = tl.max(m, axis=0)
    row_sum = tl.sum(tl.where(m == -float("inf"), 0.0, s * tl.exp(m - row_max)), axis=0)
    for start in range(0, n_cols, BLOCK_SIZE):
        cols = start + tl.arange(0, BLOCK_SIZE)
        mask = cols < n_cols
        x = tl.load(in_row + cols, mask=mask, other=-float("inf")).to(tl.float32)
        y = tl.exp(x - row_max) / row_sum
        tl.store(out_row + cols, y.to(out_ptr.dtype.element_ty), mask=mask)


def _num_warps(block_size: int) -> int:
    if block_size >= 4096:
        return 16
    if block_size >= 2048:
        return 8
    return 4


def softmax(x: torch.Tensor) -> torch.Tensor:
    """Return softmax of x over its last dimension."""
    if x.dim() == 0:
        raise ValueError("softmax: input must have at least one dimension")
    if not x.is_cuda and os.environ.get("TRITON_INTERPRET") != "1":
        raise ValueError("softmax: input must be a CUDA tensor")
    if x.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(f"softmax: unsupported dtype {x.dtype}")
    if x.stride(-1) != 1:
        x = x.contiguous()
    n_cols = x.shape[-1]
    x2d = x.reshape(-1, n_cols)
    out = torch.empty_like(x2d)
    n_rows = x2d.shape[0]
    if n_rows == 0 or n_cols == 0:
        return out.reshape(x.shape)
    block = triton.next_power_of_2(n_cols)
    if block <= MAX_FUSED_BLOCK:
        kernel = _softmax_fused_kernel
    else:
        kernel, block = _softmax_online_kernel, MAX_FUSED_BLOCK
    with torch.cuda.device(x.device) if x.is_cuda else nullcontext():
        kernel[(n_rows,)](
            out, x2d, x2d.stride(0), out.stride(0), n_cols,
            BLOCK_SIZE=block, num_warps=_num_warps(block),
        )
    return out.reshape(x.shape)
