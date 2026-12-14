"""Tiled matrix multiply in Triton."""

import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

# The CPU interpreter runs one fixed config. On a GPU, the autotuner picks one per shape.
INTERPRET_CONFIG = {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}
CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=8,
                  num_stages=2),
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4,
                  num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 128, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4,
                  num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 8}, num_warps=4,
                  num_stages=2),
]


@triton.jit
def _matmul_kernel(
    c_ptr, a_ptr, b_ptr, M, N, K,
    stride_am, stride_ak, stride_bk, stride_bn, stride_cm, stride_cn,
    UPCAST: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    # Grouped order: GROUP_M row tiles in a row use each column tile of B while it is in L2.
    pid = tl.program_id(0)
    n_tiles_m = tl.cdiv(M, BLOCK_M)
    n_tiles_n = tl.cdiv(N, BLOCK_N)
    group_size = GROUP_M * n_tiles_n
    first_m = (pid // group_size) * GROUP_M
    group_m = tl.minimum(n_tiles_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group_size) % group_m
    pid_n = (pid % group_size) // group_m

    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K).to(tl.int64)
    a_rows = a_ptr + rm[:, None].to(tl.int64) * stride_am
    b_cols = b_ptr + rn[None, :].to(tl.int64) * stride_bn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k in range(0, K, BLOCK_K):
        # int64 offsets: a transposed input can have a K stride over 2^31 / BLOCK_K.
        kk = k + rk
        k_mask = kk < K
        a_ptrs = a_rows + kk[None, :] * stride_ak
        b_ptrs = b_cols + kk[:, None] * stride_bk
        a = tl.load(a_ptrs, mask=(rm[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(b_ptrs, mask=k_mask[:, None] & (rn[None, :] < N), other=0.0)
        # Exact fp32 products, as PyTorch does. Below sm_80, Triton has no tensor-core path.
        if UPCAST:
            acc = tl.dot(a.to(tl.float32), b.to(tl.float32), acc, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)

    c_ptrs = c_ptr + rm[:, None].to(tl.int64) * stride_cm + rn[None, :] * stride_cn
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    tl.store(c_ptrs, acc.to(c_ptr.dtype.element_ty), mask=mask)


_matmul_autotuned = triton.autotune(configs=CONFIGS, key=["M", "N", "K"])(_matmul_kernel)


def matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Return a @ b for 2-D a and b."""
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("matmul: inputs must be 2-D")
    if a.shape[1] != b.shape[0]:
        raise ValueError(f"matmul: shapes {tuple(a.shape)} and {tuple(b.shape)} do not match")
    if a.device != b.device:
        raise ValueError("matmul: inputs must be on the same device")
    if not a.is_cuda and not interpret:
        raise ValueError("matmul: inputs must be CUDA tensors")
    if a.dtype != b.dtype:
        raise TypeError(f"matmul: dtypes {a.dtype} and {b.dtype} do not match")
    if a.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(f"matmul: unsupported dtype {a.dtype}")
    (m, k), n = a.shape, b.shape[1]
    c = torch.empty((m, n), device=a.device, dtype=a.dtype)
    if m == 0 or n == 0:
        return c
    if k == 0:
        return c.zero_()
    args = (c, a, b, m, n, k, *a.stride(), *b.stride(), *c.stride())
    # Below sm_80, tl.dot on fp16 falls back to FMA and spills registers. fp32 FMA is faster.
    upcast = a.dtype == torch.float32 or (
        a.is_cuda and torch.cuda.get_device_capability(a.device) < (8, 0)
    )
    with torch.cuda.device(a.device) if a.is_cuda else nullcontext():
        if interpret:
            cfg = INTERPRET_CONFIG
            grid = (triton.cdiv(m, cfg["BLOCK_M"]) * triton.cdiv(n, cfg["BLOCK_N"]),)
            _matmul_kernel[grid](*args, UPCAST=upcast, **cfg)
        else:
            def grid(meta):
                return (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)

            _matmul_autotuned[grid](*args, UPCAST=upcast)
    return c
