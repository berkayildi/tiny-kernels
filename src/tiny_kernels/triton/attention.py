"""Flash-attention forward pass in Triton."""

import math
import os
from contextlib import nullcontext

import torch
import triton
import triton.language as tl

MAX_HEAD_DIM = 128
LOG2E = 1.4426950408889634
# The CPU interpreter runs one fixed config. On a GPU, the autotuner picks one per shape.
INTERPRET_CONFIG = {"BLOCK_M": 32, "BLOCK_N": 32}
CONFIGS = [
    triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=2),
    triton.Config({"BLOCK_M": 32, "BLOCK_N": 32}, num_warps=4, num_stages=1),
]


@triton.jit
def _attention_kernel(
    o_ptr, q_ptr, k_ptr, v_ptr, qk_scale, H, N_Q, N_KV, D,
    stride_qb, stride_qh, stride_qm, stride_qd,
    stride_kb, stride_kh, stride_kn, stride_kd,
    stride_vb, stride_vh, stride_vn, stride_vd,
    stride_ob, stride_oh, stride_om, stride_od,
    CAUSAL: tl.constexpr, UPCAST: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    # One program computes BLOCK_M query rows of one (batch, head) pair.
    # One flat grid axis, because CUDA limits axes 1 and 2 to 65535.
    n_tiles_m = tl.cdiv(N_Q, BLOCK_M)
    pid_bh = tl.program_id(0) // n_tiles_m
    pid_m = tl.program_id(0) % n_tiles_m
    b = (pid_bh // H).to(tl.int64)
    h = (pid_bh % H).to(tl.int64)
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = tl.arange(0, BLOCK_N)
    # int64 offsets: a permuted input can have a head_dim stride over 2^31 / BLOCK_D.
    rd = tl.arange(0, BLOCK_D).to(tl.int64)
    m_mask = rm < N_Q
    d_mask = rd < D

    q_ptrs = (q_ptr + b * stride_qb + h * stride_qh + rm[:, None].to(tl.int64) * stride_qm
              + rd[None, :] * stride_qd)
    q = tl.load(q_ptrs, mask=m_mask[:, None] & d_mask[None, :], other=0.0)
    if UPCAST:
        q = q.to(tl.float32)
    k_base = k_ptr + b * stride_kb + h * stride_kh + rd[:, None] * stride_kd
    v_base = v_ptr + b * stride_vb + h * stride_vh + rd[None, :] * stride_vd

    # Online softmax state per row: running max in log2 units, running sum, output.
    m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
    l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
    # Causal mask is top-left aligned, as in PyTorch SDPA. Skip tiles above the diagonal.
    if CAUSAL:
        hi = tl.minimum(N_KV, (pid_m + 1) * BLOCK_M)
    else:
        hi = N_KV
    for start_n in range(0, hi, BLOCK_N):
        cols = start_n + rn
        n_mask = cols < N_KV
        k = tl.load(k_base + cols[None, :].to(tl.int64) * stride_kn,
                    mask=d_mask[:, None] & n_mask[None, :], other=0.0)
        v = tl.load(v_base + cols[:, None].to(tl.int64) * stride_vn,
                    mask=n_mask[:, None] & d_mask[None, :], other=0.0)
        # Below sm_80, Triton has no tensor-core path. fp32 FMA is faster than fp16 FMA there.
        if UPCAST:
            qk = tl.dot(q, k.to(tl.float32), input_precision="ieee")
        else:
            qk = tl.dot(q, k)
        qk = qk * qk_scale
        mask = n_mask[None, :]
        if CAUSAL:
            mask = mask & (cols[None, :] <= rm[:, None])
        qk = tl.where(mask, qk, float("-inf"))
        # Column 0 is in the first tile and valid for each row, so m_new is finite.
        m_new = tl.maximum(m_i, tl.max(qk, 1))
        p = tl.math.exp2(qk - m_new[:, None])
        alpha = tl.math.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None]
        if UPCAST:
            acc = tl.dot(p, v.to(tl.float32), acc, input_precision="ieee")
        else:
            acc = tl.dot(p.to(v.dtype), v, acc)
        m_i = m_new

    acc = acc / l_i[:, None]
    o_ptrs = (o_ptr + b * stride_ob + h * stride_oh + rm[:, None].to(tl.int64) * stride_om
              + rd[None, :] * stride_od)
    tl.store(o_ptrs, acc.to(o_ptr.dtype.element_ty), mask=m_mask[:, None] & d_mask[None, :])


_attention_autotuned = triton.autotune(configs=CONFIGS, key=["N_Q", "N_KV", "D"])(
    _attention_kernel
)


def attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Return softmax(q @ k^T * scale) @ v for (batch, heads, seq, head_dim) inputs."""
    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if q.dim() != 4 or k.dim() != 4 or v.dim() != 4:
        raise ValueError("attention: inputs must be 4-D (batch, heads, seq, head_dim)")
    if k.shape != v.shape:
        raise ValueError(f"attention: k {tuple(k.shape)} and v {tuple(v.shape)} do not match")
    if q.shape[:2] != k.shape[:2] or q.shape[3] != k.shape[3]:
        raise ValueError(f"attention: q {tuple(q.shape)} and k {tuple(k.shape)} do not match")
    if not (q.device == k.device == v.device):
        raise ValueError("attention: inputs must be on the same device")
    if not q.is_cuda and not interpret:
        raise ValueError("attention: inputs must be CUDA tensors")
    if not (q.dtype == k.dtype == v.dtype):
        raise TypeError(f"attention: dtypes {q.dtype}, {k.dtype}, {v.dtype} do not match")
    if q.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise TypeError(f"attention: unsupported dtype {q.dtype}")
    batch, heads, n_q, d = q.shape
    n_kv = k.shape[2]
    if not 1 <= d <= MAX_HEAD_DIM:
        raise ValueError(f"attention: head_dim must be 1 to {MAX_HEAD_DIM}, got {d}")
    o = torch.empty_like(q, memory_format=torch.contiguous_format)
    if n_q == 0 or batch * heads == 0:
        return o
    if n_kv == 0:
        raise ValueError("attention: k and v need at least one position")
    scale = 1 / math.sqrt(d) if scale is None else scale
    # tl.dot needs each block dimension to be at least 16.
    block_d = max(16, triton.next_power_of_2(d))
    upcast = q.dtype == torch.float32 or (
        q.is_cuda and torch.cuda.get_device_capability(q.device) < (8, 0)
    )
    args = (o, q, k, v, scale * LOG2E, heads, n_q, n_kv, d,
            *q.stride(), *k.stride(), *v.stride(), *o.stride())
    consts = {"CAUSAL": causal, "UPCAST": upcast, "BLOCK_D": block_d}
    with torch.cuda.device(q.device) if q.is_cuda else nullcontext():
        if interpret:
            grid = (batch * heads * triton.cdiv(n_q, INTERPRET_CONFIG["BLOCK_M"]),)
            _attention_kernel[grid](*args, **consts, **INTERPRET_CONFIG)
        else:
            def grid(meta):
                return (batch * heads * triton.cdiv(n_q, meta["BLOCK_M"]),)

            _attention_autotuned[grid](*args, **consts)
    return o
