"""Benchmark the attention kernel against PyTorch and print a Markdown table."""

import argparse
import math

import torch
import torch.nn.functional as F
from triton.testing import do_bench

from tiny_kernels import triton as tk_triton

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def naive(q, k, v, causal):
    """Return attention with the full score matrix in memory."""
    s = (q @ k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    if causal:
        n_q, n_kv = s.shape[-2:]
        mask = torch.ones(n_q, n_kv, dtype=torch.bool, device=q.device).tril()
        s = s.masked_fill(~mask, float("-inf"))
    return torch.softmax(s.float(), dim=-1).to(q.dtype) @ v


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    parser.add_argument("--causal", action="store_true")
    args = parser.parse_args()
    dtype = DTYPES[args.dtype]
    b, h, d, causal = args.batch, args.heads, args.head_dim, args.causal

    impls = {
        "SDPA": lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=causal),
        "Naive": lambda q, k, v: naive(q, k, v, causal),
        "Triton": lambda q, k, v: tk_triton.attention(q, k, v, causal=causal),
    }
    print(f"GPU: {torch.cuda.get_device_name()}, dtype: {args.dtype}, batch: {b}, heads: {h}, "
          f"head_dim: {d}, causal: {causal}\n")
    head = " | ".join(f"{n} (ms)" for n in impls)
    print(f"| Seq len | {head} | Triton TFLOPS | Speed-up |")
    print("| --- " * (len(impls) + 3) + "|")
    for n in args.seq_lens:
        q, k, v = (torch.randn(b, h, n, d, device="cuda", dtype=dtype) for _ in range(3))
        ms = {name: do_bench(lambda f=f, q=q, k=k, v=v: f(q, k, v)) for name, f in impls.items()}
        # Two matmuls of 2*n*n*d FLOPs each. The causal mask skips about half.
        flops = 4 * b * h * n * n * d / (2 if causal else 1)
        tflops = flops / (ms["Triton"] * 1e-3) / 1e12
        times = " | ".join(f"{t:.4f}" for t in ms.values())
        print(f"| {n} | {times} | {tflops:.1f} | {ms['SDPA'] / ms['Triton']:.2f}x |")
        del q, k, v
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
