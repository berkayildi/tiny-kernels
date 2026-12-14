"""Benchmark LayerNorm kernels against PyTorch and print a Markdown table."""

import argparse

import torch
import torch.nn.functional as F
from triton.testing import do_bench

from tiny_kernels import cuda as tk_cuda
from tiny_kernels import triton as tk_triton
from tiny_kernels.triton.layernorm import MAX_FUSED_BLOCK

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, nargs="+", default=[256, 1024, 4096, 16384, 32768])
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    args = parser.parse_args()
    dtype = DTYPES[args.dtype]

    impls = {
        "PyTorch": lambda x, w, b: F.layer_norm(x, (x.shape[-1],), w, b),
        "CUDA": tk_cuda.layer_norm,
        "Triton": tk_triton.layer_norm,
    }
    print(f"GPU: {torch.cuda.get_device_name()}, dtype: {args.dtype}\n")
    print("| Shape | " + " | ".join(f"{n} (ms)" for n in impls) + " | Triton GB/s | Speed-up |")
    print("| --- " * (len(impls) + 3) + "|")
    for n_cols in args.cols:
        x = torch.randn(args.rows, n_cols, device="cuda", dtype=dtype)
        w = torch.randn(n_cols, device="cuda", dtype=dtype)
        b = torch.randn(n_cols, device="cuda", dtype=dtype)
        ms = {name: do_bench(lambda f=f, x=x, w=w, b=b: f(x, w, b)) for name, f in impls.items()}
        # The looped kernel for long rows reads the input three times. Weight and bias stay in L2.
        passes = 2 if n_cols <= MAX_FUSED_BLOCK else 4
        gbps = passes * x.numel() * x.element_size() / (ms["Triton"] * 1e-3) / 1e9
        speedup = ms["PyTorch"] / ms["Triton"]
        times = " | ".join(f"{t:.4f}" for t in ms.values())
        print(f"| {args.rows}x{n_cols} | {times} | {gbps:.0f} | {speedup:.2f}x |")


if __name__ == "__main__":
    main()
