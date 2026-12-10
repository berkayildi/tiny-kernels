"""Benchmark softmax kernels against PyTorch and print a Markdown table."""

import argparse

import torch
from triton.testing import do_bench

from tiny_kernels import cuda as tk_cuda
from tiny_kernels import triton as tk_triton

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, nargs="+", default=[256, 1024, 4096, 16384, 32768])
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    args = parser.parse_args()
    dtype = DTYPES[args.dtype]

    impls = {
        "PyTorch": lambda x: torch.softmax(x, dim=-1),
        "CUDA": tk_cuda.softmax,
        "Triton": tk_triton.softmax,
    }
    print(f"GPU: {torch.cuda.get_device_name()}, dtype: {args.dtype}\n")
    print("| Shape | " + " | ".join(f"{n} (ms)" for n in impls) + " | Triton GB/s | Speed-up |")
    print("| --- " * (len(impls) + 3) + "|")
    for n_cols in args.cols:
        x = torch.randn(args.rows, n_cols, device="cuda", dtype=dtype)
        ms = {name: do_bench(lambda f=f, x=x: f(x)) for name, f in impls.items()}
        # The online kernel for long rows reads the input twice.
        passes = 2 if n_cols <= tk_triton.MAX_FUSED_BLOCK else 3
        gbps = passes * x.numel() * x.element_size() / (ms["Triton"] * 1e-3) / 1e9
        speedup = ms["PyTorch"] / ms["Triton"]
        times = " | ".join(f"{t:.4f}" for t in ms.values())
        print(f"| {args.rows}x{n_cols} | {times} | {gbps:.0f} | {speedup:.2f}x |")


if __name__ == "__main__":
    main()
