"""Benchmark matmul kernels against PyTorch and print a Markdown table."""

import argparse

import torch
from triton.testing import do_bench

from tiny_kernels import cuda as tk_cuda
from tiny_kernels import triton as tk_triton

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--dtype", choices=DTYPES, default="fp16")
    args = parser.parse_args()
    dtype = DTYPES[args.dtype]

    impls = {"PyTorch": torch.matmul, "CUDA": tk_cuda.matmul, "Triton": tk_triton.matmul}
    print(f"GPU: {torch.cuda.get_device_name()}, dtype: {args.dtype}\n")
    head = " | ".join(f"{n} (ms)" for n in impls)
    print(f"| Shape | {head} | CUDA TFLOPS | Triton TFLOPS | Speed-up |")
    print("| --- " * (len(impls) + 4) + "|")
    for n in args.sizes:
        a = torch.randn(n, n, device="cuda", dtype=dtype)
        b = torch.randn(n, n, device="cuda", dtype=dtype)
        ms = {name: do_bench(lambda f=f, a=a, b=b: f(a, b)) for name, f in impls.items()}
        tflops = {name: 2 * n**3 / (t * 1e-3) / 1e12 for name, t in ms.items()}
        speedup = ms["PyTorch"] / ms["Triton"]
        times = " | ".join(f"{t:.4f}" for t in ms.values())
        print(
            f"| {n}x{n}x{n} | {times} | {tflops['CUDA']:.1f} | {tflops['Triton']:.1f} "
            f"| {speedup:.2f}x |"
        )


if __name__ == "__main__":
    main()
