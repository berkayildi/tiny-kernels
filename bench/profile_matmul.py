"""Run each matmul kernel in an NVTX range for Nsight Compute. Profile with --nvtx-include profile/."""

import argparse

import torch

from tiny_kernels import cuda as tk_cuda
from tiny_kernels import triton as tk_triton


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=2048)
    args = parser.parse_args()
    a = torch.randn(args.size, args.size, device="cuda", dtype=torch.float16)
    b = torch.randn(args.size, args.size, device="cuda", dtype=torch.float16)
    # The first round compiles and autotunes. ncu profiles only the range.
    tk_cuda.matmul(a, b)
    tk_triton.matmul(a, b)
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("profile"):
        tk_cuda.matmul(a, b)
        tk_triton.matmul(a, b)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
