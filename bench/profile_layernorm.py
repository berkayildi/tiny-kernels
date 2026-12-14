"""Launch each LayerNorm kernel twice for Nsight Compute. Profile with --launch-skip 2."""

import argparse

import torch

from tiny_kernels import cuda as tk_cuda
from tiny_kernels import triton as tk_triton


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--cols", type=int, default=4096)
    args = parser.parse_args()
    x = torch.randn(args.rows, args.cols, device="cuda", dtype=torch.float16)
    w = torch.randn(args.cols, device="cuda", dtype=torch.float16)
    b = torch.randn(args.cols, device="cuda", dtype=torch.float16)
    # The first round compiles; ncu skips it.
    for _ in range(2):
        tk_cuda.layer_norm(x, w, b)
        tk_triton.layer_norm(x, w, b)
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
