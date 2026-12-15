"""Run the attention kernel in an NVTX range for Nsight Compute. Profile with --nvtx-include profile/."""

import argparse

import torch
import torch.nn.functional as F

from tiny_kernels import triton as tk_triton


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seq-len", type=int, default=2048)
    args = parser.parse_args()
    q, k, v = (torch.randn(4, 8, args.seq_len, 64, device="cuda", dtype=torch.float16)
               for _ in range(3))
    runs = [
        lambda: tk_triton.attention(q, k, v),
        lambda: tk_triton.attention(q, k, v, causal=True),
        lambda: F.scaled_dot_product_attention(q, k, v),
    ]
    # The first round compiles and autotunes. ncu profiles only the range.
    for f in runs:
        f()
    torch.cuda.synchronize()
    with torch.cuda.nvtx.range("profile"):
        for f in runs:
            f()
    torch.cuda.synchronize()


if __name__ == "__main__":
    main()
