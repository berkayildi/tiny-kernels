# LayerNorm profile

> Nsight Compute profile of the CUDA and Triton LayerNorm kernels on a T4. See [README.md](../README.md) for the full benchmark, and [softmax.md](softmax.md) for the Phase 1 profile.

- Last update: 2026-12-14
- Source: `ncu --set full` on Colab, Tesla T4, fp16, input 4096x4096, with weight and bias

---

## Summary

- Both kernels are memory-bound, but neither reaches the 80% DRAM throughput of the Triton softmax.
- The Triton fused kernel uses 68% of DRAM bandwidth. The CUDA kernel uses 65%.
- The CUDA kernel spends more SM time: 69% against 46% for Triton. Its Welford merge does one division for each element.
- Next fix for CUDA: sum and sum of squares of centred values per thread, then merge with Welford only across threads.
- Next fix for Triton: the looped kernel for rows over 8192 columns reads each row three times and drops to 0.76x of PyTorch.

## Metrics

ncu locks the SM clock at 585 MHz, so the durations are longer than in the benchmark.

| Metric                 | CUDA `layernorm_kernel` | Triton `_layernorm_fused_kernel` |
| ---------------------- | ----------------------- | -------------------------------- |
| Duration (us)          | 417.6                   | 336.7                            |
| DRAM throughput (%)    | 65.1                    | 68.4                             |
| SM throughput (%)      | 69.1                    | 45.6                             |
| L1/TEX throughput (%)  | 73.2                    | 65.9                             |
| L2 throughput (%)      | 26.8                    | 23.1                             |
| Block size             | 256                     | 512                              |
| Registers per thread   | 49                      | 31                               |
| Achieved occupancy (%) | 93.9                    | 92.1                             |

## Bottleneck

- CUDA: pass 1 runs a Welford `merge` for each element, with a division. SM throughput is 69%, so compute and memory both limit the kernel.
- CUDA pass 2 reads the row again from global memory. The row is 8 KB, so most of these reads hit L1 or L2.
- Triton: the fused kernel loads the row once and keeps it in registers. It also loads weight and bias for each row.
- The benchmark agrees. In fp16 at 4096 columns, Triton takes 0.280 ms, CUDA 0.297 ms and PyTorch 0.387 ms.
- The Triton GB/s column counts three reads for the looped kernel. At 4096x16384 fp16 it shows 307 GB/s, so some re-reads hit L2.

## Reproduce

1. Open `notebooks/t4.ipynb` in Colab with a T4 GPU.
2. Run all cells. The last cell prints these sections from `docs/layernorm.ncu-rep`.
