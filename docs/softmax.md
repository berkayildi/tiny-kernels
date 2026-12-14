# Softmax profile

> Nsight Compute profile of the CUDA and Triton softmax kernels on a T4. See [README.md](../README.md) for the full benchmark.

- Last update: 2026-12-14
- Source: `ncu --set full` on Colab, Tesla T4, fp16, input 4096x4096

---

## Summary

- Both kernels are memory-bound. Softmax reads each value once and does little maths with it.
- The Triton fused kernel uses 80% of DRAM bandwidth. The CUDA kernel uses 48%.
- The CUDA kernel reads each row twice from global memory, with 2-byte loads.
- Next fix for CUDA: keep the row in registers or shared memory, and use vector loads.
- Next fix for Triton: rows over 8192 columns use the online kernel, which also reads each row twice.

## Metrics

ncu locks the SM clock at 585 MHz, so the durations are longer than in the benchmark.

| Metric                 | CUDA `softmax_kernel` | Triton `_softmax_fused_kernel` |
| ---------------------- | --------------------- | ------------------------------ |
| Duration (us)          | 575.7                 | 284.6                          |
| DRAM throughput (%)    | 48.4                  | 80.3                           |
| SM throughput (%)      | 41.1                  | 49.2                           |
| L1/TEX throughput (%)  | 31.0                  | 62.6                           |
| L2 throughput (%)      | 15.5                  | 27.0                           |
| Block size             | 256                   | 512                            |
| Registers per thread   | 46                    | 22                             |
| Achieved occupancy (%) | 96.5                  | 91.4                           |

## Bottleneck

- CUDA: occupancy is 96%, but DRAM throughput is only 48%. ncu reports a latency problem, not a resource limit.
- CUDA pass 1 reads one 2-byte value for each thread and loop step, then runs `merge` with two `__expf` calls. Pass 2 reads the row again.
- Triton: the fused kernel loads the full row into registers once. It writes it once. At 80% of DRAM peak, little speed is left to get.
- The benchmark agrees. In fp16 at 4096 columns, Triton takes 0.280 ms, CUDA 0.340 ms and PyTorch 0.390 ms.
- At 16384 columns and more, Triton switches to `_softmax_online_kernel` and drops to 0.71x of PyTorch in fp16.

## Reproduce

1. Open `notebooks/t4.ipynb` in Colab with a T4 GPU.
2. Run all cells. The last cell prints these sections from `docs/softmax.ncu-rep`.
