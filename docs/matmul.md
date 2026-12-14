# Matmul kernels and T4 hardware note

> Design and Nsight Compute profile of the CUDA and Triton tiled matmul, and how the T4 caches, shared memory, tensor cores and streams limit them. See [README.md](../README.md) for the full benchmark, and [layernorm.md](layernorm.md) for the Phase 2 profile.

- Last update: 2026-12-14
- Source: `ncu --set full` on Colab, Tesla T4, 2048x2048x2048, Triton 3.8.0, PyTorch 2.14.1. T4 data from the NVIDIA T4 and Turing data sheets.

---

## Summary

- PyTorch (cuBLAS) reaches 22.6 TFLOPS in fp16 at 4096. Our best fp16 kernel reaches 4.5 TFLOPS.
- Triton 3.8 emits no `mma.sync` on `sm_75`. fp16 `tl.dot` fell back to FMA, spilled registers and ran at 1.0 TFLOPS.
- Fix: below `sm_80`, Triton converts fp16 tiles to fp32 first. fp16 now runs at 4.5 TFLOPS. fp32 runs at 4.1 TFLOPS, 1.05x of PyTorch.
- The CUDA fp16 kernel uses tensor cores with WMMA and reaches 4.4 TFLOPS. Its 27 KB of shared memory limits occupancy to 25%.
- All kernels accumulate in fp32. A test checks that an fp16 sum of 4096 ones gives 4096.
- Next fix for CUDA WMMA: reuse the A and B tiles for the output tile, use 128-bit loads, and double-buffer the tiles.

## Kernels

| Kernel                    | dtype          | Cores          | Tile, threads           |
| ------------------------- | -------------- | -------------- | ----------------------- |
| CUDA `matmul_wmma_kernel` | fp16           | Tensor cores   | 64x64x32, 128 threads   |
| CUDA `matmul_kernel`      | fp32, bf16     | SIMT FMA       | 64x64x16, 256 threads   |
| Triton `_matmul_kernel`   | all, autotuned | SIMT FMA on T4 | 64 to 128, 4 or 8 warps |

## Metrics

ncu locks the SM clock at 600 MHz, so the durations are longer than in the benchmark.

| Metric                 | CUDA WMMA, fp16 | CUDA SIMT, fp32 | Triton, fp16 |
| ---------------------- | --------------- | --------------- | ------------ |
| Duration (ms)          | 6.84            | 11.59           | 7.59         |
| SM throughput (%)      | 42.5            | 58.3            | 75.9         |
| L1/TEX throughput (%)  | 34.0            | 93.8            | 76.9         |
| DRAM throughput (%)    | 9.1             | 18.3            | 4.5          |
| L2 hit rate (%)        | 77.3            | 60.6            | 84.3         |
| Registers per thread   | 94              | 64              | 160          |
| Shared memory (KB)     | 27.1            | 8.3             | 24.6         |
| Achieved occupancy (%) | 24.7            | 95.4            | 24.2         |

Triton picked a 128x64 tile with 4 warps. In run 1, fp16 `tl.dot` on FMA used 255 registers, 65% DRAM throughput and took 14.79 ms.

## Bottleneck

- CUDA WMMA: shared memory limits the kernel to 2 blocks per SM. The fp32 output tile alone is 17 KB.
- With 8 warps per SM, the scalar global loads cannot hide their latency. SM throughput is only 42%.
- CUDA SIMT: L1 throughput is 94%. Shared-memory reads limit the kernel, not DRAM.
- Each SIMT thread reads 8 scalar values from shared memory for 16 FMA. Reads of B have 2-way bank conflicts.
- Triton: SM throughput is 76%. The fp16 to fp32 conversions and FMA limit the kernel. 160 registers allow only 25% occupancy.
- No kernel is DRAM-bound. DRAM throughput is 18% or less for all three.

## T4 hardware

| Item                    | T4 value                               |
| ----------------------- | -------------------------------------- |
| Architecture            | Turing, `sm_75`                        |
| SMs                     | 40                                     |
| Tensor cores            | 320, 8 per SM                          |
| Peak fp16, tensor cores | 65 TFLOPS                              |
| Peak fp32, SIMT         | 8.1 TFLOPS                             |
| DRAM                    | 16 GB GDDR6, 320 GB/s                  |
| L2 cache                | 4 MB                                   |
| L1 and shared memory    | 96 KB per SM, up to 64 KB of it shared |
| Registers               | 64K 32-bit registers per SM            |
| Threads                 | 1024 per SM                            |

## Caches

- A naive matmul reads each input element N times from DRAM. Tiles cut this to N divided by the tile size.
- The ridge point is peak FLOPS divided by DRAM bandwidth. It is 25 FLOP/byte for fp32 SIMT and 203 FLOP/byte for fp16 tensor cores.
- The CUDA 64x64 tile does 32 FMA for each element that it loads. In fp32 this is 16 FLOP/byte from DRAM, below the ridge.
- L2 hits lift the real intensity. The L2 hit rate is 61% to 84%, so DRAM throughput stays at 18% or less.
- Triton launches the tiles in groups of 8 row tiles. Each group uses one column tile of B while it is still in L2.

## Shared memory

- The CUDA SIMT kernel keeps a 64x16 tile of A and a 16x64 tile of B in shared memory as fp32. This is 8.3 KB per block.
- A is stored transposed with a pad of 2 columns. The pad puts the 32 writes of a warp in 32 different banks.
- The WMMA kernel keeps fp16 tiles of A and B, plus a 64x64 fp32 output tile. This is 27.1 KB per block.
- The T4 gives up to 64 KB of shared memory per SM, so only 2 WMMA blocks fit on one SM.
- `sm_75` has no `cp.async`, so `num_stages=2` cannot overlap the global loads with the math as on `sm_80`.

## Tensor cores

- WMMA splits each 16x16x16 fp16 tile into Turing `mma` instructions, with an fp32 accumulator.
- On fp16 at 4096, the CUDA WMMA kernel takes 32.4 ms. The CUDA SIMT kernel took 65.0 ms in run 1.
- Triton 3.8 does not use tensor cores on `sm_75`. The PTX of `_matmul_kernel` has 0 `mma.sync` instructions.
- cuBLAS reaches 22.6 TFLOPS, 35% of the 65 TFLOPS peak. Our WMMA kernel reaches 4.4 TFLOPS, 6.8% of the peak.
- The T4 has no TF32 and no native bfloat16 tensor-core path. Tests skip bfloat16 on GPUs below `sm_80`.

## Streams

- All kernels launch on the current PyTorch stream, so they order correctly with other PyTorch work.
- A 2048x2048 matmul has 1024 CUDA blocks for 40 SMs. One launch fills the GPU, so a second stream gives no overlap.
- A second stream helps for small independent matmuls, or to overlap host-to-device copies with compute.

## Reproduce

1. Open `notebooks/t4.ipynb` in Colab with a T4 GPU.
2. Run all cells. The last cell prints these sections from `docs/matmul.ncu-rep`.
