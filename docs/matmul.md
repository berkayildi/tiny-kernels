# Matmul kernels and T4 hardware note

> Design of the CUDA and Triton tiled matmul, and how the T4 caches, shared memory, tensor cores and streams limit them. See [README.md](../README.md) for the full benchmark, and [layernorm.md](layernorm.md) for the Phase 2 profile.

- Last update: 2026-12-14
- Source: NVIDIA T4 and Turing data sheets, the kernel source in `src/tiny_kernels/`

---

## Summary

- The CUDA kernel uses shared-memory tiles and fp32 FMA on the SIMT cores. Its limit is the 8.1 TFLOPS fp32 peak.
- The Triton kernel uses `tl.dot`. For fp16 it runs on the tensor cores, with a 65 TFLOPS peak.
- Both kernels accumulate in fp32. A test checks that an fp16 sum of 4096 ones gives 4096.
- fp32 inputs use IEEE products in Triton, so the result matches PyTorch with TF32 off.
- Next action: run `notebooks/t4.ipynb`, then add the bench table and the ncu metrics.

## T4 hardware

| Item                    | T4 value                                    |
| ----------------------- | ------------------------------------------- |
| Architecture            | Turing, `sm_75`                             |
| SMs                     | 40                                          |
| Tensor cores            | 320, 8 per SM                               |
| Peak fp16, tensor cores | 65 TFLOPS                                   |
| Peak fp32, SIMT         | 8.1 TFLOPS                                  |
| DRAM                    | 16 GB GDDR6, 320 GB/s                       |
| L2 cache                | 4 MB                                        |
| L1 and shared memory    | 96 KB per SM, up to 64 KB of it shared      |
| Registers               | 64K 32-bit registers per SM                 |
| Threads                 | 1024 per SM                                 |

## Caches

- A naive matmul reads each input element N times from DRAM. Tiles cut this to N divided by the tile size.
- The ridge point is peak FLOPS divided by DRAM bandwidth. It is 25 FLOP/byte for fp32 SIMT and 203 FLOP/byte for fp16 tensor cores.
- The CUDA 64x64 tile does 32 FMA for each element that it loads. In fp32 this is 16 FLOP/byte from DRAM, below the ridge.
- L2 hits lift the real intensity. At 2048x2048 fp16, A and B are 8 MB each, so they do not fit in the 4 MB L2.
- Triton launches the tiles in groups of 8 row tiles. Each group uses one column tile of B while it is still in L2.

## Shared memory

- The CUDA kernel keeps a 64x16 tile of A and a 16x64 tile of B in shared memory as fp32. This is 8.3 KB per block.
- Each thread computes a 4x4 output tile in registers. It reads 8 values from shared memory for 16 FMA.
- A is stored transposed with a pad of 2 columns. The pad puts the 32 writes of a warp in 32 different banks.
- The Triton kernel stages A and B tiles in shared memory and converts them to the tensor-core register layout.
- `sm_75` has no `cp.async`, so `num_stages=2` cannot overlap the global loads with the math as on `sm_80`.

## Tensor cores

- A Turing tensor core does a 16x8x8 fp16 matrix multiply-add per instruction, with an fp32 accumulator.
- `tl.dot` on fp16 compiles to `mma.sync` instructions. The CUDA kernel uses plain `fmaf` and no tensor cores.
- The T4 has no TF32 and no native bfloat16 tensor-core path. Tests skip bfloat16 on GPUs below `sm_80`.
- For fp32 inputs, `input_precision="ieee"` keeps `tl.dot` on the SIMT cores.

## Streams

- Both kernels launch on the current PyTorch stream, so they order correctly with other PyTorch work.
- A 2048x2048 matmul has 1024 CUDA blocks for 40 SMs. One launch fills the GPU, so a second stream gives no overlap.
- A second stream helps for small independent matmuls, or to overlap host-to-device copies with compute.
