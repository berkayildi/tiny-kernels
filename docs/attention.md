# Flash-attention kernel

> Design, Nsight Compute profile and limits of the Triton flash-attention forward kernel on the T4. See [README.md](../README.md) for the full benchmark, and [matmul.md](matmul.md) for the T4 hardware note.

- Last update: 2026-12-15
- Source: `ncu --set full` on Colab, Tesla T4, batch 4, 8 heads, seq 2048, head_dim 64, fp16, Triton 3.8.0, PyTorch 2.14.1.

---

## Summary

- The Triton kernel matches PyTorch SDPA in float64 within the dtype tolerances. 41 tests pass on the T4 and on the CPU interpreter.
- fp16: Triton reaches 1.8 TFLOPS, 0.15x of SDPA. SDPA runs a CUTLASS kernel on tensor cores.
- fp32: Triton reaches 1.6 to 1.7 TFLOPS, 0.62x to 0.89x of SDPA.
- The causal mask skips the tiles above the diagonal. In the profile, the causal kernel takes 51% of the time of the full kernel.
- A sweep of 96 configs found a best of 1.89 TFLOPS. Tuning gives 3%, so the limit is the FMA path, not the tile shape.
- Next step on `sm_80` or later: fp16 `tl.dot` on tensor cores, with no change to the kernel.

## Kernel

- One program computes `BLOCK_M` query rows of one (batch, head) pair. The grid is one flat axis.
- The loop loads one `BLOCK_N` tile of K and V, computes `Q @ K^T`, and updates an online softmax.
- The softmax keeps a running row max and a running row sum in fp32. It rescales the output when the max changes.
- The kernel works in base 2. It multiplies the scale by `log2(e)` once and uses `exp2`.
- The full score matrix never goes to DRAM. The kernel reads Q once and K and V once per query tile.
- Below `sm_80`, the kernel converts fp16 tiles to fp32. Triton 3.8 has no tensor-core path on `sm_75`.

## Metrics

ncu locks the SM clock at 600 MHz, so the durations are longer than in the benchmark.

| Metric                 | Triton, full | Triton, causal | SDPA, CUTLASS |
| ---------------------- | ------------ | -------------- | ------------- |
| Duration (ms)          | 66.00        | 33.86          | 4.70          |
| SM throughput (%)      | 18.2         | 18.0           | 39.3          |
| L1/TEX throughput (%)  | 98.1         | 97.9           | 88.1          |
| DRAM throughput (%)    | 0.2          | 0.4            | 2.7           |
| Registers per thread   | 197          | 223            | 155           |
| Shared memory (KB)     | 20.5         | 20.5           | 18.9          |
| Achieved occupancy (%) | 24.9         | 24.8           | 36.4          |

Under ncu, the autotuner picked a 32x32 tile with 4 warps. In the benchmark it picked 64x64 with 4 warps.

## Bottleneck

- L1 throughput is 98%. The FMA form of `tl.dot` moves each operand through shared memory for each tile.
- SM throughput is only 18%. The warps wait on shared memory, not on math.
- 197 to 223 registers per thread allow only 2 warps per scheduler, which is 25% occupancy.
- DRAM throughput is below 1%. The kernel is not memory-bound, as expected for flash-attention.
- SDPA uses tensor cores at 30.6% of their peak. This gives it a 14x lead in fp16.

## Config sweep

The sweep ran fp16 at seq 2048 with `BLOCK_M` 16 to 128, `BLOCK_N` 16 to 64, 1 to 8 warps and 1 or 2 stages.

| Tile    | Warps | Stages | Time (ms) | TFLOPS | Registers | Spills |
| ------- | ----- | ------ | --------- | ------ | --------- | ------ |
| 64x64   | 4     | 2      | 18.18     | 1.89   | 168       | 2      |
| 64x64   | 8     | 1      | 23.18     | 1.48   | 255       | 4      |
| 64x32   | 8     | 1      | 24.70     | 1.39   | 204       | 0      |
| 32x32   | 4     | 1      | 24.95     | 1.38   | 197       | 0      |

The autotuner already has the best config. Tiles over 64x64 spill registers.

## Reproduce

1. Open `notebooks/t4.ipynb` in Colab with a T4 GPU.
2. Run all cells. The last cell prints these sections from `docs/attention.ncu-rep`.
