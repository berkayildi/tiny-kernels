# tiny-kernels

> GPU kernels for transformer ops in CUDA and Triton, benchmarked and profiled against PyTorch.

- Last update: 2026-12-14

---

## Summary

- Goal: write softmax, LayerNorm, matmul and flash-attention as CUDA and Triton kernels.
- Each kernel must match PyTorch output and report its speed against PyTorch.
- Each kernel gets an Nsight Compute profile and a short note on its bottleneck.
- The last phase adds an MLIR pass that fuses two ops.
- Hardware: free Colab or Kaggle T4 GPUs.
- Status: Phase 2, LayerNorm, is done. 116 tests pass on a T4. Next: Phase 3, tiled matmul.

## Roadmap

| Phase | Kernel               | CUDA | Triton | Profile |
| ----- | -------------------- | ---- | ------ | ------- |
| 1     | Softmax              | Yes  | Yes    | Yes     |
| 2     | LayerNorm            | Yes  | Yes    | Yes     |
| 3     | Matmul, tiled        | Yes  | Yes    | Yes     |
| 4     | Flash-attention, fwd | No   | Yes    | Yes     |
| 5     | MLIR op fusion pass  | n/a  | n/a    | n/a     |

## Layout

| Path                       | Content                                         |
| -------------------------- | ----------------------------------------------- |
| `src/tiny_kernels/triton/` | Triton kernels and their Python wrappers        |
| `src/tiny_kernels/csrc/`   | CUDA kernels and the PyTorch C++ extension      |
| `src/tiny_kernels/cuda/`   | Python loader for the CUDA kernels              |
| `mlir/`                    | MLIR dialect sample and the fusion pass         |
| `bench/`                   | Benchmark scripts against PyTorch               |
| `tests/`                   | Tests that compare each kernel to PyTorch       |
| `notebooks/`               | Colab and Kaggle notebooks that run the project |
| `docs/`                    | Profiles, charts and notes for each kernel      |

## Setup

1. Open `notebooks/t4.ipynb` in Colab or Kaggle with a T4 GPU.
2. Run all cells. The notebook clones the repo, installs it, runs the tests, the benchmark and the profile.

## Results

Results go here after each phase. GPU: Tesla T4 on Colab, 2026-12-14. Speed-up is PyTorch time divided by Triton time. The T4 peak memory bandwidth is 320 GB/s.

| Kernel    | dtype | Shape      | PyTorch (ms) | CUDA (ms) | Triton (ms) | Triton GB/s | Speed-up |
| --------- | ----- | ---------- | ------------ | --------- | ----------- | ----------- | -------- |
| Softmax   | fp16  | 4096x256   | 0.0268       | 0.0813    | 0.0460      | 91          | 0.58x    |
| Softmax   | fp16  | 4096x1024  | 0.1001       | 0.1736    | 0.0761      | 221         | 1.32x    |
| Softmax   | fp16  | 4096x4096  | 0.3904       | 0.3404    | 0.2802      | 239         | 1.39x    |
| Softmax   | fp16  | 4096x16384 | 1.1185       | 1.7443    | 1.5683      | 257         | 0.71x    |
| Softmax   | fp16  | 4096x32768 | 3.1408       | 3.7683    | 3.3120      | 243         | 0.95x    |
| Softmax   | fp32  | 4096x256   | 0.0400       | 0.0895    | 0.0385      | 218         | 1.04x    |
| Softmax   | fp32  | 4096x1024  | 0.1563       | 0.1466    | 0.1481      | 227         | 1.06x    |
| Softmax   | fp32  | 4096x4096  | 0.5555       | 0.6940    | 0.5773      | 232         | 0.96x    |
| Softmax   | fp32  | 4096x16384 | 3.1868       | 3.3298    | 3.3290      | 242         | 0.96x    |
| Softmax   | fp32  | 4096x32768 | 8.4547       | 6.8469    | 6.6975      | 240         | 1.26x    |
| LayerNorm | fp16  | 4096x256   | 0.0574       | 0.0930    | 0.0306      | 137         | 1.87x    |
| LayerNorm | fp16  | 4096x1024  | 0.0872       | 0.0947    | 0.0746      | 225         | 1.17x    |
| LayerNorm | fp16  | 4096x4096  | 0.3873       | 0.2966    | 0.2799      | 240         | 1.38x    |
| LayerNorm | fp16  | 4096x16384 | 1.6546       | 1.7118    | 1.7506      | 307         | 0.95x    |
| LayerNorm | fp16  | 4096x32768 | 3.3310       | 3.5262    | 4.2246      | 254         | 0.79x    |
| LayerNorm | fp32  | 4096x256   | 0.0680       | 0.0942    | 0.0405      | 207         | 1.68x    |
| LayerNorm | fp32  | 4096x1024  | 0.1503       | 0.1454    | 0.1457      | 230         | 1.03x    |
| LayerNorm | fp32  | 4096x4096  | 0.8152       | 0.7760    | 0.5599      | 240         | 1.46x    |
| LayerNorm | fp32  | 4096x16384 | 3.2694       | 3.3804    | 4.2111      | 255         | 0.78x    |
| LayerNorm | fp32  | 4096x32768 | 6.5276       | 6.9096    | 8.5426      | 251         | 0.76x    |

Profile and bottleneck notes: [docs/softmax.md](docs/softmax.md), [docs/layernorm.md](docs/layernorm.md). LayerNorm runs with weight and bias.

## Licence

MIT. See [LICENSE](LICENSE).
