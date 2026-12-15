# tiny-kernels

> GPU kernels for transformer ops in CUDA and Triton, benchmarked and profiled against PyTorch.

- Last update: 2026-12-15

---

## Summary

- Goal: write softmax, LayerNorm, matmul and flash-attention as CUDA and Triton kernels.
- Each kernel must match PyTorch output and report its speed against PyTorch.
- Each kernel gets an Nsight Compute profile and a short note on its bottleneck.
- The last phase adds an MLIR pass that fuses two ops.
- Hardware: free Colab or Kaggle T4 GPUs.
- Status: Phase 5, MLIR op fusion pass, is done. 3 lit tests pass in CI.
- Phase 6 adds speed-up charts to the results. Data is in `docs/results/`.

## Roadmap

| Phase | Kernel               | CUDA | Triton | Profile |
| ----- | -------------------- | ---- | ------ | ------- |
| 1     | Softmax              | Yes  | Yes    | Yes     |
| 2     | LayerNorm            | Yes  | Yes    | Yes     |
| 3     | Matmul, tiled        | Yes  | Yes    | Yes     |
| 4     | Flash-attention, fwd | No   | Yes    | Yes     |
| 5     | MLIR op fusion pass  | n/a  | n/a    | n/a     |

Phase 5 is a pass in C++ and TableGen, not a kernel.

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
| `docs/results/`            | Benchmark results as CSV                        |
| `docs/charts/`             | Speed-up charts made from the CSV files         |

## Setup

1. Open `notebooks/t4.ipynb` in Colab or Kaggle with a T4 GPU.
2. Run all cells. The notebook clones the repo, installs it, runs the tests, the benchmark and the profile.

To build the MLIR pass and run its tests on macOS:

1. Run `brew install llvm cmake ninja`.
2. Run `pip install lit`.
3. Run `cmake -G Ninja -S mlir -B mlir/build -DMLIR_DIR="$(brew --prefix llvm)/lib/cmake/mlir" -DLLVM_EXTERNAL_LIT="$(which lit)"`.
4. Run `cmake --build mlir/build --target check-tk`.

To make the charts from the CSV files:

1. Run `pip install "matplotlib>=3.8"`.
2. Run `python bench/plot_results.py`.

## Results

Each chart shows the speed-up from the table below it. GPU: Tesla T4 on Colab, 2026-12-14. Speed-up is PyTorch time divided by Triton time. The T4 peak memory bandwidth is 320 GB/s.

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

![Softmax speed-up](docs/charts/softmax.svg)

![LayerNorm speed-up](docs/charts/layernorm.svg)

Profile and bottleneck notes: [docs/softmax.md](docs/softmax.md), [docs/layernorm.md](docs/layernorm.md). LayerNorm runs with weight and bias.

Matmul is square, MxKxN. CUDA fp16 uses tensor cores with WMMA. Triton 3.8 has no tensor-core path on the T4, so it converts fp16 to fp32. Peak: 65 TFLOPS fp16 on tensor cores, 8.1 TFLOPS fp32.

| dtype | Shape          | PyTorch (ms) | CUDA (ms) | Triton (ms) | CUDA TFLOPS | Triton TFLOPS | Speed-up |
| ----- | -------------- | ------------ | --------- | ----------- | ----------- | ------------- | -------- |
| fp16  | 512x512x512    | 0.0256       | 0.0944    | 0.0689      | 2.8         | 3.9           | 0.37x    |
| fp16  | 1024x1024x1024 | 0.0605       | 0.4953    | 0.4897      | 4.3         | 4.4           | 0.12x    |
| fp16  | 2048x2048x2048 | 0.5136       | 3.8641    | 3.8542      | 4.4         | 4.5           | 0.13x    |
| fp16  | 4096x4096x4096 | 6.0734       | 32.4416   | 30.5804     | 4.2         | 4.5           | 0.20x    |
| fp32  | 512x512x512    | 0.0952       | 0.1858    | 0.0677      | 1.4         | 4.0           | 1.41x    |
| fp32  | 1024x1024x1024 | 0.4193       | 0.8292    | 0.5061      | 2.6         | 4.2           | 0.83x    |
| fp32  | 2048x2048x2048 | 4.3757       | 7.9349    | 4.1831      | 2.2         | 4.1           | 1.05x    |
| fp32  | 4096x4096x4096 | 34.9638      | 76.0948   | 33.1711     | 1.8         | 4.1           | 1.05x    |

![Matmul speed-up](docs/charts/matmul.svg)

Matmul profile and T4 hardware note: [docs/matmul.md](docs/matmul.md).

Attention is (batch 4, heads 8, seq, head_dim 64). Naive is PyTorch with the full score matrix. Speed-up is SDPA time divided by Triton time. SDPA and naive fp16 use tensor cores. Triton on the T4 does not.

| Mask   | dtype | Seq len | SDPA (ms) | Naive (ms) | Triton (ms) | Triton TFLOPS | Speed-up |
| ------ | ----- | ------- | --------- | ---------- | ----------- | ------------- | -------- |
| Full   | fp16  | 512     | 0.2408    | 1.0998     | 1.6627      | 1.3           | 0.14x    |
| Full   | fp16  | 1024    | 0.6545    | 4.3149     | 4.7270      | 1.8           | 0.14x    |
| Full   | fp16  | 2048    | 2.7377    | 17.0118    | 18.8051     | 1.8           | 0.15x    |
| Full   | fp16  | 4096    | 11.3533   | 65.9292    | 75.8084     | 1.8           | 0.15x    |
| Causal | fp16  | 512     | 0.1934    | 1.4273     | 0.9369      | 1.1           | 0.21x    |
| Causal | fp16  | 1024    | 0.3545    | 5.5902     | 3.5386      | 1.2           | 0.10x    |
| Causal | fp16  | 2048    | 1.4649    | 22.4753    | 13.6052     | 1.3           | 0.11x    |
| Causal | fp16  | 4096    | 6.0164    | 89.1403    | 53.8069     | 1.3           | 0.11x    |
| Full   | fp32  | 512     | 1.1717    | 1.1574     | 1.3098      | 1.6           | 0.89x    |
| Full   | fp32  | 1024    | 3.0966    | 4.9389     | 4.9970      | 1.7           | 0.62x    |
| Full   | fp32  | 2048    | 12.3916   | 18.9268    | 19.9545     | 1.7           | 0.62x    |

![Attention speed-up](docs/charts/attention.svg)

Attention profile and config sweep: [docs/attention.md](docs/attention.md).

The MLIR pass fuses `tk.matmul` and `tk.relu` into `tk.matmul_relu`. Design and tests: [docs/mlir.md](docs/mlir.md).

## Licence

MIT. See [LICENSE](LICENSE).
