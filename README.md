# tiny-kernels

> GPU kernels for transformer ops in CUDA and Triton, benchmarked and profiled against PyTorch.

- Last update: 2026-12-10

---

## Summary

- Goal: write softmax, LayerNorm, matmul and flash-attention as CUDA and Triton kernels.
- Each kernel must match PyTorch output and report its speed against PyTorch.
- Each kernel gets an Nsight Compute profile and a short note on its bottleneck.
- The last phase adds an MLIR pass that fuses two ops.
- Hardware: free Colab or Kaggle T4 GPUs.
- Status: Phase 1, softmax, has code and CPU tests. Next: T4 tests, benchmark and profile.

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
2. If the repo is private, add a GitHub token with read access as the secret `GH_TOKEN`.
3. Run all cells. The notebook clones the repo, installs it, runs the tests, the benchmark and the profile.

## Results

Results go here after each phase. Each row gives the input shape, the PyTorch time, the kernel times and the Triton speed-up.

| Kernel | Shape | PyTorch (ms) | CUDA (ms) | Triton (ms) | Speed-up |
| ------ | ----- | ------------ | --------- | ----------- | -------- |

## Licence

MIT. See [LICENSE](LICENSE).
