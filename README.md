# tiny-kernels

> GPU kernels for transformer ops in CUDA and Triton, benchmarked and profiled against PyTorch.

- Last update: 2026-12-10

---

## Summary

- Goal: write softmax, LayerNorm and flash-attention as CUDA and Triton kernels.
- Each kernel must match PyTorch output and report its speed against PyTorch.
- Each kernel gets an Nsight Compute profile and a short note on its bottleneck.
- The last phase adds an MLIR pass that fuses two ops.
- Hardware: free Colab or Kaggle T4 GPUs.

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
| `mlir/`                    | MLIR dialect sample and the fusion pass         |
| `bench/`                   | Benchmark scripts against PyTorch               |
| `tests/`                   | Tests that compare each kernel to PyTorch       |
| `notebooks/`               | Colab and Kaggle notebooks that run the project |
| `docs/`                    | Profiles, charts and notes for each kernel      |

## Setup

1. Open a Colab or Kaggle notebook with a T4 GPU.
2. Clone the repo: `git clone https://github.com/berkayildi/tiny-kernels.git`
3. Install the package: `pip install -e "tiny-kernels[dev]"`
4. Run the tests: `pytest tiny-kernels/tests`

## Results

Results go here after each phase. Each row gives the input shape, the PyTorch time, the kernel time and the speed-up.

| Kernel | Shape | PyTorch (ms) | CUDA (ms) | Triton (ms) |
| ------ | ----- | ------------ | --------- | ----------- |

## Licence

MIT. See [LICENSE](LICENSE).
