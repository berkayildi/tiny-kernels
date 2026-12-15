# MLIR fusion pass

> Design and tests of the `tk` MLIR dialect and the pass that fuses `tk.matmul` and `tk.relu`. See [README.md](../README.md) for the build steps, and [matmul.md](matmul.md) for the matmul kernel.

- Last update: 2026-12-15
- Source: LLVM and MLIR 23.1.7 from Homebrew, macOS arm64.

---

## Summary

- The `tk` dialect has 3 ops on 2D float tensors: `tk.matmul`, `tk.relu` and `tk.matmul_relu`.
- The pass `--tk-fuse-matmul-relu` replaces `tk.relu(tk.matmul(a, b))` with `tk.matmul_relu(a, b)`.
- The pass fuses only when the ReLU is the single user of the matmul result.
- `tk-opt` is an `mlir-opt` driver with the `tk` dialect and pass. 3 lit tests pass with FileCheck.
- CI builds `tk-opt` on a macOS runner and runs the lit tests.

## Why fuse

- Unfused, the matmul writes C to memory. The ReLU reads C and writes it again.
- Fused, the kernel applies the ReLU to the accumulator tile in registers. It writes C once.
- For an MxN output in fp16, the fusion removes 2 x M x N x 2 bytes of DRAM traffic.
- This is the epilogue fusion that cuBLASLt, CUTLASS and Triton kernels use.

## Pass

- The pass runs on `func.func`. It uses the greedy pattern rewrite driver with one pattern on `tk.relu`.
- The pattern checks that the ReLU input comes from `tk.matmul` in the same block, and that the matmul result has one use.
- It replaces the ReLU with `tk.matmul_relu` and erases the matmul.
- A chain of matmul and ReLU pairs fuses in one run, because each pair matches on its own.
- When a second op uses the matmul result, the pass does not fuse. A fused op would compute the matmul twice.

Input:

```mlir
%0 = tk.matmul %a, %b : tensor<64x32xf32>, tensor<32x16xf32> -> tensor<64x16xf32>
%1 = tk.relu %0 : tensor<64x16xf32>
```

Output of `tk-opt --tk-fuse-matmul-relu`:

```mlir
%0 = tk.matmul_relu %arg0, %arg1 : tensor<64x32xf32>, tensor<32x16xf32> -> tensor<64x16xf32>
```

## Tests

| File                         | Check                                                                 |
| ---------------------------- | --------------------------------------------------------------------- |
| `test/fuse-matmul-relu.mlir` | Fusion on static, dynamic and chained shapes. No fusion on 2 uses, an argument or a nested region. |
| `test/ops.mlir`              | The 3 ops print and parse back with no change.                        |
| `test/invalid.mlir`          | The verifier rejects a bad inner dim, result shape and element type.  |

## Layout

| Path                     | Content                                     |
| ------------------------ | ------------------------------------------- |
| `include/tk/TkOps.td`    | Dialect and op definitions in TableGen      |
| `include/tk/TkPasses.td` | Pass definition in TableGen                 |
| `lib/TkDialect.cpp`      | Dialect registration and the shape verifier |
| `lib/FuseMatmulRelu.cpp` | Rewrite pattern and pass                    |
| `tools/tk-opt/`          | `mlir-opt` driver with the `tk` dialect     |
| `test/`                  | lit and FileCheck tests                     |
