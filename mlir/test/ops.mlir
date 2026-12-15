// RUN: tk-opt %s | tk-opt | FileCheck %s

// The ops print and parse back with no change.
// CHECK-LABEL: func.func @roundtrip
// CHECK: tk.matmul %arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32> -> tensor<2x4xf32>
// CHECK: tk.relu %{{.*}} : tensor<2x4xf32>
// CHECK: tk.matmul_relu %arg0, %arg1 : tensor<2x3xf32>, tensor<3x4xf32> -> tensor<2x4xf32>
func.func @roundtrip(%a: tensor<2x3xf32>, %b: tensor<3x4xf32>) -> (tensor<2x4xf32>, tensor<2x4xf32>) {
  %0 = tk.matmul %a, %b : tensor<2x3xf32>, tensor<3x4xf32> -> tensor<2x4xf32>
  %1 = tk.relu %0 : tensor<2x4xf32>
  %2 = tk.matmul_relu %a, %b : tensor<2x3xf32>, tensor<3x4xf32> -> tensor<2x4xf32>
  return %1, %2 : tensor<2x4xf32>, tensor<2x4xf32>
}
