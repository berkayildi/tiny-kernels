// RUN: tk-opt %s --tk-fuse-matmul-relu --split-input-file --allow-unregistered-dialect | FileCheck %s

// The pass fuses a matmul with one ReLU user.
// CHECK-LABEL: func.func @fuse
// CHECK-SAME: (%[[A:.*]]: tensor<64x32xf32>, %[[B:.*]]: tensor<32x16xf32>)
// CHECK-NEXT: %[[C:.*]] = tk.matmul_relu %[[A]], %[[B]] : tensor<64x32xf32>, tensor<32x16xf32> -> tensor<64x16xf32>
// CHECK-NEXT: return %[[C]]
func.func @fuse(%a: tensor<64x32xf32>, %b: tensor<32x16xf32>) -> tensor<64x16xf32> {
  %0 = tk.matmul %a, %b : tensor<64x32xf32>, tensor<32x16xf32> -> tensor<64x16xf32>
  %1 = tk.relu %0 : tensor<64x16xf32>
  return %1 : tensor<64x16xf32>
}

// -----

// The pass keeps the dynamic shape.
// CHECK-LABEL: func.func @fuse_dynamic
// CHECK: tk.matmul_relu {{.*}} -> tensor<?x?xf16>
// CHECK-NOT: tk.relu
func.func @fuse_dynamic(%a: tensor<?x8xf16>, %b: tensor<8x?xf16>) -> tensor<?x?xf16> {
  %0 = tk.matmul %a, %b : tensor<?x8xf16>, tensor<8x?xf16> -> tensor<?x?xf16>
  %1 = tk.relu %0 : tensor<?x?xf16>
  return %1 : tensor<?x?xf16>
}

// -----

// The pass fuses each matmul and ReLU pair in a chain.
// CHECK-LABEL: func.func @fuse_chain
// CHECK: %[[X:.*]] = tk.matmul_relu %arg0, %arg1
// CHECK: tk.matmul_relu %[[X]], %arg2
// CHECK-NOT: tk.matmul {{.*}}
// CHECK-NOT: tk.relu
func.func @fuse_chain(%a: tensor<4x4xf32>, %b: tensor<4x4xf32>, %c: tensor<4x4xf32>) -> tensor<4x4xf32> {
  %0 = tk.matmul %a, %b : tensor<4x4xf32>, tensor<4x4xf32> -> tensor<4x4xf32>
  %1 = tk.relu %0 : tensor<4x4xf32>
  %2 = tk.matmul %1, %c : tensor<4x4xf32>, tensor<4x4xf32> -> tensor<4x4xf32>
  %3 = tk.relu %2 : tensor<4x4xf32>
  return %3 : tensor<4x4xf32>
}

// -----

// The pass does not fuse when another op uses the matmul result.
// CHECK-LABEL: func.func @no_fuse_two_uses
// CHECK: %[[M:.*]] = tk.matmul
// CHECK: %[[R:.*]] = tk.relu %[[M]]
// CHECK-NOT: tk.matmul_relu
// CHECK: return %[[M]], %[[R]]
func.func @no_fuse_two_uses(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) -> (tensor<8x8xf32>, tensor<8x8xf32>) {
  %0 = tk.matmul %a, %b : tensor<8x8xf32>, tensor<8x8xf32> -> tensor<8x8xf32>
  %1 = tk.relu %0 : tensor<8x8xf32>
  return %0, %1 : tensor<8x8xf32>, tensor<8x8xf32>
}

// -----

// The pass does not fuse a ReLU of a function argument.
// CHECK-LABEL: func.func @no_fuse_arg
// CHECK: tk.relu %arg0
// CHECK-NOT: tk.matmul_relu
func.func @no_fuse_arg(%x: tensor<8x8xf32>) -> tensor<8x8xf32> {
  %0 = tk.relu %x : tensor<8x8xf32>
  return %0 : tensor<8x8xf32>
}

// -----

// The pass does not move a matmul into a nested region, such as a loop body.
// CHECK-LABEL: func.func @no_fuse_nested_region
// CHECK: %[[M:.*]] = tk.matmul
// CHECK: "test.loop"
// CHECK-NEXT: tk.relu %[[M]]
// CHECK-NOT: tk.matmul_relu
func.func @no_fuse_nested_region(%a: tensor<8x8xf32>, %b: tensor<8x8xf32>) {
  %0 = tk.matmul %a, %b : tensor<8x8xf32>, tensor<8x8xf32> -> tensor<8x8xf32>
  "test.loop"() ({
    %1 = tk.relu %0 : tensor<8x8xf32>
    "test.use"(%1) : (tensor<8x8xf32>) -> ()
  }) : () -> ()
  return
}
