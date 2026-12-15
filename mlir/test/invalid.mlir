// RUN: tk-opt %s --split-input-file --verify-diagnostics

func.func @inner_dim(%a: tensor<2x3xf32>, %b: tensor<4x5xf32>) -> tensor<2x5xf32> {
  // expected-error @+1 {{requires lhs dim 1 to match rhs dim 0, got 3 and 4}}
  %0 = tk.matmul %a, %b : tensor<2x3xf32>, tensor<4x5xf32> -> tensor<2x5xf32>
  return %0 : tensor<2x5xf32>
}

// -----

func.func @result_shape(%a: tensor<2x3xf32>, %b: tensor<3x5xf32>) -> tensor<2x4xf32> {
  // expected-error @+1 {{requires result shape [lhs dim 0, rhs dim 1]}}
  %0 = tk.matmul_relu %a, %b : tensor<2x3xf32>, tensor<3x5xf32> -> tensor<2x4xf32>
  return %0 : tensor<2x4xf32>
}

// -----

func.func @element_type(%a: tensor<2x3xf16>, %b: tensor<3x5xf32>) -> tensor<2x5xf32> {
  // expected-error @+1 {{requires the same element type on all operands and the result}}
  %0 = tk.matmul %a, %b : tensor<2x3xf16>, tensor<3x5xf32> -> tensor<2x5xf32>
  return %0 : tensor<2x5xf32>
}
