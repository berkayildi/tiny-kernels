#ifndef TK_PASSES
#define TK_PASSES

include "mlir/Pass/PassBase.td"

def TkFuseMatmulRelu : Pass<"tk-fuse-matmul-relu", "func::FuncOp"> {
  let summary = "Fuse tk.matmul and tk.relu into tk.matmul_relu";
  let description = [{
    Replaces `tk.relu(tk.matmul(a, b))` with `tk.matmul_relu(a, b)` when the
    matmul result has no other use. The fused op writes the product once.
  }];
  let dependentDialects = ["::mlir::tk::TkDialect"];
}

#endif // TK_PASSES
