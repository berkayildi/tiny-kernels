#ifndef TK_OPS
#define TK_OPS

include "mlir/IR/OpBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Tk_Dialect : Dialect {
  let name = "tk";
  let summary = "Tensor ops for the tiny-kernels fusion sample";
  let cppNamespace = "::mlir::tk";
}

class Tk_Op<string mnemonic, list<Trait> traits = []> :
    Op<Tk_Dialect, mnemonic, traits>;

def Tk_Matrix : 2DTensorOf<[AnyFloat]>;

def Tk_MatmulOp : Tk_Op<"matmul", [Pure]> {
  let summary = "Matrix product C = A @ B";
  let arguments = (ins Tk_Matrix:$lhs, Tk_Matrix:$rhs);
  let results = (outs Tk_Matrix:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)
  }];
  let hasVerifier = 1;
}

def Tk_ReluOp : Tk_Op<"relu", [Pure, AllTypesMatch<["input", "result"]>]> {
  let summary = "Element-wise max(x, 0)";
  let arguments = (ins AnyRankedTensor:$input);
  let results = (outs AnyRankedTensor:$result);
  let assemblyFormat = "$input attr-dict `:` type($input)";
}

def Tk_MatmulReluOp : Tk_Op<"matmul_relu", [Pure]> {
  let summary = "Matrix product with a ReLU epilogue, C = max(A @ B, 0)";
  let arguments = (ins Tk_Matrix:$lhs, Tk_Matrix:$rhs);
  let results = (outs Tk_Matrix:$result);
  let assemblyFormat = [{
    $lhs `,` $rhs attr-dict `:` type($lhs) `,` type($rhs) `->` type($result)
  }];
  let hasVerifier = 1;
}

#endif // TK_OPS
