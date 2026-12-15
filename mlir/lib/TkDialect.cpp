#include "tk/TkDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::tk;

#include "tk/TkOpsDialect.cpp.inc"

void TkDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tk/TkOps.cpp.inc"
      >();
}

/// Checks the shapes of a matmul-like op: [M, K] x [K, N] -> [M, N].
static LogicalResult verifyMatmulShapes(Operation *op, RankedTensorType lhs,
                                        RankedTensorType rhs,
                                        RankedTensorType result) {
  if (lhs.getElementType() != rhs.getElementType() ||
      lhs.getElementType() != result.getElementType())
    return op->emitOpError("requires the same element type on all operands and the result");

  auto compatible = [](int64_t a, int64_t b) {
    return ShapedType::isDynamic(a) || ShapedType::isDynamic(b) || a == b;
  };
  if (!compatible(lhs.getDimSize(1), rhs.getDimSize(0)))
    return op->emitOpError("requires lhs dim 1 to match rhs dim 0, got ")
           << lhs.getDimSize(1) << " and " << rhs.getDimSize(0);
  if (!compatible(result.getDimSize(0), lhs.getDimSize(0)) ||
      !compatible(result.getDimSize(1), rhs.getDimSize(1)))
    return op->emitOpError("requires result shape [lhs dim 0, rhs dim 1]");
  return success();
}

LogicalResult MatmulOp::verify() {
  return verifyMatmulShapes(*this, getLhs().getType(), getRhs().getType(),
                            getResult().getType());
}

LogicalResult MatmulReluOp::verify() {
  return verifyMatmulShapes(*this, getLhs().getType(), getRhs().getType(),
                            getResult().getType());
}

#define GET_OP_CLASSES
#include "tk/TkOps.cpp.inc"
