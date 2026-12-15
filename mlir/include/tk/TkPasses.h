#ifndef TK_TKPASSES_H
#define TK_TKPASSES_H

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "tk/TkDialect.h"

namespace mlir::tk {

#define GEN_PASS_DECL
#include "tk/TkPasses.h.inc"

#define GEN_PASS_REGISTRATION
#include "tk/TkPasses.h.inc"

} // namespace mlir::tk

#endif // TK_TKPASSES_H
