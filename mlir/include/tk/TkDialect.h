#ifndef TK_TKDIALECT_H
#define TK_TKDIALECT_H

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "tk/TkOpsDialect.h.inc"

#define GET_OP_CLASSES
#include "tk/TkOps.h.inc"

#endif // TK_TKDIALECT_H
