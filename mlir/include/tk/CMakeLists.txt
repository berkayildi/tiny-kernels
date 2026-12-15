add_mlir_dialect(TkOps tk)

set(LLVM_TARGET_DEFINITIONS TkPasses.td)
mlir_tablegen(TkPasses.h.inc --gen-pass-decls -name Tk)
add_public_tablegen_target(MLIRTkPassesIncGen)
