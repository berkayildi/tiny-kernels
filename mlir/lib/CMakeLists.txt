add_mlir_dialect_library(MLIRTk
  TkDialect.cpp
  FuseMatmulRelu.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include/tk

  DEPENDS
  MLIRTkOpsIncGen
  MLIRTkPassesIncGen
)

# Link through libMLIR.dylib when MLIR is built with it.
mlir_target_link_libraries(MLIRTk PUBLIC
  MLIRIR
  MLIRFuncDialect
  MLIRPass
  MLIRRewrite
  MLIRTransformUtils
)
