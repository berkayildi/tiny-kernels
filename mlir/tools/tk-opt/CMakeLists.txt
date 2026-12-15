add_llvm_executable(tk-opt tk-opt.cpp)
llvm_update_compile_flags(tk-opt)
mlir_target_link_libraries(tk-opt PRIVATE
  MLIRFuncDialect
  MLIROptLib
  MLIRTransforms
)
target_link_libraries(tk-opt PRIVATE MLIRTk)
mlir_check_all_link_libraries(tk-opt)
