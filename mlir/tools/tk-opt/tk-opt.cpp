#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Tools/mlir-opt/MlirOptMain.h"
#include "mlir/Transforms/Passes.h"

#include "tk/TkDialect.h"
#include "tk/TkPasses.h"

int main(int argc, char **argv) {
  mlir::registerTransformsPasses();
  mlir::tk::registerTkPasses();

  mlir::DialectRegistry registry;
  registry.insert<mlir::tk::TkDialect, mlir::func::FuncDialect>();

  return mlir::asMainReturnCode(
      mlir::MlirOptMain(argc, argv, "tk-opt: tiny-kernels MLIR driver\n", registry));
}
