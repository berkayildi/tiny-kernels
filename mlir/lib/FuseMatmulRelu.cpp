#include "tk/TkPasses.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

namespace mlir::tk {
#define GEN_PASS_DEF_TKFUSEMATMULRELU
#include "tk/TkPasses.h.inc"
} // namespace mlir::tk

using namespace mlir;
using namespace mlir::tk;

namespace {

/// Rewrites relu(matmul(a, b)) to matmul_relu(a, b).
struct FuseMatmulReluPattern : OpRewritePattern<ReluOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ReluOp relu,
                                PatternRewriter &rewriter) const override {
    auto matmul = relu.getInput().getDefiningOp<MatmulOp>();
    if (!matmul)
      return rewriter.notifyMatchFailure(relu, "input is not tk.matmul");
    // Another user still needs the product without the ReLU.
    if (!matmul.getResult().hasOneUse())
      return rewriter.notifyMatchFailure(relu, "tk.matmul has other uses");
    // Fusion across blocks could move the matmul into a loop body.
    if (matmul->getBlock() != relu->getBlock())
      return rewriter.notifyMatchFailure(relu, "tk.matmul is in another block");

    rewriter.replaceOpWithNewOp<MatmulReluOp>(relu, relu.getType(),
                                              matmul.getLhs(), matmul.getRhs());
    rewriter.eraseOp(matmul);
    return success();
  }
};

struct TkFuseMatmulReluPass
    : tk::impl::TkFuseMatmulReluBase<TkFuseMatmulReluPass> {
  void runOnOperation() override {
    RewritePatternSet patterns(&getContext());
    patterns.add<FuseMatmulReluPattern>(&getContext());
    if (failed(applyPatternsGreedily(getOperation(), std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace
