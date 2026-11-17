#include "FusePass.h"

#include "Emit.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/SmallVector.h"
#include <iterator>

using namespace mlir;

namespace rms {
namespace {

struct FusePass : PassWrapper<FusePass, OperationPass<func::FuncOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FusePass)

  FusePass() = default;
  FusePass(const FusePass &other) : PassWrapper(other) {}

  Option<uint64_t> scratchBytes{*this, "scratch-bytes",
      llvm::cl::desc("Byte budget for the residual tile"), llvm::cl::init(4096)};
  Option<bool> report{*this, "report", llvm::cl::desc("Emit planning remarks"),
                      llvm::cl::init(false)};

  StringRef getArgument() const final { return "fuse-residual-rmsnorm"; }
  StringRef getDescription() const final {
    return "Fuse residual add and RMSNorm under a residual scratch budget";
  }

  void getDependentDialects(DialectRegistry &registry) const final {
    registry.insert<arith::ArithDialect, math::MathDialect, memref::MemRefDialect,
                    scf::SCFDialect, tensor::TensorDialect>();
  }

  void runOnOperation() final {
    // Collect only matching consumers. The transform erases their producers.
    SmallVector<linalg::GenericOp> candidates;
    getOperation().walk([&](linalg::GenericOp op) {
      if (matchRMSNorm(op))
        candidates.push_back(op);
    });

    IRRewriter rewriter(&getContext());
    for (linalg::GenericOp op : candidates) {
      auto match = matchRMSNorm(op);
      if (!match)
        continue;
      auto uses = match->add->getResult(0).getUses();
      if (std::distance(uses.begin(), uses.end()) != 2 ||
          !match->reduce->getResult(0).hasOneUse()) {
        if (report)
          op->emitRemark("rmsnorm skipped: shared intermediate");
        continue;
      }
      auto tile = planTile(match->rows, match->width, scratchBytes);
      if (!tile) {
        if (report)
          op->emitRemark("rmsnorm skipped: one residual row exceeds scratch budget");
        continue;
      }
      if (report)
        op->emitRemark() << "rmsnorm fused: tile_rows=" << tile->rowsPerTile
                         << " scratch_bytes=" << tile->scratchBytes;

      rewriter.setInsertionPoint(op);
      Value output = emitTiledRMSNorm(rewriter, *match, *tile);
      rewriter.replaceOp(op, output);
      rewriter.eraseOp(match->reduce);
      rewriter.eraseOp(match->add);
      if (match->fill->use_empty())
        rewriter.eraseOp(match->fill);
    }
  }
};

} // namespace

void registerFusePass() { PassRegistration<FusePass>(); }

} // namespace rms
