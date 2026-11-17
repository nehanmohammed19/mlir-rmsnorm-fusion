#ifndef RMS_EMIT_H
#define RMS_EMIT_H

#include "Match.h"
#include "TilePlan.h"
#include "mlir/IR/PatternMatch.h"

namespace rms {

mlir::Value emitTiledRMSNorm(mlir::IRRewriter &rewriter, const Match &match,
                            TilePlan tile);

} // namespace rms

#endif
