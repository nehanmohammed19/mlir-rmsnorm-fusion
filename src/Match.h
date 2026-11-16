#ifndef RMS_MATCH_H
#define RMS_MATCH_H

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include <optional>

namespace rms {

struct Match {
  mlir::linalg::GenericOp add;
  mlir::linalg::GenericOp reduce;
  mlir::linalg::GenericOp normalize;
  mlir::linalg::FillOp fill;
  int64_t rows;
  int64_t width;
};

std::optional<Match> matchRMSNorm(mlir::linalg::GenericOp normalize);

} // namespace rms

#endif
