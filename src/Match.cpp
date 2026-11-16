#include "Match.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "llvm/ADT/STLExtras.h"
#include <iterator>

using namespace mlir;

namespace rms {
namespace {

// Check the DPS signature before inspecting the scalar region.
bool hasSignature(linalg::GenericOp op, unsigned inputs,
                  ArrayRef<AffineMap> maps,
                  ArrayRef<utils::IteratorType> iterators) {
  return op && op->getNumResults() == 1 &&
         op.getNumDpsInputs() == inputs && op.getNumDpsInits() == 1 &&
         llvm::equal(op.getIndexingMapsArray(), maps) &&
         llvm::equal(op.getIteratorTypesArray(), iterators);
}

bool isPlainF32Tensor(Type type, ArrayRef<int64_t> shape) {
  auto tensor = dyn_cast<RankedTensorType>(type);
  return tensor && !tensor.getEncoding() && tensor.getElementType().isF32() &&
         tensor.getShape() == shape;
}

// The fused program clones the scalar regions to preserve the original
// order of floating-point operations, including any fast-math attributes.
bool isAdd(Block &body) {
  if (body.getOperations().size() != 2)
    return false;
  auto add = dyn_cast<arith::AddFOp>(body.front());
  return add && add.getLhs() == body.getArgument(0) &&
         add.getRhs() == body.getArgument(1) &&
         body.getTerminator()->getOperand(0) == add.getResult();
}

bool isSquareSum(Block &body) {
  if (body.getOperations().size() != 3)
    return false;
  auto square = dyn_cast<arith::MulFOp>(body.front());
  auto add = dyn_cast<arith::AddFOp>(*std::next(body.begin()));
  return square && add && square.getLhs() == body.getArgument(0) &&
         square.getRhs() == body.getArgument(0) &&
         add.getLhs() == body.getArgument(1) &&
         add.getRhs() == square.getResult() &&
         body.getTerminator()->getOperand(0) == add.getResult();
}

bool isNormalize(Block &body, int64_t width) {
  if (body.getOperations().size() != 6)
    return false;
  auto it = body.begin();
  auto mean = dyn_cast<arith::DivFOp>(*it++);
  auto bias = dyn_cast<arith::AddFOp>(*it++);
  auto inv = dyn_cast<math::RsqrtOp>(*it++);
  auto unit = dyn_cast<arith::MulFOp>(*it++);
  auto scale = dyn_cast<arith::MulFOp>(*it++);
  if (!mean || !bias || !inv || !unit || !scale ||
      mean.getLhs() != body.getArgument(1) ||
      bias.getLhs() != mean.getResult() || inv.getOperand() != bias.getResult() ||
      unit.getLhs() != body.getArgument(0) || unit.getRhs() != inv.getResult() ||
      scale.getLhs() != unit.getResult() || scale.getRhs() != body.getArgument(2) ||
      body.getTerminator()->getOperand(0) != scale.getResult())
    return false;

  auto divisor = mean.getRhs().getDefiningOp<arith::ConstantFloatOp>();
  auto epsilon = bias.getRhs().getDefiningOp<arith::ConstantFloatOp>();
  return divisor && epsilon &&
         divisor.value().convertToDouble() == static_cast<float>(width) &&
         epsilon.value().isFinite() && epsilon.value().convertToDouble() > 0.0;
}

} // namespace

std::optional<Match> matchRMSNorm(linalg::GenericOp normalize) {
  if (normalize->getNumResults() != 1)
    return std::nullopt;
  auto type = dyn_cast<RankedTensorType>(normalize->getResult(0).getType());
  if (!type || type.getRank() != 2 || !type.hasStaticShape() ||
      !isPlainF32Tensor(type, type.getShape()))
    return std::nullopt;

  auto [rows, width] = std::pair{type.getDimSize(0), type.getDimSize(1)};
  if (rows <= 0 || width <= 0)
    return std::nullopt;

  MLIRContext *context = normalize.getContext();
  auto matrix = AffineMap::getMultiDimIdentityMap(2, context);
  auto row = AffineMap::get(2, 0, getAffineDimExpr(0, context));
  auto col = AffineMap::get(2, 0, getAffineDimExpr(1, context));
  using I = utils::IteratorType;
  if (!hasSignature(normalize, 3, {matrix, row, col, matrix},
                    {I::parallel, I::parallel}) ||
      !isPlainF32Tensor(normalize->getOperand(2).getType(), {width}) ||
      normalize->getOperand(3).getType() != type ||
      !isNormalize(normalize.getRegion().front(), width))
    return std::nullopt;

  Value residual = normalize->getOperand(0);
  Value sums = normalize->getOperand(1);
  auto add = residual.getDefiningOp<linalg::GenericOp>();
  auto reduce = sums.getDefiningOp<linalg::GenericOp>();
  if (residual.getType() != type || !isPlainF32Tensor(sums.getType(), {rows}) ||
      !hasSignature(add, 2, {matrix, matrix, matrix}, {I::parallel, I::parallel}) ||
      !hasSignature(reduce, 1, {matrix, row}, {I::parallel, I::reduction}) ||
      add->getBlock() != normalize->getBlock() ||
      reduce->getBlock() != normalize->getBlock() ||
      reduce->getOperand(0) != residual || !isAdd(add.getRegion().front()) ||
      !isSquareSum(reduce.getRegion().front()) ||
      llvm::any_of(add->getOperandTypes(), [type](Type t) { return t != type; }))
    return std::nullopt;

  auto fill = reduce->getOperand(1).getDefiningOp<linalg::FillOp>();
  if (!fill || reduce->getOperand(1).getType() != sums.getType())
    return std::nullopt;
  auto zero = fill->getOperand(0).getDefiningOp<arith::ConstantFloatOp>();
  if (!zero || !zero.value().isZero() || zero.value().isNegative())
    return std::nullopt;

  return Match{add, reduce, normalize, fill, rows, width};
}

} // namespace rms
