#include "Emit.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "llvm/ADT/STLExtras.h"

using namespace mlir;

namespace rms {
namespace {

Value cloneScalarBody(OpBuilder &builder, Block &body, ValueRange arguments) {
  IRMapping mapping;
  for (auto [argument, value] : llvm::zip(body.getArguments(), arguments))
    mapping.map(argument, value);
  for (Operation &op : body.without_terminator())
    builder.clone(op, mapping);
  return mapping.lookupOrDefault(body.getTerminator()->getOperand(0));
}

} // namespace

Value emitTiledRMSNorm(IRRewriter &rewriter, const Match &match, TilePlan tile) {
  Location loc = match.normalize->getLoc();
  Value x = match.add->getOperand(0);
  Value skip = match.add->getOperand(1);
  Value weight = match.normalize->getOperand(2);
  Value output = match.normalize->getOperand(3);
  Value zero = match.fill->getOperand(0);

  auto c0 = rewriter.create<arith::ConstantIndexOp>(loc, 0);
  auto c1 = rewriter.create<arith::ConstantIndexOp>(loc, 1);
  auto rows = rewriter.create<arith::ConstantIndexOp>(loc, match.rows);
  auto width = rewriter.create<arith::ConstantIndexOp>(loc, match.width);
  auto step = rewriter.create<arith::ConstantIndexOp>(loc, tile.rowsPerTile);
  auto scratchType =
      MemRefType::get({tile.rowsPerTile, match.width}, rewriter.getF32Type());
  auto scratch = rewriter.create<memref::AllocOp>(loc, scratchType);

  auto tiles = rewriter.create<scf::ForOp>(
      loc, c0, rows, step, ValueRange{output},
      [&](OpBuilder &b, Location l, Value base, ValueRange dst) {
        // A single scratch allocation serves every tile, including the tail.
        Value remaining = b.create<arith::SubIOp>(l, rows, base);
        Value count = b.create<arith::MinSIOp>(l, remaining, step);

        b.create<scf::ForOp>(
            l, c0, count, c1, ValueRange{},
            [&](OpBuilder &b, Location l, Value local, ValueRange) {
              Value row = b.create<arith::AddIOp>(l, base, local);
              b.create<scf::ForOp>(
                  l, c0, width, c1, ValueRange{},
                  [&](OpBuilder &b, Location l, Value col, ValueRange) {
                    Value a =
                        b.create<tensor::ExtractOp>(l, x, ValueRange{row, col});
                    Value s = b.create<tensor::ExtractOp>(l, skip,
                                                          ValueRange{row, col});
                    Value residual = cloneScalarBody(
                        b, match.add->getRegion(0).front(), ValueRange{a, s});
                    b.create<memref::StoreOp>(l, residual, scratch,
                                              ValueRange{local, col});
                    b.create<scf::YieldOp>(l);
                  });
              b.create<scf::YieldOp>(l);
            });

        auto emitRows = b.create<scf::ForOp>(
            l, c0, count, c1, dst,
            [&](OpBuilder &b, Location l, Value local, ValueRange out) {
              Value row = b.create<arith::AddIOp>(l, base, local);
              auto reduction = b.create<scf::ForOp>(
                  l, c0, width, c1, ValueRange{zero},
                  [&](OpBuilder &b, Location l, Value col, ValueRange acc) {
                    Value residual = b.create<memref::LoadOp>(
                        l, scratch, ValueRange{local, col});
                    Value sum = cloneScalarBody(b, match.reduce->getRegion(0).front(),
                                                ValueRange{residual, acc[0]});
                    b.create<scf::YieldOp>(l, sum);
                  });

              auto emitColumns = b.create<scf::ForOp>(
                  l, c0, width, c1, out,
                  [&](OpBuilder &b, Location l, Value col, ValueRange current) {
                    Value residual = b.create<memref::LoadOp>(
                        l, scratch, ValueRange{local, col});
                    Value gain =
                        b.create<tensor::ExtractOp>(l, weight, ValueRange{col});
                    Value scaled = cloneScalarBody(b, match.normalize->getRegion(0).front(),
                        ValueRange{residual, reduction.getResult(0), gain});
                    auto inserted = b.create<tensor::InsertOp>(
                        l, scaled, current[0], ValueRange{row, col});
                    b.create<scf::YieldOp>(l, inserted.getResult());
                  });
              b.create<scf::YieldOp>(l, emitColumns.getResults());
            });
        b.create<scf::YieldOp>(l, emitRows.getResults());
      });
  rewriter.create<memref::DeallocOp>(loc, scratch);
  return tiles.getResult(0);
}

} // namespace rms
