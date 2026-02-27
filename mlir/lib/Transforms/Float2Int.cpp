//===- Float2Int.cpp - Demote floating-point ops to integer ----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass finds clusters of floating-point operations whose values are
// provably integer-valued and replaces them with equivalent integer operations.
// Integer arithmetic is typically faster, uses less power, and avoids FP
// rounding issues.
//
// The algorithm is based on LLVM's Float2Int pass.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/EquivalenceClasses.h"
#include "llvm/IR/ConstantRange.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_FLOAT2INT
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "float2int"

//===----------------------------------------------------------------------===//
// Predicate mapping
//===----------------------------------------------------------------------===//

/// Map an arith::CmpFPredicate to the corresponding arith::CmpIPredicate.
static std::optional<arith::CmpIPredicate>
mapFCmpPred(arith::CmpFPredicate pred) {
  switch (pred) {
  case arith::CmpFPredicate::OEQ:
  case arith::CmpFPredicate::UEQ:
    return arith::CmpIPredicate::eq;
  case arith::CmpFPredicate::OGT:
  case arith::CmpFPredicate::UGT:
    return arith::CmpIPredicate::sgt;
  case arith::CmpFPredicate::OGE:
  case arith::CmpFPredicate::UGE:
    return arith::CmpIPredicate::sge;
  case arith::CmpFPredicate::OLT:
  case arith::CmpFPredicate::ULT:
    return arith::CmpIPredicate::slt;
  case arith::CmpFPredicate::OLE:
  case arith::CmpFPredicate::ULE:
    return arith::CmpIPredicate::sle;
  case arith::CmpFPredicate::ONE:
  case arith::CmpFPredicate::UNE:
    return arith::CmpIPredicate::ne;
  default:
    return std::nullopt;
  }
}

//===----------------------------------------------------------------------===//
// Float2Int implementation
//===----------------------------------------------------------------------===//

namespace {

class Float2IntImpl {
public:
  Float2IntImpl(unsigned maxIntBW) : maxIntegerBW(maxIntBW) {}

  bool run(FunctionOpInterface func);

private:
  void findRoots(FunctionOpInterface func);
  void walkBackwards();
  std::optional<llvm::ConstantRange> calcRange(Operation *op);
  void walkForwards();
  bool validateAndTransform();
  Value convert(Operation *op, IntegerType toTy, OpBuilder &builder);
  void cleanup();

  void seen(Operation *op, llvm::ConstantRange range) {
    seenInsts.insert_or_assign(op, std::move(range));
    if (!seenOrder.count(op)) {
      seenOrder[op] = insertionIdx++;
    }
  }

  llvm::ConstantRange badRange() {
    return llvm::ConstantRange::getFull(maxIntegerBW + 1);
  }

  llvm::ConstantRange unknownRange() {
    return llvm::ConstantRange::getEmpty(maxIntegerBW + 1);
  }

  unsigned maxIntegerBW;
  std::map<Operation *, llvm::ConstantRange> seenInsts;
  DenseMap<Operation *, unsigned> seenOrder;
  unsigned insertionIdx = 0;
  llvm::SmallSetVector<Operation *, 8> roots;
  llvm::EquivalenceClasses<Operation *> ECs;
  DenseMap<Operation *, Value> convertedInsts;
  SmallVector<Operation *> convertedOrder; // For cleanup in reverse.
};

//===----------------------------------------------------------------------===//
// Phase 1: Find roots
//===----------------------------------------------------------------------===//

void Float2IntImpl::findRoots(FunctionOpInterface func) {
  func.getFunctionBody().walk([&](Operation *op) {
    // Skip vector types.
    if (op->getNumResults() > 0 && isa<VectorType>(op->getResult(0).getType()))
      return;
    if (isa<arith::FPToUIOp, arith::FPToSIOp>(op)) {
      roots.insert(op);
      return;
    }
    if (auto cmpOp = dyn_cast<arith::CmpFOp>(op)) {
      if (mapFCmpPred(cmpOp.getPredicate()))
        roots.insert(op);
    }
  });
}

//===----------------------------------------------------------------------===//
// Phase 2: Walk backwards
//===----------------------------------------------------------------------===//

void Float2IntImpl::walkBackwards() {
  std::deque<Operation *> worklist(roots.begin(), roots.end());

  while (!worklist.empty()) {
    Operation *op = worklist.back();
    worklist.pop_back();

    if (seenInsts.count(op))
      continue;

    // Terminals: integer-to-float conversions.
    if (isa<arith::UIToFPOp, arith::SIToFPOp>(op)) {
      Value input = op->getOperand(0);
      auto intTy = cast<IntegerType>(input.getType());
      unsigned bw = intTy.getWidth();
      auto inputRange = llvm::ConstantRange::getFull(bw);
      if (isa<arith::UIToFPOp>(op))
        seen(op, inputRange.zeroExtend(maxIntegerBW + 1));
      else
        seen(op, inputRange.signExtend(maxIntegerBW + 1));
      continue;
    }

    // Mappable FP operations.
    if (isa<arith::AddFOp, arith::SubFOp, arith::MulFOp, arith::NegFOp,
            arith::FPToUIOp, arith::FPToSIOp, arith::CmpFOp>(op)) {
      seen(op, unknownRange());
    } else {
      seen(op, badRange());
    }

    // Walk FP-typed operands.
    for (Value operand : op->getOperands()) {
      if (!isa<FloatType>(operand.getType()))
        continue;

      if (Operation *defOp = operand.getDefiningOp()) {
        // Skip constant FP values — they are handled in calcRange.
        APFloat dummy(0.0);
        if (matchPattern(operand, m_ConstantFloat(&dummy)))
          continue;

        // Always union — connected ops must be in the same equivalence class.
        ECs.unionSets(op, defOp);
        // Only walk further if this op's range is not already poisoned.
        if (seenInsts.count(op) && seenInsts.at(op) != badRange())
          worklist.push_back(defOp);
      } else {
        // Block argument: can't handle.
        seen(op, badRange());
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Phase 3: Walk forwards
//===----------------------------------------------------------------------===//

std::optional<llvm::ConstantRange> Float2IntImpl::calcRange(Operation *op) {
  unsigned size = maxIntegerBW + 1;

  SmallVector<llvm::ConstantRange> opRanges;
  for (Value operand : op->getOperands()) {
    if (!isa<FloatType>(operand.getType()))
      continue;

    if (Operation *defOp = operand.getDefiningOp()) {
      auto it = seenInsts.find(defOp);
      if (it != seenInsts.end()) {
        if (it->second == unknownRange())
          return std::nullopt;
        opRanges.push_back(it->second);
        continue;
      }
      // Constant FP.
      APFloat fpVal(0.0);
      if (matchPattern(operand, m_ConstantFloat(&fpVal))) {
        if (!fpVal.isFinite())
          return badRange();
        // Reject negative zero — it converts to integer 0 but has different
        // FP semantics.
        if (fpVal.isZero() && fpVal.isNegative())
          return badRange();
        APFloat rounded = fpVal;
        rounded.roundToIntegral(llvm::APFloat::rmNearestTiesToEven);
        if (rounded != fpVal)
          return badRange();
        bool exact;
        APSInt intVal(size, /*isUnsigned=*/false);
        auto status = fpVal.convertToInteger(
            intVal, llvm::APFloat::rmNearestTiesToEven, &exact);
        if (status != llvm::APFloatBase::opOK &&
            status != llvm::APFloatBase::opInexact)
          return badRange();
        opRanges.push_back(llvm::ConstantRange(intVal));
      } else {
        return badRange();
      }
    } else {
      return badRange();
    }
  }

  if (isa<arith::NegFOp>(op)) {
    assert(opRanges.size() == 1);
    auto zero = llvm::ConstantRange(APInt::getZero(size));
    return zero.sub(opRanges[0]);
  }
  if (isa<arith::AddFOp>(op)) {
    assert(opRanges.size() == 2);
    return opRanges[0].add(opRanges[1]);
  }
  if (isa<arith::SubFOp>(op)) {
    assert(opRanges.size() == 2);
    return opRanges[0].sub(opRanges[1]);
  }
  if (isa<arith::MulFOp>(op)) {
    assert(opRanges.size() == 2);
    return opRanges[0].multiply(opRanges[1]);
  }
  if (isa<arith::FPToUIOp, arith::FPToSIOp>(op)) {
    assert(opRanges.size() == 1);
    return opRanges[0];
  }
  if (isa<arith::CmpFOp>(op)) {
    assert(opRanges.size() == 2);
    return opRanges[0].unionWith(opRanges[1]);
  }
  return badRange();
}

void Float2IntImpl::walkForwards() {
  // Collect unknowns in insertion order.
  SmallVector<std::pair<unsigned, Operation *>> unknowns;
  for (auto &[op, range] : seenInsts) {
    if (range == unknownRange())
      unknowns.push_back({seenOrder[op], op});
  }
  llvm::sort(unknowns, llvm::less_first());

  std::deque<Operation *> worklist;
  for (auto &[order, op] : unknowns)
    worklist.push_back(op);

  while (!worklist.empty()) {
    Operation *op = worklist.back();
    worklist.pop_back();

    if (auto range = calcRange(op))
      seen(op, *range);
    else
      worklist.push_front(op);
  }
}

//===----------------------------------------------------------------------===//
// Phase 4: Validate and transform
//===----------------------------------------------------------------------===//

bool Float2IntImpl::validateAndTransform() {
  bool changed = false;

  for (auto ei = ECs.begin(), ee = ECs.end(); ei != ee; ++ei) {
    if (!(*ei)->isLeader())
      continue;

    llvm::ConstantRange range(maxIntegerBW + 1, /*isFullSet=*/false);
    FloatType fpType = nullptr;
    bool fail = false;

    for (auto mi = ECs.member_begin(**ei), me = ECs.member_end();
         mi != me; ++mi) {
      Operation *op = *mi;
      auto it = seenInsts.find(op);
      if (it == seenInsts.end())
        continue;
      range = range.unionWith(it->second);

      if (!roots.contains(op)) {
        if (op->getNumResults() > 0)
          if (auto ft = dyn_cast<FloatType>(op->getResult(0).getType()))
            fpType = ft;
        for (Value result : op->getResults()) {
          for (Operation *user : result.getUsers()) {
            if (!seenInsts.count(user))
              fail = true;
          }
        }
      }
    }

    if (fail || range.isFullSet() || range.isSignWrappedSet())
      continue;
    if (!fpType)
      continue;

    unsigned minBW = range.getMinSignedBits() + 1;
    unsigned maxRepresentable =
        APFloat::semanticsPrecision(fpType.getFloatSemantics()) - 1;
    if (minBW > maxRepresentable)
      continue;

    unsigned intBW;
    if (minBW <= 8)
      intBW = 8;
    else if (minBW <= 16)
      intBW = 16;
    else if (minBW <= 32)
      intBW = 32;
    else if (minBW <= 64)
      intBW = 64;
    else
      continue;

    if (intBW > maxIntegerBW)
      continue;

    LLVM_DEBUG(llvm::dbgs() << "Float2Int: converting cluster to i" << intBW
                            << " (range needs " << minBW << " bits)\n");

    auto intType = IntegerType::get(fpType.getContext(), intBW);
    OpBuilder builder(fpType.getContext());
    for (auto mi = ECs.member_begin(**ei), me = ECs.member_end();
         mi != me; ++mi) {
      convert(*mi, intType, builder);
    }
    changed = true;
  }

  return changed;
}

//===----------------------------------------------------------------------===//
// Convert a single operation
//===----------------------------------------------------------------------===//

Value Float2IntImpl::convert(Operation *op, IntegerType toTy,
                             OpBuilder &builder) {
  if (auto it = convertedInsts.find(op); it != convertedInsts.end())
    return it->second;

  builder.setInsertionPoint(op);
  Location loc = op->getLoc();
  Value newVal;

  // Build converted operands.
  SmallVector<Value> newOps;
  for (Value operand : op->getOperands()) {
    if (!isa<FloatType>(operand.getType())) {
      newOps.push_back(operand);
      continue;
    }

    // Terminals: use original integer input.
    if (isa<arith::UIToFPOp, arith::SIToFPOp>(op)) {
      newOps.push_back(operand);
      continue;
    }

    if (Operation *defOp = operand.getDefiningOp()) {
      if (seenInsts.count(defOp)) {
        newOps.push_back(convert(defOp, toTy, builder));
        continue;
      }
      // ConstantFP.
      APFloat fpVal(0.0);
      if (matchPattern(operand, m_ConstantFloat(&fpVal))) {
        bool exact;
        APSInt intVal(toTy.getWidth(), /*isUnsigned=*/false);
        fpVal.convertToInteger(intVal, llvm::APFloat::rmNearestTiesToEven,
                               &exact);
        newOps.push_back(arith::ConstantOp::create(
            builder, loc, builder.getIntegerAttr(toTy, intVal)));
        continue;
      }
    }
    llvm_unreachable("unexpected operand in float2int convert");
  }

  // Create replacement.
  if (isa<arith::UIToFPOp>(op)) {
    auto inTy = cast<IntegerType>(newOps[0].getType());
    if (inTy.getWidth() < toTy.getWidth())
      newVal = arith::ExtUIOp::create(builder, loc, toTy, newOps[0]);
    else if (inTy.getWidth() > toTy.getWidth())
      newVal = arith::TruncIOp::create(builder, loc, toTy, newOps[0]);
    else
      newVal = newOps[0];
  } else if (isa<arith::SIToFPOp>(op)) {
    auto inTy = cast<IntegerType>(newOps[0].getType());
    if (inTy.getWidth() < toTy.getWidth())
      newVal = arith::ExtSIOp::create(builder, loc, toTy, newOps[0]);
    else if (inTy.getWidth() > toTy.getWidth())
      newVal = arith::TruncIOp::create(builder, loc, toTy, newOps[0]);
    else
      newVal = newOps[0];
  } else if (isa<arith::FPToUIOp>(op)) {
    auto outTy = cast<IntegerType>(op->getResult(0).getType());
    if (toTy.getWidth() < outTy.getWidth())
      newVal = arith::ExtUIOp::create(builder, loc, outTy, newOps[0]);
    else if (toTy.getWidth() > outTy.getWidth())
      newVal = arith::TruncIOp::create(builder, loc, outTy, newOps[0]);
    else
      newVal = newOps[0];
  } else if (isa<arith::FPToSIOp>(op)) {
    auto outTy = cast<IntegerType>(op->getResult(0).getType());
    if (toTy.getWidth() < outTy.getWidth())
      newVal = arith::ExtSIOp::create(builder, loc, outTy, newOps[0]);
    else if (toTy.getWidth() > outTy.getWidth())
      newVal = arith::TruncIOp::create(builder, loc, outTy, newOps[0]);
    else
      newVal = newOps[0];
  } else if (auto cmpOp = dyn_cast<arith::CmpFOp>(op)) {
    auto iPred = mapFCmpPred(cmpOp.getPredicate());
    assert(iPred);
    newVal = arith::CmpIOp::create(builder, loc, *iPred, newOps[0], newOps[1]);
  } else if (isa<arith::NegFOp>(op)) {
    auto zero =
        arith::ConstantOp::create(builder, loc, builder.getIntegerAttr(toTy, 0));
    newVal = arith::SubIOp::create(builder, loc, zero, newOps[0]);
  } else if (isa<arith::AddFOp>(op)) {
    newVal = arith::AddIOp::create(builder, loc, newOps[0], newOps[1]);
  } else if (isa<arith::SubFOp>(op)) {
    newVal = arith::SubIOp::create(builder, loc, newOps[0], newOps[1]);
  } else if (isa<arith::MulFOp>(op)) {
    newVal = arith::MulIOp::create(builder, loc, newOps[0], newOps[1]);
  } else {
    llvm_unreachable("unexpected op in float2int convert");
  }

  if (roots.contains(op))
    op->getResult(0).replaceAllUsesWith(newVal);

  convertedInsts[op] = newVal;
  convertedOrder.push_back(op);
  return newVal;
}

//===----------------------------------------------------------------------===//
// Phase 5: Cleanup
//===----------------------------------------------------------------------===//

void Float2IntImpl::cleanup() {
  for (auto it = convertedOrder.rbegin(), end = convertedOrder.rend();
       it != end; ++it) {
    if ((*it)->use_empty())
      (*it)->erase();
  }
}

//===----------------------------------------------------------------------===//
// Entry point
//===----------------------------------------------------------------------===//

bool Float2IntImpl::run(FunctionOpInterface func) {
  findRoots(func);
  if (roots.empty())
    return false;
  walkBackwards();
  walkForwards();
  bool changed = validateAndTransform();
  if (changed)
    cleanup();
  return changed;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct Float2IntPass : public impl::Float2IntBase<Float2IntPass> {
  using Float2IntBase::Float2IntBase;

  void runOnOperation() override {
    bool changed = false;

    getOperation()->walk([&](FunctionOpInterface func) {
      if (func.isExternal())
        return;
      Float2IntImpl impl(maxIntegerBW);
      changed |= impl.run(func);
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createFloat2IntPass() {
  return std::make_unique<Float2IntPass>();
}
