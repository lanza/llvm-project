//===- DivRemPairs.cpp - Optimize div/rem pairs ---------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass finds pairs of integer division and remainder operations sharing
// the same dividend, divisor, and signedness, and decomposes the remainder
// into `X - ((X / Y) * Y)` to avoid a redundant hardware division.
//
// The algorithm is based on LLVM's DivRemPairs pass.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Dominance.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_DIVREMPAIRS
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "div-rem-pairs"

//===----------------------------------------------------------------------===//
// DivRemKey — identifies a div/rem by {signedness, dividend, divisor}
//===----------------------------------------------------------------------===//

namespace {
struct DivRemKey {
  bool isSigned;
  Value dividend;
  Value divisor;

  bool operator==(const DivRemKey &rhs) const {
    return isSigned == rhs.isSigned && dividend == rhs.dividend &&
           divisor == rhs.divisor;
  }
};
} // namespace

namespace llvm {
template <>
struct DenseMapInfo<DivRemKey> {
  static DivRemKey getEmptyKey() {
    return {false, DenseMapInfo<Value>::getEmptyKey(),
            DenseMapInfo<Value>::getEmptyKey()};
  }
  static DivRemKey getTombstoneKey() {
    return {false, DenseMapInfo<Value>::getTombstoneKey(),
            DenseMapInfo<Value>::getTombstoneKey()};
  }
  static unsigned getHashValue(const DivRemKey &key) {
    return hash_combine(key.isSigned, hash_value(key.dividend),
                        hash_value(key.divisor));
  }
  static bool isEqual(const DivRemKey &lhs, const DivRemKey &rhs) {
    return lhs == rhs;
  }
};
} // namespace llvm

//===----------------------------------------------------------------------===//
// Worklist construction
//===----------------------------------------------------------------------===//

namespace {

/// A matched div/rem pair.
struct DivRemPairEntry {
  Operation *divOp;
  Operation *remOp;
  bool isSigned;
  Value dividend;
  Value divisor;
  bool remIsExpanded = false; // true if rem is already sub(X, mul(div, Y))
};

/// Try to match an already-expanded remainder pattern:
///   arith.subi(X, arith.muli(arith.div[su]i(X, Y), Y))
/// The mul is commutative.
static std::optional<DivRemKey> matchExpandedRem(Operation *op) {
  auto subOp = dyn_cast<arith::SubIOp>(op);
  if (!subOp)
    return std::nullopt;

  Value x = subOp.getLhs();
  Value mulResult = subOp.getRhs();

  auto mulOp = mulResult.getDefiningOp<arith::MulIOp>();
  if (!mulOp)
    return std::nullopt;

  // Try both orderings of the mul operands (commutative).
  for (int swap = 0; swap < 2; ++swap) {
    Value mulLhs = swap ? mulOp.getRhs() : mulOp.getLhs();
    Value mulRhs = swap ? mulOp.getLhs() : mulOp.getRhs();

    // mulLhs should be a div result, mulRhs should be the divisor.
    Operation *divDef = mulLhs.getDefiningOp();
    if (!divDef)
      continue;

    bool isSigned;
    Value divDividend, divDivisor;
    if (auto sdiv = dyn_cast<arith::DivSIOp>(divDef)) {
      isSigned = true;
      divDividend = sdiv.getLhs();
      divDivisor = sdiv.getRhs();
    } else if (auto udiv = dyn_cast<arith::DivUIOp>(divDef)) {
      isSigned = false;
      divDividend = udiv.getLhs();
      divDivisor = udiv.getRhs();
    } else {
      continue;
    }

    // Check: div's dividend == sub's lhs, div's divisor == mul's rhs.
    if (divDividend == x && divDivisor == mulRhs)
      return DivRemKey{isSigned, x, divDivisor};
  }
  return std::nullopt;
}

/// Build the worklist of matched div/rem pairs.
static SmallVector<DivRemPairEntry>
getWorklist(FunctionOpInterface func) {
  DenseMap<DivRemKey, Operation *> divMap;
  llvm::MapVector<DivRemKey, std::pair<Operation *, bool>> remMap;

  func.getFunctionBody().walk([&](Operation *op) {
    if (auto sdiv = dyn_cast<arith::DivSIOp>(op)) {
      DivRemKey key{true, sdiv.getLhs(), sdiv.getRhs()};
      divMap.try_emplace(key, op);
    } else if (auto udiv = dyn_cast<arith::DivUIOp>(op)) {
      DivRemKey key{false, udiv.getLhs(), udiv.getRhs()};
      divMap.try_emplace(key, op);
    } else if (auto srem = dyn_cast<arith::RemSIOp>(op)) {
      DivRemKey key{true, srem.getLhs(), srem.getRhs()};
      remMap.insert({key, {op, false}});
    } else if (auto urem = dyn_cast<arith::RemUIOp>(op)) {
      DivRemKey key{false, urem.getLhs(), urem.getRhs()};
      remMap.insert({key, {op, false}});
    } else if (auto expKey = matchExpandedRem(op)) {
      remMap.insert({*expKey, {op, true}});
    }
  });

  SmallVector<DivRemPairEntry> worklist;
  for (auto &[key, remInfo] : remMap) {
    auto it = divMap.find(key);
    if (it == divMap.end())
      continue;
    DivRemPairEntry entry;
    entry.divOp = it->second;
    entry.remOp = remInfo.first;
    entry.isSigned = key.isSigned;
    entry.dividend = key.dividend;
    entry.divisor = key.divisor;
    entry.remIsExpanded = remInfo.second;
    worklist.push_back(entry);
  }
  return worklist;
}

//===----------------------------------------------------------------------===//
// Optimization
//===----------------------------------------------------------------------===//

static bool optimizeDivRem(FunctionOpInterface func,
                           llvm::Statistic &numDecomposed,
                           llvm::Statistic &numHoisted) {
  auto worklist = getWorklist(func);
  if (worklist.empty())
    return false;

  DominanceInfo domInfo(func);
  bool changed = false;

  for (auto &entry : worklist) {
    Operation *divOp = entry.divOp;
    Operation *remOp = entry.remOp;

    // Already expanded: nothing to do.
    if (entry.remIsExpanded)
      continue;

    // Determine dominance relationship.
    bool divDominatesRem = domInfo.properlyDominates(divOp, remOp);
    bool remDominatesDiv = domInfo.properlyDominates(remOp, divOp);

    Operation *insertionPoint = nullptr;

    if (divOp->getBlock() == remOp->getBlock()) {
      // Same block: the div must come before the rem for decomposition.
      if (!divDominatesRem) {
        // Rem comes first in the block. Move div before rem.
        divOp->moveBefore(remOp);
      }
      insertionPoint = remOp;
    } else if (divDominatesRem) {
      // Div in earlier block, rem in later — decompose at rem's location.
      insertionPoint = remOp;
    } else if (remDominatesDiv) {
      // Rem in earlier block, div in later — move div before rem.
      divOp->moveBefore(remOp);
      insertionPoint = remOp;
    } else {
      // Neither dominates: skip for now.
      continue;
    }

    // Decompose: %rem = %dividend - (%div_result * %divisor)
    OpBuilder builder(insertionPoint);
    Value divResult = divOp->getResult(0);
    Value mul =
        arith::MulIOp::create(builder, remOp->getLoc(), divResult,
                              entry.divisor);
    Value newRem =
        arith::SubIOp::create(builder, remOp->getLoc(), entry.dividend, mul);

    remOp->getResult(0).replaceAllUsesWith(newRem);
    remOp->erase();

    ++numDecomposed;
    changed = true;
  }

  return changed;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct DivRemPairsPass : public impl::DivRemPairsBase<DivRemPairsPass> {
  using DivRemPairsBase::DivRemPairsBase;

  void runOnOperation() override {
    bool changed = false;

    getOperation()->walk([&](FunctionOpInterface func) {
      if (func.isExternal())
        return;
      changed |= optimizeDivRem(func, numDecomposed, numHoisted);
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createDivRemPairsPass() {
  return std::make_unique<DivRemPairsPass>();
}
