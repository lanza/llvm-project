//===- BDCE.cpp - Bit-Tracking Dead Code Elimination ----------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass uses a backward dataflow analysis (DemandedBits) to track which
// bits of each integer value are demanded by downstream consumers. Operations
// whose output bits are entirely undemanded are removed. Additionally, the
// analysis enables targeted simplifications: sign extensions where the
// extension bits are not demanded are converted to zero extensions, and
// bitwise operations with constant masks that don't affect demanded bits are
// replaced by their operands.
//
// The algorithm is based on LLVM's BDCE pass.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/DemandedBits.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_BDCE
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;
using namespace mlir::dataflow;

#define DEBUG_TYPE "bdce"

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

/// Get the scalar integer bit width for a value, or 0 if not integer-typed.
static unsigned getIntegerBitWidth(Value val) {
  Type elemTy = getElementTypeOrSelf(val.getType());
  if (auto intTy = dyn_cast<IntegerType>(elemTy))
    return intTy.getWidth();
  return 0;
}

/// Return the demanded bits for a value, or all-ones if not tracked.
static APInt getDemandedBitsFor(Value val, DataFlowSolver &solver) {
  auto *lattice = solver.getOrCreateState<DemandedBitsLattice>(val);
  if (!lattice || !lattice->isInitialized()) {
    unsigned width = getIntegerBitWidth(val);
    return width > 0 ? APInt::getAllOnes(width) : APInt();
  }
  return lattice->getDemandedBits();
}

/// Check if all integer result bits of an operation are undemanded.
static bool allResultBitsUndemanded(Operation *op, DataFlowSolver &solver) {
  for (Value result : op->getResults()) {
    unsigned width = getIntegerBitWidth(result);
    if (width == 0)
      return false; // Non-integer result — can't determine.
    APInt demanded = getDemandedBitsFor(result, solver);
    if (!demanded.isZero())
      return false;
  }
  return op->getNumResults() > 0;
}

/// Walk the use-def chain forward from a modified op, clearing overflow
/// flags (nsw/nuw) on downstream arith ops.
static void clearOverflowFlagsOfUsers(Operation *op, DataFlowSolver &solver) {
  SmallPtrSet<Operation *, 16> visited;
  SmallVector<Operation *, 16> work;
  for (Operation *user : op->getUsers())
    if (visited.insert(user).second)
      work.push_back(user);

  while (!work.empty()) {
    Operation *curr = work.pop_back_val();

    // Clear nsw/nuw overflow flags via the attribute name.
    if (auto overflow =
            dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(curr)) {
      StringRef attrName = overflow.getIntegerOverflowAttrName();
      curr->setAttr(
          attrName,
          arith::IntegerOverflowFlagsAttr::get(
              curr->getContext(), arith::IntegerOverflowFlags::none));
    }

    // Stop walking if all bits are demanded.
    bool allDemanded = true;
    for (Value result : curr->getResults()) {
      unsigned width = getIntegerBitWidth(result);
      if (width == 0)
        continue;
      APInt demanded = getDemandedBitsFor(result, solver);
      if (!demanded.isAllOnes()) {
        allDemanded = false;
        break;
      }
    }
    if (allDemanded)
      continue;

    for (Operation *user : curr->getUsers())
      if (visited.insert(user).second)
        work.push_back(user);
  }
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

namespace {
struct BDCEPass : public impl::BDCEBase<BDCEPass> {
  using BDCEBase::BDCEBase;

  void runOnOperation() override {
    Operation *op = getOperation();

    // Run the demanded bits analysis.
    DataFlowSolver solver;
    SymbolTableCollection symbolTable;
    solver.load<DeadCodeAnalysis>();
    solver.load<DemandedBitsAnalysis>(symbolTable);
    if (failed(solver.initializeAndRun(op)))
      return signalPassFailure();

    bool changed = false;
    SmallVector<Operation *, 16> opsToErase;

    op->walk([&](Operation *currOp) {
      // Skip ops with no results.
      if (currOp->getNumResults() == 0)
        return;

      // --- Transformation 1: Dead op removal ---
      if (allResultBitsUndemanded(currOp, solver) &&
          wouldOpBeTriviallyDead(currOp)) {
        LLVM_DEBUG(llvm::dbgs()
                   << "BDCE: removing dead op: " << *currOp << "\n");
        // Replace all uses with zero before erasing, since downstream ops
        // may still reference the result even though no bits are demanded.
        OpBuilder builder(currOp);
        for (Value result : currOp->getResults()) {
          if (!result.use_empty()) {
            Value zero = arith::ConstantOp::create(
                builder, currOp->getLoc(),
                builder.getZeroAttr(result.getType()));
            result.replaceAllUsesWith(zero);
          }
        }
        opsToErase.push_back(currOp);
        ++numRemoved;
        changed = true;
        return;
      }

      // --- Transformation 2: arith.extsi -> arith.extui ---
      if (auto extsi = dyn_cast<arith::ExtSIOp>(currOp)) {
        Value result = extsi.getResult();
        unsigned destWidth = getIntegerBitWidth(result);
        unsigned srcWidth = getIntegerBitWidth(extsi.getIn());
        if (destWidth == 0 || srcWidth == 0)
          return;

        APInt demanded = getDemandedBitsFor(result, solver);
        if (demanded.countl_zero() >= (destWidth - srcWidth)) {
          LLVM_DEBUG(llvm::dbgs()
                     << "BDCE: converting extsi->extui: " << *currOp << "\n");
          clearOverflowFlagsOfUsers(currOp, solver);
          OpBuilder builder(extsi);
          auto extui = arith::ExtUIOp::create(builder, extsi.getLoc(),
                                              extsi.getType(), extsi.getIn());
          extsi.replaceAllUsesWith(extui.getResult());
          opsToErase.push_back(extsi);
          ++numSExtToZExt;
          changed = true;
          return;
        }
      }

      // --- Transformation 3: arith.andi/ori/xori simplification ---
      if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(currOp)) {
        Value result = currOp->getResult(0);
        unsigned width = getIntegerBitWidth(result);
        if (width == 0)
          return;

        APInt demanded = getDemandedBitsFor(result, solver);
        if (demanded.isAllOnes())
          return;

        APInt mask;
        if (!matchPattern(currOp->getOperand(1), m_ConstantInt(&mask)))
          return;

        bool canSimplify = false;
        if (isa<arith::OrIOp, arith::XOrIOp>(currOp))
          canSimplify = !demanded.intersects(mask);
        else if (isa<arith::AndIOp>(currOp))
          canSimplify = demanded.isSubsetOf(mask);

        if (canSimplify) {
          LLVM_DEBUG(llvm::dbgs()
                     << "BDCE: simplifying bitwise op: " << *currOp << "\n");
          clearOverflowFlagsOfUsers(currOp, solver);
          currOp->getResult(0).replaceAllUsesWith(currOp->getOperand(0));
          opsToErase.push_back(currOp);
          ++numSimplified;
          changed = true;
          return;
        }
      }
    });

    // Erase dead ops in reverse order.
    for (Operation *deadOp : llvm::reverse(opsToErase))
      deadOp->erase();

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createBDCEPass() {
  return std::make_unique<BDCEPass>();
}
