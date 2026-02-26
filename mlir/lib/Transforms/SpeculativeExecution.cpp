//===- SpeculativeExecution.cpp - Speculatively execute instructions -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass hoists safe, side-effect-free instructions from conditional blocks
// (if-then triangles and degenerate diamonds) into their predecessor, executing
// them speculatively. This trades unconditional execution of cheap instructions
// for reduced control flow, enabling downstream optimizations like CSE and
// reducing branch divergence on GPU targets.
//
// The algorithm is based on LLVM's SpeculativeExecution pass.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/TargetCostModel.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_SPECULATIVEEXECUTION
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "speculative-execution"

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

/// An operation can be hoisted if it is not a terminator and is pure
/// (speculatable and memory-effect-free).
static bool canHoist(Operation *op) {
  if (op->hasTrait<OpTrait::IsTerminator>())
    return false;
  return isPure(op);
}

//===----------------------------------------------------------------------===//
// SpeculativeExecution
//===----------------------------------------------------------------------===//

namespace {
struct SpeculativeExecutionPass
    : public impl::SpeculativeExecutionBase<SpeculativeExecutionPass> {
  using SpeculativeExecutionBase::SpeculativeExecutionBase;

  void runOnOperation() override;

private:
  /// Try to hoist operations from \p from into \p to (before its terminator).
  /// Returns true if any operations were hoisted.
  bool considerHoistingFromTo(Block &from, Block &to,
                              const TargetCostModel &costModel);

  /// Analyze a block for triangle/diamond patterns and attempt hoisting.
  /// Returns true if any operations were hoisted.
  bool runOnBlock(Block &block, const TargetCostModel &costModel);
};
} // end anonymous namespace

bool SpeculativeExecutionPass::considerHoistingFromTo(
    Block &from, Block &to, const TargetCostModel &costModel) {
  // Analysis pass: determine which ops can be hoisted and check budgets.
  // Like LLVM, we iterate over ALL operations including the terminator.
  // The terminator is never hoistable and counts against maxNotHoisted,
  // matching LLVM's behavior exactly.
  llvm::SmallPtrSet<Operation *, 8> notHoisted;
  unsigned totalCost = 0;
  unsigned notHoistedCount = 0;
  unsigned numHoistable = 0;

  for (Operation &op : from) {
    // An op is hoistable if it is pure (speculatable + memory-effect-free)
    // and all of its operands defined in `from` are also hoistable.
    bool hoistable = canHoist(&op);
    if (hoistable) {
      for (Value operand : op.getOperands()) {
        // Block arguments of `from` are not available in `to` (they are
        // the MLIR equivalent of PHI nodes). In LLVM, PHI nodes are not
        // in the ComputeSpeculationCost whitelist, so they go into
        // NotHoisted, naturally preventing dependent ops from being
        // hoisted. In MLIR, we must check explicitly.
        if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
          if (blockArg.getOwner() == &from) {
            hoistable = false;
            break;
          }
        }
        if (auto *defOp = operand.getDefiningOp()) {
          if (defOp->getBlock() == &from && notHoisted.contains(defOp)) {
            hoistable = false;
            break;
          }
        }
      }
    }

    if (hoistable) {
      ++numHoistable;
      totalCost += costModel.getOperationCost(&op, CostKind::SizeAndLatency);
      if (totalCost > maxSpeculationCost) {
        LLVM_DEBUG(llvm::dbgs()
                   << "SpeculativeExecution: speculation cost exceeded\n");
        return false;
      }
    } else {
      notHoisted.insert(&op);
      ++notHoistedCount;
      if (notHoistedCount > maxNotHoisted) {
        LLVM_DEBUG(llvm::dbgs()
                   << "SpeculativeExecution: too many non-hoistable ops\n");
        return false;
      }
    }
  }

  if (numHoistable == 0)
    return false;

  // Transformation pass: move hoistable ops before the predecessor's
  // terminator. The terminator is in notHoisted so it stays in place.
  Operation *insertionPoint = to.getTerminator();
  for (Operation &op : llvm::make_early_inc_range(from.without_terminator())) {
    if (!notHoisted.contains(&op)) {
      op.moveBefore(insertionPoint);
      ++numSpeculated;
    }
  }

  return true;
}

bool SpeculativeExecutionPass::runOnBlock(Block &block,
                                          const TargetCostModel &costModel) {
  Operation *term = block.getTerminator();
  if (!term || term->getNumSuccessors() != 2)
    return false;

  Block *succ0 = term->getSuccessor(0);
  Block *succ1 = term->getSuccessor(1);

  // Reject self-loops and identical successors.
  if (&block == succ0 || &block == succ1 || succ0 == succ1)
    return false;

  // Check for if-then triangle: block -> succ0 -> succ1, block -> succ1.
  // Hoist from succ0.
  if (succ0->getSinglePredecessor() &&
      succ0->getTerminator()->getNumSuccessors() == 1 &&
      succ0->getTerminator()->getSuccessor(0) == succ1) {
    LLVM_DEBUG(llvm::dbgs()
               << "SpeculativeExecution: found if-then triangle\n");
    return considerHoistingFromTo(*succ0, block, costModel);
  }

  // Check for if-else triangle: block -> succ0, block -> succ1 -> succ0.
  // Hoist from succ1.
  if (succ1->getSinglePredecessor() &&
      succ1->getTerminator()->getNumSuccessors() == 1 &&
      succ1->getTerminator()->getSuccessor(0) == succ0) {
    LLVM_DEBUG(llvm::dbgs()
               << "SpeculativeExecution: found if-else triangle\n");
    return considerHoistingFromTo(*succ1, block, costModel);
  }

  // Check for degenerate diamond: both successors have single predecessors
  // and the same single successor (join block). Only hoist if one arm has
  // just a terminator (making it effectively a triangle).
  // The join block must not be the header itself (reject back-edges to avoid
  // hoisting loop body ops into the loop header).
  if (succ0->getSinglePredecessor() && succ1->getSinglePredecessor() &&
      succ0->getTerminator()->getNumSuccessors() == 1 &&
      succ1->getTerminator()->getNumSuccessors() == 1 &&
      succ1->getTerminator()->getSuccessor(0) != &block &&
      succ0->getTerminator()->getSuccessor(0) ==
          succ1->getTerminator()->getSuccessor(0)) {
    LLVM_DEBUG(llvm::dbgs()
               << "SpeculativeExecution: found diamond pattern\n");

    // succ0 has only a terminator -> hoist from succ1.
    if (&succ0->front() == succ0->getTerminator())
      return considerHoistingFromTo(*succ1, block, costModel);
    // succ1 has only a terminator -> hoist from succ0.
    if (&succ1->front() == succ1->getTerminator())
      return considerHoistingFromTo(*succ0, block, costModel);
  }

  return false;
}

void SpeculativeExecutionPass::runOnOperation() {
  auto &costModel = getAnalysis<TargetCostModel>();
  bool changed = false;

  getOperation()->walk([&](Operation *nestedOp) {
    for (Region &region : nestedOp->getRegions()) {
      if (region.empty() || region.hasOneBlock())
        continue;
      if (!mayHaveSSADominance(region))
        continue;

      for (Block &block : region)
        changed |= runOnBlock(block, costModel);
    }
  });

  if (!changed)
    markAllAnalysesPreserved();
}

std::unique_ptr<Pass> mlir::createSpeculativeExecutionPass() {
  return std::make_unique<SpeculativeExecutionPass>();
}
