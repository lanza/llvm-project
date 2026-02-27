//===- LoopDeadCodeElimination.cpp - Delete dead structured loops ---------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass removes structured loop operations (scf.for, scf.while, and any op
// implementing LoopLikeOpInterface) that are provably dead: either their results
// are unused, they pass iter_args through unchanged, or they have a static trip
// count of zero.
//
// The algorithm is based on LLVM's LoopDeletion pass, simplified for MLIR's
// structured control flow.
//
//===----------------------------------------------------------------------===//

#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_LOOPDEADCODEELIMINATION
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "loop-dead-code-elimination"

//===----------------------------------------------------------------------===//
// Helpers
//===----------------------------------------------------------------------===//

/// Returns true if all operations in the loop body are side-effect-free.
/// Yield/terminator ops are considered structural and skipped.
static bool isLoopBodySideEffectFree(LoopLikeOpInterface loop) {
  bool hasSideEffects = false;
  for (Region &region : loop->getRegions()) {
    region.walk([&](Operation *op) {
      if (hasSideEffects)
        return WalkResult::interrupt();
      // Skip terminators (yield ops are structural).
      if (op->hasTrait<OpTrait::IsTerminator>())
        return WalkResult::advance();
      // Skip the loop op itself.
      if (op == loop.getOperation())
        return WalkResult::advance();
      if (!isMemoryEffectFree(op))
        hasSideEffects = true;
      return WalkResult::advance();
    });
  }
  return !hasSideEffects;
}

/// Returns true if the loop is an identity loop: all yielded values are
/// the corresponding iter_args (loop body computes nothing useful).
/// For multi-region loops (e.g., scf.while), conservatively returns false
/// since the relationship between inits, region args, and results is complex.
static bool isIdentityLoop(LoopLikeOpInterface loop) {
  // Multi-region loops (scf.while) have complex value flow between regions.
  // The identity check on yielded-vs-iterArgs only covers the "after" region
  // but misses transformations in the "before" region.
  if (loop->getNumRegions() > 1)
    return false;

  auto iterArgs = loop.getRegionIterArgs();
  auto yieldedValues = loop.getYieldedValues();

  if (iterArgs.size() != yieldedValues.size())
    return false;

  for (auto [yielded, iterArg] : llvm::zip(yieldedValues, iterArgs)) {
    if (yielded != iterArg)
      return false;
  }
  return true;
}

//===----------------------------------------------------------------------===//
// Core: try to delete a single loop
//===----------------------------------------------------------------------===//

static bool tryDeleteLoop(LoopLikeOpInterface loop) {
  Operation *op = loop.getOperation();

  // Case 1: Never-executed loop (static trip count == 0).
  // Replace all results with init values regardless of side effects.
  if (auto tripCount = loop.getStaticTripCount()) {
    if (tripCount->isZero()) {
      auto inits = loop.getInits();
      auto results = loop.getLoopResults();
      if (results && inits.size() == results->size()) {
        for (auto [result, init] : llvm::zip(*results, inits))
          result.replaceAllUsesWith(init);
        op->erase();
        return true;
      }
    }
  }

  // All remaining cases require a side-effect-free body.
  if (!isLoopBodySideEffectFree(loop))
    return false;

  auto results = loop.getLoopResults();
  if (!results)
    return false;

  // Case 2: All results are unused.
  if (llvm::all_of(*results, [](OpResult r) { return r.use_empty(); })) {
    op->erase();
    return true;
  }

  // Case 3: Identity loop — all yielded values equal iter_args.
  // Replace results with init values.
  if (isIdentityLoop(loop)) {
    auto inits = loop.getInits();
    if (inits.size() == results->size()) {
      for (auto [result, init] : llvm::zip(*results, inits))
        result.replaceAllUsesWith(init);
      op->erase();
      return true;
    }
  }

  return false;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

namespace {
struct LoopDeadCodeEliminationPass
    : public impl::LoopDeadCodeEliminationBase<LoopDeadCodeEliminationPass> {
  using LoopDeadCodeEliminationBase::LoopDeadCodeEliminationBase;

  void runOnOperation() override {
    bool changed = false;

    // Walk produces post-order (inner ops before outer), which is exactly
    // the right order: delete inner dead loops first, then outer loops
    // become eligible. This also avoids use-after-free: deleting an inner
    // loop never invalidates the outer loop's Operation* in the worklist.
    SmallVector<LoopLikeOpInterface> loops;
    getOperation()->walk([&](LoopLikeOpInterface loop) {
      loops.push_back(loop);
    });

    for (auto loop : loops) {
      if (tryDeleteLoop(loop)) {
        ++numDeleted;
        changed = true;
      }
    }

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createLoopDeadCodeEliminationPass() {
  return std::make_unique<LoopDeadCodeEliminationPass>();
}
