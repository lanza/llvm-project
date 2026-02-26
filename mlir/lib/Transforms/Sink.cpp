//===- Sink.cpp - Code Sinking --------------------------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass moves operations into successor blocks, when possible, so that
// they aren't executed on paths where their results aren't needed. This
// reduces register pressure and avoids unnecessary computation.
//
// The algorithm is based on LLVM's Sink pass.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Analysis/CFGLoopInfo.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_SINK
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "sink"

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

/// Returns true if the operation may write to memory. Operations without
/// MemoryEffectOpInterface are conservatively treated as writing.
static bool mayWriteToMemory(Operation *op) {
  auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffect)
    return true;

  SmallVector<MemoryEffects::EffectInstance, 4> effects;
  memEffect.getEffects(effects);
  for (auto &effect : effects)
    if (isa<MemoryEffects::Write>(effect.getEffect()))
      return true;
  return false;
}

/// Returns true if the operation may read from memory. Operations without
/// MemoryEffectOpInterface are conservatively treated as reading.
static bool mayReadFromMemory(Operation *op) {
  auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffect)
    return true;

  SmallVector<MemoryEffects::EffectInstance, 4> effects;
  memEffect.getEffects(effects);
  for (auto &effect : effects)
    if (isa<MemoryEffects::Read>(effect.getEffect()))
      return true;
  return false;
}

/// Check whether it is safe to move this operation. An operation that writes
/// to memory is added to the stores set and is not safe to move. Terminators,
/// ops with regions, and ops with successors are never moved. Ops that read
/// memory are checked against the stores set using alias analysis.
static bool isSafeToMove(Operation *op, AliasAnalysis &aa,
                         SmallPtrSetImpl<Operation *> &stores) {
  if (mayWriteToMemory(op)) {
    stores.insert(op);
    return false;
  }

  if (op->hasTrait<OpTrait::IsTerminator>() || op->getNumRegions() > 0 ||
      op->getNumSuccessors() > 0)
    return false;

  // If the op reads memory, check if any store below it might alias.
  if (mayReadFromMemory(op)) {
    auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
    if (!memEffect) {
      // Conservative: unknown memory op, not safe to move past stores.
      if (!stores.empty())
        return false;
    } else {
      SmallVector<MemoryEffects::EffectInstance, 4> effects;
      memEffect.getEffects(effects);
      for (auto &effect : effects) {
        if (!isa<MemoryEffects::Read>(effect.getEffect()))
          continue;
        Value readLoc = effect.getValue();
        if (!readLoc) {
          // Global read effect (no specific location). Conservatively
          // assume it conflicts with any store.
          if (!stores.empty())
            return false;
          continue;
        }
        for (Operation *store : stores)
          if (aa.getModRef(store, readLoc).isMod())
            return false;
      }
    }
  }

  return true;
}

/// Return true if it is acceptable to sink the operation into the specified
/// block. We refuse to sink across critical edges if the op reads memory
/// (stores on other paths could clobber), and we refuse to sink into a loop
/// the op is not already in.
static bool isAcceptableTarget(Operation *op, Block *target, Block *srcBlock,
                               DominanceInfo &domInfo,
                               CFGLoopInfo &loopInfo) {
  // If the target's unique predecessor is not the source block, we're
  // sinking across a critical edge.
  if (target->getUniquePredecessor() != srcBlock) {
    // Don't sink memory reads across critical edges.
    if (mayReadFromMemory(op))
      return false;

    // Don't sink into a loop the op is not already in.
    CFGLoop *succLoop = loopInfo.getLoopFor(target);
    CFGLoop *curLoop = loopInfo.getLoopFor(srcBlock);
    if (succLoop != nullptr && succLoop != curLoop)
      return false;
  }

  return true;
}

/// Try to sink the given operation into a successor block. Returns true if
/// the operation was sunk.
static bool sinkOperation(Operation *op,
                           SmallPtrSetImpl<Operation *> &stores,
                           DominanceInfo &domInfo, CFGLoopInfo &loopInfo,
                           AliasAnalysis &aa) {
  if (!isSafeToMove(op, aa, stores))
    return false;

  // Find the nearest common dominator of all use blocks.
  Block *srcBlock = op->getBlock();
  Block *succToSinkTo = nullptr;

  for (OpResult result : op->getResults()) {
    for (OpOperand &use : result.getUses()) {
      Block *useBlock = use.getOwner()->getBlock();

      // Skip unreachable use blocks.
      if (!domInfo.isReachableFromEntry(useBlock))
        continue;

      if (succToSinkTo)
        succToSinkTo =
            domInfo.findNearestCommonDominator(succToSinkTo, useBlock);
      else
        succToSinkTo = useBlock;
    }
  }

  // No reachable uses — nothing to sink to.
  if (!succToSinkTo)
    return false;

  // Walk up the idom chain to find an acceptable target.
  auto &domTree = domInfo.getDomTree(srcBlock->getParent());
  while (succToSinkTo != srcBlock &&
         !isAcceptableTarget(op, succToSinkTo, srcBlock, domInfo, loopInfo))
    succToSinkTo = domTree.getNode(succToSinkTo)->getIDom()->getBlock();

  // If we walked all the way back, we can't sink.
  if (succToSinkTo == srcBlock)
    return false;

  LLVM_DEBUG(llvm::dbgs() << "Sink: " << *op << " -> block "
                          << succToSinkTo << "\n");

  // Move the op to the beginning of the target block.
  op->moveBefore(succToSinkTo, succToSinkTo->begin());
  return true;
}

/// Process a single block, walking bottom-up and trying to sink each
/// operation. Returns true if any operations were sunk.
static bool processBlock(Block &block, DominanceInfo &domInfo,
                          CFGLoopInfo &loopInfo, AliasAnalysis &aa,
                          llvm::Statistic &numSunk) {
  if (!domInfo.isReachableFromEntry(&block))
    return false;

  bool madeChange = false;
  SmallPtrSet<Operation *, 8> stores;

  // Walk bottom-up with pre-decrement to handle iterator invalidation.
  Block::iterator I = block.end();
  --I;
  bool processedBegin = false;
  do {
    Operation *op = &*I;

    processedBegin = I == block.begin();
    if (!processedBegin)
      --I;

    if (sinkOperation(op, stores, domInfo, loopInfo, aa)) {
      ++numSunk;
      madeChange = true;
    }
  } while (!processedBegin);

  return madeChange;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

namespace {
struct SinkPass : public impl::SinkBase<SinkPass> {
  using SinkBase::SinkBase;

  void runOnOperation() override {
    auto &aa = getAnalysis<AliasAnalysis>();
    bool changed = false;

    getOperation()->walk([&](Operation *nestedOp) {
      for (Region &region : nestedOp->getRegions()) {
        if (region.empty() || region.hasOneBlock())
          continue;
        if (!mayHaveSSADominance(region))
          continue;

        DominanceInfo domInfo(nestedOp);
        CFGLoopInfo loopInfo(domInfo.getDomTree(&region));

        // Fixed-point iteration.
        bool madeChange;
        do {
          madeChange = false;
          for (Block &block : region)
            madeChange |= processBlock(block, domInfo, loopInfo, aa, numSunk);
          if (madeChange) {
            changed = true;
            ++numSinkIter;
          }
        } while (madeChange);
      }
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createSinkPass() {
  return std::make_unique<SinkPass>();
}
