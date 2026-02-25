//===- MergedLoadStoreMotion.cpp - Merge and sink stores from diamonds -----===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass finds diamond-shaped control flow patterns (if-then-else merging
// to a single successor) and sinks matching stores from both arms into the
// join block. Two stores "match" when they write to the same memory location
// (must-alias) and there are no intervening operations that could observe or
// modify that location.
//
// When the stored values differ, a block argument is added to the join block
// to merge the values, similar to a PHI node in LLVM IR.
//
// The algorithm is based on LLVM's MergedLoadStoreMotion pass (mldst-motion).
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/AliasAnalysis.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_MERGEDLOADSTOREMOTION
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "mldst-motion"

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

/// Extract the Value being written to by a store-like operation.
/// Uses MemoryEffectOpInterface to find Write effects and returns the first
/// effect's value (the memory location being written to).
static Value getWriteLocation(Operation *op) {
  auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffect)
    return Value();

  SmallVector<MemoryEffects::EffectInstance, 4> effects;
  memEffect.getEffects(effects);

  for (auto &effect : effects) {
    if (isa<MemoryEffects::Write>(effect.getEffect())) {
      return effect.getValue();
    }
  }
  return Value();
}

/// Check if an operation is a "simple" store, i.e., it has a Write effect
/// with a specific memory location. Operations with global effects (where
/// getValue() returns null for non-Allocate/Free effects) are not simple
/// stores --- they may represent volatile or atomic stores.
static bool isSimpleStore(Operation *op) {
  // Operations with results cannot be sunk (their results may have uses).
  if (op->getNumResults() > 0)
    return false;

  auto memEffect = dyn_cast<MemoryEffectOpInterface>(op);
  if (!memEffect)
    return false;

  SmallVector<MemoryEffects::EffectInstance, 4> effects;
  memEffect.getEffects(effects);

  bool hasWrite = false;
  for (auto &effect : effects) {
    if (isa<MemoryEffects::Allocate>(effect.getEffect()) ||
        isa<MemoryEffects::Free>(effect.getEffect()))
      continue;

    // Read effects disqualify the op (e.g., atomic read-modify-write).
    if (isa<MemoryEffects::Read>(effect.getEffect()))
      return false;

    // If a Write effect has no specific value, it acts on all memory
    // (volatile/atomic semantics). That makes it non-simple.
    if (!effect.getValue())
      return false;

    if (isa<MemoryEffects::Write>(effect.getEffect()))
      hasWrite = true;
  }
  return hasWrite;
}

/// Check if a block is the head of a diamond (hammock) pattern.
///
/// A diamond head has a terminator with exactly 2 successors, both of which
/// have a single predecessor (the head), and both successors branch to the
/// same single successor (the footer/tail). Triangles are rejected: neither
/// successor may be the footer itself.
static bool isDiamondHead(Block *block) {
  if (!block)
    return false;

  Operation *term = block->getTerminator();
  if (!term || term->getNumSuccessors() != 2)
    return false;

  // The terminator must implement BranchOpInterface so we can manipulate
  // successor operands later.
  if (!isa<BranchOpInterface>(term))
    return false;

  Block *succ0 = term->getSuccessor(0);
  Block *succ1 = term->getSuccessor(1);

  // Both successors must have a single predecessor.
  if (!succ0->getSinglePredecessor() || !succ1->getSinglePredecessor())
    return false;

  // Both successors must have exactly one successor each.
  if (succ0->getNumSuccessors() != 1 || succ1->getNumSuccessors() != 1)
    return false;

  Block *footer0 = succ0->getSuccessor(0);
  Block *footer1 = succ1->getSuccessor(0);

  // Both must go to the same footer, and neither successor may be the footer
  // (reject triangles).
  if (footer0 != footer1)
    return false;
  if (succ0 == footer0 || succ1 == footer0)
    return false;

  return true;
}

/// Check if an operation is a barrier preventing a store from being sunk
/// past it. Pure operations (no memory effects) are never barriers.
/// Otherwise, check if the operation may read or modify the store's location.
static bool isStoreSinkBarrier(Operation *op, Value storeLoc,
                               AliasAnalysis &aa) {
  if (isMemoryEffectFree(op))
    return false;
  return aa.getModRef(op, storeLoc).isModOrRef();
}

//===----------------------------------------------------------------------===//
// MergedLoadStoreMotion
//===----------------------------------------------------------------------===//

namespace {

/// The core merged load/store motion algorithm for a single region.
class MergedLoadStoreMotion {
  AliasAnalysis &aa;
  llvm::Statistic &numStoresSunk;
  bool splitFooterBlockFlag;

  /// Compile time control: the algorithm has O(Size0 * Size1) complexity.
  /// This constant limits the search space.
  static constexpr int MagicCompileTimeControl = 250;

public:
  MergedLoadStoreMotion(AliasAnalysis &aa, llvm::Statistic &numStoresSunk,
                        bool splitFooterBlock)
      : aa(aa), numStoresSunk(numStoresSunk),
        splitFooterBlockFlag(splitFooterBlock) {}

  bool run(Region &region);

private:
  bool mergeStores(Block *header);
  Operation *findMatchingStore(Block *pred, Operation *store0);
  void sinkStorePair(Block *footer, Operation *s0, Operation *s1);
};

} // end anonymous namespace

/// Find a store in `pred` that must-aliases with `store0` and has no
/// barrier between it and the block's terminator.
Operation *MergedLoadStoreMotion::findMatchingStore(Block *pred,
                                                    Operation *store0) {
  Value loc0 = getWriteLocation(store0);
  if (!loc0)
    return nullptr;

  Block *block0 = store0->getBlock();

  for (Operation &inst : llvm::reverse(pred->getOperations())) {
    if (!isSimpleStore(&inst))
      continue;

    // Both stores must be the same operation type to ensure compatible
    // operand layout and attributes.
    if (inst.getName() != store0->getName())
      continue;

    Value loc1 = getWriteLocation(&inst);
    if (!loc1)
      continue;

    // Check must-alias between the two store locations.
    if (!aa.alias(loc0, loc1).isMust())
      continue;

    // Check that there is no barrier between inst and pred's terminator.
    Operation *term1 = pred->getTerminator();
    bool hasBarrier = false;
    for (Operation *it = inst.getNextNode(); it != term1;
         it = it->getNextNode()) {
      if (isStoreSinkBarrier(it, loc1, aa)) {
        hasBarrier = true;
        break;
      }
    }
    if (hasBarrier)
      continue;

    // Check that there is no barrier between store0 and block0's terminator.
    Operation *term0 = block0->getTerminator();
    hasBarrier = false;
    for (Operation *it = store0->getNextNode(); it != term0;
         it = it->getNextNode()) {
      if (isStoreSinkBarrier(it, loc0, aa)) {
        hasBarrier = true;
        break;
      }
    }
    if (hasBarrier)
      continue;

    return &inst;
  }
  return nullptr;
}

/// Sink a pair of matching stores from the two arms of a diamond into the
/// footer block. If the stored values or write locations differ, block
/// arguments are added to the footer to merge them.
void MergedLoadStoreMotion::sinkStorePair(Block *footer, Operation *s0,
                                          Operation *s1) {
  // Clone s0 and insert at the beginning of the footer block.
  Operation *sNew = s0->clone();
  footer->getOperations().insert(footer->begin(), sNew);

  // The stored value is operand 0 by convention for most store-like ops.
  Value value0 = s0->getOperand(0);
  Value value1 = s1->getOperand(0);

  // If the stored values differ, add a block argument to merge them.
  if (value0 != value1) {
    BlockArgument newArg =
        footer->addArgument(value0.getType(), s0->getLoc());

    // Update only the two diamond arm predecessors' branches.
    // Other predecessors (if any, when split-footer-block is used) are not
    // part of the diamond and should not be modified.
    Block *block0 = s0->getBlock();
    Block *block1 = s1->getBlock();
    for (Block *pred : {block0, block1}) {
      Operation *predTerm = pred->getTerminator();
      auto branchOp = cast<BranchOpInterface>(predTerm);

      // Find which successor index goes to footer.
      for (unsigned succIdx = 0; succIdx < predTerm->getNumSuccessors();
           ++succIdx) {
        if (predTerm->getSuccessor(succIdx) != footer)
          continue;

        SuccessorOperands succOps = branchOp.getSuccessorOperands(succIdx);
        Value valToPass = (pred == block0) ? value0 : value1;
        succOps.getMutableForwardedOperands().append(valToPass);
      }
    }

    // Point the cloned store's value operand to the new block argument.
    sNew->setOperand(0, newArg);
  }

  // Handle differing write locations (e.g., different pointer operands).
  Value writeLoc0 = getWriteLocation(s0);
  Value writeLoc1 = getWriteLocation(s1);

  if (writeLoc0 != writeLoc1) {
    BlockArgument newArg =
        footer->addArgument(writeLoc0.getType(), s0->getLoc());

    // Update only the two diamond arm predecessors' branches.
    Block *block0 = s0->getBlock();
    Block *block1 = s1->getBlock();
    for (Block *pred : {block0, block1}) {
      Operation *predTerm = pred->getTerminator();
      auto branchOp = cast<BranchOpInterface>(predTerm);

      for (unsigned succIdx = 0; succIdx < predTerm->getNumSuccessors();
           ++succIdx) {
        if (predTerm->getSuccessor(succIdx) != footer)
          continue;

        SuccessorOperands succOps = branchOp.getSuccessorOperands(succIdx);
        Value locToPass = (pred == block0) ? writeLoc0 : writeLoc1;
        succOps.getMutableForwardedOperands().append(locToPass);
      }
    }

    // Find and update the write location operand in the cloned store.
    // We need to find which operand of sNew corresponds to the write
    // location. Walk the effects to find the OpOperand for the write.
    auto memEffect = cast<MemoryEffectOpInterface>(sNew);
    SmallVector<MemoryEffects::EffectInstance, 4> effects;
    memEffect.getEffects(effects);
    for (auto &effect : effects) {
      if (!isa<MemoryEffects::Write>(effect.getEffect()))
        continue;
      if (auto *opOperand = effect.getEffectValue<OpOperand *>()) {
        opOperand->set(newArg);
        break;
      }
    }
  }

  // Merge debug locations using FusedLoc.
  Location loc0 = s0->getLoc();
  Location loc1 = s1->getLoc();
  if (loc0 != loc1) {
    OpBuilder builder(sNew);
    sNew->setLoc(builder.getFusedLoc({loc0, loc1}));
  }

  // Erase original stores.
  s0->erase();
  s1->erase();

  ++numStoresSunk;
}

/// Merge stores from both arms of a diamond headed by `header`.
/// Iterates in reverse over the first arm looking for simple stores, and
/// tries to find a matching store in the second arm to sink to the footer.
bool MergedLoadStoreMotion::mergeStores(Block *header) {
  bool mergedStores = false;

  Operation *term = header->getTerminator();
  Block *pred0 = term->getSuccessor(0);
  Block *pred1 = term->getSuccessor(1);

  // Get the footer (tail) block.
  Block *footer = pred0->getSuccessor(0);
  assert(footer && "Footer of a diamond cannot be null");

  if (pred0 == pred1)
    return false;

  // Bail out if the footer has more than 2 predecessors.
  // When split-footer-block is enabled, we would need to create an
  // intermediate block for the two diamond arms (like LLVM's
  // SplitBlockPredecessors), but this is not yet implemented.
  // For now, require exactly 2 predecessors.
  {
    unsigned predCount = 0;
    for ([[maybe_unused]] Block *pred : footer->getPredecessors()) {
      ++predCount;
      if (predCount >= 3)
        return false;
    }
  }

  // Count operations in pred1 for compile time control.
  int size1 = static_cast<int>(
      std::distance(pred1->begin(), pred1->end()));
  int nStores = 0;

  for (auto rbi = pred0->getOperations().rbegin(),
            rbe = pred0->getOperations().rend();
       rbi != rbe;) {

    Operation *inst = &*rbi;
    ++rbi;

    // Skip non-simple stores.
    if (!isSimpleStore(inst))
      continue;

    ++nStores;
    if (nStores * size1 >= MagicCompileTimeControl)
      break;

    // Check no barrier between this store and pred0's terminator.
    Value storeLoc = getWriteLocation(inst);
    if (!storeLoc)
      continue;

    bool hasBarrier = false;
    Operation *pred0Term = pred0->getTerminator();
    for (Operation *it = inst->getNextNode(); it != pred0Term;
         it = it->getNextNode()) {
      if (isStoreSinkBarrier(it, storeLoc, aa)) {
        hasBarrier = true;
        break;
      }
    }
    if (hasBarrier)
      continue;

    // Try to find a matching store in pred1.
    Operation *matchingStore = findMatchingStore(pred1, inst);
    if (!matchingStore)
      continue;

    // Sink the store pair.
    mergedStores = true;
    sinkStorePair(footer, inst, matchingStore);

    // Restart iteration since iterators may be invalidated.
    rbi = pred0->getOperations().rbegin();
    rbe = pred0->getOperations().rend();

    LLVM_DEBUG(llvm::dbgs() << "Sunk store pair to footer, restarting\n");
  }

  return mergedStores;
}

/// Run the merged load/store motion algorithm on a region.
/// Iterates over all blocks looking for diamond patterns.
bool MergedLoadStoreMotion::run(Region &region) {
  bool changed = false;
  LLVM_DEBUG(llvm::dbgs() << "MergedLoadStoreMotion: processing region\n");

  for (Block &bb : llvm::make_early_inc_range(region)) {
    if (isDiamondHead(&bb))
      changed |= mergeStores(&bb);
  }
  return changed;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

namespace {
struct MergedLoadStoreMotionPass
    : public impl::MergedLoadStoreMotionBase<MergedLoadStoreMotionPass> {
  using MergedLoadStoreMotionBase::MergedLoadStoreMotionBase;

  void runOnOperation() override {
    auto &aa = getAnalysis<AliasAnalysis>();
    bool changed = false;

    getOperation()->walk([&](Operation *nestedOp) {
      for (Region &region : nestedOp->getRegions()) {
        if (region.empty() || region.hasOneBlock())
          continue;
        if (!mayHaveSSADominance(region))
          continue;

        MergedLoadStoreMotion mlsm(aa, numStoresSunk, splitFooterBlock);
        if (mlsm.run(region))
          changed = true;
      }
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createMergedLoadStoreMotionPass() {
  return std::make_unique<MergedLoadStoreMotionPass>();
}
