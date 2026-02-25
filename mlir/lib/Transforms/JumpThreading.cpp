//===- JumpThreading.cpp - Thread branches through known conditions -------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the Jump Threading pass for MLIR. Jump threading
// redirects conditional branches when a predecessor provides enough information
// to determine the branch outcome, eliminating redundant conditional tests.
//
// The algorithm iterates to a fixed point, analyzing each block with a
// conditional terminator to determine if any predecessor can resolve the branch
// condition. When possible, those predecessors are redirected (threaded)
// directly to the known successor, cloning the intermediate block if necessary.
//
// Key patterns handled:
// - Constant block arguments that directly control branches
// - Constant block arguments feeding foldable operations that control branches
// - Boolean AND/OR short-circuits with known operands
// - Implied conditions from dominating branches (same SSA value)
// - Non-local conditions known per predecessor edge
// - Switch operations with constant selectors
//
// The analysis is dialect-agnostic: it uses BranchOpInterface for branch
// resolution and Operation::fold() for constant folding intermediate
// operations, so it works with cf, LLVM, and any other dialect that implements
// these interfaces.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/CFGLoopInfo.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_JUMPTHREADING
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "jump-threading"

// Note: statistics are defined in Passes.td and generated in the pass base
// class (numThreads, numFolds). They are incremented via the pass instance.

namespace {

/// A mapping from predecessor blocks to their known destination.
using PredToDestMap = SmallVector<std::pair<Block *, Block *>>;

/// The core jump threading algorithm for a single region.
class JumpThreading {
  Region &region;
  unsigned bbDuplicateThreshold;

  /// Cached loop info for loop header detection.
  CFGLoopInfo *loopInfo = nullptr;

  /// Statistics counters.
  llvm::Statistic &numThreads;
  llvm::Statistic &numFolds;

public:
  JumpThreading(Region &region, unsigned threshold,
                llvm::Statistic &numThreads, llvm::Statistic &numFolds)
      : region(region), bbDuplicateThreshold(threshold),
        numThreads(numThreads), numFolds(numFolds) {}

  /// Run the jump threading algorithm. Returns true if any changes were made.
  bool run();

private:
  /// Process a single block. Returns true if any transformation was made.
  bool processBlock(Block *bb);

  /// Try to fold a terminator with a constant condition to an unconditional
  /// branch. Returns true if the terminator was folded.
  bool foldTerminator(Block *bb);

  /// Compute which predecessors can determine the branch destination.
  PredToDestMap computeKnownDestinations(Block *bb);

  /// Given a value and a predecessor, try to resolve what constant attribute
  /// the value evaluates to when control flows from that predecessor to bb.
  /// Returns the resolved constant attribute, or null if unknown.
  /// Uses a memoization cache to avoid redundant work during recursion.
  Attribute resolveValueFromPred(Value value, Block *pred, Block *bb,
                                 DenseMap<Value, Attribute> &cache);

  /// Thread the given predecessors to the known destination by cloning bb.
  /// Returns true on success.
  bool threadEdge(Block *bb, ArrayRef<Block *> predsToThread,
                  Block *knownDest);

  /// Try to fold bb's branch based on an implied condition from a dominating
  /// branch. Returns true if folded.
  bool tryImpliedCondition(Block *bb);

  /// Get the cost of duplicating a block (number of non-trivial ops).
  unsigned getBlockDuplicationCost(Block *bb);

  /// Remove blocks that are unreachable from the entry block.
  bool removeUnreachableBlocks();

  /// Create a dialect-appropriate unconditional branch.
  static Operation *createUnconditionalBranch(OpBuilder &builder,
                                              Operation *refTerminator,
                                              Block *dest,
                                              ValueRange operands);

  /// Find which successor index of a terminator corresponds to a given block.
  static std::optional<unsigned> findSuccessorIndex(Operation *term,
                                                    Block *succ);

  /// Build the operand attributes array for getSuccessorForOperands, given
  /// the terminator and a mapping from values to known constants.
  static Block *resolveDestination(BranchOpInterface branchOp,
                                   DenseMap<Value, Attribute> &knownValues);
};

} // namespace

//===----------------------------------------------------------------------===//
// Utility functions
//===----------------------------------------------------------------------===//

/// Create a dialect-appropriate unconditional branch, following the same
/// pattern as ADCE.
Operation *JumpThreading::createUnconditionalBranch(OpBuilder &builder,
                                                    Operation *refTerminator,
                                                    Block *dest,
                                                    ValueRange operands) {
  Dialect *dialect = refTerminator->getDialect();
  if (isa<cf::ControlFlowDialect>(dialect))
    return cf::BranchOp::create(builder, refTerminator->getLoc(), dest,
                                operands);

  // Try to find a "<dialect>.br" op in the same dialect.
  std::string brOpName = (dialect->getNamespace() + ".br").str();
  auto registeredInfo =
      RegisteredOperationName::lookup(brOpName, refTerminator->getContext());
  if (registeredInfo) {
    OperationState state(refTerminator->getLoc(), *registeredInfo);
    state.addOperands(operands);
    state.addSuccessors(dest);
    return builder.create(state);
  }

  // Fallback: cf dialect is always available (dependent dialect).
  return cf::BranchOp::create(builder, refTerminator->getLoc(), dest, operands);
}

std::optional<unsigned> JumpThreading::findSuccessorIndex(Operation *term,
                                                          Block *succ) {
  for (unsigned i = 0; i < term->getNumSuccessors(); ++i)
    if (term->getSuccessor(i) == succ)
      return i;
  return std::nullopt;
}

/// Try to resolve the branch destination given known constant values for some
/// operands of the terminator.
Block *JumpThreading::resolveDestination(
    BranchOpInterface branchOp, DenseMap<Value, Attribute> &knownValues) {
  Operation *op = branchOp.getOperation();
  SmallVector<Attribute> operandAttrs;
  operandAttrs.reserve(op->getNumOperands());
  for (Value operand : op->getOperands()) {
    auto it = knownValues.find(operand);
    if (it != knownValues.end())
      operandAttrs.push_back(it->second);
    else
      operandAttrs.push_back(nullptr);
  }
  return branchOp.getSuccessorForOperands(operandAttrs);
}

//===----------------------------------------------------------------------===//
// Cleanup
//===----------------------------------------------------------------------===//

bool JumpThreading::removeUnreachableBlocks() {
  // Collect unreachable blocks (no predecessors, except entry).
  SmallVector<Block *, 8> unreachableBlocks;
  for (Block &bb : llvm::drop_begin(region.getBlocks(), 1))
    if (bb.hasNoPredecessors())
      unreachableBlocks.push_back(&bb);

  if (unreachableBlocks.empty())
    return false;

  for (Block *bb : unreachableBlocks) {
    // Drop all uses within the block before erasing.
    for (Operation &op : *bb)
      op.dropAllUses();
    for (BlockArgument arg : bb->getArguments())
      arg.dropAllUses();
    bb->dropAllDefinedValueUses();
    bb->erase();
  }

  return true;
}

//===----------------------------------------------------------------------===//
// Core algorithm
//===----------------------------------------------------------------------===//

bool JumpThreading::run() {
  // Build dominance and loop info.
  DominanceInfo domInfo;
  auto &domTree = domInfo.getDomTree(&region);
  CFGLoopInfo cfgLoopInfo(domTree);
  loopInfo = &cfgLoopInfo;

  bool everChanged = false;
  bool changed;
  do {
    changed = false;
    for (Block &bb : llvm::make_early_inc_range(region)) {
      if (processBlock(&bb))
        changed = true;
    }
    if (changed) {
      // Clean up unreachable blocks before rebuilding analyses.
      removeUnreachableBlocks();

      // Rebuild loop info after CFG changes.
      domInfo.invalidate(&region);
      auto &newDomTree = domInfo.getDomTree(&region);
      cfgLoopInfo = CFGLoopInfo(newDomTree);
      loopInfo = &cfgLoopInfo;
      everChanged = true;
    }
  } while (changed);

  return everChanged;
}

bool JumpThreading::processBlock(Block *bb) {
  Operation *term = bb->getTerminator();
  if (!term)
    return false;

  auto branchOp = dyn_cast<BranchOpInterface>(term);
  if (!branchOp)
    return false;

  // Only process conditional branches (multi-successor).
  if (term->getNumSuccessors() <= 1)
    return false;

  // Don't process memory-effecting terminators (e.g., llvm.invoke).
  if (!isMemoryEffectFree(term))
    return false;

  // Step 1: Try to fold the terminator directly (constant condition).
  if (foldTerminator(bb))
    return true;

  // Step 2: Try implied condition folding.
  if (tryImpliedCondition(bb))
    return true;

  // Step 3: Compute known destinations per predecessor.
  PredToDestMap knownDests = computeKnownDestinations(bb);
  if (knownDests.empty())
    return false;

  // Step 4: If ALL predecessors agree on the same destination, fold
  // (no block duplication needed).
  if (knownDests.size() ==
      static_cast<size_t>(std::distance(bb->pred_begin(), bb->pred_end()))) {
    Block *unanimousDest = knownDests.front().second;
    bool allSame = llvm::all_of(knownDests, [&](auto &pair) {
      return pair.second == unanimousDest;
    });
    if (allSame) {
      auto destIdx = findSuccessorIndex(term, unanimousDest);
      if (!destIdx)
        return false;

      SuccessorOperands succOps = branchOp.getSuccessorOperands(*destIdx);
      SmallVector<Value> operands;
      for (unsigned i = 0; i < succOps.size(); ++i) {
        Value v = succOps[i];
        // Produced operands (null values) should not occur for standard
        // branch ops, but guard against it.
        if (v)
          operands.push_back(v);
      }

      OpBuilder builder(term);
      createUnconditionalBranch(builder, term, unanimousDest, operands);
      term->erase();
      ++numFolds;
      LLVM_DEBUG(llvm::dbgs()
                 << "jump-threading: folded terminator in block " << bb
                 << " (all predecessors agree)\n");
      return true;
    }
  }

  // Step 5: Thread predecessors with known destinations.
  // Group predecessors by their known destination, then pick the most popular.
  DenseMap<Block *, SmallVector<Block *>> destToPreds;
  for (auto &[pred, dest] : knownDests)
    destToPreds[dest].push_back(pred);

  // Filter out destinations that are loop headers (threading into a loop
  // header creates irreducible control flow).
  Block *bestDest = nullptr;
  unsigned bestCount = 0;
  for (auto &[dest, preds] : destToPreds) {
    if (loopInfo && loopInfo->isLoopHeader(dest))
      continue;
    if (preds.size() > bestCount) {
      bestCount = preds.size();
      bestDest = dest;
    }
  }

  if (!bestDest)
    return false;

  return threadEdge(bb, destToPreds[bestDest], bestDest);
}

bool JumpThreading::foldTerminator(Block *bb) {
  Operation *term = bb->getTerminator();
  auto branchOp = cast<BranchOpInterface>(term);

  // Check if we can resolve the destination using only constants already
  // defined in the block (not block arguments from predecessors).
  DenseMap<Value, Attribute> knownValues;
  for (Value operand : term->getOperands()) {
    Attribute attr;
    if (matchPattern(operand, m_Constant(&attr)))
      knownValues[operand] = attr;
  }

  Block *dest = resolveDestination(branchOp, knownValues);
  if (!dest)
    return false;

  auto destIdx = findSuccessorIndex(term, dest);
  if (!destIdx)
    return false;

  SuccessorOperands succOps = branchOp.getSuccessorOperands(*destIdx);
  SmallVector<Value> operands;
  for (unsigned i = 0; i < succOps.size(); ++i)
    if (Value v = succOps[i])
      operands.push_back(v);

  OpBuilder builder(term);
  createUnconditionalBranch(builder, term, dest, operands);
  term->erase();
  ++numFolds;
  LLVM_DEBUG(llvm::dbgs() << "jump-threading: folded constant terminator in "
                          << bb << "\n");
  return true;
}

Attribute JumpThreading::resolveValueFromPred(Value value, Block *pred,
                                              Block *bb,
                                              DenseMap<Value, Attribute> &cache) {
  // Check cache first.
  auto cacheIt = cache.find(value);
  if (cacheIt != cache.end())
    return cacheIt->second;

  // Mark as being computed (nullptr) to prevent infinite recursion.
  cache[value] = nullptr;

  Attribute result = nullptr;

  // Case 1: Value is already a constant.
  Attribute constAttr;
  if (matchPattern(value, m_Constant(&constAttr))) {
    result = constAttr;
  }
  // Case 2: Value is a block argument of bb — look at what the predecessor
  // passes for it.
  else if (auto blockArg = dyn_cast<BlockArgument>(value)) {
    if (blockArg.getOwner() == bb) {
      Operation *predTerm = pred->getTerminator();
      auto predBranch = dyn_cast<BranchOpInterface>(predTerm);
      if (predBranch) {
        auto succIdx = findSuccessorIndex(predTerm, bb);
        if (succIdx) {
          SuccessorOperands succOps = predBranch.getSuccessorOperands(*succIdx);
          unsigned argIdx = blockArg.getArgNumber();
          if (argIdx < succOps.size()) {
            Value forwarded = succOps[argIdx];
            if (forwarded) {
              Attribute attr;
              if (matchPattern(forwarded, m_Constant(&attr)))
                result = attr;
            }
          }
        }
      }
    }
  }
  // Case 3: Value is defined by an operation in bb — try to resolve its
  // operands and fold.
  else if (Operation *defOp = value.getDefiningOp()) {
    if (defOp->getBlock() == bb && defOp->getNumResults() == 1) {
      // Try to resolve all operands of the defining op.
      SmallVector<Attribute> operandAttrs;
      bool allResolved = true;
      for (Value operand : defOp->getOperands()) {
        Attribute opAttr = resolveValueFromPred(operand, pred, bb, cache);
        if (!opAttr) {
          allResolved = false;
          operandAttrs.push_back(nullptr);
        } else {
          operandAttrs.push_back(opAttr);
        }
      }

      // For binary operations, try short-circuit evaluation.
      // This is critical for AND/OR patterns where only one operand is known.
      if (!result && defOp->getNumOperands() == 2) {
        for (unsigned i = 0; i < 2 && !result; ++i) {
          auto knownAttr = dyn_cast_or_null<IntegerAttr>(operandAttrs[i]);
          if (!knownAttr)
            continue;

          // Try folding with the known operand and itself as the other
          // operand. This detects absorbing elements:
          //   and(0, x) = 0  (0 is absorbing for AND)
          //   or(1, x) = 1   (1 is absorbing for OR)
          SmallVector<Attribute> testAttrs = {knownAttr, knownAttr};
          SmallVector<OpFoldResult> foldResults;
          if (succeeded(defOp->fold(testAttrs, foldResults)) &&
              foldResults.size() == 1) {
            // Extract the constant result. fold() may return either:
            // - An Attribute (constant result), or
            // - A Value (reference to a live operand that the result equals).
            //   When fold returns a Value, it refers to a live SSA operand of
            //   the op. We need to map it back to the test attribute we
            //   provided for that operand position.
            Attribute foldAttr;
            if (auto attr = dyn_cast<Attribute>(foldResults[0])) {
              foldAttr = attr;
            } else if (auto val = dyn_cast<Value>(foldResults[0])) {
              // Map the returned Value back to its operand index, then use
              // the test attribute for that index.
              for (unsigned j = 0; j < defOp->getNumOperands(); ++j) {
                if (defOp->getOperand(j) == val) {
                  foldAttr = testAttrs[j];
                  break;
                }
              }
              // If not an operand, try matching as a constant.
              if (!foldAttr)
                matchPattern(val, m_Constant(&foldAttr));
            }
            if (auto foldInt = dyn_cast_or_null<IntegerAttr>(foldAttr)) {
              // Check that types match (fold result may differ, e.g., cmpi
              // returns i1 from i32 operands).
              if (foldInt.getType() == knownAttr.getType() &&
                  foldInt.getValue() == knownAttr.getValue()) {
                // The known value is an absorbing element for this op.
                // E.g., and(0, anything) = 0, or(allOnes, anything) = allOnes.
                result = knownAttr;
              }
            }
          }
        }
      }

      // If short-circuit didn't work and all operands are resolved, try
      // a full fold. This handles comparisons, XOR/NOT, and any other
      // dialect's foldable operations generically.
      if (!result && allResolved) {
        SmallVector<OpFoldResult> foldResults;
        if (succeeded(defOp->fold(operandAttrs, foldResults)) &&
            foldResults.size() == 1) {
          if (auto foldAttr = dyn_cast<Attribute>(foldResults[0])) {
            result = foldAttr;
          } else if (auto val = dyn_cast<Value>(foldResults[0])) {
            // Fold returned a Value (e.g., fold simplified to an existing
            // operand). Map it back to the operand's resolved attribute.
            for (unsigned j = 0; j < defOp->getNumOperands(); ++j) {
              if (defOp->getOperand(j) == val) {
                result = operandAttrs[j];
                break;
              }
            }
            // If not an operand, try matching as a constant.
            if (!result) {
              Attribute attr;
              if (matchPattern(val, m_Constant(&attr)))
                result = attr;
            }
          }
        }
      }
    }
  }

  cache[value] = result;
  return result;
}

PredToDestMap JumpThreading::computeKnownDestinations(Block *bb) {
  PredToDestMap result;
  Operation *term = bb->getTerminator();
  auto branchOp = cast<BranchOpInterface>(term);

  for (Block *pred : bb->getPredecessors()) {
    DenseMap<Value, Attribute> cache;

    // Build map of known values for the terminator's operands.
    DenseMap<Value, Attribute> knownValues;
    for (Value operand : term->getOperands()) {
      // Try to resolve the value from this predecessor.
      Attribute resolved = resolveValueFromPred(operand, pred, bb, cache);
      if (resolved) {
        knownValues[operand] = resolved;
        continue;
      }

      // Non-local condition: if the operand is defined outside bb, check if
      // it was the branch condition of the predecessor's conditional branch.
      // This handles patterns like:
      //   ^pred: cond_br %c, ^bb, ^other
      //   ^bb: cond_br %c, ^T, ^F
      // where %c is known to be true/false based on which edge was taken.
      if (!operand.getDefiningOp() ||
          operand.getDefiningOp()->getBlock() != bb) {
        Operation *predTerm = pred->getTerminator();
        if (predTerm->getNumSuccessors() == 2 &&
            predTerm->getNumOperands() > 0) {
          Value predCondition = predTerm->getOperand(0);
          // Only infer the condition value if the two successors are distinct.
          // If both successors point to bb (e.g., cond_br %c, ^bb, ^bb),
          // we cannot determine which edge was taken.
          Block *trueSucc = predTerm->getSuccessor(0);
          Block *falseSucc = predTerm->getSuccessor(1);
          if (predCondition == operand && trueSucc != falseSucc) {
            bool isTrueEdge = (trueSucc == bb);
            knownValues[operand] = IntegerAttr::get(
                IntegerType::get(term->getContext(), 1), isTrueEdge ? 1 : 0);
          }
        }
      }
    }

    Block *dest = resolveDestination(branchOp, knownValues);
    if (dest)
      result.push_back({pred, dest});
  }

  return result;
}

bool JumpThreading::tryImpliedCondition(Block *bb) {
  Operation *term = bb->getTerminator();
  if (term->getNumSuccessors() != 2)
    return false;

  // We need a cond_br-like terminator with a condition operand.
  // Convention: operand 0 is the condition for 2-successor branches
  // (holds for cf.cond_br, llvm.cond_br).
  if (term->getNumOperands() == 0)
    return false;

  Value condition = term->getOperand(0);

  // Walk up single-predecessor chains looking for a dominating conditional
  // branch on the same condition (up to ImplicationSearchThreshold = 3,
  // matching LLVM).
  Block *current = bb;
  for (unsigned depth = 0; depth < 3; ++depth) {
    // Must have exactly one predecessor.
    auto predIt = current->pred_begin();
    auto predEnd = current->pred_end();
    if (predIt == predEnd)
      break;
    Block *pred = *predIt;
    ++predIt;
    if (predIt != predEnd)
      break; // Multiple predecessors.

    Operation *predTerm = pred->getTerminator();
    if (predTerm->getNumSuccessors() != 2 || predTerm->getNumOperands() == 0)
      break;

    Value predCondition = predTerm->getOperand(0);

    // Same SSA value as our condition?
    // Only infer the condition value if the two successors are distinct.
    // If both successors point to the same block, we can't determine
    // which edge was taken.
    if (predCondition == condition) {
      Block *trueSucc = predTerm->getSuccessor(0);
      Block *falseSucc = predTerm->getSuccessor(1);
      if (trueSucc == falseSucc)
        break;
      bool isTrueEdge = (trueSucc == current);

      auto branchOp = cast<BranchOpInterface>(term);
      IntegerAttr condAttr = IntegerAttr::get(
          IntegerType::get(term->getContext(), 1), isTrueEdge ? 1 : 0);

      DenseMap<Value, Attribute> knownValues;
      knownValues[condition] = condAttr;
      Block *dest = resolveDestination(branchOp, knownValues);
      if (!dest)
        break;

      auto destIdx = findSuccessorIndex(term, dest);
      if (!destIdx)
        break;

      SuccessorOperands succOps = branchOp.getSuccessorOperands(*destIdx);
      SmallVector<Value> operands;
      for (unsigned i = 0; i < succOps.size(); ++i)
        if (Value v = succOps[i])
          operands.push_back(v);

      OpBuilder builder(term);
      createUnconditionalBranch(builder, term, dest, operands);
      term->erase();
      ++numFolds;
      LLVM_DEBUG(llvm::dbgs()
                 << "jump-threading: folded implied condition in " << bb
                 << " (implied by " << pred << ")\n");
      return true;
    }

    current = pred;
  }

  return false;
}

unsigned JumpThreading::getBlockDuplicationCost(Block *bb) {
  unsigned cost = 0;
  for (Operation &op : bb->without_terminator()) {
    if (op.hasTrait<OpTrait::ConstantLike>())
      continue;
    ++cost;
  }
  return cost;
}

bool JumpThreading::threadEdge(Block *bb, ArrayRef<Block *> predsToThread,
                               Block *knownDest) {
  // Safety checks.
  if (predsToThread.empty())
    return false;

  // Don't thread if the known destination is the block itself (infinite loop).
  if (knownDest == bb)
    return false;

  // Don't thread if bb is a loop header (would create irreducible CFG).
  if (loopInfo && loopInfo->isLoopHeader(bb))
    return false;

  // Don't thread if the destination is a loop header (would create an
  // additional entry to the loop, making it irreducible).
  if (loopInfo && loopInfo->isLoopHeader(knownDest))
    return false;

  // Check block duplication cost.
  unsigned cost = getBlockDuplicationCost(bb);
  if (cost > bbDuplicateThreshold) {
    LLVM_DEBUG(llvm::dbgs()
               << "jump-threading: skipping thread in " << bb
               << " (cost " << cost << " > threshold "
               << bbDuplicateThreshold << ")\n");
    return false;
  }

  // Check that all ops in the block can be safely cloned.
  for (Operation &op : bb->without_terminator()) {
    // Don't clone ops with regions (too complex).
    if (op.getNumRegions() > 0)
      return false;
  }

  Operation *term = bb->getTerminator();
  auto branchOp = cast<BranchOpInterface>(term);

  // Find the successor index for the known destination.
  auto destIdx = findSuccessorIndex(term, knownDest);
  if (!destIdx)
    return false;

  // Get the operands that the terminator forwards to the known destination.
  SuccessorOperands succOps = branchOp.getSuccessorOperands(*destIdx);

  // Clone the block.
  Block *newBB = new Block();
  region.getBlocks().insertAfter(bb->getIterator(), newBB);

  // Clone block arguments.
  IRMapping mapper;
  for (BlockArgument arg : bb->getArguments()) {
    BlockArgument newArg = newBB->addArgument(arg.getType(), arg.getLoc());
    mapper.map(arg, newArg);
  }

  // Clone all operations except the terminator.
  for (Operation &op : bb->without_terminator())
    newBB->push_back(op.clone(mapper));

  // Build the operands for the unconditional branch to knownDest.
  SmallVector<Value> destOperands;
  for (unsigned i = 0; i < succOps.size(); ++i) {
    Value v = succOps[i];
    if (v)
      destOperands.push_back(mapper.lookupOrDefault(v));
  }

  // Add unconditional branch to known destination.
  OpBuilder builder(newBB, newBB->end());
  createUnconditionalBranch(builder, term, knownDest, destOperands);

  // Redirect the predecessors from bb to newBB.
  for (Block *pred : predsToThread) {
    Operation *predTerm = pred->getTerminator();
    for (unsigned i = 0; i < predTerm->getNumSuccessors(); ++i) {
      if (predTerm->getSuccessor(i) == bb)
        predTerm->setSuccessor(newBB, i);
    }
  }

  ++numThreads;
  LLVM_DEBUG(llvm::dbgs() << "jump-threading: threaded " << predsToThread.size()
                          << " predecessors of " << bb << " to " << knownDest
                          << " via new block " << newBB << "\n");
  return true;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

namespace {
struct JumpThreadingPass
    : public impl::JumpThreadingBase<JumpThreadingPass> {
  using JumpThreadingBase::JumpThreadingBase;

  void runOnOperation() override {
    Operation *op = getOperation();
    bool changed = false;

    op->walk([&](Operation *nestedOp) {
      for (Region &region : nestedOp->getRegions()) {
        // Skip empty and single-block regions.
        if (region.empty() || region.hasOneBlock())
          continue;

        // Only process SSACFG regions.
        if (!mayHaveSSADominance(region))
          continue;

        JumpThreading jt(region, bbDuplicateThreshold, numThreads, numFolds);
        if (jt.run())
          changed = true;
      }
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // namespace

std::unique_ptr<Pass> mlir::createJumpThreadingPass() {
  return std::make_unique<JumpThreadingPass>();
}
