//===- GVNSink.cpp - Sink identical ops from predecessors -----------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass finds identical operations across predecessor blocks and sinks
// them into their common successor. When operands differ between copies,
// block arguments are added to merge the values (analogous to PHI nodes).
//
// This is the bottom-up complement to CSE: CSE eliminates duplicates in
// dominated blocks (top-down), while GVNSink merges duplicates from
// predecessor blocks (bottom-up). It also generalizes MergedLoadStoreMotion,
// which only handles matching stores in diamond patterns.
//
// The algorithm is based on LLVM's GVNSink pass.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_GVNSINK
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "gvn-sink"

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

/// Returns true if `pred` is a valid predecessor for sinking into `succ`:
/// its terminator must implement BranchOpInterface and have exactly one
/// successor, which must be `succ`.
static bool canSinkFrom(Block *pred, Block *succ) {
  Operation *term = pred->getTerminator();
  if (!term)
    return false;
  if (!isa<BranchOpInterface>(term))
    return false;
  if (term->getNumSuccessors() != 1)
    return false;
  return term->getSuccessor(0) == succ;
}

/// Returns true if the operation can be considered for sinking. Operations
/// with regions, successors, or that are terminators are never sunk.
static bool canSinkOp(Operation *op) {
  if (op->hasTrait<OpTrait::IsTerminator>())
    return false;
  if (op->getNumRegions() > 0)
    return false;
  if (op->getNumSuccessors() > 0)
    return false;
  return true;
}

/// RAII helper to temporarily neutralize overflow flags during structural
/// comparison. Overflow flags are merged (AND'd) after sinking, so they
/// should not prevent two otherwise-identical ops from being considered
/// equivalent.
struct ScopedOverflowFlagNeutralizer {
  Operation *op;
  std::optional<arith::IntegerOverflowFlagsAttr> savedFlags;

  ScopedOverflowFlagNeutralizer(Operation *op) : op(op) {
    if (auto overflow =
            dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(op)) {
      savedFlags = overflow.getOverflowAttr();
      StringRef attrName = overflow.getIntegerOverflowAttrName();
      op->setAttr(attrName,
                  arith::IntegerOverflowFlagsAttr::get(
                      op->getContext(), arith::IntegerOverflowFlags::none));
    }
  }

  ~ScopedOverflowFlagNeutralizer() {
    if (savedFlags) {
      auto overflow = cast<arith::ArithIntegerOverflowFlagsInterface>(op);
      StringRef attrName = overflow.getIntegerOverflowAttrName();
      op->setAttr(attrName, *savedFlags);
    }
  }
};

/// Compute a structural hash for an operation, ignoring operand values and
/// result values (but considering the operation name, types, attributes, etc.).
/// Overflow flags are also ignored since they are merged after sinking.
static llvm::hash_code computeOpHash(Operation *op) {
  ScopedOverflowFlagNeutralizer guard(op);
  return OperationEquivalence::computeHash(
      op, OperationEquivalence::ignoreHashValue,
      OperationEquivalence::ignoreHashValue,
      OperationEquivalence::Flags::IgnoreLocations);
}

/// Returns true if two operations are structurally equivalent, ignoring
/// operand values (they may differ) and overflow flags (they are merged).
/// Operations must have matching names, result types, attributes, etc.
static bool areOpsStructurallyEquivalent(Operation *a, Operation *b) {
  ScopedOverflowFlagNeutralizer guardA(a);
  ScopedOverflowFlagNeutralizer guardB(b);
  return OperationEquivalence::isEquivalentTo(
      a, b, OperationEquivalence::ignoreValueEquivalence,
      /*markEquivalent=*/nullptr,
      OperationEquivalence::Flags::IgnoreLocations);
}

//===----------------------------------------------------------------------===//
// LockstepReverseIterator
//===----------------------------------------------------------------------===//

namespace {
/// Walks backward through multiple blocks in lockstep, returning the
/// operations at the same distance from each block's terminator. Blocks
/// that run out of non-terminator operations are dropped from the active set.
class LockstepReverseIterator {
  SmallVector<Operation *, 4> insts;
  llvm::SmallSetVector<Block *, 4> activeBlocks;
  bool valid = false;

public:
  LockstepReverseIterator(ArrayRef<Block *> preds) {
    for (Block *pred : preds) {
      Operation *term = pred->getTerminator();
      Operation *prev = term->getPrevNode();
      if (!prev)
        continue; // Block has only a terminator.
      insts.push_back(prev);
      activeBlocks.insert(pred);
    }
    valid = insts.size() >= 2;
  }

  bool isValid() const { return valid; }

  ArrayRef<Operation *> operator*() const { return insts; }

  /// Returns the set of blocks that still have instructions to process.
  const llvm::SmallSetVector<Block *, 4> &getActiveBlocks() const {
    return activeBlocks;
  }

  /// Step backward by one instruction in each active block.
  LockstepReverseIterator &operator--() {
    SmallVector<Operation *, 4> newInsts;
    llvm::SmallSetVector<Block *, 4> newBlocks;
    for (auto [inst, block] :
         llvm::zip(insts, SmallVector<Block *, 4>(activeBlocks.begin(),
                                                  activeBlocks.end()))) {
      Operation *prev = inst->getPrevNode();
      if (!prev)
        continue; // Reached the beginning of the block.
      newInsts.push_back(prev);
      newBlocks.insert(block);
    }
    insts = std::move(newInsts);
    activeBlocks = std::move(newBlocks);
    valid = insts.size() >= 2;
    return *this;
  }
};
} // namespace

//===----------------------------------------------------------------------===//
// Sinking logic
//===----------------------------------------------------------------------===//

namespace {

/// A candidate for sinking at a particular depth level. Records the
/// participating blocks and the cumulative PHI counts needed for the cost
/// model.
struct SinkingCandidate {
  /// Number of instructions being sunk (cumulative depth).
  unsigned numInstructions = 0;
  /// Total number of block arguments (PHIs) needed after sinking.
  unsigned numPHIs = 0;
  /// The set of predecessor blocks participating at this depth.
  SmallVector<Block *, 4> blocks;
  /// Computed cost (set by calculateCost).
  int cost = 0;

  void calculateCost(unsigned numOrigPHIs, unsigned numOrigBlocks) {
    unsigned numExtraPHIs =
        numPHIs > numOrigPHIs ? numPHIs - numOrigPHIs : 0;
    cost = static_cast<int>(numInstructions * (blocks.size() - 1)) -
           static_cast<int>(numExtraPHIs * numExtraPHIs);
  }
};

/// Sink the last non-terminator instruction from each of the given
/// predecessor blocks into the successor block.
///
/// The algorithm:
/// 1. Clone the canonical op (from first predecessor) into the successor.
/// 2. Find any results that were forwarded as successor operands to existing
///    block arguments — these become redundant after sinking.
/// 3. Replace those block arg uses with the clone's results.
/// 4. Remove the corresponding successor operands from all branches.
/// 5. Add new block arguments for operands that differ across predecessors.
/// 6. Set the clone's operands.
/// 7. Erase all original ops.
/// 8. Merge metadata (locations, overflow flags).
static void sinkLastInstruction(ArrayRef<Block *> preds, Block *succ,
                                llvm::Statistic &numSunk) {
  // Gather the last non-terminator from each pred.
  SmallVector<Operation *, 4> insts;
  for (Block *pred : preds) {
    Operation *term = pred->getTerminator();
    Operation *lastOp = term->getPrevNode();
    assert(lastOp && "predecessor block has no non-terminator ops");
    insts.push_back(lastOp);
  }

  Operation *i0 = insts[0];

  // Collect metadata before any mutation.
  SmallVector<Location> locs;
  for (auto *inst : insts)
    locs.push_back(inst->getLoc());

  std::optional<arith::IntegerOverflowFlags> mergedFlags;
  for (auto *inst : insts) {
    if (auto overflow =
            dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(inst)) {
      auto f = overflow.getOverflowAttr().getValue();
      mergedFlags = mergedFlags ? (*mergedFlags & f) : f;
    }
  }

  // Step 1: Clone i0 at the beginning of succ.
  Operation *sunkOp = i0->clone();
  succ->getOperations().insert(succ->begin(), sunkOp);

  // Step 2: Find result -> block_arg mappings.
  // For each result of the canonical op that is forwarded as a successor
  // operand to succ, record the (result_idx, block_arg_idx) pair.
  SmallVector<std::pair<unsigned, unsigned>> resultToArg;
  if (i0->getNumResults() > 0) {
    auto br0 = cast<BranchOpInterface>(preds[0]->getTerminator());
    SuccessorOperands so0 = br0.getSuccessorOperands(0);
    OperandRange fwd0 = so0.getForwardedOperands();
    unsigned produced = so0.getProducedOperandCount();

    for (unsigned r = 0; r < i0->getNumResults(); ++r) {
      Value result = i0->getResult(r);
      for (unsigned fi = 0; fi < fwd0.size(); ++fi) {
        if (fwd0[fi] == result) {
          resultToArg.push_back({r, produced + fi});
          break;
        }
      }
    }
  }

  // Step 3: Replace block arg uses with sunkOp's results.
  for (auto [r, argIdx] : resultToArg)
    succ->getArgument(argIdx).replaceAllUsesWith(sunkOp->getResult(r));

  // Step 4: Remove successor operands and erase block args.
  // Process in reverse order of argIdx to maintain valid indices.
  llvm::sort(resultToArg,
             [](auto &a, auto &b) { return a.second > b.second; });
  if (!resultToArg.empty()) {
    unsigned produced = cast<BranchOpInterface>(preds[0]->getTerminator())
                            .getSuccessorOperands(0)
                            .getProducedOperandCount();
    for (auto [r, argIdx] : resultToArg) {
      unsigned foIdx = argIdx - produced;
      for (Block *pred : preds) {
        auto br = cast<BranchOpInterface>(pred->getTerminator());
        br.getSuccessorOperands(0).getMutableForwardedOperands().erase(foIdx);
      }
      succ->eraseArgument(argIdx);
    }
  }

  // Step 5: Add new block args for differing operands.
  SmallVector<Value> newOperands;
  for (unsigned opIdx = 0, e = i0->getNumOperands(); opIdx < e; ++opIdx) {
    Value val0 = i0->getOperand(opIdx);
    bool allSame = llvm::all_of(
        insts, [&](Operation *inst) { return inst->getOperand(opIdx) == val0; });

    if (allSame) {
      newOperands.push_back(val0);
    } else {
      BlockArgument arg = succ->addArgument(val0.getType(), val0.getLoc());
      for (auto [pred, inst] : llvm::zip(preds, insts)) {
        auto br = cast<BranchOpInterface>(pred->getTerminator());
        br.getSuccessorOperands(0).append(inst->getOperand(opIdx));
      }
      newOperands.push_back(arg);
    }
  }

  // Step 6: Set sunkOp's operands.
  for (unsigned opIdx = 0, e = sunkOp->getNumOperands(); opIdx < e; ++opIdx)
    sunkOp->setOperand(opIdx, newOperands[opIdx]);

  // Step 7: Replace all remaining uses of original ops with sunkOp and erase.
  for (auto *inst : insts) {
    inst->replaceAllUsesWith(sunkOp);
    inst->erase();
  }

  // Step 8: Merge locations.
  bool allSameLoc =
      llvm::all_of(locs, [&](Location l) { return l == locs[0]; });
  if (!allSameLoc)
    sunkOp->setLoc(FusedLoc::get(sunkOp->getContext(), locs));

  // Step 9: Merge overflow flags (AND/intersection).
  if (mergedFlags) {
    if (auto overflow =
            dyn_cast<arith::ArithIntegerOverflowFlagsInterface>(sunkOp)) {
      StringRef attrName = overflow.getIntegerOverflowAttrName();
      sunkOp->setAttr(attrName, arith::IntegerOverflowFlagsAttr::get(
                                    sunkOp->getContext(), *mergedFlags));
    }
  }

  ++numSunk;
}

/// Remove block arguments from `succ` that have the same incoming value
/// from all predecessors. This cleans up trivial block arguments that may
/// result from sinking.
static void foldTrivialBlockArgs(Block *succ) {
  // Collect all predecessor terminators once.
  SmallVector<BranchOpInterface> predBranches;
  for (Block *pred : succ->getPredecessors()) {
    auto br = dyn_cast<BranchOpInterface>(pred->getTerminator());
    if (!br)
      return; // Can't simplify if any pred doesn't have branch interface.
    predBranches.push_back(br);
  }
  if (predBranches.empty())
    return;

  // Process arguments in reverse to maintain valid indices.
  for (int argIdx = static_cast<int>(succ->getNumArguments()) - 1;
       argIdx >= 0; --argIdx) {
    BlockArgument arg = succ->getArgument(argIdx);

    // Check if all predecessors pass the same value for this arg.
    Value commonVal;
    bool allSame = true;
    for (auto br : predBranches) {
      // Find which successor index points to succ.
      Operation *term = br.getOperation();
      for (unsigned si = 0; si < term->getNumSuccessors(); ++si) {
        if (term->getSuccessor(si) != succ)
          continue;
        SuccessorOperands so = br.getSuccessorOperands(si);
        unsigned produced = so.getProducedOperandCount();
        if (static_cast<unsigned>(argIdx) < produced) {
          allSame = false;
          break;
        }
        unsigned foIdx = argIdx - produced;
        OperandRange fwd = so.getForwardedOperands();
        if (foIdx >= fwd.size()) {
          allSame = false;
          break;
        }
        Value val = fwd[foIdx];
        if (!commonVal)
          commonVal = val;
        else if (val != commonVal) {
          allSame = false;
          break;
        }
      }
      if (!allSame)
        break;
    }

    if (!allSame || !commonVal)
      continue;

    // All predecessors pass the same value. Replace and clean up.
    arg.replaceAllUsesWith(commonVal);
    // Remove the forwarded operand from each predecessor.
    // Only process the first matching successor index per predecessor
    // to avoid double-erasing when a terminator has multiple edges to succ.
    for (auto br : predBranches) {
      Operation *term = br.getOperation();
      for (unsigned si = 0; si < term->getNumSuccessors(); ++si) {
        if (term->getSuccessor(si) != succ)
          continue;
        SuccessorOperands so = br.getSuccessorOperands(si);
        unsigned produced = so.getProducedOperandCount();
        unsigned foIdx = argIdx - produced;
        so.getMutableForwardedOperands().erase(foIdx);
        break; // Only erase once per predecessor.
      }
    }
    succ->eraseArgument(argIdx);
  }
}

/// Try to sink identical operations from predecessor blocks into the given
/// successor block. Returns true if any operations were sunk.
static bool sinkFromPredecessors(Block *block, llvm::Statistic &numSunk) {
  // Collect predecessors that satisfy the sinking criteria.
  SmallVector<Block *, 4> preds;
  for (Block *pred : block->getPredecessors()) {
    if (canSinkFrom(pred, block))
      preds.push_back(pred);
  }
  if (preds.size() < 2)
    return false;

  // Count existing block arguments (the "original PHIs" for the cost model).
  unsigned numOrigPHIs = block->getNumArguments();

  // Use lockstep reverse iteration to find structurally equivalent ops.
  LockstepReverseIterator iter(preds);

  // Track the set of needed PHIs (block arguments). Start with the existing
  // block arguments represented as sets of incoming values.
  // neededPHIs maps: sorted vector of incoming values -> true.
  // This is used to detect when a new PHI would be redundant (it already
  // exists), matching LLVM's ModelledPHISet.
  llvm::DenseSet<unsigned> neededPHIHashes;

  // Record existing block args as "free" PHIs.
  for (unsigned argIdx = 0; argIdx < block->getNumArguments(); ++argIdx) {
    // Collect the incoming value for this arg from each active predecessor.
    llvm::hash_code h{0};
    for (Block *pred : preds) {
      auto br = cast<BranchOpInterface>(pred->getTerminator());
      SuccessorOperands so = br.getSuccessorOperands(0);
      unsigned produced = so.getProducedOperandCount();
      if (argIdx >= produced) {
        unsigned foIdx = argIdx - produced;
        OperandRange fwd = so.getForwardedOperands();
        if (foIdx < fwd.size())
          h = llvm::hash_combine(h, llvm::hash_value(fwd[foIdx].getAsOpaquePointer()));
      }
    }
    neededPHIHashes.insert(static_cast<unsigned>(h));
  }

  // Accumulate the list of candidates.
  SmallVector<SinkingCandidate> candidates;
  unsigned totalPHIs = numOrigPHIs;
  unsigned cumulativeInsts = 0;

  while (iter.isValid()) {
    ArrayRef<Operation *> instSlice = *iter;

    // All operations must be sinkable.
    if (!llvm::all_of(instSlice, canSinkOp))
      break;

    // All operations must have the same hash (quick structural check).
    llvm::hash_code hash0 = computeOpHash(instSlice[0]);
    bool allSameHash = llvm::all_of(instSlice, [&](Operation *op) {
      return computeOpHash(op) == hash0;
    });
    if (!allSameHash)
      break;

    // Verify pairwise structural equivalence.
    bool allEquiv = llvm::all_of(instSlice, [&](Operation *op) {
      return areOpsStructurallyEquivalent(instSlice[0], op);
    });
    if (!allEquiv)
      break;

    // Check operand type compatibility across all copies.
    Operation *ref = instSlice[0];
    bool operandsCompatible = true;
    for (unsigned opIdx = 0, e = ref->getNumOperands(); opIdx < e; ++opIdx) {
      Type ty0 = ref->getOperand(opIdx).getType();
      for (Operation *op : instSlice) {
        if (op->getOperand(opIdx).getType() != ty0) {
          operandsCompatible = false;
          break;
        }
      }
      if (!operandsCompatible)
        break;
    }
    if (!operandsCompatible)
      break;

    // Memory safety: stop sinking at any memory-effecting operation.
    if (llvm::any_of(instSlice,
                     [](Operation *op) { return !isMemoryEffectFree(op); }))
      break;

    // PHI subsumption: if this instruction's results are already forwarded
    // through existing block args, sinking subsumes that PHI. Check by
    // looking at whether the result values form a PHI that matches an
    // existing needed PHI.
    for (unsigned r = 0; r < ref->getNumResults(); ++r) {
      // Build a hash of the incoming result values.
      llvm::hash_code resultHash{0};
      for (Operation *op : instSlice)
        resultHash = llvm::hash_combine(
            resultHash,
            llvm::hash_value(op->getResult(r).getAsOpaquePointer()));
      if (neededPHIHashes.erase(static_cast<unsigned>(resultHash)))
        --totalPHIs; // This PHI is subsumed by sinking.
    }

    // Count new block arguments (PHIs) for differing operands.
    for (unsigned opIdx = 0, e = ref->getNumOperands(); opIdx < e; ++opIdx) {
      Value val0 = instSlice[0]->getOperand(opIdx);
      bool allSame = llvm::all_of(instSlice, [&](Operation *op) {
        return op->getOperand(opIdx) == val0;
      });
      if (!allSame) {
        // Check if this PHI already exists in neededPHIs (it's free).
        llvm::hash_code opHash{0};
        for (Operation *op : instSlice)
          opHash = llvm::hash_combine(
              opHash,
              llvm::hash_value(op->getOperand(opIdx).getAsOpaquePointer()));
        if (!neededPHIHashes.count(static_cast<unsigned>(opHash))) {
          ++totalPHIs;
          neededPHIHashes.insert(static_cast<unsigned>(opHash));
        }
      }
    }

    ++cumulativeInsts;

    SinkingCandidate candidate;
    candidate.numInstructions = cumulativeInsts;
    candidate.numPHIs = totalPHIs;
    candidate.blocks.assign(iter.getActiveBlocks().begin(),
                            iter.getActiveBlocks().end());
    candidate.calculateCost(numOrigPHIs, preds.size());
    candidates.push_back(std::move(candidate));

    --iter;
  }

  if (candidates.empty())
    return false;

  // Pick the candidate with the highest cost (must be > 0).
  SinkingCandidate *best = nullptr;
  for (auto &c : candidates) {
    if (c.cost > 0 && (!best || c.cost > best->cost))
      best = &c;
  }

  if (!best)
    return false;

  // Only sink if ALL predecessors participate. Subset sinking requires
  // edge splitting (creating a new intermediate block), which we don't
  // implement. Without edge splitting, erasing block arguments shared by
  // non-participating predecessors would corrupt their branch operands.
  if (best->blocks.size() != preds.size())
    return false;

  LLVM_DEBUG(llvm::dbgs() << "GVNSink: sinking " << best->numInstructions
                          << " ops from " << best->blocks.size()
                          << " predecessors into block " << block << "\n");

  // Perform sinking using the candidate's block list (not the full preds).
  for (unsigned d = 0; d < best->numInstructions; ++d)
    sinkLastInstruction(best->blocks, block, numSunk);

  // Clean up any trivial block arguments that resulted from sinking.
  foldTrivialBlockArgs(block);

  return true;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct GVNSinkPass : public impl::GVNSinkBase<GVNSinkPass> {
  using GVNSinkBase::GVNSinkBase;

  void runOnOperation() override {
    bool changed = false;

    getOperation()->walk([&](Operation *nestedOp) {
      for (Region &region : nestedOp->getRegions()) {
        if (region.empty() || region.hasOneBlock())
          continue;
        if (!mayHaveSSADominance(region))
          continue;

        // Process blocks in reverse post-order for determinism.
        // Iterate until no more sinking is possible.
        bool regionChanged;
        do {
          regionChanged = false;
          for (Block *block :
               llvm::ReversePostOrderTraversal<Block *>(&region.front()))
            regionChanged |= sinkFromPredecessors(block, numSunk);
          if (regionChanged)
            changed = true;
        } while (regionChanged);
      }
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createGVNSinkPass() {
  return std::make_unique<GVNSinkPass>();
}
