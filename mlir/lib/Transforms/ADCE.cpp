//===- ADCE.cpp - Aggressive Dead Code Elimination ------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the Aggressive Dead Code Elimination pass for MLIR.
// This pass optimistically assumes that all operations are dead until proven
// otherwise, allowing it to eliminate dead computations that other DCE passes
// do not catch, particularly involving loop computations and dead control flow.
//
// The algorithm is based on LLVM's ADCE pass and uses post-dominance-based
// control dependence analysis via the iterated dominance frontier.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DepthFirstIterator.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/GenericIteratedDominanceFrontier.h"

// Specialize ChildrenGetterTy for MLIR Block in the post-dominator case.
// The default implementation assumes forward and inverse GraphTraits have
// the same ChildIteratorType, but for MLIR Block, successors use
// SuccessorRange::iterator while predecessors use PredecessorIterator.
namespace llvm {
namespace IDFCalculatorDetail {
template <>
struct ChildrenGetterTy<mlir::Block, true> {
  using NodeRef = mlir::Block *;
  using ChildIteratorType = mlir::Block::pred_iterator;
  using range = iterator_range<ChildIteratorType>;

  range get(const NodeRef &N) {
    return make_range(N->pred_begin(), N->pred_end());
  }
};
} // namespace IDFCalculatorDetail
} // namespace llvm

namespace mlir {
#define GEN_PASS_DEF_ADCE
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "adce"

// Note: statistics are defined in Passes.td and generated in the pass base
// class (numRemoved, numBranchesRemoved). They are incremented via the pass
// instance, not global STATISTIC macros.

namespace {

/// Per-operation liveness metadata.
struct InstInfoType {
  /// True if the associated operation has been proven live.
  bool live = false;

  /// Quick access to information for the block containing this operation.
  struct BlockInfoType *block = nullptr;
};

/// Per-block liveness metadata.
struct BlockInfoType {
  /// True when this block contains at least one live operation.
  bool live = false;

  /// True when this block ends in an unconditional branch (cf.br).
  bool unconditionalBranch = false;

  /// True when this block is known to have live block arguments.
  bool hasLiveBlockArgs = false;

  /// Control dependence sources need to be live for this block.
  bool cfLive = false;

  /// Quick access to the InstInfoType for the terminator.
  InstInfoType *terminatorLiveInfo = nullptr;

  /// The corresponding block.
  Block *block = nullptr;

  /// Cache of the block's terminator.
  Operation *terminator = nullptr;

  /// Post-order numbering of reverse control flow graph.
  unsigned postOrder = 0;

  bool terminatorIsLive() const { return terminatorLiveInfo->live; }
};

/// The core aggressive dead code elimination algorithm for a single region.
class AggressiveDeadCodeElimination {
  Region &region;
  PostDominanceInfo &PDT;
  bool removeControlFlowFlag;
  bool removeLoopsFlag;

  /// Statistics counters.
  llvm::Statistic &numRemoved;
  llvm::Statistic &numBranchesRemoved;

  /// Mapping of blocks to associated information.
  /// Use MapVector to get deterministic iteration order.
  llvm::MapVector<Block *, BlockInfoType> blockInfo;

  /// Mapping of operations to associated information.
  DenseMap<Operation *, InstInfoType> instInfo;

  /// Operations known to be live where we need to mark reaching definitions
  /// as live.
  SmallVector<Operation *, 128> worklist;

  /// Set of blocks with not-known-to-have-live terminators.
  llvm::SmallSetVector<Block *, 16> blocksWithDeadTerminators;

  /// The set of blocks which we have determined whose control dependence
  /// sources must be live and which have not had those dependences analyzed.
  SmallPtrSet<Block *, 16> newLiveBlocks;

  /// Set up auxiliary data structures and initialize the worklist.
  void initialize();

  /// Return true for operations which are always treated as live.
  bool isAlwaysLive(Operation &op);

  /// Propagate liveness to reaching definitions.
  void markLiveInstructions();

  /// Mark an operation as live.
  void markLive(Operation *op);

  /// Mark a block as live.
  void markLive(BlockInfoType &bbInfo);
  void markLive(Block *bb) { markLive(blockInfo[bb]); }

  /// Mark block arguments live and their control flow predecessors.
  /// This is the MLIR equivalent of LLVM's markPhiLive.
  void markBlockArgLive(BlockArgument arg);

  /// Analyze dead branches to find those whose branches are the sources
  /// of control dependences impacting a live block.
  void markLiveBranchesFromControlDependences();

  /// Remove instructions not marked live.
  bool removeDeadInstructions();

  /// Identify connected sections of the control flow graph which have dead
  /// terminators and rewrite them.
  bool updateDeadRegions();

  /// Compute reverse post-order numbering for successor selection.
  void computeReversePostOrder();

  /// Check if a terminator is an unconditional branch. This is
  /// dialect-agnostic: any BranchOpInterface with exactly one successor
  /// counts (e.g., cf.br, llvm.br).
  static bool isUnconditionalBranch(Operation *term) {
    return isa<BranchOpInterface>(term) && term->getNumSuccessors() == 1;
  }

public:
  AggressiveDeadCodeElimination(Region &region, PostDominanceInfo &PDT,
                                bool removeControlFlow, bool removeLoops,
                                llvm::Statistic &numRemoved,
                                llvm::Statistic &numBranchesRemoved)
      : region(region), PDT(PDT), removeControlFlowFlag(removeControlFlow),
        removeLoopsFlag(removeLoops), numRemoved(numRemoved),
        numBranchesRemoved(numBranchesRemoved) {}

  bool performDeadCodeElimination();
};

} // end anonymous namespace

bool AggressiveDeadCodeElimination::performDeadCodeElimination() {
  initialize();
  markLiveInstructions();
  return removeDeadInstructions();
}

void AggressiveDeadCodeElimination::initialize() {
  size_t numBlocks = std::distance(region.begin(), region.end());

  // Reserve space to avoid rehashing.
  blockInfo.reserve(numBlocks);
  size_t numOps = 0;

  // Build per-block metadata.
  for (Block &bb : region) {
    numOps += std::distance(bb.begin(), bb.end());
    auto &info = blockInfo[&bb];
    info.block = &bb;
    info.terminator = bb.getTerminator();
    info.unconditionalBranch =
        info.terminator && isUnconditionalBranch(info.terminator);
  }

  // Build per-operation metadata.
  instInfo.reserve(numOps);
  for (auto &bbInfoEntry : blockInfo)
    for (Operation &op : *bbInfoEntry.second.block)
      instInfo[&op].block = &bbInfoEntry.second;

  // Link terminator info pointers (after instInfo is fully populated).
  for (auto &bbInfoEntry : blockInfo)
    if (bbInfoEntry.second.terminator)
      bbInfoEntry.second.terminatorLiveInfo =
          &instInfo[bbInfoEntry.second.terminator];

  // Seed the worklist with always-live operations.
  for (Block &bb : region)
    for (Operation &op : bb)
      if (isAlwaysLive(op))
        markLive(&op);

  if (!removeControlFlowFlag)
    return;

  // Identify back edges and mark loop-forming branches live to preserve
  // potentially infinite loops.
  if (!removeLoopsFlag) {
    // DFS state: tracks whether each block is currently on the ancestor stack.
    DenseMap<Block *, bool> state;
    state.reserve(numBlocks);

    // We use a custom DFS to detect back edges.
    struct DFSFrame {
      Block *block;
      Block::succ_iterator succIt;
      Block::succ_iterator succEnd;
    };
    SmallVector<DFSFrame, 32> stack;

    Block *entry = &region.front();
    state[entry] = true; // on stack
    stack.push_back({entry, entry->succ_begin(), entry->succ_end()});

    while (!stack.empty()) {
      auto &frame = stack.back();
      if (frame.succIt == frame.succEnd) {
        // Done with this block's children.
        state[frame.block] = false; // completed
        stack.pop_back();
        continue;
      }

      Block *succ = *frame.succIt;
      ++frame.succIt;

      auto it = state.find(succ);
      if (it != state.end()) {
        // Already visited.
        if (it->second) {
          // On the stack = back edge. Mark the branch live.
          Operation *term = frame.block->getTerminator();
          if (term && !instInfo[term].live)
            markLive(term);
        }
        continue;
      }

      // Not visited yet - push onto stack.
      state[succ] = true;
      stack.push_back({succ, succ->succ_begin(), succ->succ_end()});
    }
  }

  // Mark blocks live if there is no path from the block to a return of the
  // function. We do this by examining post-dominator tree root children:
  // children that don't lead to return-like terminators represent infinite
  // loop regions and need all their terminators marked live.
  if (numBlocks > 1) {
    auto *rootNode = PDT.getRootNode(&region);
    if (rootNode) {
      for (auto *pdtChild : rootNode->children()) {
        Block *bb = pdtChild->getBlock();
        if (!bb)
          continue;
        auto &info = blockInfo[bb];
        // If the block has a return-like terminator, it's a normal function
        // return path.
        if (info.terminator &&
            info.terminator->hasTrait<OpTrait::ReturnLike>())
          continue;

        // This child represents an infinite loop region.
        // Mark all terminators in the subtree live.
        for (auto *dfNode : llvm::depth_first(pdtChild)) {
          Block *dfBlock = dfNode->getBlock();
          if (dfBlock)
            markLive(blockInfo[dfBlock].terminator);
        }
      }
    }
  }

  // The entry block is always live.
  Block *entry = &region.front();
  auto &entryInfo = blockInfo[entry];
  entryInfo.live = true;
  if (entryInfo.unconditionalBranch)
    markLive(entryInfo.terminator);

  // Build initial collection of blocks with dead terminators.
  for (auto &bbInfoEntry : blockInfo)
    if (bbInfoEntry.second.terminator &&
        !bbInfoEntry.second.terminatorIsLive())
      blocksWithDeadTerminators.insert(bbInfoEntry.second.block);
}

bool AggressiveDeadCodeElimination::isAlwaysLive(Operation &op) {
  // Operations with side effects are always live.
  if (!wouldOpBeTriviallyDead(&op)) {
    // But terminators need special handling when removeControlFlow is enabled.
    if (op.hasTrait<OpTrait::IsTerminator>()) {
      // A BranchOpInterface terminator can be treated as potentially dead
      // ONLY if it is a pure branch (no memory effects). This ensures that
      // terminators like llvm.invoke (which is a call + branch) are kept
      // alive. We also never make return-like terminators dead.
      if (removeControlFlowFlag && isa<BranchOpInterface>(op) &&
          !op.hasTrait<OpTrait::ReturnLike>() && isMemoryEffectFree(&op))
        return false;
    }
    return true;
  }

  // Non-terminators that would be trivially dead are not always live.
  if (!op.hasTrait<OpTrait::IsTerminator>())
    return false;

  // Terminators: when removeControlFlow is enabled, pure BranchOpInterface
  // terminators (except return-like ones) can potentially be dead.
  if (removeControlFlowFlag && isa<BranchOpInterface>(op) &&
      !op.hasTrait<OpTrait::ReturnLike>() && isMemoryEffectFree(&op))
    return false;

  return true;
}

void AggressiveDeadCodeElimination::markLiveInstructions() {
  // Propagate liveness backwards to operands.
  do {
    // Inner loop: data-flow liveness via worklist.
    while (!worklist.empty()) {
      Operation *liveOp = worklist.pop_back_val();
      LLVM_DEBUG(llvm::dbgs() << "work live: " << *liveOp << "\n");

      // Mark all operands live.
      for (Value operand : liveOp->getOperands()) {
        if (auto *defOp = operand.getDefiningOp()) {
          markLive(defOp);
        } else if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
          markBlockArgLive(blockArg);
        }
      }
    }

    // After data-flow liveness has been identified, examine which branch
    // decisions are required to ensure live operations are executed.
    markLiveBranchesFromControlDependences();

  } while (!worklist.empty());
}

void AggressiveDeadCodeElimination::markLive(Operation *op) {
  if (!op)
    return;
  auto &info = instInfo[op];
  if (info.live)
    return;

  LLVM_DEBUG(llvm::dbgs() << "mark live: " << *op << "\n");
  info.live = true;
  worklist.push_back(op);

  // Mark the containing block live.
  auto &bbInfo = *info.block;
  if (bbInfo.terminator == op) {
    blocksWithDeadTerminators.remove(bbInfo.block);
    // For live conditional terminators, mark destination blocks live to
    // preserve the control flow edges.
    if (!bbInfo.unconditionalBranch)
      for (Block *succ : bbInfo.block->getSuccessors())
        markLive(succ);
  }
  markLive(bbInfo);
}

void AggressiveDeadCodeElimination::markLive(BlockInfoType &bbInfo) {
  if (bbInfo.live)
    return;
  LLVM_DEBUG(llvm::dbgs() << "mark block live: " << bbInfo.block << "\n");
  bbInfo.live = true;
  if (!bbInfo.cfLive) {
    bbInfo.cfLive = true;
    newLiveBlocks.insert(bbInfo.block);
  }

  // Mark unconditional branches at the end of live blocks as live since there
  // is no work to do for them later.
  if (bbInfo.unconditionalBranch)
    markLive(bbInfo.terminator);
}

void AggressiveDeadCodeElimination::markBlockArgLive(BlockArgument arg) {
  Block *block = arg.getOwner();
  auto &info = blockInfo[block];

  // Only need to process predecessors once per block.
  if (info.hasLiveBlockArgs)
    return;
  info.hasLiveBlockArgs = true;

  // If a predecessor block is not CF-live, mark it as control-flow live
  // which will trigger marking live branches upon which that block is
  // control dependent.
  for (Block *predBB : block->getPredecessors()) {
    auto &predInfo = blockInfo[predBB];
    if (!predInfo.cfLive) {
      predInfo.cfLive = true;
      newLiveBlocks.insert(predBB);
    }
  }
}

void AggressiveDeadCodeElimination::markLiveBranchesFromControlDependences() {
  if (blocksWithDeadTerminators.empty())
    return;

  LLVM_DEBUG({
    llvm::dbgs() << "new live blocks:\n";
    for (auto *bb : newLiveBlocks)
      llvm::dbgs() << "\t" << bb << "\n";
    llvm::dbgs() << "dead terminator blocks:\n";
    for (auto *bb : blocksWithDeadTerminators)
      llvm::dbgs() << "\t" << bb << "\n";
  });

  // The dominance frontier of a live block X in the reverse control graph
  // is the set of blocks upon which X is control dependent. The following
  // computes the set of blocks which currently have dead terminators that are
  // control dependence sources of a block which is in newLiveBlocks.

  const SmallPtrSet<Block *, 16> bwdt(llvm::from_range,
                                      blocksWithDeadTerminators);
  SmallVector<Block *, 32> idfBlocks;
  auto &postDomTree = PDT.getDomTree(&region);
  llvm::IDFCalculatorBase<Block, /*IsPostDom=*/true> idfs(postDomTree);
  idfs.setDefiningBlocks(newLiveBlocks);
  idfs.setLiveInBlocks(bwdt);
  idfs.calculate(idfBlocks);
  newLiveBlocks.clear();

  // Dead terminators which control live blocks are now marked live.
  for (auto *bb : idfBlocks) {
    LLVM_DEBUG(llvm::dbgs() << "live control in: " << bb << "\n");
    markLive(bb->getTerminator());
  }
}

bool AggressiveDeadCodeElimination::removeDeadInstructions() {
  bool changed = false;

  // Update dead regions (rewrite dead branches to unconditional).
  changed |= updateDeadRegions();

  // Collect dead operations in reverse program order.
  SmallVector<Operation *, 64> deadOps;
  for (Block &bb : region) {
    for (Operation &op : llvm::reverse(bb.getOperations())) {
      if (!instInfo[&op].live)
        deadOps.push_back(&op);
    }
  }

  // Drop all uses of dead op results first (handles cycles where dead ops
  // reference each other's results). This is dropAllUses (not
  // dropAllReferences) because we need to break the use-chains OF the dead
  // ops' results, which may include other dead ops that haven't been erased
  // yet. Dead ops should not have live users at this point.
  for (Operation *op : deadOps)
    op->dropAllUses();

  // Erase dead operations.
  for (Operation *op : deadOps) {
    ++numRemoved;
    op->erase();
    changed = true;
  }

  // Clean up dead block arguments and their corresponding successor operands.
  // First, remove successor operands from live terminators that map to dead
  // block arguments.
  for (Block &bb : region) {
    Operation *term = bb.getTerminator();
    if (!term)
      continue;
    auto branchOp = dyn_cast<BranchOpInterface>(term);
    if (!branchOp)
      continue;

    for (unsigned succIdx = 0; succIdx < term->getNumSuccessors();
         ++succIdx) {
      Block *succ = term->getSuccessor(succIdx);
      SuccessorOperands succOperands = branchOp.getSuccessorOperands(succIdx);
      // Iterate in reverse over forwarded operands (skip produced operands)
      // to avoid index invalidation.
      unsigned producedCount = succOperands.getProducedOperandCount();
      for (int argIdx = succOperands.size() - 1;
           argIdx >= static_cast<int>(producedCount); --argIdx) {
        unsigned blockArgIdx = argIdx;
        if (blockArgIdx < succ->getNumArguments()) {
          BlockArgument blockArg = succ->getArgument(blockArgIdx);
          if (blockArg.use_empty()) {
            succOperands.erase(argIdx);
            changed = true;
          }
        }
      }
    }
  }

  // Now erase dead block arguments (skip entry block).
  for (Block &bb : llvm::drop_begin(region.getBlocks(), 1)) {
    unsigned numErased = 0;
    bb.eraseArguments([&](BlockArgument arg) {
      bool dead = arg.use_empty();
      if (dead)
        ++numErased;
      return dead;
    });
    if (numErased > 0)
      changed = true;
  }

  // Erase unreachable blocks (blocks with no predecessors, except entry).
  SmallVector<Block *, 8> unreachableBlocks;
  for (Block &bb : llvm::drop_begin(region.getBlocks(), 1))
    if (bb.hasNoPredecessors())
      unreachableBlocks.push_back(&bb);

  for (Block *bb : unreachableBlocks) {
    // Drop all uses of values defined in this block before erasing.
    bb->dropAllDefinedValueUses();
    bb->erase();
    changed = true;
  }

  return changed;
}

bool AggressiveDeadCodeElimination::updateDeadRegions() {
  LLVM_DEBUG({
    llvm::dbgs() << "final dead terminator blocks:\n";
    for (auto *bb : blocksWithDeadTerminators)
      llvm::dbgs() << "\t" << bb
                   << (blockInfo[bb].live ? " LIVE\n" : "\n");
  });

  bool havePostOrder = false;
  bool changed = false;

  for (auto *bb : blocksWithDeadTerminators) {
    auto &info = blockInfo[bb];
    if (info.unconditionalBranch) {
      instInfo[info.terminator].live = true;
      continue;
    }

    if (!havePostOrder) {
      computeReversePostOrder();
      havePostOrder = true;
    }

    // Find the successor closest to the end of the function (highest
    // post-order number) to ensure a path to the exit exists.
    BlockInfoType *preferredSucc = nullptr;
    for (Block *succ : bb->getSuccessors()) {
      auto *succInfo = &blockInfo[succ];
      if (!preferredSucc || preferredSucc->postOrder < succInfo->postOrder)
        preferredSucc = succInfo;
    }
    assert(preferredSucc && "Failed to find successor for dead branch");

    LLVM_DEBUG(llvm::dbgs()
               << "making unconditional: " << bb << " -> "
               << preferredSucc->block << "\n");

    // Get the successor operands for the preferred successor.
    Operation *oldTerm = info.terminator;
    auto branchOp = cast<BranchOpInterface>(oldTerm);

    // Find which successor index corresponds to the preferred successor.
    unsigned preferredIdx = 0;
    for (unsigned i = 0; i < oldTerm->getNumSuccessors(); ++i) {
      if (oldTerm->getSuccessor(i) == preferredSucc->block) {
        preferredIdx = i;
        break;
      }
    }

    // Get the operands for the preferred successor.
    SuccessorOperands succOps = branchOp.getSuccessorOperands(preferredIdx);
    SmallVector<Value, 4> operands;
    for (unsigned i = 0; i < succOps.size(); ++i)
      if (Value v = succOps[i])
        operands.push_back(v);

    // Build the new unconditional branch. We create a dialect-appropriate
    // branch to avoid mixing dialects (e.g., inserting cf.br into LLVM
    // dialect IR). We look for a registered "<dialect>.br" operation; if
    // one exists, we use OperationState to construct it generically.
    // Otherwise, we fall back to cf::BranchOp.
    OpBuilder builder(oldTerm);
    Operation *newBranch = nullptr;

    Dialect *dialect = oldTerm->getDialect();
    if (isa<cf::ControlFlowDialect>(dialect)) {
      newBranch = cf::BranchOp::create(builder, oldTerm->getLoc(),
                                       preferredSucc->block, operands);
    } else {
      // Try to find a "<dialect>.br" op in the same dialect.
      std::string brOpName = (dialect->getNamespace() + ".br").str();
      auto registeredInfo =
          RegisteredOperationName::lookup(brOpName, oldTerm->getContext());
      if (registeredInfo) {
        OperationState state(oldTerm->getLoc(), *registeredInfo);
        state.addOperands(operands);
        state.addSuccessors(preferredSucc->block);
        newBranch = builder.create(state);
      } else {
        // Fallback: cf dialect is always available (dependent dialect).
        newBranch = cf::BranchOp::create(builder, oldTerm->getLoc(),
                                         preferredSucc->block, operands);
      }
    }

    // Update our tracking.
    instInfo[newBranch].live = true;
    instInfo[newBranch].block = &info;
    info.terminator = newBranch;
    info.terminatorLiveInfo = &instInfo[newBranch];
    info.unconditionalBranch = true;

    // Erase the old terminator.
    instInfo.erase(oldTerm);
    oldTerm->erase();

    ++numBranchesRemoved;
    changed = true;
  }

  return changed;
}

void AggressiveDeadCodeElimination::computeReversePostOrder() {
  // Compute post-order numbering of the reverse control flow graph.
  // This is incomplete in the presence of infinite loops, but we don't need
  // numbers for blocks which don't reach the end of the function since all
  // branches in those blocks are forced live during initialization.
  SmallPtrSet<Block *, 16> visited;
  unsigned postOrder = 0;
  for (Block &bb : region) {
    if (bb.getNumSuccessors() != 0)
      continue;
    // This is an exit block (no successors). Do inverse post-order from it.
    for (Block *block : llvm::inverse_post_order_ext(&bb, visited))
      blockInfo[block].postOrder = postOrder++;
  }
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

namespace {
struct ADCEPass : public impl::ADCEBase<ADCEPass> {
  using ADCEBase::ADCEBase;

  void runOnOperation() override {
    Operation *op = getOperation();
    bool changed = false;

    auto &postDomInfo = getAnalysis<PostDominanceInfo>();

    // Process each region in the operation.
    op->walk([&](Operation *nestedOp) {
      for (Region &region : nestedOp->getRegions()) {
        if (region.empty())
          continue;

        // For single-block SSACFG regions, perform trivial DCE (remove ops
        // with no side effects and no live uses). LLVM's ADCE processes
        // single-block functions too; skipping them would diverge.
        if (region.hasOneBlock() && mayHaveSSADominance(region)) {
          Block &block = region.front();
          for (Operation &op :
               llvm::make_early_inc_range(llvm::reverse(block))) {
            if (isOpTriviallyDead(&op)) {
              op.erase();
              ++numRemoved;
              changed = true;
            }
          }
          continue;
        }

        // Only process SSACFG regions (not graph regions).
        if (!mayHaveSSADominance(region))
          continue;

        AggressiveDeadCodeElimination adce(region, postDomInfo,
                                           removeControlFlow, removeLoops,
                                           numRemoved, numBranchesRemoved);
        if (adce.performDeadCodeElimination()) {
          changed = true;
          // Invalidate post-dominance info for modified regions.
          postDomInfo.invalidate(&region);
        }
      }
    });

    if (!changed)
      return markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createADCEPass() {
  return std::make_unique<ADCEPass>();
}
