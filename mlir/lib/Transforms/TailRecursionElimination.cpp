//===- TailRecursionElimination.cpp - Convert tail recursion to loops ------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass identifies self-recursive function calls in tail position (or with
// an accumulator pattern) and replaces them with loops, eliminating call
// overhead and stack growth.
//
// The algorithm is based on LLVM's TailRecursionElimination pass.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/ControlFlow/IR/ControlFlowOps.h"
#include "mlir/IR/RegionKindInterface.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Interfaces/CallInterfaces.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_TAILRECURSIONELIMINATION
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "tail-recursion-elimination"

//===----------------------------------------------------------------------===//
// Helper functions
//===----------------------------------------------------------------------===//

/// Returns true if `call` is a direct self-recursive call to `funcOp`.
static bool isSelfRecursiveCall(CallOpInterface call, Operation *funcOp,
                                SymbolTableCollection &symbolTable) {
  auto callee = call.getCallableForCallee();
  if (!callee)
    return false;
  auto symbolRef = dyn_cast<SymbolRefAttr>(callee);
  if (!symbolRef)
    return false;
  Operation *resolved =
      symbolTable.lookupNearestSymbolFrom(call.getOperation(), symbolRef);
  return resolved == funcOp;
}

/// Returns true if `op` is a known associative and commutative operation.
static bool isAssociativeAndCommutative(Operation *op) {
  if (!op->hasTrait<OpTrait::IsCommutative>())
    return false;
  return isa<arith::AddIOp, arith::MulIOp, arith::AndIOp, arith::OrIOp,
             arith::XOrIOp>(op);
}

/// Create an identity constant for the given operation type.
/// Returns nullptr if the operation is not recognized.
static Value createIdentityConstant(Operation *op, OpBuilder &builder,
                                    Location loc) {
  Type type = op->getResult(0).getType();
  auto intType = dyn_cast<IntegerType>(type);
  if (!intType)
    return nullptr;

  if (isa<arith::AddIOp, arith::OrIOp, arith::XOrIOp>(op))
    return arith::ConstantOp::create(builder, loc,
                                     builder.getIntegerAttr(type, 0));
  if (isa<arith::MulIOp>(op))
    return arith::ConstantOp::create(builder, loc,
                                     builder.getIntegerAttr(type, 1));
  if (isa<arith::AndIOp>(op))
    return arith::ConstantOp::create(
        builder, loc,
        builder.getIntegerAttr(type, APInt::getAllOnes(intType.getWidth())));
  return nullptr;
}

//===----------------------------------------------------------------------===//
// Tail recursion elimination
//===----------------------------------------------------------------------===//

namespace {

/// Information about a tail-recursive call candidate.
struct TRECandidate {
  CallOpInterface call;
  Operation *returnOp;
  Operation *accumulatorOp = nullptr;
  unsigned accCallOperandIdx = 0; // Which operand of acc is the call result
  SmallVector<Operation *> opsToMove;
};

/// Scan a block backwards from the return to find a tail-recursive call.
static std::optional<TRECandidate>
findTailRecursiveCall(Block *block, Operation *funcOp,
                      SymbolTableCollection &symbolTable) {
  Operation *term = block->getTerminator();
  if (!term || !term->hasTrait<OpTrait::ReturnLike>())
    return std::nullopt;

  SmallVector<Operation *> opsToMove;
  Operation *current = term->getPrevNode();

  while (current) {
    auto call = dyn_cast<CallOpInterface>(current);
    if (call && isSelfRecursiveCall(call, funcOp, symbolTable)) {
      // Direct tail call: all return operands must come from call results.
      bool directTail = true;
      if (term->getNumOperands() > 0) {
        for (Value retVal : term->getOperands()) {
          if (retVal.getDefiningOp() != call.getOperation()) {
            directTail = false;
            break;
          }
        }
      }
      if (directTail) {
        // Verify opsToMove don't use any call result (would cause
        // use-before-def after moving them above the call).
        bool safeToMove = true;
        for (Operation *moveOp : opsToMove) {
          for (Value operand : moveOp->getOperands()) {
            if (operand.getDefiningOp() == call.getOperation()) {
              safeToMove = false;
              break;
            }
          }
          if (!safeToMove)
            break;
        }
        if (!safeToMove)
          return std::nullopt;

        TRECandidate cand;
        cand.call = call;
        cand.returnOp = term;
        cand.opsToMove = std::move(opsToMove);
        return cand;
      }
    }

    // Check if this is an accumulator operation.
    if (isAssociativeAndCommutative(current) &&
        current->getNumOperands() == 2 && current->getNumResults() == 1) {
      // The accumulator must have exactly one use (the return op).
      if (!current->getResult(0).hasOneUse())
        goto tryMove;

      for (unsigned i = 0; i < 2; ++i) {
        Operation *operandDef = current->getOperand(i).getDefiningOp();
        if (!operandDef)
          continue;
        auto innerCall = dyn_cast<CallOpInterface>(operandDef);
        if (!innerCall ||
            !isSelfRecursiveCall(innerCall, funcOp, symbolTable))
          continue;
        if (innerCall->getNumResults() != 1)
          continue;

        // Reject if both operands come from the same call (can't distinguish).
        unsigned otherIdx = 1 - i;
        if (current->getOperand(otherIdx).getDefiningOp() == operandDef)
          continue;

        // The accumulator's result must be the return value.
        bool isReturnValue = false;
        for (Value retVal : term->getOperands()) {
          if (retVal == current->getResult(0)) {
            isReturnValue = true;
            break;
          }
        }
        if (!isReturnValue)
          continue;

        // Verify no side-effecting ops between the call and the accumulator.
        bool safeBetween = true;
        for (Operation *between = innerCall->getNextNode();
             between && between != current; between = between->getNextNode()) {
          if (!isMemoryEffectFree(between)) {
            safeBetween = false;
            break;
          }
        }
        if (!safeBetween)
          continue;

        TRECandidate cand;
        cand.call = innerCall;
        cand.returnOp = term;
        cand.accumulatorOp = current;
        cand.accCallOperandIdx = i;
        cand.opsToMove = std::move(opsToMove);
        return cand;
      }
    }

  tryMove:

    // Try to move this op above the (yet-to-be-found) call.
    if (!isMemoryEffectFree(current))
      return std::nullopt;
    opsToMove.push_back(current);
    current = current->getPrevNode();
  }

  return std::nullopt;
}

/// State maintained across multiple call eliminations within one function.
struct TREState {
  Block *loopHeader = nullptr;
  Block *newEntry = nullptr;
  int accArgIdx = -1;
  /// Saved accumulator op name and attributes for cloning at return sites.
  std::optional<OperationName> accOpName;
  DictionaryAttr accOpAttrs;
  unsigned accCallOperandIdx = 0;
  Type accType;
};

/// Create the loop header structure on first tail-call elimination.
static void createLoopHeader(FunctionOpInterface func, TREState &state) {
  Region &body = func.getFunctionBody();
  Block *oldEntry = &body.front();

  // Create a new entry block.
  Block *newEntry = new Block();
  body.push_front(newEntry);

  unsigned numArgs = oldEntry->getNumArguments();

  // Add block arguments to the old entry for the loop variables.
  SmallVector<BlockArgument> loopArgs;
  for (unsigned i = 0; i < numArgs; ++i) {
    BlockArgument oldArg = oldEntry->getArgument(i);
    loopArgs.push_back(
        oldEntry->addArgument(oldArg.getType(), oldArg.getLoc()));
  }

  // Replace uses of original function arguments with loop args.
  for (unsigned i = 0; i < numArgs; ++i)
    oldEntry->getArgument(i).replaceAllUsesWith(loopArgs[i]);

  // Create matching arguments on newEntry (these become the function params).
  for (unsigned i = 0; i < numArgs; ++i)
    newEntry->addArgument(oldEntry->getArgument(i).getType(),
                          oldEntry->getArgument(i).getLoc());

  // Remove the original arguments from oldEntry (they've been replaced).
  for (int i = numArgs - 1; i >= 0; --i)
    oldEntry->eraseArgument(i);

  // Branch from newEntry to the loop header.
  OpBuilder builder(func->getContext());
  builder.setInsertionPointToEnd(newEntry);
  SmallVector<Value> branchArgs;
  for (BlockArgument arg : newEntry->getArguments())
    branchArgs.push_back(arg);
  cf::BranchOp::create(builder, func.getLoc(), oldEntry, branchArgs);

  state.loopHeader = oldEntry;
  state.newEntry = newEntry;
}

/// Eliminate a single tail-recursive call.
static void eliminateCall(TRECandidate &cand, TREState &state,
                          llvm::Statistic &numEliminated,
                          llvm::Statistic &numAccumulators) {
  CallOpInterface call = cand.call;
  Operation *returnOp = cand.returnOp;
  Block *loopHeader = state.loopHeader;

  // Move any ops that need to be above the call.
  for (Operation *op : llvm::reverse(cand.opsToMove))
    op->moveBefore(call.getOperation());

  // Build back-edge arguments (one per function parameter).
  SmallVector<Value> backEdgeArgs;
  for (Value operand : call.getArgOperands())
    backEdgeArgs.push_back(operand);

  if (cand.accumulatorOp) {
    Operation *accOp = cand.accumulatorOp;

    // The accumulator block arg was created upfront in
    // eliminateTailRecursion, so state.accArgIdx is always valid here.
    assert(state.accArgIdx >= 0 && "accumulator arg should exist");

    BlockArgument accArg = loopHeader->getArgument(state.accArgIdx);
    unsigned otherIdx = 1 - cand.accCallOperandIdx;
    Value otherOperand = accOp->getOperand(otherIdx);

    // Create new accumulator: op(otherOperand, accArg).
    OpBuilder builder(returnOp);
    OperationState opState(accOp->getLoc(), accOp->getName());
    opState.addOperands({accOp->getOperand(0), accOp->getOperand(1)});
    opState.addTypes(accOp->getResultTypes());
    opState.addAttributes(accOp->getAttrs());
    Operation *newAccOp = builder.create(opState);
    newAccOp->setOperand(cand.accCallOperandIdx, accArg);
    newAccOp->setOperand(otherIdx, otherOperand);

    backEdgeArgs.push_back(newAccOp->getResult(0));

    // The original accOp's result was used by returnOp. Disconnect it.
    accOp->getResult(0).replaceAllUsesWith(call->getResult(0));
    accOp->erase();
  } else if (state.accArgIdx >= 0) {
    // Pass accumulator through unchanged on non-accumulator paths.
    backEdgeArgs.push_back(loopHeader->getArgument(state.accArgIdx));
  }

  // Replace call + return with back-edge branch.
  OpBuilder builder(returnOp);
  cf::BranchOp::create(builder, returnOp->getLoc(), loopHeader, backEdgeArgs);

  returnOp->erase();
  call->erase();

  ++numEliminated;
}

/// Fix up remaining return sites for the accumulator pattern.
static void cleanupAndFinalize(FunctionOpInterface func, TREState &state) {
  if (state.accArgIdx < 0)
    return;

  BlockArgument accArg = state.loopHeader->getArgument(state.accArgIdx);

  // For each remaining return, combine the accumulator with the return value.
  SmallVector<Operation *> returns;
  func.getFunctionBody().walk([&](Operation *op) {
    if (op->hasTrait<OpTrait::ReturnLike>() && op->getNumOperands() > 0)
      returns.push_back(op);
  });

  for (Operation *ret : returns) {
    OpBuilder builder(ret);
    // Create a fresh accumulator op: op(accArg, retVal).
    OperationState opState(ret->getLoc(), *state.accOpName);
    // Set up operands in the right order.
    SmallVector<Value, 2> operands(2);
    operands[state.accCallOperandIdx] = accArg;
    operands[1 - state.accCallOperandIdx] = ret->getOperand(0);
    opState.addOperands(operands);
    opState.addTypes(state.accType);
    // Copy attributes from the saved prototype.
    for (auto attr : state.accOpAttrs)
      opState.addAttribute(attr.getName(), attr.getValue());
    Operation *accClone = builder.create(opState);
    ret->setOperand(0, accClone->getResult(0));
  }
}

/// Try to eliminate tail recursion in the given function.
static bool
eliminateTailRecursion(FunctionOpInterface func,
                       SymbolTableCollection &symbolTable,
                       llvm::Statistic &numEliminated,
                       llvm::Statistic &numAccumulators) {
  Region &body = func.getFunctionBody();
  if (body.empty())
    return false;

  // Pass 1: Collect all candidates.
  SmallVector<TRECandidate> candidates;
  for (Block &block : body) {
    auto cand =
        findTailRecursiveCall(&block, func.getOperation(), symbolTable);
    if (!cand)
      continue;
    candidates.push_back(std::move(*cand));
  }
  if (candidates.empty())
    return false;

  // Check if any candidate is an accumulator. If so, ALL candidates must
  // use the same accumulator op type, or we reject the accumulators and
  // only process direct tail calls.
  bool hasAccumulator = false;
  std::optional<OperationName> accOpName;
  for (auto &cand : candidates) {
    if (cand.accumulatorOp) {
      if (!accOpName) {
        accOpName = cand.accumulatorOp->getName();
        hasAccumulator = true;
      } else if (*accOpName != cand.accumulatorOp->getName()) {
        // Mixed accumulator types: reject all accumulators.
        hasAccumulator = false;
        break;
      }
    }
  }
  // If mixed types, clear accumulators from all candidates.
  if (!hasAccumulator) {
    for (auto &cand : candidates)
      cand.accumulatorOp = nullptr;
  }

  // Verify call operand counts match function args.
  unsigned numFuncArgs = body.front().getNumArguments();
  for (auto &cand : candidates) {
    if (cand.call.getArgOperands().size() != numFuncArgs)
      return false;
  }

  // Create the loop header.
  TREState state;
  createLoopHeader(func, state);

  // If we have accumulators, set up the accumulator block arg upfront
  // so all back-edges (direct and accumulator) have the same arg count.
  if (hasAccumulator) {
    Operation *firstAcc = nullptr;
    unsigned firstAccCallIdx = 0;
    for (auto &cand : candidates) {
      if (cand.accumulatorOp) {
        firstAcc = cand.accumulatorOp;
        firstAccCallIdx = cand.accCallOperandIdx;
        break;
      }
    }
    assert(firstAcc);

    OpBuilder identBuilder(state.newEntry->getTerminator());
    Value identity =
        createIdentityConstant(firstAcc, identBuilder, firstAcc->getLoc());
    assert(identity && "identity constant must exist");

    BlockArgument accArg = state.loopHeader->addArgument(
        firstAcc->getResult(0).getType(), firstAcc->getLoc());
    state.accArgIdx = accArg.getArgNumber();
    state.accOpName = firstAcc->getName();
    state.accOpAttrs = firstAcc->getAttrDictionary();
    state.accCallOperandIdx = firstAccCallIdx;
    state.accType = firstAcc->getResult(0).getType();

    // Update branch from newEntry to pass identity constant.
    auto branchOp = cast<cf::BranchOp>(state.newEntry->getTerminator());
    SmallVector<Value> newBranchArgs(branchOp.getDestOperands());
    newBranchArgs.push_back(identity);
    OpBuilder brBuilder(branchOp);
    cf::BranchOp::create(brBuilder, branchOp.getLoc(), branchOp.getDest(),
                         newBranchArgs);
    branchOp->erase();

    ++numAccumulators;
  }

  // Pass 2: Eliminate each candidate.
  bool changed = false;
  for (auto &cand : candidates) {
    eliminateCall(cand, state, numEliminated, numAccumulators);
    changed = true;
  }

  if (changed)
    cleanupAndFinalize(func, state);

  return changed;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct TailRecursionEliminationPass
    : public impl::TailRecursionEliminationBase<TailRecursionEliminationPass> {
  using TailRecursionEliminationBase::TailRecursionEliminationBase;

  void runOnOperation() override {
    SymbolTableCollection symbolTable;
    bool changed = false;

    getOperation()->walk([&](FunctionOpInterface func) {
      if (func.isExternal())
        return;
      Region &body = func.getFunctionBody();
      if (body.empty())
        return;
      if (!mayHaveSSADominance(body))
        return;

      changed |= eliminateTailRecursion(func, symbolTable, numEliminated,
                                        numAccumulators);
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createTailRecursionEliminationPass() {
  return std::make_unique<TailRecursionEliminationPass>();
}
