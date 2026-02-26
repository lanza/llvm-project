//===- DemandedBits.cpp - Demanded bits analysis --------------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a demanded bits analysis using the sparse backward
// data-flow analysis framework. For each integer-typed SSA value, the analysis
// tracks which bits are actually demanded (needed) by downstream consumers.
//
// The analysis is based on LLVM's DemandedBits analysis.
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/DemandedBits.h"
#include "mlir/Analysis/DataFlow/DeadCodeAnalysis.h"
#include "mlir/Analysis/DataFlow/Utils.h"
#include "mlir/Analysis/DataFlowFramework.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "demanded-bits"

using namespace mlir;
using namespace mlir::dataflow;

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

/// Get all-ones APInt of appropriate width for a value, or empty APInt.
static APInt getAllOnesBits(Value val) {
  unsigned width = getIntegerBitWidth(val);
  if (width == 0)
    return APInt();
  return APInt::getAllOnes(width);
}

/// Get the demanded bits from a result lattice, defaulting to all-ones.
static APInt getResultDemanded(const DemandedBitsLattice *lattice, Value val) {
  if (lattice && lattice->isInitialized())
    return lattice->getDemandedBits();
  return getAllOnesBits(val);
}

//===----------------------------------------------------------------------===//
// DemandedBitsLattice
//===----------------------------------------------------------------------===//

void DemandedBitsLattice::print(raw_ostream &os) const {
  if (!isInitialized())
    os << "uninitialized";
  else {
    SmallString<32> str;
    demandedBits.toString(str, 16, /*Signed=*/false);
    os << "0x" << str;
  }
}

ChangeResult
DemandedBitsLattice::meet(const AbstractSparseLattice &other) {
  const auto &otherDB = static_cast<const DemandedBitsLattice &>(other);
  if (!otherDB.isInitialized())
    return ChangeResult::NoChange;

  unsigned myWidth = getIntegerBitWidth(getAnchor());
  if (myWidth == 0)
    return ChangeResult::NoChange;

  // If we are uninitialized or have wrong width, reset to zero with correct
  // width before merging.
  if (!isInitialized() || demandedBits.getBitWidth() != myWidth)
    demandedBits = APInt::getZero(myWidth);

  // Skip if incoming bits have wrong width for this value.
  if (otherDB.demandedBits.getBitWidth() != myWidth)
    return ChangeResult::NoChange;

  APInt newBits = demandedBits | otherDB.demandedBits;
  if (newBits == demandedBits)
    return ChangeResult::NoChange;
  demandedBits = std::move(newBits);
  return ChangeResult::Change;
}

ChangeResult DemandedBitsLattice::setDemandedBits(const APInt &bits) {
  if (isInitialized()) {
    if (demandedBits.getBitWidth() == bits.getBitWidth()) {
      if (bits == demandedBits)
        return ChangeResult::NoChange;
    }
    // Width changed (e.g., correcting a wrong initialization) or bits changed.
  }
  demandedBits = bits;
  return ChangeResult::Change;
}

//===----------------------------------------------------------------------===//
// DemandedBitsAnalysis
//===----------------------------------------------------------------------===//

LogicalResult DemandedBitsAnalysis::visitOperation(
    Operation *op, ArrayRef<DemandedBitsLattice *> operands,
    ArrayRef<const DemandedBitsLattice *> results) {

  // Register dependencies on result lattices so we get re-visited when
  // a result's demanded bits change.
  for (const DemandedBitsLattice *r : results)
    addDependency(const_cast<DemandedBitsLattice *>(r),
                  getProgramPointAfter(op));

  // Helper lambdas that call the protected meet/propagateIfChanged methods.
  auto setAllDemanded = [&](DemandedBitsLattice *lattice, Value val) {
    APInt allOnes = getAllOnesBits(val);
    if (allOnes.getBitWidth() > 0) {
      DemandedBitsLattice tmp(val);
      (void)tmp.setDemandedBits(allOnes);
      meet(lattice, tmp);
    }
  };
  auto meetBits = [&](DemandedBitsLattice *lattice, Value val,
                      const APInt &bits) {
    DemandedBitsLattice tmp(val);
    (void)tmp.setDemandedBits(bits);
    meet(lattice, tmp);
  };

  // Side-effecting or non-trivially-dead ops: all operands needed.
  if (!wouldOpBeTriviallyDead(op)) {
    for (auto [operand, val] : llvm::zip(operands, op->getOperands()))
      setAllDemanded(operand, val);
    return success();
  }

  // Check if any result has demanded bits.
  bool anyResultDemanded = false;
  for (auto [r, resVal] : llvm::zip(results, op->getResults())) {
    if (!r)
      continue;
    unsigned width = getIntegerBitWidth(resVal);
    if (width == 0) {
      anyResultDemanded = true;
      break;
    }
    if (!getResultDemanded(r, resVal).isZero()) {
      anyResultDemanded = true;
      break;
    }
  }
  if (!anyResultDemanded)
    return success();

  // For ops with no integer results, demand all operand bits.
  if (op->getNumResults() == 0) {
    for (auto [operand, val] : llvm::zip(operands, op->getOperands()))
      setAllDemanded(operand, val);
    return success();
  }

  Value primaryResult = op->getResult(0);
  unsigned resultWidth = getIntegerBitWidth(primaryResult);
  if (resultWidth == 0) {
    for (auto [operand, val] : llvm::zip(operands, op->getOperands()))
      setAllDemanded(operand, val);
    return success();
  }

  APInt AOut = getResultDemanded(results[0], primaryResult);

  // --- Bitwise operations: bit-for-bit passthrough ---
  if (isa<arith::AndIOp, arith::OrIOp, arith::XOrIOp>(op)) {
    meetBits(operands[0], op->getOperand(0), AOut);
    meetBits(operands[1], op->getOperand(1), AOut);
    return success();
  }

  // --- Add/Sub: if AOut is a mask, only those bits matter ---
  if (isa<arith::AddIOp, arith::SubIOp>(op)) {
    if (AOut.isMask()) {
      meetBits(operands[0], op->getOperand(0), AOut);
      meetBits(operands[1], op->getOperand(1), AOut);
    } else {
      setAllDemanded(operands[0], op->getOperand(0));
      setAllDemanded(operands[1], op->getOperand(1));
    }
    return success();
  }

  // --- Mul: carries only ripple left ---
  if (isa<arith::MulIOp>(op)) {
    APInt AB = APInt::getLowBitsSet(resultWidth, AOut.getActiveBits());
    meetBits(operands[0], op->getOperand(0), AB);
    meetBits(operands[1], op->getOperand(1), AB);
    return success();
  }

  // --- Shift left with constant amount ---
  if (isa<arith::ShLIOp>(op)) {
    APInt shiftAmt;
    if (matchPattern(op->getOperand(1), m_ConstantInt(&shiftAmt))) {
      unsigned shAmt = shiftAmt.getZExtValue();
      if (shAmt < resultWidth)
        meetBits(operands[0], op->getOperand(0), AOut.lshr(shAmt));
      setAllDemanded(operands[1], op->getOperand(1));
    } else {
      setAllDemanded(operands[0], op->getOperand(0));
      setAllDemanded(operands[1], op->getOperand(1));
    }
    return success();
  }

  // --- Unsigned right shift with constant amount ---
  if (isa<arith::ShRUIOp>(op)) {
    APInt shiftAmt;
    if (matchPattern(op->getOperand(1), m_ConstantInt(&shiftAmt))) {
      unsigned shAmt = shiftAmt.getZExtValue();
      if (shAmt < resultWidth)
        meetBits(operands[0], op->getOperand(0), AOut.shl(shAmt));
      setAllDemanded(operands[1], op->getOperand(1));
    } else {
      setAllDemanded(operands[0], op->getOperand(0));
      setAllDemanded(operands[1], op->getOperand(1));
    }
    return success();
  }

  // --- Signed right shift with constant amount ---
  if (isa<arith::ShRSIOp>(op)) {
    APInt shiftAmt;
    if (matchPattern(op->getOperand(1), m_ConstantInt(&shiftAmt))) {
      unsigned shAmt = shiftAmt.getZExtValue();
      if (shAmt < resultWidth) {
        APInt AB = AOut.shl(shAmt);
        if (shAmt > 0 &&
            AOut.intersects(APInt::getHighBitsSet(resultWidth, shAmt)))
          AB.setSignBit();
        meetBits(operands[0], op->getOperand(0), AB);
      }
      setAllDemanded(operands[1], op->getOperand(1));
    } else {
      setAllDemanded(operands[0], op->getOperand(0));
      setAllDemanded(operands[1], op->getOperand(1));
    }
    return success();
  }

  // --- Truncation: demanded bits zero-extended to source width ---
  if (isa<arith::TruncIOp>(op)) {
    unsigned srcWidth = getIntegerBitWidth(op->getOperand(0));
    if (srcWidth > 0)
      meetBits(operands[0], op->getOperand(0), AOut.zext(srcWidth));
    return success();
  }

  // --- Zero extension: demanded bits truncated to source width ---
  if (isa<arith::ExtUIOp>(op)) {
    unsigned srcWidth = getIntegerBitWidth(op->getOperand(0));
    if (srcWidth > 0)
      meetBits(operands[0], op->getOperand(0), AOut.trunc(srcWidth));
    return success();
  }

  // --- Sign extension: truncated, plus sign bit if ext bits demanded ---
  if (isa<arith::ExtSIOp>(op)) {
    unsigned srcWidth = getIntegerBitWidth(op->getOperand(0));
    if (srcWidth > 0) {
      APInt AB = AOut.trunc(srcWidth);
      if (AOut.intersects(
              APInt::getHighBitsSet(resultWidth, resultWidth - srcWidth)))
        AB.setSignBit();
      meetBits(operands[0], op->getOperand(0), AB);
    }
    return success();
  }

  // --- Select: pass demanded bits through to both data operands ---
  if (isa<arith::SelectOp>(op)) {
    setAllDemanded(operands[0], op->getOperand(0));
    meetBits(operands[1], op->getOperand(1), AOut);
    meetBits(operands[2], op->getOperand(2), AOut);
    return success();
  }

  // --- Min/Max: low dead bits propagate ---
  if (isa<arith::MaxSIOp, arith::MinSIOp, arith::MaxUIOp, arith::MinUIOp>(
          op)) {
    APInt AB = APInt::getBitsSetFrom(resultWidth, AOut.countr_zero());
    meetBits(operands[0], op->getOperand(0), AB);
    meetBits(operands[1], op->getOperand(1), AB);
    return success();
  }

  // --- Default: all bits demanded for all integer operands ---
  for (auto [operand, val] : llvm::zip(operands, op->getOperands()))
    setAllDemanded(operand, val);

  return success();
}

void DemandedBitsAnalysis::visitBranchOperand(OpOperand &operand) {
  DemandedBitsLattice *lattice = getLatticeElement(operand.get());
  APInt allOnes = getAllOnesBits(operand.get());
  if (allOnes.getBitWidth() > 0) {
    DemandedBitsLattice tmp(operand.get());
    (void)tmp.setDemandedBits(allOnes);
    meet(lattice, tmp);
  }
}

void DemandedBitsAnalysis::visitCallOperand(OpOperand &operand) {
  DemandedBitsLattice *lattice = getLatticeElement(operand.get());
  APInt allOnes = getAllOnesBits(operand.get());
  if (allOnes.getBitWidth() > 0) {
    DemandedBitsLattice tmp(operand.get());
    (void)tmp.setDemandedBits(allOnes);
    meet(lattice, tmp);
  }
}

void DemandedBitsAnalysis::setToExitState(DemandedBitsLattice *lattice) {
  Value val = lattice->getAnchor();
  APInt allOnes = getAllOnesBits(val);
  if (allOnes.getBitWidth() > 0)
    propagateIfChanged(lattice, lattice->setDemandedBits(allOnes));
}

void DemandedBitsAnalysis::visitNonControlFlowArguments(
    RegionSuccessor &successor, ArrayRef<BlockArgument> arguments) {
  Operation *parentOp = successor.getSuccessor()->getParentOp();

  for (Value result : parentOp->getResults()) {
    const DemandedBitsLattice *resultLattice = getLatticeElement(result);
    if (!resultLattice)
      continue;
    APInt demanded = getResultDemanded(resultLattice, result);
    if (!demanded.isZero()) {
      for (BlockArgument arg : arguments) {
        DemandedBitsLattice *argLattice = getLatticeElement(arg);
        APInt allOnes = getAllOnesBits(arg);
        if (allOnes.getBitWidth() > 0) {
          DemandedBitsLattice tmp(arg);
          (void)tmp.setDemandedBits(allOnes);
          meet(argLattice, tmp);
        }
      }
      return;
    }
  }

  SmallVector<DemandedBitsLattice *, 4> argLattices;
  for (BlockArgument arg : arguments)
    argLattices.push_back(getLatticeElement(arg));
  SmallVector<const DemandedBitsLattice *, 4> resultLattices;
  for (Value result : parentOp->getResults())
    resultLattices.push_back(getLatticeElement(result));
  (void)visitOperation(parentOp, argLattices, resultLattices);
}

//===----------------------------------------------------------------------===//
// RunDemandedBitsAnalysis
//===----------------------------------------------------------------------===//

RunDemandedBitsAnalysis::RunDemandedBitsAnalysis(Operation *op) {
  SymbolTableCollection symbolTable;
  solver.load<DeadCodeAnalysis>();
  solver.load<DemandedBitsAnalysis>(symbolTable);
  (void)solver.initializeAndRun(op);

  // Ensure all values have lattice states (unreachable code may not be
  // visited by the framework).
  op->walk([&](Operation *nestedOp) {
    for (Value result : nestedOp->getResults()) {
      if (!getDemandedBits(result))
        solver.getOrCreateState<DemandedBitsLattice>(result);
    }
    for (Region &region : nestedOp->getRegions())
      for (Block &block : region)
        for (BlockArgument arg : block.getArguments())
          if (!getDemandedBits(arg))
            solver.getOrCreateState<DemandedBitsLattice>(arg);
  });
}

const DemandedBitsLattice *
RunDemandedBitsAnalysis::getDemandedBits(Value val) const {
  return solver.lookupState<DemandedBitsLattice>(val);
}
