//===- DemandedBits.h - Demanded bits analysis -------------------*- C++ -*-===//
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

#ifndef MLIR_ANALYSIS_DEMANDEDBITS_H
#define MLIR_ANALYSIS_DEMANDEDBITS_H

#include "mlir/Analysis/DataFlow/SparseAnalysis.h"
#include "llvm/ADT/APInt.h"

namespace mlir::dataflow {

//===----------------------------------------------------------------------===//
// DemandedBitsLattice
//===----------------------------------------------------------------------===//

/// This lattice represents, for a given integer-typed value, which bits are
/// demanded (needed) by downstream consumers.
///
/// The lattice starts at "no bits demanded" (bottom, all-zeros APInt) and
/// monotonically grows toward "all bits demanded" (top, all-ones APInt) via
/// bitwise OR in the meet operation.
///
/// For non-integer-typed values, the lattice has a 0-width APInt and is
/// treated conservatively as fully demanded.
struct DemandedBitsLattice : public AbstractSparseLattice {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DemandedBitsLattice)
  using AbstractSparseLattice::AbstractSparseLattice;

  void print(raw_ostream &os) const override;

  ChangeResult meet(const AbstractSparseLattice &other) override;

  /// Set the demanded bits. Returns whether the state changed.
  ChangeResult setDemandedBits(const APInt &bits);

  /// Get the current demanded bits.
  const APInt &getDemandedBits() const { return demandedBits; }

  /// Whether this value has been initialized with a specific bit width.
  bool isInitialized() const { return demandedBits.getBitWidth() > 0; }

private:
  /// The demanded bits. Default-constructed APInt has 0 bit width
  /// (uninitialized). Once initialized, bits only grow via OR.
  APInt demandedBits;
};

//===----------------------------------------------------------------------===//
// DemandedBitsAnalysis
//===----------------------------------------------------------------------===//

/// A backward dataflow analysis that determines which bits of each integer
/// value are demanded by downstream consumers.
class DemandedBitsAnalysis
    : public SparseBackwardDataFlowAnalysis<DemandedBitsLattice> {
public:
  using SparseBackwardDataFlowAnalysis::SparseBackwardDataFlowAnalysis;

  LogicalResult visitOperation(Operation *op,
                               ArrayRef<DemandedBitsLattice *> operands,
                               ArrayRef<const DemandedBitsLattice *> results)
      override;

  void visitBranchOperand(OpOperand &operand) override;

  void visitCallOperand(OpOperand &operand) override;

  void setToExitState(DemandedBitsLattice *lattice) override;

  void visitNonControlFlowArguments(RegionSuccessor &successor,
                                    ArrayRef<BlockArgument> arguments) override;
};

//===----------------------------------------------------------------------===//
// RunDemandedBitsAnalysis
//===----------------------------------------------------------------------===//

/// Runs demanded bits analysis on the IR defined by `op`.
struct RunDemandedBitsAnalysis {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(RunDemandedBitsAnalysis)

  RunDemandedBitsAnalysis(Operation *op);

  const DemandedBitsLattice *getDemandedBits(Value val) const;

private:
  DataFlowSolver solver;
};

} // end namespace mlir::dataflow

#endif // MLIR_ANALYSIS_DEMANDEDBITS_H
