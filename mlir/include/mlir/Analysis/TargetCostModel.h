//===- TargetCostModel.h - Cost Model for Target-Aware Opts -*- C++ -*------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This header declares a target cost model analysis that provides per-operation
// cost estimates for optimization passes. The cost model is designed to replace
// flat cost=1 assumptions in passes like SpeculativeExecution, JumpThreading,
// and the Inliner with target-aware cost estimates.
//
// The default implementation uses a static cost table matching LLVM's
// TargetTransformInfoImplBase defaults. This gives useful cost differentiation
// (e.g., division costs 4x more than addition) without requiring any LLVM
// target library dependencies.
//
// The design follows the DataLayoutAnalysis pattern: passes query the analysis
// via getAnalysis<TargetCostModel>(), and the analysis provides costs for
// operations based on their type and semantics.
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_ANALYSIS_TARGETCOSTMODEL_H
#define MLIR_ANALYSIS_TARGETCOSTMODEL_H

#include "mlir/Support/LLVM.h"

namespace mlir {

class Operation;

/// Cost kind for target cost queries, matching LLVM's TargetCostKind.
enum class CostKind {
  /// Reciprocal throughput (how many of these per cycle).
  RecipThroughput,
  /// Latency of the instruction.
  Latency,
  /// Code size cost.
  CodeSize,
  /// Weighted sum of size and latency (default for speculation).
  SizeAndLatency,
};

/// Well-known cost constants matching LLVM's TargetCostConstants.
struct CostConstants {
  static constexpr unsigned Free = 0;
  static constexpr unsigned Basic = 1;
  static constexpr unsigned Expensive = 4;
};

/// Provides per-operation cost estimates for optimization passes.
///
/// This analysis is constructed from a root operation (typically a module)
/// and provides cost queries for any operation within it. The default
/// implementation uses a static cost table matching LLVM's
/// TargetTransformInfoImplBase defaults:
///   - Simple arithmetic (add, sub, mul, and, or, xor, shifts): 1
///   - Integer division/remainder: 4
///   - Floating-point ops: 1
///   - Casts: 0 (free) or 1
///   - Comparisons and selects: 1
///   - Memory ops (load, store): 1
///   - Vector insert/extract: 1
///   - GEP: 0 (free) or 1
///   - Terminators: 0 (free)
///   - Unknown/unrecognized ops: 1
///
/// Passes use this via:
///   auto &costModel = getAnalysis<TargetCostModel>();
///   unsigned cost = costModel.getOperationCost(op);
class TargetCostModel {
public:
  /// Construct a cost model rooted at the given operation.
  explicit TargetCostModel(Operation *root);

  /// Get the cost of an operation.
  unsigned getOperationCost(
      Operation *op,
      CostKind costKind = CostKind::SizeAndLatency) const;

  /// Returns true if this operation is free (cost 0).
  bool isFree(Operation *op) const {
    return getOperationCost(op) == CostConstants::Free;
  }

  /// Returns true if this operation is expensive (cost >= 4).
  bool isExpensive(Operation *op) const {
    return getOperationCost(op) >= CostConstants::Expensive;
  }

private:
  // Reserved for future use (e.g., extracting target triple from the module).
  [[maybe_unused]] Operation *root;
};

} // namespace mlir

#endif // MLIR_ANALYSIS_TARGETCOSTMODEL_H
