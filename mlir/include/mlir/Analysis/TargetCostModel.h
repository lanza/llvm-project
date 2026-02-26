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
// TargetTransformInfoImplBase defaults. An external cost provider can be
// registered via setCostFnFactory() to supply real target-specific costs
// (e.g., backed by LLVM's TargetTransformInfo).
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_ANALYSIS_TARGETCOSTMODEL_H
#define MLIR_ANALYSIS_TARGETCOSTMODEL_H

#include "mlir/Pass/AnalysisManager.h"
#include "mlir/Support/LLVM.h"
#include <functional>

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
/// and provides cost queries for any operation within it.
///
/// Two-tier cost model:
/// 1. If a custom cost provider has been registered (via setCostFnFactory),
///    it is used. This enables real target-specific costs (e.g., from LLVM's
///    TargetTransformInfo).
/// 2. Otherwise, falls back to a static cost table matching LLVM's
///    TargetTransformInfoImplBase defaults.
///
/// Passes use this via:
///   auto &costModel = getAnalysis<TargetCostModel>();
///   unsigned cost = costModel.getOperationCost(op);
class TargetCostModel {
public:
  /// A cost function that returns the cost of an operation.
  using CostFn = std::function<unsigned(Operation *, CostKind)>;

  /// A factory that creates a cost function for a given root operation.
  /// Returns an empty CostFn if no custom costs are available for this root.
  using CostFnFactory = CostFn (*)(Operation *);

  /// Register a custom cost provider factory. When set, newly constructed
  /// TargetCostModel instances will use this factory to create their cost
  /// function. Must be called before any TargetCostModel is constructed
  /// (typically at tool initialization time).
  static void setCostFnFactory(CostFnFactory factory);

  /// Returns true if a custom cost provider factory has been registered.
  static bool hasCustomCostProvider();

  /// Construct a cost model rooted at the given operation.
  explicit TargetCostModel(Operation *root);

  /// The cost model depends only on target attributes, not on the IR, so it
  /// is never invalidated by IR transformations.
  bool isInvalidated(const AnalysisManager::PreservedAnalyses &) { return false; }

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

  /// Static cost table fallback (matches LLVM's TTI base defaults).
  /// External cost providers can delegate to this for non-LLVM-dialect ops.
  static unsigned getStaticCost(Operation *op, CostKind costKind);

private:

  /// Custom cost function created by the factory, if available.
  CostFn customCostFn;

  /// Global factory for creating custom cost functions.
  static CostFnFactory costFnFactory;
};

} // namespace mlir

#endif // MLIR_ANALYSIS_TARGETCOSTMODEL_H
