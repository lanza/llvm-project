//===- TargetCostModel.cpp - Cost Model for Target-Aware Opts -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the TargetCostModel analysis, providing per-operation
// cost estimates that match LLVM's TargetTransformInfoImplBase defaults.
//
// The cost dispatch follows LLVM's getInstructionCost() pattern:
// - Identify the operation category (arith, cast, cmp, memory, vector, etc.)
// - Return the appropriate cost constant
//
// For LLVM dialect ops, costs are assigned based on the LLVM IR opcode they
// correspond to. For arith dialect ops, costs follow the same logic applied
// to the equivalent LLVM operations. Unknown ops get cost 1 (TCC_Basic).
//
// This implementation intentionally avoids linking against LLVM target
// libraries. It uses the same DEFAULT costs that LLVM's base TTI returns.
// A future extension could optionally use real TargetTransformInfo when a
// target triple is available, by constructing a TargetMachine and querying
// TTI's per-opcode cost methods (which don't require llvm::Instruction*).
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/TargetCostModel.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "llvm/ADT/StringSwitch.h"

using namespace mlir;

TargetCostModel::TargetCostModel(Operation *root) : root(root) {}

/// Map an operation to a cost based on its name.
///
/// This uses string-based dispatch on the operation name to avoid hard
/// dependencies on specific dialect headers. The costs match LLVM's
/// TargetTransformInfoImplBase::getInstructionCost() defaults.
unsigned TargetCostModel::getOperationCost(Operation *op,
                                           CostKind costKind) const {
  // Terminators are free (they don't generate real instructions on most
  // targets, and LLVM's getCFInstrCost returns 0 for branches).
  if (op->hasTrait<OpTrait::IsTerminator>())
    return CostConstants::Free;

  StringRef name = op->getName().getStringRef();

  // ===== LLVM Dialect Ops =====
  // Costs match LLVM's TargetTransformInfoImplBase defaults.

  // Integer division/remainder: TCC_Expensive (4)
  if (name == "llvm.udiv" || name == "llvm.sdiv" ||
      name == "llvm.urem" || name == "llvm.srem")
    return CostConstants::Expensive;

  // Simple integer arithmetic and bitwise: TCC_Basic (1)
  if (name == "llvm.add" || name == "llvm.sub" || name == "llvm.mul" ||
      name == "llvm.and" || name == "llvm.or" || name == "llvm.xor" ||
      name == "llvm.shl" || name == "llvm.lshr" || name == "llvm.ashr")
    return CostConstants::Basic;

  // Floating-point arithmetic: TCC_Basic (1)
  // (TTI base returns 1 for TCK_SizeAndLatency; 3 for TCK_Latency)
  if (name == "llvm.fadd" || name == "llvm.fsub" || name == "llvm.fmul" ||
      name == "llvm.fdiv" || name == "llvm.frem" || name == "llvm.fneg")
    return costKind == CostKind::Latency ? 3 : CostConstants::Basic;

  // Comparisons and select: TCC_Basic (1)
  if (name == "llvm.icmp" || name == "llvm.fcmp" || name == "llvm.select")
    return CostConstants::Basic;

  // Cast operations: TCC_Free (0) for bitcast/pointer casts, TCC_Basic (1)
  // for value-changing casts.
  if (name == "llvm.bitcast" || name == "llvm.addrspacecast")
    return CostConstants::Free;
  if (name == "llvm.trunc" || name == "llvm.zext" || name == "llvm.sext" ||
      name == "llvm.fptoui" || name == "llvm.fptosi" ||
      name == "llvm.uitofp" || name == "llvm.sitofp" ||
      name == "llvm.fpext" || name == "llvm.fptrunc" ||
      name == "llvm.ptrtoint" || name == "llvm.inttoptr")
    return CostConstants::Basic;

  // GEP: TCC_Free when all indices are constant, TCC_Basic otherwise.
  // We conservatively return Basic since we don't inspect operands.
  if (name == "llvm.getelementptr")
    return CostConstants::Basic;

  // Memory operations: TCC_Basic (1)
  if (name == "llvm.load" || name == "llvm.store")
    return CostConstants::Basic;

  // Vector operations: TCC_Basic (1)
  if (name == "llvm.extractelement" || name == "llvm.insertelement" ||
      name == "llvm.shufflevector")
    return CostConstants::Basic;

  // Aggregate operations: TCC_Free (0) for extractvalue (folds away),
  // TCC_Basic (1) for insertvalue when not throughput-only.
  if (name == "llvm.extractvalue")
    return CostConstants::Free;
  if (name == "llvm.insertvalue")
    return costKind == CostKind::RecipThroughput ? CostConstants::Free
                                                 : CostConstants::Basic;

  // Freeze: TCC_Free (identity operation)
  if (name == "llvm.freeze")
    return CostConstants::Free;

  // Alloca: TCC_Free (stack allocation is just pointer bump)
  if (name == "llvm.alloca")
    return CostConstants::Free;

  // Call: TCC_Basic (1) -- actual cost depends on callee
  if (name == "llvm.call")
    return CostConstants::Basic;

  // ===== Arith Dialect Ops =====
  // Map arith ops to equivalent LLVM costs.

  // Integer division/remainder: TCC_Expensive (4)
  if (name == "arith.divui" || name == "arith.divsi" ||
      name == "arith.remui" || name == "arith.remsi" ||
      name == "arith.ceildivui" || name == "arith.ceildivsi" ||
      name == "arith.floordivsi")
    return CostConstants::Expensive;

  // Simple integer arithmetic: TCC_Basic (1)
  if (name == "arith.addi" || name == "arith.subi" || name == "arith.muli" ||
      name == "arith.andi" || name == "arith.ori" || name == "arith.xori" ||
      name == "arith.shli" || name == "arith.shrui" || name == "arith.shrsi" ||
      name == "arith.maxsi" || name == "arith.maxui" ||
      name == "arith.minsi" || name == "arith.minui")
    return CostConstants::Basic;

  // Floating-point arithmetic: TCC_Basic (1)
  if (name == "arith.addf" || name == "arith.subf" || name == "arith.mulf" ||
      name == "arith.divf" || name == "arith.remf" || name == "arith.negf" ||
      name == "arith.maximumf" || name == "arith.minimumf" ||
      name == "arith.maxnumf" || name == "arith.minnumf")
    return costKind == CostKind::Latency ? 3 : CostConstants::Basic;

  // Comparisons: TCC_Basic (1)
  if (name == "arith.cmpi" || name == "arith.cmpf" || name == "arith.select")
    return CostConstants::Basic;

  // Casts: TCC_Basic (1) for value-changing, TCC_Free (0) for bitcasts
  if (name == "arith.extui" || name == "arith.extsi" ||
      name == "arith.extf" || name == "arith.trunci" ||
      name == "arith.truncf" || name == "arith.sitofp" ||
      name == "arith.uitofp" || name == "arith.fptosi" ||
      name == "arith.fptoui" || name == "arith.index_cast" ||
      name == "arith.index_castui")
    return CostConstants::Basic;
  if (name == "arith.bitcast")
    return CostConstants::Free;

  // Constants: TCC_Free (0)
  if (name == "arith.constant" || name == "llvm.mlir.constant")
    return CostConstants::Free;

  // ===== Default =====
  // Unknown operations get TCC_Basic (1).
  return CostConstants::Basic;
}
