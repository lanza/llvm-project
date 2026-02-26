//===- TargetCostModel.cpp - Cost Model for Target-Aware Opts -------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "mlir/Analysis/TargetCostModel.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"

using namespace mlir;

// Global factory for custom cost providers (raw function pointer, no destructor).
TargetCostModel::CostFnFactory TargetCostModel::costFnFactory = nullptr;

void TargetCostModel::setCostFnFactory(CostFnFactory factory) {
  costFnFactory = std::move(factory);
}

bool TargetCostModel::hasCustomCostProvider() {
  return static_cast<bool>(costFnFactory);
}

TargetCostModel::TargetCostModel(Operation *root) {
  if (costFnFactory)
    customCostFn = costFnFactory(root);
}

unsigned TargetCostModel::getOperationCost(Operation *op,
                                           CostKind costKind) const {
  // Use custom provider if available.
  if (customCostFn)
    return customCostFn(op, costKind);
  return getStaticCost(op, costKind);
}

/// Static cost table matching LLVM's TargetTransformInfoImplBase defaults.
unsigned TargetCostModel::getStaticCost(Operation *op, CostKind costKind) {
  // Terminators are free.
  if (op->hasTrait<OpTrait::IsTerminator>())
    return CostConstants::Free;

  // Constant-like ops are free (arith.constant, llvm.mlir.constant,
  // llvm.mlir.undef, llvm.mlir.poison, llvm.mlir.zero, etc.)
  if (op->hasTrait<OpTrait::ConstantLike>())
    return CostConstants::Free;

  StringRef name = op->getName().getStringRef();

  // ===== LLVM Dialect Ops =====

  // Integer division/remainder: TCC_Expensive (4)
  if (name == "llvm.udiv" || name == "llvm.sdiv" ||
      name == "llvm.urem" || name == "llvm.srem")
    return CostConstants::Expensive;

  // Simple integer arithmetic and bitwise: TCC_Basic (1)
  if (name == "llvm.add" || name == "llvm.sub" || name == "llvm.mul" ||
      name == "llvm.and" || name == "llvm.or" || name == "llvm.xor" ||
      name == "llvm.shl" || name == "llvm.lshr" || name == "llvm.ashr")
    return CostConstants::Basic;

  // Floating-point division/remainder: TCC_Expensive (4), same as integer div.
  // LLVM's TargetTransformInfoImplBase groups FDiv/FRem with SDiv/UDiv/URem/SRem.
  if (name == "llvm.fdiv" || name == "llvm.frem")
    return CostConstants::Expensive;

  // Floating-point arithmetic (non-division): TCC_Basic (1), 3 for Latency
  if (name == "llvm.fadd" || name == "llvm.fsub" || name == "llvm.fmul" ||
      name == "llvm.fneg")
    return costKind == CostKind::Latency ? 3 : CostConstants::Basic;

  // Comparisons and select: TCC_Basic (1)
  if (name == "llvm.icmp" || name == "llvm.fcmp" || name == "llvm.select")
    return CostConstants::Basic;

  // Cast operations: TCC_Free (0) for bitcast/pointer casts
  if (name == "llvm.bitcast" || name == "llvm.addrspacecast")
    return CostConstants::Free;
  if (name == "llvm.trunc" || name == "llvm.zext" || name == "llvm.sext" ||
      name == "llvm.fptoui" || name == "llvm.fptosi" ||
      name == "llvm.uitofp" || name == "llvm.sitofp" ||
      name == "llvm.fpext" || name == "llvm.fptrunc" ||
      name == "llvm.ptrtoint" || name == "llvm.inttoptr")
    return CostConstants::Basic;

  // GEP: conservatively TCC_Basic
  if (name == "llvm.getelementptr")
    return CostConstants::Basic;

  // Memory operations: TCC_Basic (1)
  if (name == "llvm.load" || name == "llvm.store")
    return CostConstants::Basic;

  // Vector operations: TCC_Basic (1)
  if (name == "llvm.extractelement" || name == "llvm.insertelement" ||
      name == "llvm.shufflevector")
    return CostConstants::Basic;

  // Aggregate: extractvalue is free, insertvalue depends on cost kind
  if (name == "llvm.extractvalue")
    return CostConstants::Free;
  if (name == "llvm.insertvalue")
    return costKind == CostKind::RecipThroughput ? CostConstants::Free
                                                 : CostConstants::Basic;

  // Freeze, alloca: TCC_Free
  if (name == "llvm.freeze" || name == "llvm.alloca")
    return CostConstants::Free;

  // Call: TCC_Basic
  if (name == "llvm.call")
    return CostConstants::Basic;

  // ===== Arith Dialect Ops =====

  if (name == "arith.divui" || name == "arith.divsi" ||
      name == "arith.remui" || name == "arith.remsi" ||
      name == "arith.ceildivui" || name == "arith.ceildivsi" ||
      name == "arith.floordivsi")
    return CostConstants::Expensive;

  if (name == "arith.addi" || name == "arith.subi" || name == "arith.muli" ||
      name == "arith.andi" || name == "arith.ori" || name == "arith.xori" ||
      name == "arith.shli" || name == "arith.shrui" || name == "arith.shrsi" ||
      name == "arith.maxsi" || name == "arith.maxui" ||
      name == "arith.minsi" || name == "arith.minui")
    return CostConstants::Basic;

  // Floating-point division/remainder: TCC_Expensive (4)
  if (name == "arith.divf" || name == "arith.remf")
    return CostConstants::Expensive;

  // Floating-point arithmetic (non-division): TCC_Basic (1), 3 for Latency
  if (name == "arith.addf" || name == "arith.subf" || name == "arith.mulf" ||
      name == "arith.negf" ||
      name == "arith.maximumf" || name == "arith.minimumf" ||
      name == "arith.maxnumf" || name == "arith.minnumf")
    return costKind == CostKind::Latency ? 3 : CostConstants::Basic;

  if (name == "arith.cmpi" || name == "arith.cmpf" || name == "arith.select")
    return CostConstants::Basic;

  if (name == "arith.extui" || name == "arith.extsi" ||
      name == "arith.extf" || name == "arith.trunci" ||
      name == "arith.truncf" || name == "arith.sitofp" ||
      name == "arith.uitofp" || name == "arith.fptosi" ||
      name == "arith.fptoui" || name == "arith.index_cast" ||
      name == "arith.index_castui")
    return CostConstants::Basic;
  if (name == "arith.bitcast")
    return CostConstants::Free;

  // Default: TCC_Basic
  return CostConstants::Basic;
}
