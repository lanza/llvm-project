//===- LLVMTargetCostModel.cpp - TTI-backed cost model for MLIR -----------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements a TargetCostModel provider backed by LLVM's
// TargetTransformInfo. It creates a TargetMachine from the module's
// llvm.target attribute and queries TTI's per-opcode cost methods.
//
// Key design: TTI cost methods mostly work with opcode + llvm::Type*, NOT
// llvm::Instruction*. This means we can query TTI costs for MLIR ops by
// mapping the op to an LLVM opcode and translating the MLIR type to
// llvm::Type*, without constructing temporary LLVM instructions.
//
//===----------------------------------------------------------------------===//

#include "mlir/Target/LLVMIR/Transforms/LLVMTargetCostModel.h"
#include "mlir/Analysis/TargetCostModel.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Target/LLVMIR/Transforms/TargetUtils.h"
#include "mlir/Target/LLVMIR/TypeToLLVM.h"
#include "llvm/Analysis/TargetTransformInfo.h"
#include "llvm/IR/Function.h"
#include "llvm/IR/Module.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "llvm-target-cost-model"

using namespace mlir;

/// Map an LLVM dialect op name to an llvm::Instruction opcode.
/// Returns 0 if the op is not recognized.
static unsigned getOpcodeForOp(StringRef name) {
  // Integer arithmetic
  if (name == "llvm.add") return llvm::Instruction::Add;
  if (name == "llvm.sub") return llvm::Instruction::Sub;
  if (name == "llvm.mul") return llvm::Instruction::Mul;
  if (name == "llvm.udiv") return llvm::Instruction::UDiv;
  if (name == "llvm.sdiv") return llvm::Instruction::SDiv;
  if (name == "llvm.urem") return llvm::Instruction::URem;
  if (name == "llvm.srem") return llvm::Instruction::SRem;
  // Bitwise
  if (name == "llvm.and") return llvm::Instruction::And;
  if (name == "llvm.or") return llvm::Instruction::Or;
  if (name == "llvm.xor") return llvm::Instruction::Xor;
  if (name == "llvm.shl") return llvm::Instruction::Shl;
  if (name == "llvm.lshr") return llvm::Instruction::LShr;
  if (name == "llvm.ashr") return llvm::Instruction::AShr;
  // Floating point
  if (name == "llvm.fadd") return llvm::Instruction::FAdd;
  if (name == "llvm.fsub") return llvm::Instruction::FSub;
  if (name == "llvm.fmul") return llvm::Instruction::FMul;
  if (name == "llvm.fdiv") return llvm::Instruction::FDiv;
  if (name == "llvm.frem") return llvm::Instruction::FRem;
  if (name == "llvm.fneg") return llvm::Instruction::FNeg;
  // Comparisons
  if (name == "llvm.icmp") return llvm::Instruction::ICmp;
  if (name == "llvm.fcmp") return llvm::Instruction::FCmp;
  // Casts
  if (name == "llvm.trunc") return llvm::Instruction::Trunc;
  if (name == "llvm.zext") return llvm::Instruction::ZExt;
  if (name == "llvm.sext") return llvm::Instruction::SExt;
  if (name == "llvm.fptoui") return llvm::Instruction::FPToUI;
  if (name == "llvm.fptosi") return llvm::Instruction::FPToSI;
  if (name == "llvm.uitofp") return llvm::Instruction::UIToFP;
  if (name == "llvm.sitofp") return llvm::Instruction::SIToFP;
  if (name == "llvm.fpext") return llvm::Instruction::FPExt;
  if (name == "llvm.fptrunc") return llvm::Instruction::FPTrunc;
  if (name == "llvm.bitcast") return llvm::Instruction::BitCast;
  if (name == "llvm.ptrtoint") return llvm::Instruction::PtrToInt;
  if (name == "llvm.inttoptr") return llvm::Instruction::IntToPtr;
  if (name == "llvm.addrspacecast") return llvm::Instruction::AddrSpaceCast;
  // Memory
  if (name == "llvm.load") return llvm::Instruction::Load;
  if (name == "llvm.store") return llvm::Instruction::Store;
  if (name == "llvm.getelementptr") return llvm::Instruction::GetElementPtr;
  if (name == "llvm.alloca") return llvm::Instruction::Alloca;
  // Vector
  if (name == "llvm.extractelement") return llvm::Instruction::ExtractElement;
  if (name == "llvm.insertelement") return llvm::Instruction::InsertElement;
  if (name == "llvm.shufflevector") return llvm::Instruction::ShuffleVector;
  // Aggregate
  if (name == "llvm.extractvalue") return llvm::Instruction::ExtractValue;
  if (name == "llvm.insertvalue") return llvm::Instruction::InsertValue;
  // Misc
  if (name == "llvm.select") return llvm::Instruction::Select;
  if (name == "llvm.freeze") return llvm::Instruction::Freeze;
  if (name == "llvm.call") return llvm::Instruction::Call;
  return 0;
}

/// Convert MLIR CostKind to LLVM's TargetTransformInfo::TargetCostKind.
static llvm::TargetTransformInfo::TargetCostKind
convertCostKind(CostKind kind) {
  switch (kind) {
  case CostKind::RecipThroughput:
    return llvm::TargetTransformInfo::TCK_RecipThroughput;
  case CostKind::Latency:
    return llvm::TargetTransformInfo::TCK_Latency;
  case CostKind::CodeSize:
    return llvm::TargetTransformInfo::TCK_CodeSize;
  case CostKind::SizeAndLatency:
    return llvm::TargetTransformInfo::TCK_SizeAndLatency;
  }
  llvm_unreachable("unhandled CostKind");
}

/// Query TTI for the cost of an LLVM dialect operation.
static unsigned queryTTICost(Operation *op, CostKind costKind,
                             llvm::TargetTransformInfo &tti,
                             LLVM::TypeToLLVMIRTranslator &typeTranslator) {
  // Constant-like ops are always free.
  if (op->hasTrait<OpTrait::ConstantLike>())
    return CostConstants::Free;

  StringRef name = op->getName().getStringRef();
  unsigned opcode = getOpcodeForOp(name);
  if (!opcode)
    return CostConstants::Basic; // Unknown op

  auto llvmCostKind = convertCostKind(costKind);

  // Get the result type (or first operand type for stores).
  mlir::Type mlirTy;
  if (op->getNumResults() > 0)
    mlirTy = op->getResult(0).getType();
  else if (op->getNumOperands() > 0)
    mlirTy = op->getOperand(0).getType();
  else
    return CostConstants::Basic;

  llvm::Type *llvmTy = typeTranslator.translateType(mlirTy);
  if (!llvmTy)
    return CostConstants::Basic;

  // Dispatch to the appropriate TTI cost method based on opcode category.
  switch (opcode) {
  // Arithmetic (integer and FP)
  case llvm::Instruction::Add:
  case llvm::Instruction::Sub:
  case llvm::Instruction::Mul:
  case llvm::Instruction::UDiv:
  case llvm::Instruction::SDiv:
  case llvm::Instruction::URem:
  case llvm::Instruction::SRem:
  case llvm::Instruction::Shl:
  case llvm::Instruction::LShr:
  case llvm::Instruction::AShr:
  case llvm::Instruction::And:
  case llvm::Instruction::Or:
  case llvm::Instruction::Xor:
  case llvm::Instruction::FAdd:
  case llvm::Instruction::FSub:
  case llvm::Instruction::FMul:
  case llvm::Instruction::FDiv:
  case llvm::Instruction::FRem:
  case llvm::Instruction::FNeg: {
    auto cost = tti.getArithmeticInstrCost(opcode, llvmTy, llvmCostKind);
    return cost.isValid() ? cost.getValue() : CostConstants::Basic;
  }

  // Casts
  case llvm::Instruction::Trunc:
  case llvm::Instruction::ZExt:
  case llvm::Instruction::SExt:
  case llvm::Instruction::FPToUI:
  case llvm::Instruction::FPToSI:
  case llvm::Instruction::UIToFP:
  case llvm::Instruction::SIToFP:
  case llvm::Instruction::FPExt:
  case llvm::Instruction::FPTrunc:
  case llvm::Instruction::BitCast:
  case llvm::Instruction::PtrToInt:
  case llvm::Instruction::IntToPtr:
  case llvm::Instruction::AddrSpaceCast: {
    // Get source type from first operand
    llvm::Type *srcTy = llvmTy; // default
    if (op->getNumOperands() > 0) {
      llvm::Type *translated =
          typeTranslator.translateType(op->getOperand(0).getType());
      if (translated)
        srcTy = translated;
    }
    auto cost = tti.getCastInstrCost(
        opcode, llvmTy, srcTy,
        llvm::TargetTransformInfo::CastContextHint::None, llvmCostKind);
    return cost.isValid() ? cost.getValue() : CostConstants::Basic;
  }

  // Comparisons and select
  // Comparisons: ValTy is the operand type (e.g., i32), not the result (i1).
  case llvm::Instruction::ICmp:
  case llvm::Instruction::FCmp: {
    llvm::Type *valTy = llvmTy; // default to result type (i1)
    if (op->getNumOperands() > 0) {
      llvm::Type *opTy =
          typeTranslator.translateType(op->getOperand(0).getType());
      if (opTy)
        valTy = opTy;
    }
    auto cost = tti.getCmpSelInstrCost(
        opcode, valTy, llvmTy, llvm::CmpInst::BAD_ICMP_PREDICATE,
        llvmCostKind);
    return cost.isValid() ? cost.getValue() : CostConstants::Basic;
  }
  case llvm::Instruction::Select: {
    auto cost = tti.getCmpSelInstrCost(
        opcode, llvmTy, llvm::Type::getInt1Ty(llvmTy->getContext()),
        llvm::CmpInst::BAD_ICMP_PREDICATE, llvmCostKind);
    return cost.isValid() ? cost.getValue() : CostConstants::Basic;
  }

  // Vector element ops
  case llvm::Instruction::ExtractElement:
  case llvm::Instruction::InsertElement: {
    auto cost = tti.getVectorInstrCost(opcode, llvmTy, llvmCostKind);
    return cost.isValid() ? cost.getValue() : CostConstants::Basic;
  }

  // Shuffle
  case llvm::Instruction::ShuffleVector:
    return CostConstants::Basic; // Need mask for accurate cost

  // Aggregate
  case llvm::Instruction::ExtractValue:
  case llvm::Instruction::InsertValue: {
    auto cost = tti.getInsertExtractValueCost(opcode, llvmCostKind);
    return cost.isValid() ? cost.getValue() : CostConstants::Basic;
  }

  // Memory
  case llvm::Instruction::Load:
  case llvm::Instruction::Store: {
    auto cost = tti.getMemoryOpCost(opcode, llvmTy, llvm::Align(1), 0,
                                    llvmCostKind);
    return cost.isValid() ? cost.getValue() : CostConstants::Basic;
  }

  // GEP
  case llvm::Instruction::GetElementPtr:
    return CostConstants::Basic;

  // Alloca
  case llvm::Instruction::Alloca:
    return CostConstants::Free;

  // Call
  case llvm::Instruction::Call:
    return CostConstants::Basic;

  // Freeze
  case llvm::Instruction::Freeze:
    return CostConstants::Free;

  default:
    return CostConstants::Basic;
  }
}

/// Factory function that creates a TTI-backed cost function for a module.
static TargetCostModel::CostFn createLLVMCostFn(Operation *root) {
  // Look for llvm.target attribute on the module.
  auto targetAttr = root->getAttrOfType<LLVM::TargetAttrInterface>(
      LLVM::LLVMDialect::getTargetAttrName());
  if (!targetAttr)
    return {}; // No target info — fall back to static costs.

  // Initialize LLVM backends.
  LLVM::detail::initializeBackendsOnce();

  // Create TargetMachine.
  auto tmOrFailure = LLVM::detail::getTargetMachine(targetAttr);
  if (failed(tmOrFailure)) {
    LLVM_DEBUG(llvm::dbgs()
               << "LLVMTargetCostModel: failed to create TargetMachine\n");
    return {}; // Fall back to static costs.
  }

  // Capture the TargetMachine, LLVMContext, and TypeTranslator in a
  // shared state object.
  struct SharedState {
    std::unique_ptr<llvm::TargetMachine> tm;
    std::unique_ptr<llvm::LLVMContext> ctx;
    std::unique_ptr<llvm::Module> mod;
    std::unique_ptr<LLVM::TypeToLLVMIRTranslator> typeTranslator;
    std::unique_ptr<llvm::TargetTransformInfo> tti;
  };
  auto state = std::make_shared<SharedState>();
  state->tm = std::move(*tmOrFailure);
  state->ctx = std::make_unique<llvm::LLVMContext>();
  state->mod =
      std::make_unique<llvm::Module>("tti_query", *state->ctx);
  state->mod->setTargetTriple(
      llvm::Triple(targetAttr.getTriple()));
  state->mod->setDataLayout(state->tm->createDataLayout());

  // Create a dummy function for TTI queries.
  auto *funcTy =
      llvm::FunctionType::get(llvm::Type::getVoidTy(*state->ctx), false);
  auto *dummyFunc = llvm::Function::Create(
      funcTy, llvm::GlobalValue::ExternalLinkage, "dummy", state->mod.get());
  state->tti = std::make_unique<llvm::TargetTransformInfo>(
      state->tm->getTargetTransformInfo(*dummyFunc));
  state->typeTranslator =
      std::make_unique<LLVM::TypeToLLVMIRTranslator>(*state->ctx);

  LLVM_DEBUG(llvm::dbgs()
             << "LLVMTargetCostModel: initialized for target '"
             << targetAttr.getTriple() << "'\n");

  // Return a closure that queries TTI for each operation.
  return [state](Operation *op, CostKind costKind) -> unsigned {
    // Terminators and constants are free.
    if (op->hasTrait<OpTrait::IsTerminator>())
      return CostConstants::Free;
    if (op->hasTrait<OpTrait::ConstantLike>())
      return CostConstants::Free;

    // For LLVM dialect ops, query TTI.
    StringRef name = op->getName().getStringRef();
    if (name.starts_with("llvm."))
      return queryTTICost(op, costKind, *state->tti, *state->typeTranslator);

    // For non-LLVM ops, use the static cost table.
    return TargetCostModel::getStaticCost(op, costKind);
  };
}

void mlir::LLVM::registerLLVMTargetCostModel() {
  TargetCostModel::setCostFnFactory(&createLLVMCostFn);
}
