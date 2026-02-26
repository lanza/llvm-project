//===- LLVMTargetCostModel.h - TTI-backed cost model for MLIR ---*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Registers a TargetCostModel provider backed by LLVM's TargetTransformInfo.
// When the module has a `llvm.target` attribute, this provider constructs a
// TargetMachine and queries TTI for real target-specific instruction costs.
//
// Usage (at tool initialization time):
//   mlir::LLVM::registerLLVMTargetCostModel();
//
//===----------------------------------------------------------------------===//

#ifndef MLIR_TARGET_LLVMIR_TRANSFORMS_LLVMTARGETCOSTMODEL_H
#define MLIR_TARGET_LLVMIR_TRANSFORMS_LLVMTARGETCOSTMODEL_H

namespace mlir {
namespace LLVM {

/// Register a TargetCostModel provider backed by LLVM's TargetTransformInfo.
/// After calling this, any TargetCostModel analysis constructed for a module
/// with a `llvm.target` attribute will use real target-specific costs.
/// Falls back to the static cost table for modules without target info.
void registerLLVMTargetCostModel();

} // namespace LLVM
} // namespace mlir

#endif // MLIR_TARGET_LLVMIR_TRANSFORMS_LLVMTARGETCOSTMODEL_H
