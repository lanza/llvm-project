//===- SimpleMemoryOpt.cpp - Load forwarding and dead store elimination ---===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This pass performs within-block memory optimizations:
// 1. Load-after-load forwarding
// 2. Store-to-load forwarding
// 3. Dead store elimination
//
// The algorithm is based on the DSE and load-forwarding subset of LLVM's
// EarlyCSE pass, using a generation counter for conservative memory tracking.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_SIMPLEMEMORYOPT
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "simple-memory-opt"

//===----------------------------------------------------------------------===//
// MemoryAddress — identifies a memory location by memref + indices
//===----------------------------------------------------------------------===//

namespace {

struct MemoryAddress {
  Value memref;
  SmallVector<Value, 4> indices;

  bool operator==(const MemoryAddress &rhs) const {
    return memref == rhs.memref && indices == rhs.indices;
  }
};

} // namespace

namespace llvm {
template <>
struct DenseMapInfo<MemoryAddress> {
  static MemoryAddress getEmptyKey() {
    return {DenseMapInfo<Value>::getEmptyKey(), {}};
  }
  static MemoryAddress getTombstoneKey() {
    return {DenseMapInfo<Value>::getTombstoneKey(), {}};
  }
  static unsigned getHashValue(const MemoryAddress &addr) {
    unsigned h = hash_value(addr.memref);
    for (Value idx : addr.indices)
      h = hash_combine(h, hash_value(idx));
    return h;
  }
  static bool isEqual(const MemoryAddress &lhs, const MemoryAddress &rhs) {
    return lhs == rhs;
  }
};
} // namespace llvm

//===----------------------------------------------------------------------===//
// Available value tracking
//===----------------------------------------------------------------------===//

namespace {

struct AvailableValue {
  Value value;       // The loaded/stored value.
  unsigned generation; // The generation when this value was recorded.
};

//===----------------------------------------------------------------------===//
// Core: process a single block
//===----------------------------------------------------------------------===//

static bool processBlock(Block &block, llvm::Statistic &numLoadsFwd,
                         llvm::Statistic &numStoresKilled) {
  DenseMap<MemoryAddress, AvailableValue> availableLoads;
  DenseMap<MemoryAddress, Operation *> lastStore;
  unsigned currentGeneration = 0;
  bool changed = false;
  SmallVector<Operation *> toErase;

  for (Operation &op : llvm::make_early_inc_range(block)) {
    // Handle memref.load: try to forward from an earlier load or store.
    if (auto loadOp = dyn_cast<memref::LoadOp>(&op)) {
      MemoryAddress addr;
      addr.memref = loadOp.getMemRef();
      addr.indices.assign(loadOp.getIndices().begin(),
                          loadOp.getIndices().end());

      auto it = availableLoads.find(addr);
      if (it != availableLoads.end() &&
          it->second.generation == currentGeneration) {
        // Forward the value.
        LLVM_DEBUG(llvm::dbgs()
                   << "SimpleMemOpt: forwarding load " << op << "\n");
        loadOp.getResult().replaceAllUsesWith(it->second.value);
        toErase.push_back(&op);
        ++numLoadsFwd;
        changed = true;
        continue;
      }

      // Record this load as available.
      availableLoads[addr] = {loadOp.getResult(), currentGeneration};
      // A load blocks DSE of ALL prior stores — indices may alias at runtime.
      lastStore.clear();
      continue;
    }

    // Handle memref.store: DSE and store-to-load forwarding setup.
    if (auto storeOp = dyn_cast<memref::StoreOp>(&op)) {
      MemoryAddress addr;
      addr.memref = storeOp.getMemRef();
      addr.indices.assign(storeOp.getIndices().begin(),
                          storeOp.getIndices().end());

      // DSE: kill earlier store to same address if no intervening read.
      auto storeIt = lastStore.find(addr);
      if (storeIt != lastStore.end()) {
        LLVM_DEBUG(llvm::dbgs()
                   << "SimpleMemOpt: killing dead store "
                   << *storeIt->second << "\n");
        toErase.push_back(storeIt->second);
        ++numStoresKilled;
        changed = true;
      }

      // Bump generation: this write invalidates all other available loads.
      ++currentGeneration;

      // Record the stored value as available for load forwarding.
      availableLoads[addr] = {storeOp.getValueToStore(), currentGeneration};
      lastStore[addr] = &op;
      continue;
    }

    // Any other op that may write memory: bump generation, clear lastStore.
    if (!isMemoryEffectFree(&op)) {
      // Check if this op writes memory.
      bool mayWrite = false;
      if (auto memEffects = dyn_cast<MemoryEffectOpInterface>(&op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memEffects.getEffects(effects);
        for (auto &effect : effects) {
          if (isa<MemoryEffects::Write>(effect.getEffect())) {
            mayWrite = true;
            break;
          }
        }
      } else {
        // Unknown effects: assume may write.
        mayWrite = true;
      }

      if (mayWrite) {
        ++currentGeneration;
        lastStore.clear();
      }

      // If the op may read, clear lastStore entries (blocks DSE).
      bool mayRead = false;
      if (auto memEffects = dyn_cast<MemoryEffectOpInterface>(&op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memEffects.getEffects(effects);
        for (auto &effect : effects) {
          if (isa<MemoryEffects::Read>(effect.getEffect())) {
            mayRead = true;
            break;
          }
        }
      } else {
        mayRead = true;
      }

      if (mayRead)
        lastStore.clear();
    }
  }

  // Erase dead ops.
  for (Operation *op : toErase)
    op->erase();

  return changed;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

struct SimpleMemoryOptPass
    : public impl::SimpleMemoryOptBase<SimpleMemoryOptPass> {
  using SimpleMemoryOptBase::SimpleMemoryOptBase;

  void runOnOperation() override {
    bool changed = false;

    getOperation()->walk([&](Block *block) {
      changed |= processBlock(*block, numLoadsFwd, numStoresKilled);
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // end anonymous namespace

std::unique_ptr<Pass> mlir::createSimpleMemoryOptPass() {
  return std::make_unique<SimpleMemoryOptPass>();
}
