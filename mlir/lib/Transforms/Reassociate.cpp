//===- Reassociate.cpp - Reassociate associative expressions --------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements the Reassociate pass for MLIR. This pass reassociates
// expression trees of commutative and associative operations into a canonical
// form that:
// - Groups constants together at leaves (enabling constant folding)
// - Places loop-invariant sub-expressions at the tree root (enabling LICM)
// - Uses a canonical operand ordering (enabling CSE)
//
// The algorithm is based on LLVM's Reassociate pass, adapted for MLIR's
// trait-based operation system.
//
//===----------------------------------------------------------------------===//

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/IR/Dominance.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/PostOrderIterator.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/Statistic.h"
#include "llvm/Support/Debug.h"

namespace mlir {
#define GEN_PASS_DEF_REASSOCIATE
#include "mlir/Transforms/Passes.h.inc"
} // namespace mlir

using namespace mlir;

#define DEBUG_TYPE "reassociate"

//===----------------------------------------------------------------------===//
// Data structures
//===----------------------------------------------------------------------===//

namespace {

/// A (rank, value) pair for sorting operands in expression trees.
struct ValueEntry {
  unsigned rank;
  Value value;

  /// Sort descending by rank: highest rank first (loop-carried values at root,
  /// constants at leaves).
  bool operator<(const ValueEntry &rhs) const {
    if (rank != rhs.rank)
      return rank > rhs.rank;
    // Tie-break deterministically by value pointer.
    return value.getAsOpaquePointer() > rhs.value.getAsOpaquePointer();
  }

  bool operator==(const ValueEntry &rhs) const {
    return rank == rhs.rank && value == rhs.value;
  }
  bool operator!=(const ValueEntry &rhs) const { return !(*this == rhs); }
};

//===----------------------------------------------------------------------===//
// Binary operation classification
//===----------------------------------------------------------------------===//

/// Classification of binary operations for dialect-independent pattern matching.
enum class BinOpKind { Add, Mul, And, Or, Xor, FAdd, FMul, Unknown };

/// Classify a binary operation by its semantic kind, regardless of dialect.
static BinOpKind getBinOpKind(Operation *op) {
  if (isa<arith::AddIOp, LLVM::AddOp>(op))
    return BinOpKind::Add;
  if (isa<arith::MulIOp, LLVM::MulOp>(op))
    return BinOpKind::Mul;
  if (isa<arith::AndIOp, LLVM::AndOp>(op))
    return BinOpKind::And;
  if (isa<arith::OrIOp, LLVM::OrOp>(op))
    return BinOpKind::Or;
  if (isa<arith::XOrIOp, LLVM::XOrOp>(op))
    return BinOpKind::Xor;
  if (isa<arith::AddFOp, LLVM::FAddOp>(op))
    return BinOpKind::FAdd;
  if (isa<arith::MulFOp, LLVM::FMulOp>(op))
    return BinOpKind::FMul;
  return BinOpKind::Unknown;
}

/// Classify a binary operation by name, regardless of dialect.
static BinOpKind getBinOpKind(OperationName opName) {
  StringRef name = opName.getStringRef();
  if (name == "arith.addi" || name == "llvm.add")
    return BinOpKind::Add;
  if (name == "arith.muli" || name == "llvm.mul")
    return BinOpKind::Mul;
  if (name == "arith.andi" || name == "llvm.and")
    return BinOpKind::And;
  if (name == "arith.ori" || name == "llvm.or")
    return BinOpKind::Or;
  if (name == "arith.xori" || name == "llvm.xor")
    return BinOpKind::Xor;
  if (name == "arith.addf" || name == "llvm.fadd")
    return BinOpKind::FAdd;
  if (name == "arith.mulf" || name == "llvm.fmul")
    return BinOpKind::FMul;
  return BinOpKind::Unknown;
}

/// Return true if the given operation belongs to the LLVM dialect.
static bool isLLVMDialectOp(Operation *op) {
  return op->getName().getDialectNamespace() == "llvm";
}

/// Create a constant appropriate for the given context operation's dialect.
/// For LLVM dialect ops, creates LLVM::ConstantOp; otherwise arith::ConstantOp.
static Value createDialectConstant(OpBuilder &builder, Location loc,
                                   Operation *contextOp, Type type,
                                   Attribute attr) {
  if (isLLVMDialectOp(contextOp))
    return LLVM::ConstantOp::create(builder, loc, type, attr);
  return arith::ConstantOp::create(builder, loc, type,
                                   cast<TypedAttr>(attr));
}

//===----------------------------------------------------------------------===//
// Reassociate implementation
//===----------------------------------------------------------------------===//

class Reassociate {
  /// Rank maps: block -> base rank, value -> computed rank.
  DenseMap<Block *, unsigned> blockRankMap;
  DenseMap<Value, unsigned> valueRankMap;

  /// Statistics counters.
  llvm::Statistic &numReassociated;
  llvm::Statistic &numConstantsFolded;
  llvm::Statistic &numAnnihilations;

public:
  Reassociate(llvm::Statistic &numReassociated,
              llvm::Statistic &numConstantsFolded,
              llvm::Statistic &numAnnihilations)
      : numReassociated(numReassociated),
        numConstantsFolded(numConstantsFolded),
        numAnnihilations(numAnnihilations) {}

  bool run(Region &region);

private:
  // Phase 1: Rank assignment.
  void buildRankMap(Region &region);
  unsigned getRank(Value v);

  // Core gate.
  bool isReassociableOp(Operation *op);
  bool isReassociableOp(Value v, OperationName name);

  // Phase 2: Per-instruction optimization.
  bool optimizeInst(Operation *op);

  // Pre-canonicalization helpers.
  Value negateValue(Value v, OpBuilder &builder, Operation *contextOp);
  bool breakUpSubtract(Operation *op);
  bool convertShiftToMul(Operation *op);

  // Phase 3: Linearize + Optimize.
  bool reassociateExpression(Operation *root);
  void linearizeExprTree(Operation *root,
                         SmallVectorImpl<std::pair<Value, uint64_t>> &ops);
  void optimizeAndOrXor(OperationName opName, SmallVectorImpl<ValueEntry> &ops,
                        Operation *root);
  void optimizeAdd(SmallVectorImpl<ValueEntry> &ops, Operation *root);

  // Phase 4: Rebuild tree.
  void rewriteExprTree(Operation *root, SmallVectorImpl<ValueEntry> &ops);

  // Helpers.
  bool isNegation(Value v, Value &x);
  bool isComplement(Value v, Value &x);
  Value getIdentity(OperationName opName, Type type, OpBuilder &builder,
                     Operation *contextOp);
  bool isIdentityValue(OperationName opName, Value v);
  bool isAbsorbingValue(OperationName opName, Value v);
  bool hasFastMathReassoc(Operation *op);
};

} // namespace

//===----------------------------------------------------------------------===//
// Rank assignment
//===----------------------------------------------------------------------===//

void Reassociate::buildRankMap(Region &region) {
  unsigned rank = 2;

  // Entry block arguments get low ranks (like function arguments).
  Block &entryBlock = region.front();
  for (Value arg : entryBlock.getArguments())
    valueRankMap[arg] = ++rank;

  // Assign base ranks to blocks in RPO. Blocks deeper in the CFG get higher
  // ranks, so values defined in loops get high ranks.
  for (Block *block : llvm::ReversePostOrderTraversal<Region *>(&region))
    blockRankMap[block] = (++rank) << 16;
}

unsigned Reassociate::getRank(Value v) {
  auto it = valueRankMap.find(v);
  if (it != valueRankMap.end())
    return it->second;

  // Constants always get rank 0.
  if (matchPattern(v, m_Constant()))
    return valueRankMap[v] = 0;

  // Block arguments.
  if (auto blockArg = dyn_cast<BlockArgument>(v)) {
    unsigned blockRank = blockRankMap.lookup(blockArg.getOwner());
    return valueRankMap[v] = blockRank;
  }

  // Regular operations.
  Operation *op = v.getDefiningOp();
  if (!op)
    return valueRankMap[v] = 0;

  unsigned maxRank = blockRankMap.lookup(op->getBlock());
  unsigned opRank = 0;
  for (Value operand : op->getOperands()) {
    opRank = std::max(opRank, getRank(operand));
    if (opRank >= maxRank)
      break;
  }

  // Don't count negation/complement as an extra rank level so that x and
  // -x / ~x get the same rank (enabling annihilation detection).
  Value dummy;
  if (!isNegation(v, dummy) && !isComplement(v, dummy))
    ++opRank;

  return valueRankMap[v] = opRank;
}

//===----------------------------------------------------------------------===//
// Core gate — what is reassociable?
//===----------------------------------------------------------------------===//

bool Reassociate::hasFastMathReassoc(Operation *op) {
  // Check arith fast-math interface.
  if (auto fmfInterface = dyn_cast<arith::ArithFastMathInterface>(op)) {
    auto fmf = fmfInterface.getFastMathFlagsAttr().getValue();
    return bitEnumContainsAll(fmf, arith::FastMathFlags::reassoc |
                                       arith::FastMathFlags::nsz);
  }
  // Check LLVM fast-math interface.
  if (auto fmfInterface = dyn_cast<LLVM::FastmathFlagsInterface>(op)) {
    auto fmf = fmfInterface.getFastmathAttr().getValue();
    return bitEnumContainsAll(fmf,
                              LLVM::FastmathFlags::reassoc |
                                  LLVM::FastmathFlags::nsz);
  }
  return false;
}

bool Reassociate::isReassociableOp(Operation *op) {
  if (!op || op->getNumResults() != 1 || op->getNumOperands() != 2)
    return false;

  // FP ops: check fast-math flags at runtime.
  if (isa<arith::AddFOp, arith::MulFOp, LLVM::FAddOp, LLVM::FMulOp>(op))
    return hasFastMathReassoc(op);

  // Integer ops: check traits.
  return op->hasTrait<OpTrait::IsCommutative>() &&
         op->hasTrait<OpTrait::IsAssociative>();
}

bool Reassociate::isReassociableOp(Value v, OperationName name) {
  Operation *op = v.getDefiningOp();
  if (!op || op->getName() != name || op->getNumResults() != 1)
    return false;
  return isReassociableOp(op);
}

//===----------------------------------------------------------------------===//
// Pattern detection helpers
//===----------------------------------------------------------------------===//

/// Check if v = subi(0, x) or muli(x, -1), returning x.
bool Reassociate::isNegation(Value v, Value &x) {
  Operation *op = v.getDefiningOp();
  if (!op)
    return false;

  // subi(0, x) or subf(0, x) — also handles llvm.sub and llvm.fsub
  if (isa<arith::SubIOp, LLVM::SubOp>(op)) {
    if (matchPattern(op->getOperand(0), m_Zero())) {
      x = op->getOperand(1);
      return true;
    }
  }
  if (isa<arith::SubFOp, LLVM::FSubOp>(op)) {
    if (matchPattern(op->getOperand(0), m_AnyZeroFloat())) {
      x = op->getOperand(1);
      return true;
    }
  }

  // muli(x, -1) — also handles llvm.mul
  if (isa<arith::MulIOp, LLVM::MulOp>(op)) {
    APInt val;
    if (matchPattern(op->getOperand(1), m_ConstantInt(&val)) &&
        val.isAllOnes()) {
      x = op->getOperand(0);
      return true;
    }
    if (matchPattern(op->getOperand(0), m_ConstantInt(&val)) &&
        val.isAllOnes()) {
      x = op->getOperand(1);
      return true;
    }
  }

  // negf(x) — also handles llvm.fneg
  if (isa<arith::NegFOp, LLVM::FNegOp>(op)) {
    x = op->getOperand(0);
    return true;
  }

  return false;
}

/// Check if v = xori(x, -1), returning x.
bool Reassociate::isComplement(Value v, Value &x) {
  Operation *op = v.getDefiningOp();
  if (!op || !isa<arith::XOrIOp, LLVM::XOrOp>(op))
    return false;

  APInt val;
  if (matchPattern(op->getOperand(1), m_ConstantInt(&val)) &&
      val.isAllOnes()) {
    x = op->getOperand(0);
    return true;
  }
  if (matchPattern(op->getOperand(0), m_ConstantInt(&val)) &&
      val.isAllOnes()) {
    x = op->getOperand(1);
    return true;
  }
  return false;
}

/// Return the identity value for the given operation (0 for add, 1 for mul,
/// 0 for or/xor, -1 for and).
Value Reassociate::getIdentity(OperationName opName, Type type,
                               OpBuilder &builder, Operation *contextOp) {
  BinOpKind kind = getBinOpKind(opName);
  Location loc = builder.getUnknownLoc();
  switch (kind) {
  case BinOpKind::Add:
  case BinOpKind::Or:
  case BinOpKind::Xor:
    return createDialectConstant(builder, loc, contextOp, type,
                                 builder.getZeroAttr(type));
  case BinOpKind::Mul: {
    auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type));
    if (!intType)
      return Value();
    auto oneAttr = IntegerAttr::get(intType, 1);
    if (auto shapedType = dyn_cast<ShapedType>(type))
      return createDialectConstant(
          builder, loc, contextOp, type,
          DenseElementsAttr::get(shapedType, oneAttr));
    return createDialectConstant(builder, loc, contextOp, type, oneAttr);
  }
  case BinOpKind::And: {
    auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type));
    if (!intType)
      return Value();
    auto allOnesAttr =
        IntegerAttr::get(intType, APInt::getAllOnes(intType.getWidth()));
    if (auto shapedType = dyn_cast<ShapedType>(type))
      return createDialectConstant(
          builder, loc, contextOp, type,
          DenseElementsAttr::get(shapedType, allOnesAttr));
    return createDialectConstant(builder, loc, contextOp, type, allOnesAttr);
  }
  case BinOpKind::FAdd: {
    auto floatType = dyn_cast<FloatType>(getElementTypeOrSelf(type));
    if (!floatType)
      return Value();
    auto zeroAttr = FloatAttr::get(floatType, 0.0);
    if (auto shapedType = dyn_cast<ShapedType>(type))
      return createDialectConstant(
          builder, loc, contextOp, type,
          DenseElementsAttr::get(shapedType, zeroAttr));
    return createDialectConstant(builder, loc, contextOp, type, zeroAttr);
  }
  case BinOpKind::FMul: {
    auto floatType = dyn_cast<FloatType>(getElementTypeOrSelf(type));
    if (!floatType)
      return Value();
    auto oneAttr = FloatAttr::get(floatType, 1.0);
    if (auto shapedType = dyn_cast<ShapedType>(type))
      return createDialectConstant(
          builder, loc, contextOp, type,
          DenseElementsAttr::get(shapedType, oneAttr));
    return createDialectConstant(builder, loc, contextOp, type, oneAttr);
  }
  default:
    return Value();
  }
}

bool Reassociate::isIdentityValue(OperationName opName, Value v) {
  switch (getBinOpKind(opName)) {
  case BinOpKind::Add:
  case BinOpKind::Or:
  case BinOpKind::Xor:
    return matchPattern(v, m_Zero());
  case BinOpKind::Mul:
    return matchPattern(v, m_One());
  case BinOpKind::And: {
    APInt val;
    return matchPattern(v, m_ConstantInt(&val)) && val.isAllOnes();
  }
  case BinOpKind::FAdd:
    return matchPattern(v, m_AnyZeroFloat());
  case BinOpKind::FMul:
    return matchPattern(v, m_OneFloat());
  default:
    return false;
  }
}

bool Reassociate::isAbsorbingValue(OperationName opName, Value v) {
  switch (getBinOpKind(opName)) {
  case BinOpKind::Mul:
    return matchPattern(v, m_Zero());
  case BinOpKind::And:
    return matchPattern(v, m_Zero());
  case BinOpKind::Or: {
    APInt val;
    return matchPattern(v, m_ConstantInt(&val)) && val.isAllOnes();
  }
  default:
    break;
  }
  // Note: 0.0 is NOT an absorber for mulf without nnan+ninf flags, because
  // 0.0 * NaN = NaN and 0.0 * Inf = NaN. Since the fast-math flags are
  // checked at the op level (not the value level), we conservatively don't
  // treat zero as an absorber for mulf. A more precise check would require
  // passing the operation to verify it has nnan+ninf flags.
  return false;
}

//===----------------------------------------------------------------------===//
// Pre-canonicalization
//===----------------------------------------------------------------------===//

/// Negate a value: produce -v. The contextOp determines which dialect's
/// operations to create.
Value Reassociate::negateValue(Value v, OpBuilder &builder,
                               Operation *contextOp) {
  bool isLLVM = isLLVMDialectOp(contextOp);

  // If constant, fold directly.
  APInt intVal;
  if (matchPattern(v, m_ConstantInt(&intVal))) {
    Type type = v.getType();
    auto negAttr = IntegerAttr::get(getElementTypeOrSelf(type), -intVal);
    if (auto shapedType = dyn_cast<ShapedType>(type)) {
      auto denseAttr = DenseElementsAttr::get(shapedType, negAttr);
      if (isLLVM)
        return LLVM::ConstantOp::create(builder, builder.getUnknownLoc(), type,
                                        denseAttr);
      return arith::ConstantOp::create(builder, builder.getUnknownLoc(), type,
                                       denseAttr);
    }
    if (isLLVM)
      return LLVM::ConstantOp::create(builder, builder.getUnknownLoc(), type,
                                      negAttr);
    return arith::ConstantOp::create(builder, builder.getUnknownLoc(), type,
                                     negAttr);
  }

  // If already a negation, return the original value.
  Value x;
  if (isNegation(v, x))
    return x;

  // Otherwise, create sub(0, v).
  Type type = v.getType();
  if (isLLVM) {
    Value zero = LLVM::ConstantOp::create(builder, builder.getUnknownLoc(),
                                          type, builder.getZeroAttr(type));
    return LLVM::SubOp::create(builder, builder.getUnknownLoc(), zero, v);
  }
  Value zero = arith::ConstantOp::create(builder, builder.getUnknownLoc(), type,
                                         builder.getZeroAttr(type));
  return arith::SubIOp::create(builder, builder.getUnknownLoc(), zero, v);
}

/// Break up sub(x, y) -> add(x, neg(y)) when it feeds an add chain.
bool Reassociate::breakUpSubtract(Operation *op) {
  bool isArithSub = isa<arith::SubIOp>(op);
  bool isLLVMSub = isa<LLVM::SubOp>(op);
  if (!isArithSub && !isLLVMSub)
    return false;

  // Don't break up negation patterns (sub 0, x). These are already in a
  // canonical form that annihilation detection depends on.
  if (matchPattern(op->getOperand(0), m_Zero()))
    return false;

  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);

  // Only break up if this feeds into or is fed by an add chain.
  bool profitable = false;
  for (Operation *user : op->getResult(0).getUsers()) {
    if (isa<arith::AddIOp, LLVM::AddOp>(user)) {
      profitable = true;
      break;
    }
  }
  if (!profitable) {
    if (auto *lhsDef = lhs.getDefiningOp())
      if (isa<arith::AddIOp, LLVM::AddOp>(lhsDef))
        profitable = true;
    if (auto *rhsDef = rhs.getDefiningOp())
      if (isa<arith::AddIOp, LLVM::AddOp>(rhsDef))
        profitable = true;
  }
  if (!profitable)
    return false;

  OpBuilder builder(op);
  Value negRhs = negateValue(rhs, builder, op);
  Value addResult;
  if (isLLVMSub)
    addResult = LLVM::AddOp::create(builder, op->getLoc(), lhs, negRhs);
  else
    addResult = arith::AddIOp::create(builder, op->getLoc(), lhs, negRhs);
  op->getResult(0).replaceAllUsesWith(addResult);
  op->erase();
  return true;
}

/// Convert shl(x, C) -> mul(x, 1 << C) when it feeds a mul chain.
bool Reassociate::convertShiftToMul(Operation *op) {
  bool isArithShl = isa<arith::ShLIOp>(op);
  bool isLLVMShl = isa<LLVM::ShlOp>(op);
  if (!isArithShl && !isLLVMShl)
    return false;

  Value lhs = op->getOperand(0);
  Value rhs = op->getOperand(1);

  APInt shiftAmt;
  if (!matchPattern(rhs, m_ConstantInt(&shiftAmt)))
    return false;

  // Only convert if this feeds into or is fed by a mul chain.
  bool profitable = false;
  for (Operation *user : op->getResult(0).getUsers()) {
    if (isa<arith::MulIOp, LLVM::MulOp>(user)) {
      profitable = true;
      break;
    }
  }
  if (!profitable) {
    if (auto *lhsDef = lhs.getDefiningOp())
      if (isa<arith::MulIOp, LLVM::MulOp>(lhsDef))
        profitable = true;
  }
  if (!profitable)
    return false;

  Type type = op->getResult(0).getType();
  auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type));
  if (!intType)
    return false;

  // Don't convert shifts by amounts >= bitwidth (would produce poison).
  if (shiftAmt.uge(intType.getWidth()))
    return false;

  APInt mulVal = APInt(intType.getWidth(), 1).shl(shiftAmt.getZExtValue());
  OpBuilder builder(op);
  auto mulConst = IntegerAttr::get(intType, mulVal);
  Value mulConstVal;
  if (auto shapedType = dyn_cast<ShapedType>(type))
    mulConstVal = createDialectConstant(
        builder, op->getLoc(), op, type,
        DenseElementsAttr::get(shapedType, mulConst));
  else
    mulConstVal =
        createDialectConstant(builder, op->getLoc(), op, type, mulConst);

  Value mulResult;
  if (isLLVMShl)
    mulResult = LLVM::MulOp::create(builder, op->getLoc(), lhs, mulConstVal);
  else
    mulResult = arith::MulIOp::create(builder, op->getLoc(), lhs, mulConstVal);
  op->getResult(0).replaceAllUsesWith(mulResult);
  op->erase();
  return true;
}

//===----------------------------------------------------------------------===//
// Linearization
//===----------------------------------------------------------------------===//

/// Walk the expression tree rooted at `root`, collecting leaf values with
/// their weights (number of occurrences).
void Reassociate::linearizeExprTree(
    Operation *root, SmallVectorImpl<std::pair<Value, uint64_t>> &ops) {
  OperationName opName = root->getName();

  // Worklist: (operation, weight).
  SmallVector<std::pair<Operation *, uint64_t>> worklist;
  worklist.push_back({root, 1});

  // Leaf value -> accumulated weight.
  DenseMap<Value, uint64_t> leaves;
  SmallVector<Value> leafOrder; // for deterministic output.

  // Track which ops are internal nodes so we can reset them.
  SmallVector<Operation *> internalNodes;
  SmallPtrSet<Operation *, 8> internalNodeSet;

  while (!worklist.empty()) {
    auto [node, weight] = worklist.pop_back_val();

    for (unsigned i = 0; i < 2; ++i) {
      Value operand = node->getOperand(i);
      Operation *defOp = operand.getDefiningOp();

      // An operand is an internal node if it has the same opcode, has one use
      // (within this tree), and is reassociable.
      if (defOp && defOp->getName() == opName && operand.hasOneUse() &&
          isReassociableOp(defOp)) {
        worklist.push_back({defOp, weight});
        if (internalNodeSet.insert(defOp).second)
          internalNodes.push_back(defOp);
      } else {
        // It's a leaf.
        if (leaves.find(operand) == leaves.end())
          leafOrder.push_back(operand);
        leaves[operand] += weight;
      }
    }
  }

  // Output: weighted leaf values.
  for (Value v : leafOrder)
    ops.push_back({v, leaves[v]});
}

//===----------------------------------------------------------------------===//
// Expression optimization: AND/OR/XOR identities
//===----------------------------------------------------------------------===//

void Reassociate::optimizeAndOrXor(OperationName opName,
                                   SmallVectorImpl<ValueEntry> &ops,
                                   Operation *root) {
  BinOpKind kind = getBinOpKind(opName);

  if (kind == BinOpKind::Xor) {
    // XOR: x ^ x = 0 — remove pairs of identical values.
    for (unsigned i = 0; i + 1 < ops.size();) {
      if (ops[i].value == ops[i + 1].value) {
        LLVM_DEBUG(llvm::dbgs()
                   << "Reassociate: XOR annihilation: " << ops[i].value
                   << "\n");
        ops.erase(ops.begin() + i, ops.begin() + i + 2);
        ++numAnnihilations;
      } else {
        ++i;
      }
    }
  } else if (kind == BinOpKind::And) {
    // AND: x & x = x — remove duplicates.
    for (unsigned i = 0; i + 1 < ops.size();) {
      if (ops[i].value == ops[i + 1].value) {
        ops.erase(ops.begin() + i + 1);
      } else {
        ++i;
      }
    }
    // AND: x & ~x = 0 — complement annihilation.
    for (unsigned i = 0; i < ops.size(); ++i) {
      Value x;
      if (!isComplement(ops[i].value, x))
        continue;
      for (unsigned j = 0; j < ops.size(); ++j) {
        if (i == j)
          continue;
        if (ops[j].value == x) {
          LLVM_DEBUG(llvm::dbgs()
                     << "Reassociate: AND complement annihilation\n");
          // Result is 0.
          ops.clear();
          ++numAnnihilations;
          return;
        }
      }
    }
  } else if (kind == BinOpKind::Or) {
    // OR: x | x = x — remove duplicates.
    for (unsigned i = 0; i + 1 < ops.size();) {
      if (ops[i].value == ops[i + 1].value) {
        ops.erase(ops.begin() + i + 1);
      } else {
        ++i;
      }
    }
    // OR: x | ~x = -1 — complement annihilation.
    for (unsigned i = 0; i < ops.size(); ++i) {
      Value x;
      if (!isComplement(ops[i].value, x))
        continue;
      for (unsigned j = 0; j < ops.size(); ++j) {
        if (i == j)
          continue;
        if (ops[j].value == x) {
          LLVM_DEBUG(llvm::dbgs()
                     << "Reassociate: OR complement annihilation\n");
          // Replace entire expression with -1.
          Type type = root->getResult(0).getType();
          auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type));
          if (!intType)
            return;
          OpBuilder builder(root);
          auto allOnesAttr =
              IntegerAttr::get(intType, APInt::getAllOnes(intType.getWidth()));
          Value allOnes;
          if (auto shapedType = dyn_cast<ShapedType>(type))
            allOnes = createDialectConstant(
                builder, root->getLoc(), root, type,
                DenseElementsAttr::get(shapedType, allOnesAttr));
          else
            allOnes = createDialectConstant(builder, root->getLoc(), root, type,
                                            allOnesAttr);
          ops.clear();
          ops.push_back({0, allOnes});
          ++numAnnihilations;
          return;
        }
      }
    }
  }
}

//===----------------------------------------------------------------------===//
// Expression optimization: ADD identities
//===----------------------------------------------------------------------===//

void Reassociate::optimizeAdd(SmallVectorImpl<ValueEntry> &ops,
                              Operation *root) {
  // x + (-x) = 0 annihilation.
  bool annihilated = true;
  while (annihilated) {
    annihilated = false;
    for (unsigned i = 0; i < ops.size(); ++i) {
      Value x;
      if (!isNegation(ops[i].value, x))
        continue;
      for (unsigned j = 0; j < ops.size(); ++j) {
        if (i == j)
          continue;
        if (ops[j].value == x) {
          LLVM_DEBUG(llvm::dbgs() << "Reassociate: ADD annihilation\n");
          // Remove both.
          unsigned hi = std::max(i, j), lo = std::min(i, j);
          ops.erase(ops.begin() + hi);
          ops.erase(ops.begin() + lo);
          ++numAnnihilations;
          annihilated = true;
          break;
        }
      }
      if (annihilated)
        break;
    }
  }

  // Factor extraction: a*b + a*c → a*(b+c).
  if (ops.size() < 2)
    return;

  BinOpKind rootKind = getBinOpKind(root);
  bool isIntAdd = (rootKind == BinOpKind::Add);
  if (!isIntAdd)
    return; // Only do factor extraction for integer add for now.

  bool isLLVM = isLLVMDialectOp(root);

  // Collect factors from each multiply operand.
  DenseMap<Value, unsigned> factorCount;
  for (auto &entry : ops) {
    Operation *defOp = entry.value.getDefiningOp();
    if (!defOp || !isa<arith::MulIOp, LLVM::MulOp>(defOp))
      continue;
    for (Value operand : defOp->getOperands()) {
      factorCount[operand]++;
    }
  }

  // Find a factor that appears in more than one multiply.
  Value commonFactor;
  for (auto &[factor, count] : factorCount) {
    if (count > 1) {
      commonFactor = factor;
      break;
    }
  }

  if (!commonFactor)
    return;

  // Extract the common factor.
  SmallVector<Value> factored; // values to add after factoring out.
  SmallVector<ValueEntry> remaining;

  for (auto &entry : ops) {
    Operation *defOp = entry.value.getDefiningOp();
    if (defOp && isa<arith::MulIOp, LLVM::MulOp>(defOp)) {
      Value lhs = defOp->getOperand(0), rhs = defOp->getOperand(1);
      if (lhs == commonFactor) {
        factored.push_back(rhs);
        continue;
      }
      if (rhs == commonFactor) {
        factored.push_back(lhs);
        continue;
      }
    }
    remaining.push_back(entry);
  }

  if (factored.size() < 2) {
    // Not profitable.
    return;
  }

  // Build the sum of factored values: b + c + ...
  OpBuilder builder(root);
  Value sum = factored[0];
  for (unsigned i = 1; i < factored.size(); ++i) {
    if (isLLVM)
      sum = LLVM::AddOp::create(builder, root->getLoc(), sum, factored[i]);
    else
      sum = arith::AddIOp::create(builder, root->getLoc(), sum, factored[i]);
  }

  // Build commonFactor * sum.
  Value product;
  if (isLLVM)
    product =
        LLVM::MulOp::create(builder, root->getLoc(), commonFactor, sum);
  else
    product =
        arith::MulIOp::create(builder, root->getLoc(), commonFactor, sum);

  remaining.push_back({getRank(product), product});
  llvm::stable_sort(remaining);
  ops = std::move(remaining);
}

//===----------------------------------------------------------------------===//
// Tree rebuilding
//===----------------------------------------------------------------------===//

void Reassociate::rewriteExprTree(Operation *root,
                                  SmallVectorImpl<ValueEntry> &ops) {
  assert(!ops.empty() && "Cannot rewrite empty expression");

  if (ops.size() == 1) {
    // Single value — replace root with that value.
    root->getResult(0).replaceAllUsesWith(ops[0].value);
    root->erase();
    return;
  }

  // Collect interior nodes of the original tree.
  SmallVector<Operation *> internalNodes;
  OperationName opName = root->getName();
  SmallVector<Operation *> worklist = {root};
  while (!worklist.empty()) {
    Operation *node = worklist.pop_back_val();
    for (unsigned i = 0; i < 2; ++i) {
      Value operand = node->getOperand(i);
      Operation *defOp = operand.getDefiningOp();
      if (defOp && defOp->getName() == opName && operand.hasOneUse() &&
          isReassociableOp(defOp)) {
        internalNodes.push_back(defOp);
        worklist.push_back(defOp);
      }
    }
  }

  // We need exactly (ops.size() - 1) internal nodes. The root is one.
  unsigned needed = ops.size() - 1;
  // Root is already accounted for.
  (void)needed;

  // Build a right-leaning chain.
  // ops is sorted descending by rank: ops[0] has highest rank.
  // Build: root = op(ops[0], subtree)
  //        subtree = op(ops[1], subtree)
  //        leaf = op(ops[n-2], ops[n-1])
  // This creates a right-leaning tree with high-rank at root.

  // We need (needed - 1) additional internal nodes (root is the first).
  unsigned internalIdx = 0;
  Operation *current = root;

  for (unsigned i = 0; i < ops.size() - 2; ++i) {
    current->setOperand(0, ops[i].value);

    Operation *next;
    if (internalIdx < internalNodes.size()) {
      next = internalNodes[internalIdx++];
      // Propagate attributes from root to reused internal nodes (important
      // for FP ops where fast-math flags must be consistent in the chain).
      next->setAttrs(root->getAttrs());
      // Strip overflow flags (nsw/nuw) since reassociation may invalidate
      // them. The reassociated expression may have different operands that
      // don't preserve the original overflow guarantees.
      if (auto iofOp =
              dyn_cast<LLVM::IntegerOverflowFlagsInterface>(*next))
        iofOp.setOverflowFlags(LLVM::IntegerOverflowFlags::none);
      else if (auto addOp = dyn_cast<arith::AddIOp>(*next))
        addOp.setOverflowFlags(arith::IntegerOverflowFlags::none);
      else if (auto mulOp = dyn_cast<arith::MulIOp>(*next))
        mulOp.setOverflowFlags(arith::IntegerOverflowFlags::none);
    } else {
      // Need to create a new operation.
      OpBuilder builder(root);
      OperationState state(root->getLoc(), opName);
      state.addTypes(root->getResultTypes());
      // Placeholder operands.
      state.addOperands({ops[i + 1].value, ops[i + 2].value});
      // Copy attributes.
      state.addAttributes(root->getAttrs());
      next = builder.create(state);
      // Strip overflow flags from newly created ops.
      if (auto iofOp =
              dyn_cast<LLVM::IntegerOverflowFlagsInterface>(next))
        iofOp.setOverflowFlags(LLVM::IntegerOverflowFlags::none);
      else if (auto addOp = dyn_cast<arith::AddIOp>(next))
        addOp.setOverflowFlags(arith::IntegerOverflowFlags::none);
      else if (auto mulOp = dyn_cast<arith::MulIOp>(next))
        mulOp.setOverflowFlags(arith::IntegerOverflowFlags::none);
    }
    current->setOperand(1, next->getResult(0));
    current = next;
  }

  // Set the leaf node.
  current->setOperand(0, ops[ops.size() - 2].value);
  current->setOperand(1, ops[ops.size() - 1].value);

  // Strip overflow flags from root since reassociation invalidates them.
  if (auto iofOp = dyn_cast<LLVM::IntegerOverflowFlagsInterface>(root))
    iofOp.setOverflowFlags(LLVM::IntegerOverflowFlags::none);
  else if (auto addOp = dyn_cast<arith::AddIOp>(root))
    addOp.setOverflowFlags(arith::IntegerOverflowFlags::none);
  else if (auto mulOp = dyn_cast<arith::MulIOp>(root))
    mulOp.setOverflowFlags(arith::IntegerOverflowFlags::none);

  // Move all chain nodes before root to maintain dominance.
  // Walk the chain and move each node.
  SmallVector<Operation *> chainNodes;
  Operation *node = root;
  while (true) {
    Value rhs = node->getOperand(1);
    Operation *rhsDef = rhs.getDefiningOp();
    if (!rhsDef || rhsDef->getName() != opName || !rhs.hasOneUse())
      break;
    chainNodes.push_back(rhsDef);
    node = rhsDef;
  }

  // Move in reverse order (leaf first, then toward root).
  for (auto it = chainNodes.rbegin(); it != chainNodes.rend(); ++it)
    (*it)->moveBefore(root);

  // Clean up unused internal nodes.
  for (Operation *internalNode : internalNodes) {
    if (internalNode->use_empty())
      internalNode->erase();
  }
}

//===----------------------------------------------------------------------===//
// Main reassociation logic
//===----------------------------------------------------------------------===//

bool Reassociate::reassociateExpression(Operation *root) {
  OperationName opName = root->getName();

  // Don't reassociate if the root is an interior node of a larger tree.
  // An interior node has exactly one use, and that use is the same op type.
  // If the root has multiple uses, it IS a tree root even if one user is
  // the same op type (that user treats it as a leaf due to multi-use).
  if (root->getResult(0).hasOneUse()) {
    Operation *user = *root->getResult(0).getUsers().begin();
    if (user->getName() == opName && isReassociableOp(user))
      return false;
  }

  // Step 1: Linearize.
  SmallVector<std::pair<Value, uint64_t>> weightedOps;
  linearizeExprTree(root, weightedOps);

  // Need at least 2 total leaf occurrences to have a tree worth reassociating.
  uint64_t totalWeight = 0;
  for (auto &[value, weight] : weightedOps)
    totalWeight += weight;
  if (totalWeight < 2)
    return false;

  // Step 2: Expand weights into individual entries and sort by rank.
  SmallVector<ValueEntry> ops;
  BinOpKind rootKind = getBinOpKind(opName);
  bool isAdd = (rootKind == BinOpKind::Add || rootKind == BinOpKind::FAdd);
  bool duplicateGrouped = false;

  for (auto &[value, weight] : weightedOps) {
    if (weight > 1 && isAdd) {
      // Duplicate grouping: a + a + a → a * 3.
      Type type = value.getType();
      auto intType = dyn_cast<IntegerType>(getElementTypeOrSelf(type));
      if (intType && rootKind == BinOpKind::Add) {
        OpBuilder builder(root);
        auto mulConst =
            IntegerAttr::get(intType, APInt(intType.getWidth(), weight));
        Value mulConstVal;
        if (auto shapedType = dyn_cast<ShapedType>(type))
          mulConstVal = createDialectConstant(
              builder, root->getLoc(), root, type,
              DenseElementsAttr::get(shapedType, mulConst));
        else
          mulConstVal = createDialectConstant(builder, root->getLoc(), root,
                                              type, mulConst);
        Value mulResult;
        if (isLLVMDialectOp(root))
          mulResult =
              LLVM::MulOp::create(builder, root->getLoc(), value, mulConstVal);
        else
          mulResult = arith::MulIOp::create(builder, root->getLoc(), value,
                                            mulConstVal);
        ops.push_back({getRank(mulResult), mulResult});
        duplicateGrouped = true;
        continue;
      }
    }

    for (uint64_t i = 0; i < weight; ++i)
      ops.push_back({getRank(value), value});
  }

  // Save the pre-sort order for comparison.
  SmallVector<ValueEntry> preSortOps(ops);

  // Step 3: Sort by rank (stable, descending — highest rank first).
  llvm::stable_sort(ops);

  // Track whether anything changed from the original tree.
  bool changed = (ops != preSortOps) || duplicateGrouped;

  // Step 4: Fold constants at the end (rank 0).
  while (ops.size() > 1) {
    ValueEntry &last = ops[ops.size() - 1];
    ValueEntry &secondLast = ops[ops.size() - 2];

    if (!matchPattern(last.value, m_Constant()) ||
        !matchPattern(secondLast.value, m_Constant()))
      break;

    // Try to fold the two constants.
    OpBuilder builder(root);
    OperationState state(root->getLoc(), opName);
    state.addTypes(root->getResultTypes());
    state.addOperands({secondLast.value, last.value});
    state.addAttributes(root->getAttrs());
    Operation *foldOp = builder.create(state);

    SmallVector<OpFoldResult> foldResults;
    if (succeeded(foldOp->fold(foldResults)) && foldResults.size() == 1) {
      Value folded;
      if (auto attr = dyn_cast<Attribute>(foldResults[0])) {
        auto typedAttr = dyn_cast<TypedAttr>(attr);
        if (!typedAttr) {
          foldOp->erase();
          break;
        }
        folded = createDialectConstant(builder, root->getLoc(), root,
                                       root->getResult(0).getType(),
                                       typedAttr);
      } else {
        folded = cast<Value>(foldResults[0]);
      }
      foldOp->erase();
      ops.pop_back();
      ops.pop_back();
      ops.push_back({0, folded});
      ++numConstantsFolded;
      changed = true;
    } else {
      foldOp->erase();
      break;
    }
  }

  // Remove identity elements.
  if (ops.size() > 1 && isIdentityValue(opName, ops.back().value)) {
    ops.pop_back();
    changed = true;
  }

  // Check for absorbing elements.
  for (auto &entry : ops) {
    if (isAbsorbingValue(opName, entry.value)) {
      root->getResult(0).replaceAllUsesWith(entry.value);
      root->erase();
      ++numReassociated;
      return true;
    }
  }

  // Step 5: Algebraic identities.
  size_t opsBefore = ops.size();
  if (rootKind == BinOpKind::And || rootKind == BinOpKind::Or ||
      rootKind == BinOpKind::Xor)
    optimizeAndOrXor(opName, ops, root);
  else if (rootKind == BinOpKind::Add)
    optimizeAdd(ops, root);
  if (ops.size() != opsBefore)
    changed = true;

  // Handle empty result from annihilation (e.g., x ^ x = 0).
  if (ops.empty()) {
    Type type = root->getResult(0).getType();
    OpBuilder builder(root);
    Value zero = createDialectConstant(builder, root->getLoc(), root, type,
                                       builder.getZeroAttr(type));
    root->getResult(0).replaceAllUsesWith(zero);
    root->erase();
    ++numReassociated;
    return true;
  }

  // Also mark changed if duplicate grouping reduced the number of ops.
  if (ops.size() != preSortOps.size())
    changed = true;

  // Step 6: Rebuild the tree if anything changed.
  if (changed) {
    rewriteExprTree(root, ops);
    ++numReassociated;
    return true;
  }

  return false;
}

//===----------------------------------------------------------------------===//
// Per-instruction processing
//===----------------------------------------------------------------------===//

bool Reassociate::optimizeInst(Operation *op) {
  // Step 1: Convert shift to multiply.
  if (isa<arith::ShLIOp, LLVM::ShlOp>(op))
    return convertShiftToMul(op);

  // Step 2: Break up subtract.
  if (isa<arith::SubIOp, LLVM::SubOp>(op))
    return breakUpSubtract(op);

  // Step 3: FP subtract to add + negate (when reassoc flags present).
  // Only convert if it feeds into or is fed by an addf chain (profitability).
  if (isa<arith::SubFOp>(op)) {
    if (hasFastMathReassoc(op)) {
      bool profitable = false;
      for (Operation *user : op->getResult(0).getUsers()) {
        if (isa<arith::AddFOp>(user) && hasFastMathReassoc(user)) {
          profitable = true;
          break;
        }
      }
      if (!profitable) {
        if (auto *lhsDef = op->getOperand(0).getDefiningOp())
          if (isa<arith::AddFOp>(lhsDef) && hasFastMathReassoc(lhsDef))
            profitable = true;
        if (auto *rhsDef = op->getOperand(1).getDefiningOp())
          if (isa<arith::AddFOp>(rhsDef) && hasFastMathReassoc(rhsDef))
            profitable = true;
      }
      if (profitable) {
        auto subf = cast<arith::SubFOp>(op);
        OpBuilder builder(op);
        auto negRhs = arith::NegFOp::create(builder, op->getLoc(),
                                             op->getOperand(1),
                                             subf.getFastmathAttr());
        auto addOp = arith::AddFOp::create(builder, op->getLoc(),
                                            op->getOperand(0), negRhs,
                                            subf.getFastmathAttr());
        op->getResult(0).replaceAllUsesWith(addOp.getResult());
        op->erase();
        return true;
      }
    }
  }

  // LLVM FP subtract to add + negate.
  if (isa<LLVM::FSubOp>(op)) {
    if (hasFastMathReassoc(op)) {
      bool profitable = false;
      for (Operation *user : op->getResult(0).getUsers()) {
        if (isa<LLVM::FAddOp>(user) && hasFastMathReassoc(user)) {
          profitable = true;
          break;
        }
      }
      if (!profitable) {
        if (auto *lhsDef = op->getOperand(0).getDefiningOp())
          if (isa<LLVM::FAddOp>(lhsDef) && hasFastMathReassoc(lhsDef))
            profitable = true;
        if (auto *rhsDef = op->getOperand(1).getDefiningOp())
          if (isa<LLVM::FAddOp>(rhsDef) && hasFastMathReassoc(rhsDef))
            profitable = true;
      }
      if (profitable) {
        auto fsub = cast<LLVM::FSubOp>(op);
        OpBuilder builder(op);
        auto negRhs = LLVM::FNegOp::create(builder, op->getLoc(),
                                            op->getOperand(1),
                                            fsub.getFastmathAttr());
        auto addOp = LLVM::FAddOp::create(builder, op->getLoc(),
                                           op->getOperand(0), negRhs,
                                           fsub.getFastmathAttr());
        op->getResult(0).replaceAllUsesWith(addOp.getResult());
        op->erase();
        return true;
      }
    }
  }

  // Step 4: Skip i1 types.
  if (op->getNumResults() == 1) {
    Type elemType = getElementTypeOrSelf(op->getResult(0).getType());
    if (auto intType = dyn_cast<IntegerType>(elemType))
      if (intType.getWidth() == 1)
        return false;
  }

  // Step 5: Check if this is a reassociable op and root of a tree.
  if (!isReassociableOp(op))
    return false;

  return reassociateExpression(op);
}

//===----------------------------------------------------------------------===//
// Main entry point
//===----------------------------------------------------------------------===//

bool Reassociate::run(Region &region) {
  if (region.empty())
    return false;

  // Phase 1: Build rank map.
  buildRankMap(region);

  // Process operations in RPO for each block.
  bool changed = false;
  for (Block *block : llvm::ReversePostOrderTraversal<Region *>(&region)) {
    // Use make_early_inc_range for safe iteration when optimizeInst erases
    // the current op (e.g., breakUpSubtract, convertShiftToMul, or
    // rewriteExprTree with single-value result). Internal nodes erased by
    // rewriteExprTree are always before the current op in the block, so the
    // pre-advanced iterator remains valid.
    for (Operation &op : llvm::make_early_inc_range(*block)) {
      if (optimizeInst(&op))
        changed = true;
    }
  }

  return changed;
}

//===----------------------------------------------------------------------===//
// Pass definition
//===----------------------------------------------------------------------===//

namespace {
struct ReassociatePass : public impl::ReassociateBase<ReassociatePass> {
  using ReassociateBase::ReassociateBase;

  void runOnOperation() override {
    Operation *op = getOperation();
    bool changed = false;

    op->walk([&](Operation *nestedOp) {
      for (Region &region : nestedOp->getRegions()) {
        if (region.empty())
          continue;

        Reassociate reassoc(numReassociated, numConstantsFolded,
                            numAnnihilations);
        if (reassoc.run(region))
          changed = true;
      }
    });

    if (!changed)
      markAllAnalysesPreserved();
  }
};
} // namespace

std::unique_ptr<Pass> mlir::createReassociatePass() {
  return std::make_unique<ReassociatePass>();
}
