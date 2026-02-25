// RUN: mlir-opt %s -jump-threading -split-input-file | FileCheck %s

// -----

// Test 1: Constant block argument directly controls branch.
// Predecessor passes constant true, should fold to unconditional branch.
// CHECK-LABEL: func.func @const_block_arg_true
// CHECK-NOT:   cf.cond_br
// CHECK:       cf.br
func.func @const_block_arg_true(%arg0: i32) -> i32 {
  %true = arith.constant true
  cf.br ^merge(%true : i1)
^merge(%cond : i1):
  cf.cond_br %cond, ^taken, ^not_taken
^taken:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^not_taken:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 2: Two predecessors, both pass constants to branch condition.
// Both agree on the same destination, so the branch should be folded.
// CHECK-LABEL: func.func @all_preds_agree
// CHECK:       cf.cond_br
// CHECK-NOT:   cf.cond_br
func.func @all_preds_agree(%flag: i1) -> i32 {
  %true1 = arith.constant true
  %true2 = arith.constant true
  cf.cond_br %flag, ^left, ^right
^left:
  cf.br ^merge(%true1 : i1)
^right:
  cf.br ^merge(%true2 : i1)
^merge(%cond : i1):
  cf.cond_br %cond, ^taken, ^not_taken
^taken:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^not_taken:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 3: Constant block argument feeds comparison controlling branch.
// Predecessor passes constant 12, compared to 42 → known ne result.
// CHECK-LABEL: func.func @const_comparison
// CHECK-NOT:   cf.cond_br
func.func @const_comparison(%arg0: i32) -> i32 {
  %c12 = arith.constant 12 : i32
  cf.br ^merge(%c12 : i32)
^merge(%val : i32):
  %c42 = arith.constant 42 : i32
  %cmp = arith.cmpi ne, %val, %c42 : i32
  cf.cond_br %cmp, ^T, ^F
^T:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^F:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 4: Terminator folding - constant condition in same block.
// cf.cond_br with literal true should fold to cf.br.
// CHECK-LABEL: func.func @fold_constant_cond_br
// CHECK-NOT:   cf.cond_br
// CHECK:       cf.br
func.func @fold_constant_cond_br() -> i32 {
  %true = arith.constant true
  cf.cond_br %true, ^T, ^F
^T:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^F:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 5: Same condition reused (implied condition).
// cond_br on %cond, then successor block also branches on same %cond.
// On the true edge, %cond is known true → fold to unconditional.
// On the false edge, %cond is known false → fold to unconditional.
// CHECK-LABEL: func.func @implied_condition
// CHECK:       cf.cond_br %{{.*}}, ^[[T1:.*]], ^[[F1:.*]]
// CHECK:       ^[[T1]]:
// CHECK-NEXT:    cf.br
// CHECK:       ^[[F1]]:
// CHECK-NEXT:    cf.br
func.func @implied_condition(%cond: i1) -> i32 {
  cf.cond_br %cond, ^T1, ^F1
^T1:
  cf.cond_br %cond, ^T2, ^F2
^T2:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^F1:
  cf.cond_br %cond, ^T2, ^F2
^F2:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 6: Boolean AND with constant false operand (short-circuit).
// Predecessor passes false for %A. false AND %cond2 = false → fold.
// CHECK-LABEL: func.func @and_short_circuit
// CHECK-NOT:   cf.cond_br
func.func @and_short_circuit(%cond2: i1) -> i32 {
  %false = arith.constant false
  cf.br ^merge(%false : i1)
^merge(%A : i1):
  %C = arith.andi %A, %cond2 : i1
  cf.cond_br %C, ^T, ^F
^T:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^F:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 7: Boolean OR with constant true operand (short-circuit).
// Predecessor passes true for %A. true OR %cond2 = true → fold.
// CHECK-LABEL: func.func @or_short_circuit
// CHECK-NOT:   cf.cond_br
func.func @or_short_circuit(%cond2: i1) -> i32 {
  %true = arith.constant true
  cf.br ^merge(%true : i1)
^merge(%A : i1):
  %C = arith.ori %A, %cond2 : i1
  cf.cond_br %C, ^T, ^F
^T:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^F:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 8: XOR NOT with known value.
// Predecessor passes true for %A. NOT(true) = false → fold.
// CHECK-LABEL: func.func @xor_not
// CHECK-NOT:   cf.cond_br
func.func @xor_not(%arg0: i32) -> i32 {
  %true = arith.constant true
  cf.br ^merge(%true : i1)
^merge(%A : i1):
  %all_ones = arith.constant true
  %not_A = arith.xori %A, %all_ones : i1
  cf.cond_br %not_A, ^T, ^F
^T:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^F:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 9: Switch with constant selector via block argument.
// Predecessor passes constant 1 → fold to case1.
// CHECK-LABEL: func.func @switch_const_selector
// CHECK-NOT:   cf.switch
func.func @switch_const_selector() -> i32 {
  %c1 = arith.constant 1 : i32
  cf.br ^sw(%c1 : i32)
^sw(%val : i32):
  cf.switch %val : i32, [
    default: ^default,
    1: ^case1,
    2: ^case2
  ]
^default:
  %c99 = arith.constant 99 : i32
  return %c99 : i32
^case1:
  %c10 = arith.constant 10 : i32
  return %c10 : i32
^case2:
  %c20 = arith.constant 20 : i32
  return %c20 : i32
}

// -----

// Test 10: Thread only some predecessors (partial threading).
// One predecessor passes true, another passes unknown value.
// The true-passing predecessor should be threaded (cloned block goes
// to ^taken), while the unknown predecessor keeps the cond_br.
// CHECK-LABEL: func.func @partial_thread
// CHECK:       cf.cond_br
func.func @partial_thread(%arg: i1) -> i32 {
  %true = arith.constant true
  cf.cond_br %arg, ^left, ^right
^left:
  cf.br ^merge(%true : i1)
^right:
  cf.br ^merge(%arg : i1)
^merge(%cond : i1):
  cf.cond_br %cond, ^taken, ^not_taken
^taken:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^not_taken:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 11: Block with operations that get cloned during threading.
// Verify operations in the block are properly duplicated.
// CHECK-LABEL: func.func @thread_with_ops
// CHECK:       arith.addi
// CHECK-NOT:   cf.cond_br
func.func @thread_with_ops(%base: i32) -> i32 {
  %true = arith.constant true
  cf.br ^merge(%true, %base : i1, i32)
^merge(%cond : i1, %val : i32):
  %c1 = arith.constant 1 : i32
  %sum = arith.addi %val, %c1 : i32
  cf.cond_br %cond, ^taken(%sum : i32), ^not_taken(%sum : i32)
^taken(%x : i32):
  return %x : i32
^not_taken(%y : i32):
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 12: Block above duplication threshold should NOT be threaded
// when only some predecessors know the destination.
// The cond_br should remain because the block is too large to clone.
// CHECK-LABEL: func.func @above_threshold
// CHECK:       cf.cond_br
func.func @above_threshold(%arg: i1, %base: i32) -> i32 {
  %true = arith.constant true
  cf.cond_br %arg, ^left, ^right
^left:
  cf.br ^merge(%true, %base : i1, i32)
^right:
  cf.br ^merge(%arg, %base : i1, i32)
^merge(%cond : i1, %val : i32):
  // Many operations to exceed the default threshold of 6.
  %c1 = arith.constant 1 : i32
  %s1 = arith.addi %val, %c1 : i32
  %s2 = arith.addi %s1, %c1 : i32
  %s3 = arith.addi %s2, %c1 : i32
  %s4 = arith.addi %s3, %c1 : i32
  %s5 = arith.addi %s4, %c1 : i32
  %s6 = arith.addi %s5, %c1 : i32
  %s7 = arith.addi %s6, %c1 : i32
  cf.cond_br %cond, ^taken(%s7 : i32), ^not_taken(%s7 : i32)
^taken(%x : i32):
  return %x : i32
^not_taken(%y : i32):
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 13: Don't thread loop headers.
// CHECK-LABEL: func.func @no_thread_loop_header
// CHECK:       cf.cond_br
func.func @no_thread_loop_header(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %c1 = arith.constant 1 : i32
  %true = arith.constant true
  cf.br ^header(%c0, %true : i32, i1)
^header(%i: i32, %first: i1):
  %cmp = arith.cmpi slt, %i, %n : i32
  cf.cond_br %cmp, ^body, ^exit
^body:
  %i_next = arith.addi %i, %c1 : i32
  %false = arith.constant false
  cf.br ^header(%i_next, %false : i32, i1)
^exit:
  return %i : i32
}

// -----

// Test 14: Comparison with equal constants (eq predicate).
// Predecessor passes 42, compared eq to 42 → true → fold.
// CHECK-LABEL: func.func @const_cmpi_eq
// CHECK-NOT:   cf.cond_br
func.func @const_cmpi_eq() -> i32 {
  %c42 = arith.constant 42 : i32
  cf.br ^merge(%c42 : i32)
^merge(%val : i32):
  %c42b = arith.constant 42 : i32
  %cmp = arith.cmpi eq, %val, %c42b : i32
  cf.cond_br %cmp, ^T, ^F
^T:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^F:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 15: Single-block region is skipped (no crash).
// CHECK-LABEL: func.func @single_block_noop
// CHECK:       return
func.func @single_block_noop(%arg0: i32) -> i32 {
  return %arg0 : i32
}

// -----

// Test 16: Block argument passed as false, used in cond_br directly.
// Should fold to the false destination.
// CHECK-LABEL: func.func @const_block_arg_false
// CHECK-NOT:   cf.cond_br
func.func @const_block_arg_false() -> i32 {
  %false = arith.constant false
  cf.br ^merge(%false : i1)
^merge(%cond : i1):
  cf.cond_br %cond, ^taken, ^not_taken
^taken:
  %c1 = arith.constant 1 : i32
  return %c1 : i32
^not_taken:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
}

// -----

// Test 17: Switch with constant selector going to default.
// Predecessor passes constant 99, no matching case → default.
// CHECK-LABEL: func.func @switch_default
// CHECK-NOT:   cf.switch
func.func @switch_default() -> i32 {
  %c99 = arith.constant 99 : i32
  cf.br ^sw(%c99 : i32)
^sw(%val : i32):
  cf.switch %val : i32, [
    default: ^default,
    1: ^case1,
    2: ^case2
  ]
^default:
  %c0 = arith.constant 0 : i32
  return %c0 : i32
^case1:
  %c10 = arith.constant 10 : i32
  return %c10 : i32
^case2:
  %c20 = arith.constant 20 : i32
  return %c20 : i32
}

// -----

// Test 18: Jump threading with LLVM dialect: constant block arg controlling branch.
// Predecessor passes constant true, so cond_br folds to unconditional branch
// to the true destination.
// CHECK-LABEL: llvm.func @llvm_const_block_arg
// CHECK-NOT:   llvm.cond_br
// CHECK:       llvm.br
llvm.func @llvm_const_block_arg(%arg0: i32) -> i32 {
  %true = llvm.mlir.constant(true) : i1
  llvm.br ^bb1(%true : i1)
^bb1(%cond: i1):
  llvm.cond_br %cond, ^bb2, ^bb3
^bb2:
  %c1 = llvm.mlir.constant(1 : i32) : i32
  llvm.return %c1 : i32
^bb3:
  %c0 = llvm.mlir.constant(0 : i32) : i32
  llvm.return %c0 : i32
}

// -----

// Test 19: Jump threading with LLVM switch: constant selector via block argument.
// Predecessor passes constant 2, matching case 2, so switch folds to
// unconditional branch to bb_case2.
// CHECK-LABEL: llvm.func @llvm_switch_fold
// CHECK-NOT:   llvm.switch
// CHECK:       llvm.br
llvm.func @llvm_switch_fold(%arg0: i32) -> i32 {
  %c2 = llvm.mlir.constant(2 : i32) : i32
  llvm.br ^bb1(%c2 : i32)
^bb1(%sel: i32):
  llvm.switch %sel : i32, ^bb_default [
    1: ^bb_case1,
    2: ^bb_case2
  ]
^bb_case1:
  %r1 = llvm.mlir.constant(10 : i32) : i32
  llvm.return %r1 : i32
^bb_case2:
  %r2 = llvm.mlir.constant(20 : i32) : i32
  llvm.return %r2 : i32
^bb_default:
  %r3 = llvm.mlir.constant(30 : i32) : i32
  llvm.return %r3 : i32
}
