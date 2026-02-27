// RUN: mlir-opt %s -tail-recursion-elimination -split-input-file | FileCheck %s

// Test: direct_tail_call - Simple tail-recursive countdown.
// CHECK-LABEL: func.func @countdown
func.func @countdown(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %cmp = arith.cmpi sle, %n, %c0 : i32
  cf.cond_br %cmp, ^base, ^rec
^base:
  return %c0 : i32
^rec:
  %c1 = arith.constant 1 : i32
  %n1 = arith.subi %n, %c1 : i32
  %res = func.call @countdown(%n1) : (i32) -> i32
  return %res : i32
}
// The recursive call should be replaced with a branch back to a loop header.
// CHECK-NOT: call @countdown
// CHECK: cf.br ^[[LOOP:.*]](
// CHECK: ^[[LOOP]]({{.*}}: i32

// -----

// Test: accumulator_mul - Factorial with multiplication accumulator.
// CHECK-LABEL: func.func @factorial
func.func @factorial(%n: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %cmp = arith.cmpi sle, %n, %c1 : i32
  cf.cond_br %cmp, ^base, ^rec
^base:
  return %c1 : i32
^rec:
  %n1 = arith.subi %n, %c1 : i32
  %sub = func.call @factorial(%n1) : (i32) -> i32
  %res = arith.muli %n, %sub : i32
  return %res : i32
}
// The recursive call with accumulator should be eliminated.
// CHECK-NOT: call @factorial
// CHECK: arith.muli
// CHECK: cf.br ^[[LOOP:.*]](

// -----

// Test: accumulator_add - Sum with addition accumulator.
// CHECK-LABEL: func.func @sum
func.func @sum(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %cmp = arith.cmpi sle, %n, %c0 : i32
  cf.cond_br %cmp, ^base, ^rec
^base:
  return %c0 : i32
^rec:
  %c1 = arith.constant 1 : i32
  %n1 = arith.subi %n, %c1 : i32
  %sub = func.call @sum(%n1) : (i32) -> i32
  %res = arith.addi %n, %sub : i32
  return %res : i32
}
// CHECK-NOT: call @sum
// CHECK: arith.addi
// CHECK: cf.br ^[[LOOP:.*]](

// -----

// Test: no_elim_side_effect - Side-effecting op between call and return.
// CHECK-LABEL: func.func @no_elim_side_effect
func.func @no_elim_side_effect(%n: i32, %mem: memref<i32>) -> i32 {
  %c0 = arith.constant 0 : i32
  %cmp = arith.cmpi sle, %n, %c0 : i32
  cf.cond_br %cmp, ^base, ^rec
^base:
  return %c0 : i32
^rec:
  %c1 = arith.constant 1 : i32
  %n1 = arith.subi %n, %c1 : i32
  %sub = func.call @no_elim_side_effect(%n1, %mem) : (i32, memref<i32>) -> i32
  memref.store %sub, %mem[] : memref<i32>
  return %sub : i32
}
// The store between call and return prevents elimination.
// CHECK: call @no_elim_side_effect

// -----

// Test: no_elim_different_callee - Call to a different function.
// CHECK-LABEL: func.func @no_elim_different_callee
func.func @no_elim_different_callee(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %cmp = arith.cmpi sle, %n, %c0 : i32
  cf.cond_br %cmp, ^base, ^rec
^base:
  return %c0 : i32
^rec:
  %c1 = arith.constant 1 : i32
  %n1 = arith.subi %n, %c1 : i32
  %sub = func.call @other_func(%n1) : (i32) -> i32
  return %sub : i32
}
func.func private @other_func(%n: i32) -> i32
// CHECK: call @other_func

// -----

// Test: no_elim_not_tail - Call result used in non-accumulator way.
// CHECK-LABEL: func.func @no_elim_not_tail
func.func @no_elim_not_tail(%n: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %cmp = arith.cmpi sle, %n, %c0 : i32
  cf.cond_br %cmp, ^base, ^rec
^base:
  return %c0 : i32
^rec:
  %c1 = arith.constant 1 : i32
  %n1 = arith.subi %n, %c1 : i32
  %sub = func.call @no_elim_not_tail(%n1) : (i32) -> i32
  // subi is not commutative, so not an accumulator candidate.
  %res = arith.subi %n, %sub : i32
  return %res : i32
}
// CHECK: call @no_elim_not_tail

// -----

// Test: void_return - Tail-recursive void function.
// CHECK-LABEL: func.func @void_tail
func.func @void_tail(%n: i32) {
  %c0 = arith.constant 0 : i32
  %cmp = arith.cmpi sle, %n, %c0 : i32
  cf.cond_br %cmp, ^base, ^rec
^base:
  return
^rec:
  %c1 = arith.constant 1 : i32
  %n1 = arith.subi %n, %c1 : i32
  func.call @void_tail(%n1) : (i32) -> ()
  return
}
// CHECK-NOT: call @void_tail
// CHECK: cf.br ^[[LOOP:.*]](

// -----

// Test: multi_arg - Function with multiple arguments.
// CHECK-LABEL: func.func @multi_arg
func.func @multi_arg(%a: i32, %b: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %cmp = arith.cmpi sle, %a, %c0 : i32
  cf.cond_br %cmp, ^base, ^rec
^base:
  return %b : i32
^rec:
  %c1 = arith.constant 1 : i32
  %a1 = arith.subi %a, %c1 : i32
  %b1 = arith.addi %b, %a : i32
  %res = func.call @multi_arg(%a1, %b1) : (i32, i32) -> i32
  return %res : i32
}
// CHECK-NOT: call @multi_arg
// CHECK: cf.br ^[[LOOP:.*]](

// -----

// Test: single_block_noop - No recursion at all.
// CHECK-LABEL: func.func @single_block_noop
func.func @single_block_noop(%x: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %res = arith.addi %x, %c1 : i32
  return %res : i32
}
// CHECK-NOT: cf.br
// CHECK: arith.addi
// CHECK-NEXT: return
