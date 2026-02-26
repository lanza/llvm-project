// RUN: mlir-opt %s -adce -split-input-file -allow-unregistered-dialect | FileCheck %s

// -----

// Test 1: Dead ops in single-block regions are removed (trivial DCE).
// This matches LLVM's ADCE which also removes dead ops in single-block functions.
// CHECK-LABEL: func.func @single_block_dce
// CHECK-NOT:     arith.addi
// CHECK:         return
func.func @single_block_dce(%arg0: i32) {
  %0 = arith.addi %arg0, %arg0 : i32
  return
}

// -----

// Test 1b: Side-effecting ops in single-block regions are preserved.
// CHECK-LABEL: func.func @single_block_side_effects
// CHECK:         memref.store
// CHECK:         return
func.func @single_block_side_effects(%arg0: i32, %buf: memref<i32>) {
  %0 = arith.addi %arg0, %arg0 : i32
  memref.store %arg0, %buf[] : memref<i32>
  return
}

// -----

// Test 1c: Used ops in single-block regions are preserved.
// CHECK-LABEL: func.func @single_block_live
// CHECK:         arith.addi
// CHECK:         return
func.func @single_block_live(%arg0: i32) -> i32 {
  %0 = arith.addi %arg0, %arg0 : i32
  return %0 : i32
}

// -----

// Test 2: Side-effecting operations are preserved in multi-block CFG.
// CHECK-LABEL: func.func @side_effecting_ops
// CHECK:         arith.constant
// CHECK:         memref.store
// CHECK:         return
func.func @side_effecting_ops(%arg0: i32, %buf: memref<i32>) {
  %c = arith.constant 42 : i32
  cf.br ^bb1
^bb1:
  memref.store %c, %buf[] : memref<i32>
  return
}

// -----

// Test 3: Dead conditional branch simplified to unconditional.
// Both arms compute unused values, so the branch itself is dead.
// CHECK-LABEL: func.func @dead_cond_br
// CHECK:         cf.br ^[[BB:.*]]
// CHECK-NOT:     cf.cond_br
// CHECK:         return
func.func @dead_cond_br(%cond: i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.constant 1 : i32
  cf.br ^bb3
^bb2:
  %1 = arith.constant 2 : i32
  cf.br ^bb3
^bb3:
  return
}

// -----

// Test 4: Live conditional branch is preserved when one arm has side effects.
// CHECK-LABEL: func.func @live_cond_br
// CHECK:         cf.cond_br
// CHECK:         memref.store
func.func @live_cond_br(%cond: i1, %buf: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %c = arith.constant 42 : i32
  memref.store %c, %buf[] : memref<i32>
  cf.br ^bb3
^bb2:
  cf.br ^bb3
^bb3:
  return
}

// -----

// Test 5: Dead block arguments are removed.
// CHECK-LABEL: func.func @dead_block_args
// CHECK:         cf.br ^[[BB1:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    return
func.func @dead_block_args(%arg0: f32) {
  cf.br ^bb1(%arg0 : f32)
^bb1(%0: f32):
  return
}

// -----

// Test 6: Loop with dead block arguments - loop back edge preserved (default).
// The block args used only in the loop itself are still carried because the
// back edge is alive.
// CHECK-LABEL: func.func @dead_block_args_loop
// CHECK:         cf.br ^[[BB1:.*]](
// CHECK:       ^[[BB1]]
// CHECK:         cf.br ^[[BB1]](
func.func @dead_block_args_loop(%arg0: f32) {
  cf.br ^loop(%arg0 : f32)
^loop(%val: f32):
  cf.br ^loop(%val : f32)
}

// -----

// Test 7: Loop with side effects is preserved.
// CHECK-LABEL: func.func @live_loop
// CHECK:         cf.cond_br
func.func @live_loop(%cond: i1, %buf: memref<i32>) {
  %c = arith.constant 1 : i32
  cf.br ^loop
^loop:
  memref.store %c, %buf[] : memref<i32>
  cf.cond_br %cond, ^loop, ^exit
^exit:
  return
}

// -----

// Test 8: Control dependence keeps branch alive when live operation is
// control-dependent on it.
// CHECK-LABEL: func.func @control_dependence
// CHECK:         cf.cond_br
// CHECK:         memref.store
// CHECK:         return
func.func @control_dependence(%cond: i1, %buf: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %c = arith.constant 42 : i32
  memref.store %c, %buf[] : memref<i32>
  cf.br ^bb3
^bb2:
  cf.br ^bb3
^bb3:
  return
}

// -----

// Test 9: Dead operations on dead branch arms are removed.
// CHECK-LABEL: func.func @dead_ops_on_dead_arm
// CHECK:         cf.cond_br
// CHECK:         memref.store
// CHECK-NOT:     arith.muli
func.func @dead_ops_on_dead_arm(%cond: i1, %arg0: i32, %buf: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %arg0, %buf[] : memref<i32>
  cf.br ^bb3
^bb2:
  // This arm has no side effects and its computed value is unused.
  %dead = arith.muli %arg0, %arg0 : i32
  cf.br ^bb3
^bb3:
  return
}

// -----

// Test 10: Entry block arguments are preserved.
// CHECK-LABEL: func.func @entry_args_preserved
// CHECK-SAME:    (%{{.*}}: i32, %{{.*}}: memref<i32>)
func.func @entry_args_preserved(%arg0: i32, %buf: memref<i32>) {
  cf.br ^bb1
^bb1:
  memref.store %arg0, %buf[] : memref<i32>
  return
}

// -----

// Test 11: Dead diamond CFG - both arms dead, entire diamond simplified.
// CHECK-LABEL: func.func @dead_diamond
// CHECK:         cf.br ^[[BB:.*]]
// CHECK:       ^[[BB]]:
// CHECK:         cf.br ^[[EXIT:.*]]
// CHECK:       ^[[EXIT]]:
// CHECK-NEXT:    return
func.func @dead_diamond(%cond: i1, %arg0: i32) {
  cf.cond_br %cond, ^left, ^right
^left:
  %0 = arith.addi %arg0, %arg0 : i32
  cf.br ^merge(%0 : i32)
^right:
  %1 = arith.muli %arg0, %arg0 : i32
  cf.br ^merge(%1 : i32)
^merge(%result: i32):
  // The result is not used by anything live.
  return
}

// -----

// Test 12: Live value through diamond keeps both arms alive.
// CHECK-LABEL: func.func @live_diamond
// CHECK:         cf.cond_br
// CHECK:         arith.addi
// CHECK:         arith.muli
// CHECK:         memref.store
func.func @live_diamond(%cond: i1, %arg0: i32, %buf: memref<i32>) {
  cf.cond_br %cond, ^left, ^right
^left:
  %0 = arith.addi %arg0, %arg0 : i32
  cf.br ^merge(%0 : i32)
^right:
  %1 = arith.muli %arg0, %arg0 : i32
  cf.br ^merge(%1 : i32)
^merge(%result: i32):
  memref.store %result, %buf[] : memref<i32>
  return
}

// -----

// Test 13: Unregistered operations are treated conservatively (kept alive).
// CHECK-LABEL: func.func @unregistered_ops
// CHECK:         "foo.unknown"
func.func @unregistered_ops(%arg0: i32) {
  cf.br ^bb1
^bb1:
  "foo.unknown"(%arg0) : (i32) -> ()
  return
}

// -----

// Test 14: Chain of dead operations in multi-block region.
// CHECK-LABEL: func.func @dead_chain_multiblock
// CHECK:         cf.br
// CHECK:         return
// CHECK-NOT:     arith.addi
// CHECK-NOT:     arith.muli
func.func @dead_chain_multiblock(%arg0: i32) {
  cf.br ^bb1
^bb1:
  %0 = arith.addi %arg0, %arg0 : i32
  %1 = arith.muli %0, %arg0 : i32
  %2 = arith.subi %1, %0 : i32
  return
}

// -----

// Test 15: Live return value keeps computation alive.
// CHECK-LABEL: func.func @live_return
// CHECK:         arith.addi
// CHECK:         return
func.func @live_return(%arg0: i32) -> i32 {
  cf.br ^bb1
^bb1:
  %0 = arith.addi %arg0, %arg0 : i32
  return %0 : i32
}

// -----

// Test 16: Mixed live and dead values - only live chains kept.
// CHECK-LABEL: func.func @mixed_live_dead
// CHECK:         arith.addi
// CHECK-NOT:     arith.muli
// CHECK:         return
func.func @mixed_live_dead(%arg0: i32) -> i32 {
  cf.br ^bb1
^bb1:
  %0 = arith.addi %arg0, %arg0 : i32
  %1 = arith.muli %arg0, %arg0 : i32
  return %0 : i32
}

// -----

// Test 17: Dead cond_br where both sides have same target with different args.
// The branch is dead because neither block arg is used.
// CHECK-LABEL: func.func @dead_cond_br_same_target
// CHECK:         cf.br ^[[BB:.*]]
// CHECK-NOT:     cf.cond_br
// CHECK:       ^[[BB]]:
// CHECK-NEXT:    return
func.func @dead_cond_br_same_target(%cond: i1, %a: i32, %b: i32) {
  cf.cond_br %cond, ^merge(%a : i32), ^merge(%b : i32)
^merge(%val: i32):
  return
}

// -----

// Test 18: Nested function regions - each region processed independently.
// CHECK-LABEL: func.func @outer
// CHECK:         cf.br
// CHECK:         return
func.func @outer(%arg0: i32) {
  cf.br ^bb1
^bb1:
  %dead = arith.addi %arg0, %arg0 : i32
  return
}

// -----

// Test 19: Infinite loop coexisting with normal return path.
// The infinite loop is preserved (default: removeLoops=false) while the
// normal return path remains intact.
// CHECK-LABEL: func.func @infinite_loop_with_return
// CHECK:         cf.cond_br
// CHECK:         cf.br ^bb
// CHECK:         return
func.func @infinite_loop_with_return(%cond: i1) {
  cf.cond_br %cond, ^loop, ^exit
^loop:
  cf.br ^loop
^exit:
  return
}

// -----

// Test 20: Pure infinite self-loop is preserved by default.
// CHECK-LABEL: func.func @pure_self_loop
// CHECK:         cf.br ^bb
// CHECK:         cf.br ^bb
func.func @pure_self_loop() {
  cf.br ^loop
^loop:
  cf.br ^loop
}

// -----

// Test 21: Cascading dead conditionals - multiple levels of dead branches.
// Both conditionals are dead because neither computes anything live.
// The cond_br ops are replaced with cf.br; unreachable arms are removed.
// CHECK-LABEL: func.func @cascading_dead_cond
// CHECK-NOT:     cf.cond_br
// CHECK:         return
func.func @cascading_dead_cond(%c1: i1, %c2: i1) {
  cf.cond_br %c1, ^left1, ^right1
^left1:
  cf.br ^mid
^right1:
  cf.br ^mid
^mid:
  cf.cond_br %c2, ^left2, ^right2
^left2:
  cf.br ^end
^right2:
  cf.br ^end
^end:
  return
}

// -----

// Test 22: Live block argument with trivial predecessor.
// The block arg is used by a live memref.store, so the branch carrying
// the value and the conditional branch must both be preserved.
// CHECK-LABEL: func.func @live_block_arg_trivial_pred
// CHECK:         cf.cond_br
// CHECK:         memref.store
func.func @live_block_arg_trivial_pred(%cond: i1, %a: i32, %b: i32,
                                        %buf: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  cf.br ^merge(%a : i32)
^bb2:
  cf.br ^merge(%b : i32)
^merge(%val: i32):
  memref.store %val, %buf[] : memref<i32>
  return
}

// -----

// Test 23: Dead operations in a loop body are removed but loop is preserved.
// The loop itself is kept (potentially infinite) but dead arithmetic is removed.
// CHECK-LABEL: func.func @dead_ops_in_loop
// CHECK-NOT:     arith.addi
// CHECK:         cf.br ^bb
func.func @dead_ops_in_loop(%arg0: i32) {
  cf.br ^loop
^loop:
  %dead = arith.addi %arg0, %arg0 : i32
  cf.br ^loop
}

// -----

// Test 24: Multiple return paths - dead branch simplified, live branch kept.
// CHECK-LABEL: func.func @multiple_returns
// CHECK:         cf.cond_br
// CHECK:         memref.store
// CHECK:         return
// CHECK:         return
func.func @multiple_returns(%cond: i1, %arg0: i32, %buf: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %arg0, %buf[] : memref<i32>
  return
^bb2:
  return
}

// -----

// Test 25: ADCE with LLVM dialect: dead integer ops in multi-block region.
// Dead add/mul chains are removed; live add is preserved.
// CHECK-LABEL: llvm.func @llvm_dead_code
// CHECK-NOT:     llvm.mul
// CHECK:         llvm.mlir.constant(42 : i32)
// CHECK:         llvm.add
// CHECK:         llvm.return
llvm.func @llvm_dead_code(%arg0: i32) -> i32 {
  llvm.br ^bb1
^bb1:
  %0 = llvm.mlir.constant(1 : i32) : i32
  %dead1 = llvm.add %arg0, %0 : i32
  %1 = llvm.mlir.constant(2 : i32) : i32
  %dead2 = llvm.mul %dead1, %1 : i32
  %2 = llvm.mlir.constant(42 : i32) : i32
  %live = llvm.add %arg0, %2 : i32
  llvm.return %live : i32
}

// -----

// Test 26: ADCE with LLVM dialect: dead conditional branch simplified.
// Both arms of the cond_br are dead (no side effects), so it becomes
// an unconditional branch.
// CHECK-LABEL: llvm.func @llvm_dead_branch
// CHECK:         llvm.br ^[[BB1:.*]]
// CHECK-NOT:     llvm.cond_br
// CHECK:       ^[[BB1]]:
// CHECK:         llvm.br ^[[BB2:.*]]
// CHECK:       ^[[BB2]]:
// CHECK-NEXT:    llvm.return
llvm.func @llvm_dead_branch(%arg0: i1) {
  llvm.cond_br %arg0, ^bb1, ^bb2
^bb1:
  llvm.br ^bb3
^bb2:
  llvm.br ^bb3
^bb3:
  llvm.return
}
