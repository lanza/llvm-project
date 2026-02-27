// RUN: mlir-opt %s -loop-dead-code-elimination -split-input-file | FileCheck %s

// Test: unused results, pure body → deleted.
// CHECK-LABEL: func.func @unused_results
func.func @unused_results(%lb: index, %ub: index, %step: index) {
  %c0 = arith.constant 0 : i32
  %r = scf.for %i = %lb to %ub step %step iter_args(%a = %c0) -> i32 {
    %x = arith.addi %a, %a : i32
    scf.yield %x : i32
  }
  // %r is unused
  return
}
// CHECK-NOT: scf.for
// CHECK: return

// -----

// Test: identity loop — yields iter_args → replaced with inits.
// CHECK-LABEL: func.func @identity_loop
// CHECK-SAME:    (%{{.*}}: index, %{{.*}}: index, %{{.*}}: index, %[[INIT:.*]]: i32)
func.func @identity_loop(%lb: index, %ub: index, %step: index, %init: i32) -> i32 {
  %r = scf.for %i = %lb to %ub step %step iter_args(%a = %init) -> i32 {
    scf.yield %a : i32
  }
  return %r : i32
}
// CHECK-NOT: scf.for
// CHECK: return %[[INIT]]

// -----

// Test: zero trip count → replaced with inits.
// CHECK-LABEL: func.func @zero_trip_count
// CHECK-SAME:    (%[[INIT:.*]]: i32)
func.func @zero_trip_count(%init: i32) -> i32 {
  %c10 = arith.constant 10 : index
  %c10b = arith.constant 10 : index
  %c1 = arith.constant 1 : index
  %r = scf.for %i = %c10 to %c10b step %c1 iter_args(%a = %init) -> i32 {
    memref.alloca() : memref<i32>  // has side effect, but trip count is 0
    scf.yield %a : i32
  }
  return %r : i32
}
// CHECK-NOT: scf.for
// CHECK: return %[[INIT]]

// -----

// Test: no delete — side-effecting body.
// CHECK-LABEL: func.func @no_delete_side_effect
func.func @no_delete_side_effect(%lb: index, %ub: index, %step: index,
                                  %mem: memref<i32>) {
  %c0 = arith.constant 0 : i32
  scf.for %i = %lb to %ub step %step {
    memref.store %c0, %mem[] : memref<i32>
  }
  return
}
// CHECK: scf.for
// CHECK: memref.store

// -----

// Test: no delete — result is used and loop-variant.
// CHECK-LABEL: func.func @no_delete_used_result
func.func @no_delete_used_result(%lb: index, %ub: index, %step: index, %init: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %r = scf.for %i = %lb to %ub step %step iter_args(%a = %init) -> i32 {
    %x = arith.addi %a, %c1 : i32
    scf.yield %x : i32
  }
  return %r : i32
}
// CHECK: scf.for
// CHECK: arith.addi

// -----

// Test: nested dead loops — inner deleted first, then outer.
// CHECK-LABEL: func.func @nested_dead_loops
func.func @nested_dead_loops(%lb: index, %ub: index, %step: index) {
  %c0 = arith.constant 0 : i32
  scf.for %i = %lb to %ub step %step {
    %r = scf.for %j = %lb to %ub step %step iter_args(%a = %c0) -> i32 {
      %x = arith.addi %a, %a : i32
      scf.yield %x : i32
    }
  }
  return
}
// CHECK-NOT: scf.for
// CHECK: return

// -----

// Test: no iter_args, pure body → deleted.
// CHECK-LABEL: func.func @no_iter_args
func.func @no_iter_args(%lb: index, %ub: index, %step: index) {
  scf.for %i = %lb to %ub step %step {
    %c0 = arith.constant 0 : i32
    %x = arith.addi %c0, %c0 : i32
  }
  return
}
// CHECK-NOT: scf.for
// CHECK: return

// -----

// Test: noop — no loops.
// CHECK-LABEL: func.func @noop
func.func @noop(%x: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %r = arith.addi %x, %c1 : i32
  return %r : i32
}
// CHECK: arith.addi
// CHECK-NEXT: return
