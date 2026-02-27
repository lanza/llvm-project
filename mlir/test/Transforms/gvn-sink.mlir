// RUN: mlir-opt %s -gvn-sink -split-input-file | FileCheck %s

// -----

// Test: basic_sink - Same pure op in 2 predecessors sunk to successor.
// CHECK-LABEL: func.func @basic_sink
func.func @basic_sink(%cond: i1, %x: i32, %c: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %x, %c : i32
  cf.br ^bb3(%0 : i32)
^bb2:
  %1 = arith.addi %x, %c : i32
  cf.br ^bb3(%1 : i32)
^bb3(%r: i32):
  return %r : i32
}
// CHECK:       cf.cond_br
// CHECK:       cf.br ^[[JOIN:.*]]
// CHECK:       cf.br ^[[JOIN]]
// CHECK:     ^[[JOIN]]:
// CHECK-NEXT:  arith.addi
// CHECK-NEXT:  return

// -----

// Test: different_operands - Same op with different operands → block argument.
// CHECK-LABEL: func.func @different_operands
func.func @different_operands(%cond: i1, %x: i32, %y: i32, %c: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %x, %c : i32
  cf.br ^bb3(%0 : i32)
^bb2:
  %1 = arith.addi %y, %c : i32
  cf.br ^bb3(%1 : i32)
^bb3(%r: i32):
  return %r : i32
}
// One new block arg for the differing operand.
// CHECK:       cf.br ^[[JOIN:.*]]({{.*}} : i32)
// CHECK:       cf.br ^[[JOIN]]({{.*}} : i32)
// CHECK:     ^[[JOIN]]({{.*}}: i32):
// CHECK-NEXT:  arith.addi
// CHECK-NEXT:  return

// -----

// Test: same_operands - Same op with same operands → no block argument.
// CHECK-LABEL: func.func @same_operands
func.func @same_operands(%cond: i1, %x: i32, %c: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %x, %c : i32
  cf.br ^bb3(%0 : i32)
^bb2:
  %1 = arith.addi %x, %c : i32
  cf.br ^bb3(%1 : i32)
^bb3(%r: i32):
  return %r : i32
}
// No block argument needed — operands are the same.
// CHECK:       cf.br ^[[JOIN:.*]]{{$}}
// CHECK:       cf.br ^[[JOIN]]{{$}}
// CHECK:     ^[[JOIN]]:
// CHECK-NEXT:  arith.addi
// CHECK-NEXT:  return

// -----

// Test: chain_sink - Multiple ops sunk as a chain.
// CHECK-LABEL: func.func @chain_sink
func.func @chain_sink(%cond: i1, %x: i32, %y: i32, %c: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %x, %c : i32
  %1 = arith.muli %0, %c : i32
  cf.br ^bb3(%1 : i32)
^bb2:
  %2 = arith.addi %y, %c : i32
  %3 = arith.muli %2, %c : i32
  cf.br ^bb3(%3 : i32)
^bb3(%r: i32):
  return %r : i32
}
// Both addi and muli should be sunk.
// CHECK:     ^[[JOIN:.*]]({{.*}}: i32):
// CHECK-NEXT:  arith.addi
// CHECK-NEXT:  arith.muli
// CHECK-NEXT:  return

// -----

// Test: no_sink_conditional - Predecessors with conditional branches → not sunk.
// CHECK-LABEL: func.func @no_sink_conditional
func.func @no_sink_conditional(%cond: i1, %x: i32, %c: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %x, %c : i32
  cf.cond_br %cond, ^bb3(%0 : i32), ^bb3(%0 : i32)
^bb2:
  %1 = arith.addi %x, %c : i32
  cf.br ^bb3(%1 : i32)
^bb3(%r: i32):
  return %r : i32
}
// ^bb1 has a conditional branch (2 successors), so we can't sink from it.
// CHECK: arith.addi
// CHECK: arith.addi

// -----

// Test: no_sink_different_ops - Different operations → not sunk.
// CHECK-LABEL: func.func @no_sink_different_ops
func.func @no_sink_different_ops(%cond: i1, %x: i32, %c: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %x, %c : i32
  cf.br ^bb3(%0 : i32)
^bb2:
  %1 = arith.muli %x, %c : i32
  cf.br ^bb3(%1 : i32)
^bb3(%r: i32):
  return %r : i32
}
// CHECK: arith.addi
// CHECK: arith.muli

// -----

// Test: no_sink_single_pred - Only one predecessor → nothing to sink.
// CHECK-LABEL: func.func @no_sink_single_pred
func.func @no_sink_single_pred(%x: i32, %c: i32) -> i32 {
  %0 = arith.addi %x, %c : i32
  cf.br ^bb1(%0 : i32)
^bb1(%r: i32):
  return %r : i32
}
// CHECK: arith.addi
// CHECK: cf.br

// -----

// Test: three_predecessors - Sinking from 3 predecessors.
// CHECK-LABEL: func.func @three_predecessors
func.func @three_predecessors(%cond1: i1, %cond2: i1, %x: i32, %c: i32) -> i32 {
  cf.cond_br %cond1, ^a, ^bc
^bc:
  cf.cond_br %cond2, ^b, ^c
^a:
  %va = arith.addi %x, %c : i32
  cf.br ^join(%va : i32)
^b:
  %vb = arith.addi %x, %c : i32
  cf.br ^join(%vb : i32)
^c:
  %vc = arith.addi %x, %c : i32
  cf.br ^join(%vc : i32)
^join(%r: i32):
  return %r : i32
}
// CHECK:     ^[[JOIN:.*]]:
// CHECK:       arith.addi
// CHECK-NEXT:  return

// -----

// Test: cost_model_rejects - Too many new block args → cost negative, not sunk.
// With 2 preds and 2 differing operands: benefit = 1, penalty = 4 → rejected.
// CHECK-LABEL: func.func @cost_model_rejects
func.func @cost_model_rejects(%cond: i1, %a: i32, %b: i32,
                               %d: i32, %e: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %a, %b : i32
  cf.br ^bb3(%0 : i32)
^bb2:
  %1 = arith.addi %d, %e : i32
  cf.br ^bb3(%1 : i32)
^bb3(%r: i32):
  return %r : i32
}
// 2 new block args, 1 removed → net 1. benefit=1, penalty=1 → cost=0 → not sunk.
// CHECK: arith.addi
// CHECK: arith.addi

// -----

// Test: no_sink_regions - Ops with regions not sunk.
// CHECK-LABEL: func.func @no_sink_regions
func.func @no_sink_regions(%cond: i1, %x: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = scf.execute_region -> i32 {
    scf.yield %x : i32
  }
  cf.br ^bb3(%0 : i32)
^bb2:
  %1 = scf.execute_region -> i32 {
    scf.yield %x : i32
  }
  cf.br ^bb3(%1 : i32)
^bb3(%r: i32):
  return %r : i32
}
// CHECK: scf.execute_region
// CHECK: scf.execute_region

// -----

// Test: no_sink_side_effects - Side-effecting ops not sunk.
// CHECK-LABEL: func.func @no_sink_side_effects
func.func @no_sink_side_effects(%cond: i1, %mem: memref<i32>, %val: i32) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %val, %mem[] : memref<i32>
  cf.br ^bb3
^bb2:
  memref.store %val, %mem[] : memref<i32>
  cf.br ^bb3
^bb3:
  return
}
// CHECK: memref.store
// CHECK: memref.store

// -----

// Test: overflow_flags_merged - nsw/nuw flags intersected when merging.
// CHECK-LABEL: func.func @overflow_flags_merged
func.func @overflow_flags_merged(%cond: i1, %x: i32, %c: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %x, %c overflow<nsw, nuw> : i32
  cf.br ^bb3(%0 : i32)
^bb2:
  %1 = arith.addi %x, %c overflow<nsw> : i32
  cf.br ^bb3(%1 : i32)
^bb3(%r: i32):
  return %r : i32
}
// CHECK:     ^[[JOIN:.*]]:
// CHECK:       arith.addi {{.*}} overflow<nsw>
// CHECK-NEXT:  return

// -----

// Test: single_block_noop - Single-block region unchanged.
// CHECK-LABEL: func.func @single_block_noop
func.func @single_block_noop(%x: i32, %c: i32) -> i32 {
  %0 = arith.addi %x, %c : i32
  return %0 : i32
}
// CHECK: arith.addi
// CHECK-NEXT: return

// -----

// Test: iterative - Sinking enables further sinking on next iteration.
// CHECK-LABEL: func.func @iterative
func.func @iterative(%cond: i1, %x: i32, %y: i32, %c: i32) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = arith.addi %x, %c : i32
  %1 = arith.muli %0, %c : i32
  cf.br ^bb3(%1 : i32)
^bb2:
  %2 = arith.addi %y, %c : i32
  %3 = arith.muli %2, %c : i32
  cf.br ^bb3(%3 : i32)
^bb3(%r: i32):
  return %r : i32
}
// Both addi and muli should be sunk.
// CHECK:     ^[[JOIN:.*]]({{.*}}: i32):
// CHECK-NEXT:  arith.addi
// CHECK-NEXT:  arith.muli
// CHECK-NEXT:  return

// -----

// Test: llvm_dialect - LLVM dialect ops sunk correctly.
// CHECK-LABEL: llvm.func @llvm_dialect
llvm.func @llvm_dialect(%cond: i1, %x: i32, %c: i32) -> i32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %0 = llvm.add %x, %c : i32
  llvm.br ^bb3(%0 : i32)
^bb2:
  %1 = llvm.add %x, %c : i32
  llvm.br ^bb3(%1 : i32)
^bb3(%r: i32):
  llvm.return %r : i32
}
// CHECK:       llvm.br ^[[JOIN:.*]]{{$}}
// CHECK:       llvm.br ^[[JOIN]]{{$}}
// CHECK:     ^[[JOIN]]:
// CHECK-NEXT:  llvm.add
// CHECK-NEXT:  llvm.return
