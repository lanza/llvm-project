// RUN: mlir-opt %s --merged-load-store-motion --split-input-file | FileCheck %s
// RUN: mlir-opt %s --merged-load-store-motion='split-footer-block=true' --split-input-file | FileCheck %s --check-prefix=SPLIT

// -----

// Test 1: Two stores writing different values to the same memref in both
// arms of a diamond are sunk to the footer with a block argument.
// CHECK-LABEL: func.func @basic_store_sink
// CHECK-SAME:    (%[[COND:.*]]: i1, %[[V1:.*]]: i32, %[[V2:.*]]: i32, %[[MEM:.*]]: memref<i32>)
// CHECK:         cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    cf.br ^[[BB3:.*]](%[[V1]] : i32)
// CHECK:       ^[[BB2]]:
// CHECK-NEXT:    cf.br ^[[BB3]](%[[V2]] : i32)
// CHECK:       ^[[BB3]](%[[ARG:.*]]: i32):
// CHECK-NEXT:    memref.store %[[ARG]], %[[MEM]][] : memref<i32>
// CHECK-NEXT:    return
// SPLIT-LABEL: func.func @basic_store_sink
// SPLIT:         memref.store
// SPLIT-NOT:     memref.store
func.func @basic_store_sink(%cond: i1, %val1: i32, %val2: i32, %mem: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %val1, %mem[] : memref<i32>
  cf.br ^bb3
^bb2:
  memref.store %val2, %mem[] : memref<i32>
  cf.br ^bb3
^bb3:
  return
}

// -----

// Test 2: Both arms store the SAME value. The store is sunk without adding
// a block argument since the stored value is identical.
// CHECK-LABEL: func.func @same_value_sink
// CHECK-SAME:    (%[[COND:.*]]: i1, %[[VAL:.*]]: i32, %[[MEM:.*]]: memref<i32>)
// CHECK:         cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    cf.br ^[[BB3:.*]]
// CHECK:       ^[[BB2]]:
// CHECK-NEXT:    cf.br ^[[BB3]]
// CHECK:       ^[[BB3]]:
// CHECK-NEXT:    memref.store %[[VAL]], %[[MEM]][] : memref<i32>
// CHECK-NEXT:    return
// SPLIT-LABEL: func.func @same_value_sink
// SPLIT:         memref.store
// SPLIT-NOT:     memref.store
func.func @same_value_sink(%cond: i1, %val: i32, %mem: memref<i32>) {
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

// -----

// Test 3: Stores to different memrefs cannot be matched (alias analysis
// cannot prove must-alias), so no sinking occurs.
// CHECK-LABEL: func.func @no_match_different_locations
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.br
// CHECK:       ^[[BB2:.*]]:
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.br
// CHECK:       ^[[BB3:.*]]:
// CHECK-NEXT:    return
// SPLIT-LABEL: func.func @no_match_different_locations
// SPLIT:       ^{{.*}}:
// SPLIT-NEXT:    memref.store
// SPLIT:       ^{{.*}}:
// SPLIT-NEXT:    memref.store
func.func @no_match_different_locations(%cond: i1, %val: i32, %mem1: memref<i32>, %mem2: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %val, %mem1[] : memref<i32>
  cf.br ^bb3
^bb2:
  memref.store %val, %mem2[] : memref<i32>
  cf.br ^bb3
^bb3:
  return
}

// -----

// Test 4: Triangular CFG (one arm IS the footer). The pass rejects this
// because isDiamondHead requires neither successor to be the footer.
// CHECK-LABEL: func.func @triangle_rejected
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.br
// CHECK:       ^[[BB2:.*]]:
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    return
// SPLIT-LABEL: func.func @triangle_rejected
// SPLIT:       ^{{.*}}:
// SPLIT-NEXT:    memref.store
// SPLIT:       ^{{.*}}:
// SPLIT-NEXT:    memref.store
func.func @triangle_rejected(%cond: i1, %val1: i32, %val2: i32, %mem: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %val1, %mem[] : memref<i32>
  cf.br ^bb2
^bb2:
  memref.store %val2, %mem[] : memref<i32>
  return
}

// -----

// Test 5: Only one arm has a store. No matching pair is found, so no
// sinking occurs.
// CHECK-LABEL: func.func @no_store_in_one_arm
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.br
// CHECK:       ^[[BB2:.*]]:
// CHECK-NEXT:    cf.br
// CHECK:       ^[[BB3:.*]]:
// CHECK-NEXT:    return
// SPLIT-LABEL: func.func @no_store_in_one_arm
// SPLIT:       ^{{.*}}:
// SPLIT-NEXT:    memref.store
func.func @no_store_in_one_arm(%cond: i1, %val: i32, %mem: memref<i32>) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %val, %mem[] : memref<i32>
  cf.br ^bb3
^bb2:
  cf.br ^bb3
^bb3:
  return
}

// -----

// Test 6: A load from the SAME memref after the store acts as a barrier
// preventing the store from being sunk past it.
// CHECK-LABEL: func.func @barrier_load_same_location
// CHECK:         cf.cond_br
// CHECK:         memref.store
// CHECK-NEXT:    memref.load
// CHECK:         memref.store
// CHECK-NEXT:    cf.br
// SPLIT-LABEL: func.func @barrier_load_same_location
// SPLIT:         memref.store
// SPLIT-NEXT:    memref.load
// SPLIT:         memref.store
// SPLIT-NEXT:    cf.br
func.func @barrier_load_same_location(%cond: i1, %val1: i32, %val2: i32, %mem: memref<i32>) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %val1, %mem[] : memref<i32>
  %loaded = memref.load %mem[] : memref<i32>
  cf.br ^bb3(%loaded : i32)
^bb2:
  memref.store %val2, %mem[] : memref<i32>
  cf.br ^bb3(%val2 : i32)
^bb3(%result: i32):
  return %result : i32
}

// -----

// Test 7: A load from a DIFFERENT memref after the store. Under MLIR's
// default conservative alias analysis, this still blocks sinking because
// the two memrefs may alias.
// CHECK-LABEL: func.func @no_barrier_different_location
// CHECK:         cf.cond_br
// CHECK:         memref.store
// CHECK-NEXT:    memref.load
// CHECK:         memref.store
// CHECK-NEXT:    cf.br
// SPLIT-LABEL: func.func @no_barrier_different_location
// SPLIT:         memref.store
// SPLIT-NEXT:    memref.load
// SPLIT:         memref.store
// SPLIT-NEXT:    cf.br
func.func @no_barrier_different_location(%cond: i1, %val1: i32, %val2: i32, %mem1: memref<i32>, %mem2: memref<i32>) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %val1, %mem1[] : memref<i32>
  %loaded = memref.load %mem2[] : memref<i32>
  cf.br ^bb3(%loaded : i32)
^bb2:
  memref.store %val2, %mem1[] : memref<i32>
  cf.br ^bb3(%val2 : i32)
^bb3(%result: i32):
  return %result : i32
}

// -----

// Test 8: Single-block function has no diamond CFG, so the pass is a no-op.
// CHECK-LABEL: func.func @single_block_noop
// CHECK-SAME:    (%[[VAL:.*]]: i32, %[[MEM:.*]]: memref<i32>)
// CHECK-NEXT:    memref.store %[[VAL]], %[[MEM]][] : memref<i32>
// CHECK-NEXT:    return
// SPLIT-LABEL: func.func @single_block_noop
// SPLIT-NEXT:    memref.store
// SPLIT-NEXT:    return
func.func @single_block_noop(%val: i32, %mem: memref<i32>) {
  memref.store %val, %mem[] : memref<i32>
  return
}

// -----

// Test 9: Footer already has block arguments. The new block argument for
// the sunk store's value is appended alongside the existing ones.
// CHECK-LABEL: func.func @existing_block_args
// CHECK-SAME:    (%[[COND:.*]]: i1, %[[V1:.*]]: i32, %[[V2:.*]]: i32, %[[X:.*]]: i32, %[[Y:.*]]: i32, %[[MEM:.*]]: memref<i32>)
// CHECK:         cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    cf.br ^[[BB3:.*]](%[[X]], %[[V1]] : i32, i32)
// CHECK:       ^[[BB2]]:
// CHECK-NEXT:    cf.br ^[[BB3]](%[[Y]], %[[V2]] : i32, i32)
// CHECK:       ^[[BB3]](%[[R0:.*]]: i32, %[[R1:.*]]: i32):
// CHECK-NEXT:    memref.store %[[R1]], %[[MEM]][] : memref<i32>
// CHECK-NEXT:    return %[[R0]] : i32
// SPLIT-LABEL: func.func @existing_block_args
// SPLIT:         memref.store
// SPLIT-NOT:     memref.store
func.func @existing_block_args(%cond: i1, %val1: i32, %val2: i32, %x: i32, %y: i32, %mem: memref<i32>) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  memref.store %val1, %mem[] : memref<i32>
  cf.br ^bb3(%x : i32)
^bb2:
  memref.store %val2, %mem[] : memref<i32>
  cf.br ^bb3(%y : i32)
^bb3(%result: i32):
  return %result : i32
}

// -----

// Test 10: Footer has 3+ predecessors (via a loop back-edge). Sinking is
// rejected because the footer has more than 2 predecessors.
// CHECK-LABEL: func.func @three_pred_footer_no_split
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.br ^[[FOOTER:.*]]
// CHECK:       ^[[BB2:.*]]:
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.br ^[[FOOTER]]
// CHECK:       ^[[FOOTER]]:
// CHECK-NEXT:    cf.cond_br
// SPLIT-LABEL: func.func @three_pred_footer_no_split
// SPLIT:       ^{{.*}}:
// SPLIT-NEXT:    memref.store
// SPLIT:       ^{{.*}}:
// SPLIT-NEXT:    memref.store
func.func @three_pred_footer_no_split(%cond1: i1, %cond2: i1, %val1: i32, %val2: i32, %mem: memref<i32>) {
  cf.cond_br %cond1, ^left, ^right
^left:
  memref.store %val1, %mem[] : memref<i32>
  cf.br ^footer
^right:
  memref.store %val2, %mem[] : memref<i32>
  cf.br ^footer
^footer:
  cf.cond_br %cond2, ^extra, ^end
^extra:
  cf.br ^footer
^end:
  return
}

// -----

// Test 11: LLVM dialect basic store sinking with different values.
// CHECK-LABEL: llvm.func @llvm_basic_sink
// CHECK-SAME:  (%[[COND:.*]]: i1, %[[V1:.*]]: i32, %[[V2:.*]]: i32, %[[P:.*]]: !llvm.ptr)
// CHECK:         llvm.cond_br %[[COND]], ^bb1, ^bb2
// CHECK:       ^bb1:
// CHECK-NEXT:    llvm.br ^bb3(%[[V1]] : i32)
// CHECK:       ^bb2:
// CHECK-NEXT:    llvm.br ^bb3(%[[V2]] : i32)
// CHECK:       ^bb3(%[[SUNK:.*]]: i32):
// CHECK-NEXT:    llvm.store %[[SUNK]], %[[P]] : i32, !llvm.ptr
// CHECK-NEXT:    llvm.return
// SPLIT-LABEL: llvm.func @llvm_basic_sink
// SPLIT:         llvm.store
// SPLIT-NOT:     llvm.store
llvm.func @llvm_basic_sink(%cond: i1, %v1: i32, %v2: i32, %p: !llvm.ptr) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  llvm.store %v1, %p : i32, !llvm.ptr
  llvm.br ^bb3
^bb2:
  llvm.store %v2, %p : i32, !llvm.ptr
  llvm.br ^bb3
^bb3:
  llvm.return
}

// -----

// Test 12: LLVM dialect volatile stores should NOT be sunk.
// CHECK-LABEL: llvm.func @llvm_volatile
// CHECK:       ^bb1:
// CHECK-NEXT:    llvm.store volatile
// CHECK:       ^bb2:
// CHECK-NEXT:    llvm.store volatile
// SPLIT-LABEL: llvm.func @llvm_volatile
// SPLIT:         llvm.store volatile
// SPLIT:         llvm.store volatile
llvm.func @llvm_volatile(%cond: i1, %v1: i32, %v2: i32, %p: !llvm.ptr) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  llvm.store volatile %v1, %p : i32, !llvm.ptr
  llvm.br ^bb3
^bb2:
  llvm.store volatile %v2, %p : i32, !llvm.ptr
  llvm.br ^bb3
^bb3:
  llvm.return
}

// -----

// Test 13: LLVM dialect same value sink (no block arg needed).
// CHECK-LABEL: llvm.func @llvm_same_value
// CHECK:       ^bb3:
// CHECK-NOT:     i32
// CHECK-NEXT:    llvm.store %{{.*}}, %{{.*}} : i32, !llvm.ptr
// CHECK-NEXT:    llvm.return
// SPLIT-LABEL: llvm.func @llvm_same_value
// SPLIT:         llvm.store
// SPLIT-NOT:     llvm.store
llvm.func @llvm_same_value(%cond: i1, %v: i32, %p: !llvm.ptr) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  llvm.store %v, %p : i32, !llvm.ptr
  llvm.br ^bb3
^bb2:
  llvm.store %v, %p : i32, !llvm.ptr
  llvm.br ^bb3
^bb3:
  llvm.return
}
