// RUN: mlir-opt %s -simple-memory-opt -split-input-file | FileCheck %s

// Test: load-after-load forwarding.
// CHECK-LABEL: func.func @load_after_load
func.func @load_after_load(%mem: memref<10xi32>, %idx: index) -> (i32, i32) {
  %v1 = memref.load %mem[%idx] : memref<10xi32>
  %v2 = memref.load %mem[%idx] : memref<10xi32>
  return %v1, %v2 : i32, i32
}
// Second load should be forwarded to first load's result.
// CHECK: %[[V:.*]] = memref.load
// CHECK-NOT: memref.load
// CHECK: return %[[V]], %[[V]]

// -----

// Test: store-to-load forwarding.
// CHECK-LABEL: func.func @store_to_load
func.func @store_to_load(%mem: memref<10xi32>, %idx: index, %val: i32) -> i32 {
  memref.store %val, %mem[%idx] : memref<10xi32>
  %v = memref.load %mem[%idx] : memref<10xi32>
  return %v : i32
}
// Load should be forwarded to the stored value.
// CHECK: memref.store %[[VAL:.*]], %{{.*}}
// CHECK-NOT: memref.load
// CHECK: return %[[VAL]]

// -----

// Test: dead store elimination.
// CHECK-LABEL: func.func @dead_store
func.func @dead_store(%mem: memref<10xi32>, %idx: index, %v1: i32, %v2: i32) {
  memref.store %v1, %mem[%idx] : memref<10xi32>
  memref.store %v2, %mem[%idx] : memref<10xi32>
  return
}
// First store is dead — killed by the second.
// CHECK: memref.store
// CHECK-NOT: memref.store
// CHECK: return

// -----

// Test: intervening unknown write blocks load forwarding.
// CHECK-LABEL: func.func @intervening_write
func.func @intervening_write(%mem: memref<10xi32>, %idx: index,
                              %mem2: memref<10xi32>, %val: i32) -> (i32, i32) {
  %v1 = memref.load %mem[%idx] : memref<10xi32>
  memref.store %val, %mem2[%idx] : memref<10xi32>  // write to different memref
  %v2 = memref.load %mem[%idx] : memref<10xi32>
  return %v1, %v2 : i32, i32
}
// The intervening store bumps generation, so second load is NOT forwarded.
// CHECK: memref.load
// CHECK: memref.store
// CHECK: memref.load

// -----

// Test: intervening read blocks DSE — but store-to-load forwarding
// removes the read first, enabling DSE.
// CHECK-LABEL: func.func @intervening_read_then_dse
func.func @intervening_read_then_dse(%mem: memref<10xi32>, %idx: index,
                                      %v1: i32, %v2: i32) -> i32 {
  memref.store %v1, %mem[%idx] : memref<10xi32>
  %r = memref.load %mem[%idx] : memref<10xi32>
  memref.store %v2, %mem[%idx] : memref<10xi32>
  return %r : i32
}
// Store-to-load forwards %v1 to the load, removing the load.
// Then DSE kills the first store since no read remains before the second store.
// CHECK: memref.store
// CHECK-NOT: memref.load
// CHECK-NOT: memref.store
// CHECK: return

// -----

// Test: different indices → no forwarding.
// CHECK-LABEL: func.func @different_indices
func.func @different_indices(%mem: memref<10xi32>, %i: index, %j: index) -> (i32, i32) {
  %v1 = memref.load %mem[%i] : memref<10xi32>
  %v2 = memref.load %mem[%j] : memref<10xi32>
  return %v1, %v2 : i32, i32
}
// Different indices: both loads remain.
// CHECK: memref.load
// CHECK: memref.load

// -----

// Test: different memrefs → no forwarding.
// CHECK-LABEL: func.func @different_memrefs
func.func @different_memrefs(%m1: memref<10xi32>, %m2: memref<10xi32>, %idx: index) -> (i32, i32) {
  %v1 = memref.load %m1[%idx] : memref<10xi32>
  %v2 = memref.load %m2[%idx] : memref<10xi32>
  return %v1, %v2 : i32, i32
}
// Different memrefs: both loads remain.
// CHECK: memref.load %{{.*}}[
// CHECK: memref.load %{{.*}}[

// -----

// Test: multi-dimensional memref load forwarding.
// CHECK-LABEL: func.func @multidim
func.func @multidim(%mem: memref<10x20xi32>, %i: index, %j: index) -> (i32, i32) {
  %v1 = memref.load %mem[%i, %j] : memref<10x20xi32>
  %v2 = memref.load %mem[%i, %j] : memref<10x20xi32>
  return %v1, %v2 : i32, i32
}
// CHECK: %[[V:.*]] = memref.load
// CHECK-NOT: memref.load
// CHECK: return %[[V]], %[[V]]

// -----

// Test: no memory ops → unchanged.
// CHECK-LABEL: func.func @noop
func.func @noop(%x: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %r = arith.addi %x, %c1 : i32
  return %r : i32
}
// CHECK: arith.addi
// CHECK-NEXT: return
