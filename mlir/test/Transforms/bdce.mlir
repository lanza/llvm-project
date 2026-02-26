// RUN: mlir-opt %s --bdce --split-input-file | FileCheck %s

// Test 1: Dead or mask — arith.ori with mask that doesn't affect demanded
// low bits is removed. Only low 8 bits are demanded via trunci.
// CHECK-LABEL: func.func @dead_or_mask
// CHECK-SAME:    (%[[X:.*]]: i32)
// CHECK-NOT:     arith.ori
// CHECK:         arith.trunci %[[X]] : i32 to i8
func.func @dead_or_mask(%x: i32) -> i8 {
  %mask = arith.constant 0xFF00 : i32
  %ored = arith.ori %x, %mask : i32
  %trunc = arith.trunci %ored : i32 to i8
  return %trunc : i8
}

// -----

// Test 2: Dead and mask — arith.andi whose mask preserves all demanded bits.
// CHECK-LABEL: func.func @dead_and_mask
// CHECK-SAME:    (%[[X:.*]]: i32)
// CHECK-NOT:     arith.andi
// CHECK:         arith.trunci %[[X]] : i32 to i8
func.func @dead_and_mask(%x: i32) -> i8 {
  %mask = arith.constant 0xFFFF : i32
  %anded = arith.andi %x, %mask : i32
  %trunc = arith.trunci %anded : i32 to i8
  return %trunc : i8
}

// -----

// Test 3: Dead xor mask — arith.xori with high-bit constant removed.
// CHECK-LABEL: func.func @dead_xor_mask
// CHECK-SAME:    (%[[X:.*]]: i32)
// CHECK-NOT:     arith.xori
// CHECK:         arith.trunci %[[X]] : i32 to i8
func.func @dead_xor_mask(%x: i32) -> i8 {
  %mask = arith.constant 0xFF000000 : i32
  %xored = arith.xori %x, %mask : i32
  %trunc = arith.trunci %xored : i32 to i8
  return %trunc : i8
}

// -----

// Test 4: extsi NOT converted — Phase 1 doesn't have KnownBits to determine
// that andi with 0xFF makes extension bits undemanded.
// CHECK-LABEL: func.func @extsi_with_mask
// CHECK:         arith.extsi
func.func @extsi_with_mask(%x: i8) -> i32 {
  %ext = arith.extsi %x : i8 to i32
  %mask = arith.constant 0xFF : i32
  %masked = arith.andi %ext, %mask : i32
  return %masked : i32
}

// -----

// Test 5: extsi stays when sign bits ARE demanded.
// CHECK-LABEL: func.func @extsi_no_convert
// CHECK:         arith.extsi
// CHECK-NOT:     arith.extui
func.func @extsi_no_convert(%x: i8) -> i32 {
  %ext = arith.extsi %x : i8 to i32
  return %ext : i32
}

// -----

// Test 6: Completely dead op removed.
// CHECK-LABEL: func.func @dead_add_removed
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK-NOT:     arith.addi
// CHECK:         return %[[X]]
func.func @dead_add_removed(%x: i32, %y: i32) -> i32 {
  %dead = arith.addi %x, %y : i32
  return %x : i32
}

// -----

// Test 7: Shift demanded bits — shli by 8 means no bits of the ori input
// are demanded (since trunci takes bits 0-7 which are shifted-in zeros).
// The ori is removed and its uses are replaced with zero.
// CHECK-LABEL: func.func @shift_demanded
// CHECK-SAME:    (%[[X:.*]]: i32)
// CHECK-NOT:     arith.ori
// CHECK:         arith.shli
func.func @shift_demanded(%x: i32) -> i8 {
  %high_mask = arith.constant 0xFF000000 : i32
  %ored = arith.ori %x, %high_mask : i32
  %c8 = arith.constant 8 : i32
  %shifted = arith.shli %ored, %c8 : i32
  %trunc = arith.trunci %shifted : i32 to i8
  return %trunc : i8
}

// -----

// Test 8: trunci passes through without issue.
// CHECK-LABEL: func.func @trunc_narrows
// CHECK:         arith.trunci
func.func @trunc_narrows(%x: i32) -> i8 {
  %trunc = arith.trunci %x : i32 to i8
  return %trunc : i8
}

// -----

// Test 9: Side-effecting ops are never removed.
// CHECK-LABEL: func.func @side_effect_preserved
// CHECK:         memref.store
func.func @side_effect_preserved(%val: i32, %mem: memref<i32>) {
  memref.store %val, %mem[] : memref<i32>
  return
}

// -----

// Test 10: Ops with all bits demanded are unchanged.
// CHECK-LABEL: func.func @all_bits_demanded
// CHECK:         arith.addi
func.func @all_bits_demanded(%x: i32, %y: i32) -> i32 {
  %add = arith.addi %x, %y : i32
  return %add : i32
}

// -----

// Test 11: Mul demands only low bits — high-bit ori on operand is dead.
// CHECK-LABEL: func.func @mul_low_bits
// CHECK-NOT:     arith.ori
// CHECK:         arith.muli
func.func @mul_low_bits(%x: i32, %y: i32) -> i8 {
  %high_mask = arith.constant 0xFF000000 : i32
  %ored = arith.ori %x, %high_mask : i32
  %mul = arith.muli %ored, %y : i32
  %trunc = arith.trunci %mul : i32 to i8
  return %trunc : i8
}

// -----

// Test 12: LLVM dialect dead ops are removed.
// CHECK-LABEL: llvm.func @llvm_dead_op
// CHECK-NOT:     llvm.add
// CHECK:         llvm.return %[[X:.*]]
llvm.func @llvm_dead_op(%x: i32, %y: i32) -> i32 {
  %dead = llvm.add %x, %y : i32
  llvm.return %x : i32
}

// -----

// Test 13: Min/max ops preserved when all bits demanded.
// CHECK-LABEL: func.func @minmax_preserved
// CHECK:         arith.maxsi
func.func @minmax_preserved(%x: i32, %y: i32) -> i32 {
  %max = arith.maxsi %x, %y : i32
  return %max : i32
}

// -----

// Test 14: Select preserved when bits are demanded.
// CHECK-LABEL: func.func @select_passthrough
// CHECK:         arith.select
func.func @select_passthrough(%cond: i1, %x: i32, %y: i32) -> i8 {
  %sel = arith.select %cond, %x, %y : i32
  %trunc = arith.trunci %sel : i32 to i8
  return %trunc : i8
}

// -----

// Test 15: shrui demanded bits — ori of low bits is dead when only high
// bits (after shift) are demanded.
// CHECK-LABEL: func.func @shrui_demanded
// CHECK-SAME:    (%[[X:.*]]: i32)
// CHECK-NOT:     arith.ori
// CHECK:         arith.shrui
func.func @shrui_demanded(%x: i32) -> i8 {
  %low_mask = arith.constant 0xFF : i32
  %ored = arith.ori %x, %low_mask : i32
  %c24 = arith.constant 24 : i32
  %shifted = arith.shrui %ored, %c24 : i32
  %trunc = arith.trunci %shifted : i32 to i8
  return %trunc : i8
}
