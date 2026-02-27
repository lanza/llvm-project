// RUN: mlir-opt %s -div-rem-pairs -split-input-file | FileCheck %s

// Test: basic signed div/rem pair → rem decomposed to mul+sub.
// CHECK-LABEL: func.func @basic_sdiv_srem
func.func @basic_sdiv_srem(%x: i32, %y: i32) -> (i32, i32) {
  %div = arith.divsi %x, %y : i32
  %rem = arith.remsi %x, %y : i32
  return %div, %rem : i32, i32
}
// CHECK: %[[DIV:.*]] = arith.divsi
// CHECK: %[[MUL:.*]] = arith.muli %[[DIV]]
// CHECK: %[[REM:.*]] = arith.subi %{{.*}}, %[[MUL]]
// CHECK-NOT: arith.remsi
// CHECK: return %[[DIV]], %[[REM]]

// -----

// Test: basic unsigned div/rem pair → rem decomposed.
// CHECK-LABEL: func.func @basic_udiv_urem
func.func @basic_udiv_urem(%x: i32, %y: i32) -> (i32, i32) {
  %div = arith.divui %x, %y : i32
  %rem = arith.remui %x, %y : i32
  return %div, %rem : i32, i32
}
// CHECK: %[[DIV:.*]] = arith.divui
// CHECK: %[[MUL:.*]] = arith.muli %[[DIV]]
// CHECK: %[[REM:.*]] = arith.subi %{{.*}}, %[[MUL]]
// CHECK-NOT: arith.remui
// CHECK: return %[[DIV]], %[[REM]]

// -----

// Test: div dominates rem across blocks → decompose at rem's location.
// CHECK-LABEL: func.func @div_dominates_rem
func.func @div_dominates_rem(%x: i32, %y: i32, %cond: i1) -> i32 {
  %div = arith.divsi %x, %y : i32
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %rem = arith.remsi %x, %y : i32
  return %rem : i32
^bb2:
  return %div : i32
}
// CHECK: arith.divsi
// CHECK-NOT: arith.remsi
// CHECK: arith.muli
// CHECK: arith.subi

// -----

// Test: rem dominates div → div moved before rem, then decompose.
// CHECK-LABEL: func.func @rem_dominates_div
func.func @rem_dominates_div(%x: i32, %y: i32, %cond: i1) -> i32 {
  %rem = arith.remsi %x, %y : i32
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %div = arith.divsi %x, %y : i32
  return %div : i32
^bb2:
  return %rem : i32
}
// The div should be moved before rem, and rem decomposed.
// CHECK: arith.divsi
// CHECK: arith.muli
// CHECK: arith.subi
// CHECK-NOT: arith.remsi

// -----

// Test: different operands → no match.
// CHECK-LABEL: func.func @no_match_different_ops
func.func @no_match_different_ops(%x: i32, %y: i32, %z: i32) -> (i32, i32) {
  %div = arith.divsi %x, %y : i32
  %rem = arith.remsi %x, %z : i32
  return %div, %rem : i32, i32
}
// CHECK: arith.divsi
// CHECK: arith.remsi

// -----

// Test: cross-sign → no match (divsi with remui).
// CHECK-LABEL: func.func @no_match_cross_sign
func.func @no_match_cross_sign(%x: i32, %y: i32) -> (i32, i32) {
  %div = arith.divsi %x, %y : i32
  %rem = arith.remui %x, %y : i32
  return %div, %rem : i32, i32
}
// CHECK: arith.divsi
// CHECK: arith.remui

// -----

// Test: already expanded remainder → no change.
// CHECK-LABEL: func.func @already_expanded
func.func @already_expanded(%x: i32, %y: i32) -> (i32, i32) {
  %div = arith.divsi %x, %y : i32
  %mul = arith.muli %div, %y : i32
  %rem = arith.subi %x, %mul : i32
  return %div, %rem : i32, i32
}
// CHECK: arith.divsi
// CHECK: arith.muli
// CHECK: arith.subi
// CHECK-NOT: arith.remsi

// -----

// Test: multiple independent pairs → both decomposed.
// CHECK-LABEL: func.func @multiple_pairs
func.func @multiple_pairs(%x: i32, %y: i32, %a: i32, %b: i32) -> (i32, i32, i32, i32) {
  %div1 = arith.divsi %x, %y : i32
  %rem1 = arith.remsi %x, %y : i32
  %div2 = arith.divui %a, %b : i32
  %rem2 = arith.remui %a, %b : i32
  return %div1, %rem1, %div2, %rem2 : i32, i32, i32, i32
}
// CHECK: arith.divsi
// CHECK: arith.muli
// CHECK: arith.subi
// CHECK: arith.divui
// CHECK: arith.muli
// CHECK: arith.subi
// CHECK-NOT: arith.remsi
// CHECK-NOT: arith.remui

// -----

// Test: division without remainder → no change.
// CHECK-LABEL: func.func @no_rem
func.func @no_rem(%x: i32, %y: i32) -> i32 {
  %div = arith.divsi %x, %y : i32
  return %div : i32
}
// CHECK: arith.divsi
// CHECK-NOT: arith.muli
// CHECK-NOT: arith.subi
