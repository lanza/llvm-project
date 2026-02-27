// RUN: mlir-opt %s -float2int -split-input-file | FileCheck %s

// Test: basic uitofp + addf + fptoui → addi
// CHECK-LABEL: func.func @basic_add
func.func @basic_add(%a: i8, %b: i8) -> i32 {
  %af = arith.uitofp %a : i8 to f64
  %bf = arith.uitofp %b : i8 to f64
  %sum = arith.addf %af, %bf : f64
  %result = arith.fptoui %sum : f64 to i32
  return %result : i32
}
// CHECK-NOT: arith.addf
// CHECK: arith.addi
// CHECK-NOT: arith.fptoui

// -----

// Test: sitofp + subf + fptosi → subi
// CHECK-LABEL: func.func @basic_sub
func.func @basic_sub(%a: i8, %b: i8) -> i32 {
  %af = arith.sitofp %a : i8 to f64
  %bf = arith.sitofp %b : i8 to f64
  %diff = arith.subf %af, %bf : f64
  %result = arith.fptosi %diff : f64 to i32
  return %result : i32
}
// CHECK-NOT: arith.subf
// CHECK: arith.subi
// CHECK-NOT: arith.fptosi

// -----

// Test: uitofp + mulf + fptoui → muli
// CHECK-LABEL: func.func @basic_mul
func.func @basic_mul(%a: i8, %b: i8) -> i32 {
  %af = arith.uitofp %a : i8 to f64
  %bf = arith.uitofp %b : i8 to f64
  %prod = arith.mulf %af, %bf : f64
  %result = arith.fptoui %prod : f64 to i32
  return %result : i32
}
// CHECK-NOT: arith.mulf
// CHECK: arith.muli
// CHECK-NOT: arith.fptoui

// -----

// Test: negf → subi(0, x)
// CHECK-LABEL: func.func @basic_neg
func.func @basic_neg(%a: i8) -> i32 {
  %af = arith.sitofp %a : i8 to f64
  %neg = arith.negf %af : f64
  %result = arith.fptosi %neg : f64 to i32
  return %result : i32
}
// CHECK-NOT: arith.negf
// CHECK: arith.subi
// CHECK-NOT: arith.fptosi

// -----

// Test: no_convert_divf — divf breaks the chain.
// CHECK-LABEL: func.func @no_convert_divf
func.func @no_convert_divf(%a: i8, %b: i8) -> i32 {
  %af = arith.uitofp %a : i8 to f64
  %bf = arith.uitofp %b : i8 to f64
  %div = arith.divf %af, %bf : f64
  %result = arith.fptoui %div : f64 to i32
  return %result : i32
}
// CHECK: arith.divf
// CHECK: arith.fptoui

// -----

// Test: no_convert_block_arg — FP block argument prevents conversion.
// CHECK-LABEL: func.func @no_convert_block_arg
func.func @no_convert_block_arg(%a: f64) -> i32 {
  %result = arith.fptosi %a : f64 to i32
  return %result : i32
}
// CHECK: arith.fptosi

// -----

// Test: separate_clusters — Two independent clusters both converted.
// CHECK-LABEL: func.func @separate_clusters
func.func @separate_clusters(%a: i8, %b: i8, %c: i8, %d: i8) -> (i32, i32) {
  %af = arith.uitofp %a : i8 to f64
  %bf = arith.uitofp %b : i8 to f64
  %sum1 = arith.addf %af, %bf : f64
  %r1 = arith.fptoui %sum1 : f64 to i32

  %cf = arith.uitofp %c : i8 to f64
  %df = arith.uitofp %d : i8 to f64
  %sum2 = arith.addf %cf, %df : f64
  %r2 = arith.fptoui %sum2 : f64 to i32

  return %r1, %r2 : i32, i32
}
// CHECK-NOT: arith.addf
// CHECK: arith.addi
// CHECK: arith.addi

// -----

// Test: constant_fp — FP constant 3.0 is an exact integer.
// CHECK-LABEL: func.func @constant_fp
func.func @constant_fp(%a: i8) -> i32 {
  %af = arith.uitofp %a : i8 to f64
  %three = arith.constant 3.0 : f64
  %sum = arith.addf %af, %three : f64
  %result = arith.fptoui %sum : f64 to i32
  return %result : i32
}
// CHECK-NOT: arith.addf
// CHECK: arith.addi

// -----

// Test: non_integer_constant — FP constant 3.5 prevents conversion.
// CHECK-LABEL: func.func @non_integer_constant
func.func @non_integer_constant(%a: i8) -> i32 {
  %af = arith.uitofp %a : i8 to f64
  %half = arith.constant 3.5 : f64
  %sum = arith.addf %af, %half : f64
  %result = arith.fptoui %sum : f64 to i32
  return %result : i32
}
// CHECK: arith.addf
// CHECK: arith.fptoui

// -----

// Test: single_block_noop — No FP-to-int conversions → unchanged.
// CHECK-LABEL: func.func @single_block_noop
func.func @single_block_noop(%x: i32, %c: i32) -> i32 {
  %r = arith.addi %x, %c : i32
  return %r : i32
}
// CHECK: arith.addi
// CHECK-NEXT: return
