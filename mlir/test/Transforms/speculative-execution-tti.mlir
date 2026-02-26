// REQUIRES: target=x86{{.*}}

// RUN: mlir-opt %s --speculative-execution='max-speculation-cost=7' --split-input-file | FileCheck %s

// -----

// Test: When llvm.target is present, the TTI-backed cost model is used.
// On x86, the real TTI should report costs that are at least as accurate as
// the static defaults. This test verifies the basic flow: target attribute
// present -> TTI initialized -> costs queried -> correct hoisting decisions.

// Simple integer ops should be hoisted (cost 1 each on x86).
// CHECK-LABEL: llvm.func @tti_int_arith_hoisted
// CHECK:         llvm.add
// CHECK-NEXT:    llvm.sub
// CHECK-NEXT:    llvm.mul
// CHECK-NEXT:    llvm.cond_br
// CHECK:       ^{{.*}}:
// CHECK-NEXT:    llvm.br
module attributes { llvm.target = #llvm.target<triple = "x86_64-unknown-linux-gnu",
                                               chip = "generic"> } {
  llvm.func @tti_int_arith_hoisted(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
    llvm.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %add = llvm.add %arg0, %arg1 : i32
    %sub = llvm.sub %arg0, %arg1 : i32
    %mul = llvm.mul %arg0, %arg1 : i32
    llvm.br ^bb2
  ^bb2:
    llvm.return %arg0 : i32
  }
}

// -----

// Floating-point ops should also be hoisted with default budget (7).
// CHECK-LABEL: llvm.func @tti_fp_arith_hoisted
// CHECK:         llvm.fadd
// CHECK-NEXT:    llvm.fmul
// CHECK-NEXT:    llvm.cond_br
module attributes { llvm.target = #llvm.target<triple = "x86_64-unknown-linux-gnu",
                                               chip = "generic"> } {
  llvm.func @tti_fp_arith_hoisted(%arg0: f64, %arg1: f64, %cond: i1) -> f64 {
    llvm.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %fadd = llvm.fadd %arg0, %arg1 : f64
    %fmul = llvm.fmul %arg0, %arg1 : f64
    llvm.br ^bb2
  ^bb2:
    llvm.return %arg0 : f64
  }
}

// -----

// Cast ops: bitcast should be free (cost 0), zext should be cheap.
// With budget 7, all of these should be hoisted.
// CHECK-LABEL: llvm.func @tti_casts_hoisted
// CHECK:         llvm.bitcast
// CHECK-NEXT:    llvm.zext
// CHECK-NEXT:    llvm.cond_br
module attributes { llvm.target = #llvm.target<triple = "x86_64-unknown-linux-gnu",
                                               chip = "generic"> } {
  llvm.func @tti_casts_hoisted(%arg0: i32, %cond: i1) {
    llvm.cond_br %cond, ^bb1, ^bb2
  ^bb1:
    %bc = llvm.bitcast %arg0 : i32 to f32
    %zext = llvm.zext %arg0 : i32 to i64
    llvm.br ^bb2
  ^bb2:
    llvm.return
  }
}

// -----

// Without llvm.target, the static cost table is used as fallback.
// This should work identically to the basic speculative execution tests.
// CHECK-LABEL: llvm.func @no_target_attr_fallback
// CHECK:         llvm.add
// CHECK-NEXT:    llvm.cond_br
llvm.func @no_target_attr_fallback(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = llvm.add %arg0, %arg1 : i32
  llvm.br ^bb2
^bb2:
  llvm.return %arg0 : i32
}
