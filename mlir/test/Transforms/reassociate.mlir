// RUN: mlir-opt %s -reassociate -split-input-file | FileCheck %s

// -----

// Test 1: Constant grouping for addi.
// addi(addi(x, c3), c5) → addi(x, c8)
// CHECK-LABEL: func.func @constant_grouping_addi
// CHECK-SAME:  (%[[X:.*]]: i32)
// CHECK-DAG:   %[[C8:.*]] = arith.constant 8 : i32
// CHECK:       %[[R:.*]] = arith.addi %[[X]], %[[C8]] : i32
// CHECK:       return %[[R]] : i32
func.func @constant_grouping_addi(%x: i32) -> i32 {
  %c3 = arith.constant 3 : i32
  %c5 = arith.constant 5 : i32
  %0 = arith.addi %x, %c3 : i32
  %1 = arith.addi %0, %c5 : i32
  return %1 : i32
}

// -----

// Test 2: Constant grouping for muli.
// muli(muli(x, c3), c5) → muli(x, c15)
// CHECK-LABEL: func.func @constant_grouping_muli
// CHECK-SAME:  (%[[X:.*]]: i32)
// CHECK-DAG:   %[[C15:.*]] = arith.constant 15 : i32
// CHECK:       %[[R:.*]] = arith.muli %[[X]], %[[C15]] : i32
// CHECK:       return %[[R]] : i32
func.func @constant_grouping_muli(%x: i32) -> i32 {
  %c3 = arith.constant 3 : i32
  %c5 = arith.constant 5 : i32
  %0 = arith.muli %x, %c3 : i32
  %1 = arith.muli %0, %c5 : i32
  return %1 : i32
}

// -----

// Test 3: Operand reordering — constant sinks to leaf of the tree.
// addi(addi(c1, x), y) → addi(y, addi(x, c1))
// The tree is restructured so high-rank operands are at the root and constants
// are at the leaves.
// CHECK-LABEL: func.func @operand_reordering
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK-DAG:   %[[C1:.*]] = arith.constant 1 : i32
// CHECK:       %[[INNER:.*]] = arith.addi %[[X]], %[[C1]] : i32
// CHECK:       %[[R:.*]] = arith.addi %[[Y]], %[[INNER]] : i32
// CHECK:       return %[[R]] : i32
func.func @operand_reordering(%x: i32, %y: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %0 = arith.addi %c1, %x : i32
  %1 = arith.addi %0, %y : i32
  return %1 : i32
}

// -----

// Test 4: XOR self-annihilation.
// xori(xori(x, y), x) → y
// CHECK-LABEL: func.func @xor_annihilation
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK:       return %[[Y]] : i32
func.func @xor_annihilation(%x: i32, %y: i32) -> i32 {
  %0 = arith.xori %x, %y : i32
  %1 = arith.xori %0, %x : i32
  return %1 : i32
}

// -----

// Test 5: AND complement annihilation.
// andi(x, xori(x, -1)) → 0
// CHECK-LABEL: func.func @and_complement_annihilation
// CHECK-SAME:  (%[[X:.*]]: i32)
// CHECK:       %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK:       return %[[ZERO]] : i32
func.func @and_complement_annihilation(%x: i32) -> i32 {
  %allones = arith.constant -1 : i32
  %comp = arith.xori %x, %allones : i32
  %0 = arith.andi %x, %comp : i32
  return %0 : i32
}

// -----

// Test 6: OR idempotent — duplicate removal.
// ori(ori(x, y), x) → ori(y, x) (one of the duplicate x's removed)
// CHECK-LABEL: func.func @or_idempotent
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK:       %[[R:.*]] = arith.ori
// CHECK-NOT:   arith.ori
// CHECK:       return %[[R]] : i32
func.func @or_idempotent(%x: i32, %y: i32) -> i32 {
  %0 = arith.ori %x, %y : i32
  %1 = arith.ori %0, %x : i32
  return %1 : i32
}

// -----

// Test 7: Additive annihilation.
// addi(x, subi(0, x)) → 0
// The sub is broken up by pre-canonicalization, then x + (-x) is annihilated.
// Dead code from intermediate transformations may remain.
// CHECK-LABEL: func.func @add_annihilation
// CHECK-SAME:  (%[[X:.*]]: i32)
// CHECK-NOT:   return %[[X]]
// CHECK:       return %{{.*}} : i32
func.func @add_annihilation(%x: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %neg = arith.subi %c0, %x : i32
  %0 = arith.addi %x, %neg : i32
  return %0 : i32
}

// -----

// Test 8: Factor extraction.
// addi(muli(a, b), muli(a, c)) → muli(a, addi(b, c))
// CHECK-LABEL: func.func @factor_extraction
// CHECK-SAME:  (%[[A:.*]]: i32, %[[B:.*]]: i32, %[[C:.*]]: i32)
// CHECK:       arith.addi
// CHECK:       %[[R:.*]] = arith.muli %[[A]]
// CHECK:       return %[[R]] : i32
func.func @factor_extraction(%a: i32, %b: i32, %c: i32) -> i32 {
  %0 = arith.muli %a, %b : i32
  %1 = arith.muli %a, %c : i32
  %2 = arith.addi %0, %1 : i32
  return %2 : i32
}

// -----

// Test 9: FP with fast-math flags — constants should be grouped.
// addf(addf(x, c3), c5) fastmath<reassoc,nsz> → addf(x, c8)
// CHECK-LABEL: func.func @fp_constant_grouping
// CHECK-SAME:  (%[[X:.*]]: f32)
// CHECK-DAG:   %[[C8:.*]] = arith.constant 8.000000e+00 : f32
// CHECK:       %[[R:.*]] = arith.addf %[[X]], %[[C8]] fastmath<reassoc,nsz> : f32
// CHECK:       return %[[R]] : f32
func.func @fp_constant_grouping(%x: f32) -> f32 {
  %c3 = arith.constant 3.0 : f32
  %c5 = arith.constant 5.0 : f32
  %0 = arith.addf %x, %c3 fastmath<reassoc,nsz> : f32
  %1 = arith.addf %0, %c5 fastmath<reassoc,nsz> : f32
  return %1 : f32
}

// -----

// Test 10: FP without flags — should NOT reassociate.
// CHECK-LABEL: func.func @fp_no_flags
// CHECK-SAME:  (%[[X:.*]]: f32)
// CHECK:       %[[C3:.*]] = arith.constant 3.000000e+00 : f32
// CHECK:       %[[C5:.*]] = arith.constant 5.000000e+00 : f32
// CHECK:       %[[T0:.*]] = arith.addf %[[X]], %[[C3]] : f32
// CHECK:       %[[T1:.*]] = arith.addf %[[T0]], %[[C5]] : f32
// CHECK:       return %[[T1]] : f32
func.func @fp_no_flags(%x: f32) -> f32 {
  %c3 = arith.constant 3.0 : f32
  %c5 = arith.constant 5.0 : f32
  %0 = arith.addf %x, %c3 : f32
  %1 = arith.addf %0, %c5 : f32
  return %1 : f32
}

// -----

// Test 11: Long chain with multiple constants.
// a + b + c + 7 + 3 → constants folded and ranked ordering.
// CHECK-LABEL: func.func @long_chain
// CHECK-SAME:  (%[[A:.*]]: i32, %[[B:.*]]: i32, %[[C:.*]]: i32)
// CHECK-DAG:   %[[C10:.*]] = arith.constant 10 : i32
// CHECK-NOT:   arith.constant 7
// CHECK-NOT:   arith.constant 3
func.func @long_chain(%a: i32, %b: i32, %c: i32) -> i32 {
  %c7 = arith.constant 7 : i32
  %c3 = arith.constant 3 : i32
  %0 = arith.addi %a, %c7 : i32
  %1 = arith.addi %0, %b : i32
  %2 = arith.addi %1, %c : i32
  %3 = arith.addi %2, %c3 : i32
  return %3 : i32
}

// -----

// Test 12: Multi-use — intermediate op with multiple uses is not absorbed.
// CHECK-LABEL: func.func @multi_use
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
func.func @multi_use(%x: i32, %y: i32) -> (i32, i32) {
  %c1 = arith.constant 1 : i32
  %0 = arith.addi %x, %y : i32
  %1 = arith.addi %0, %c1 : i32
  // %0 has two uses, so it should not be absorbed into %1's tree.
  return %1, %0 : i32, i32
}

// -----

// Test 13: Identity removal.
// addi(addi(x, y), 0) → addi(x, y) (in some operand order)
// CHECK-LABEL: func.func @identity_removal
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK:       %[[R:.*]] = arith.addi
// CHECK-NOT:   arith.addi
// CHECK:       return %[[R]] : i32
func.func @identity_removal(%x: i32, %y: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %0 = arith.addi %x, %y : i32
  %1 = arith.addi %0, %c0 : i32
  return %1 : i32
}

// -----

// Test 14: Absorber detection.
// muli(muli(x, y), 0) → 0
// CHECK-LABEL: func.func @absorber_detection
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK-DAG:   %[[ZERO:.*]] = arith.constant 0 : i32
// CHECK:       return %[[ZERO]] : i32
func.func @absorber_detection(%x: i32, %y: i32) -> i32 {
  %c0 = arith.constant 0 : i32
  %0 = arith.muli %x, %y : i32
  %1 = arith.muli %0, %c0 : i32
  return %1 : i32
}

// -----

// Test 15: Sub-to-add conversion feeding add chain.
// subi(x, y) + z → the original subi is broken into addi(x, neg(y)), and the
// neg(y) = subi(0, y) remains as the negation.
// CHECK-LABEL: func.func @sub_to_add
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[Z:.*]]: i32)
// CHECK:       arith.addi
// CHECK:       arith.addi
func.func @sub_to_add(%x: i32, %y: i32, %z: i32) -> i32 {
  %0 = arith.subi %x, %y : i32
  %1 = arith.addi %0, %z : i32
  return %1 : i32
}

// -----

// Test 16: Shift-to-mul conversion feeding mul chain.
// shli(x, 2) * y → muli(muli(x, 4), y)
// CHECK-LABEL: func.func @shift_to_mul
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK-NOT:   arith.shli
// CHECK:       arith.muli
func.func @shift_to_mul(%x: i32, %y: i32) -> i32 {
  %c2 = arith.constant 2 : i32
  %0 = arith.shli %x, %c2 : i32
  %1 = arith.muli %0, %y : i32
  return %1 : i32
}

// -----

// Test 17: Single op — operands may be reordered by rank.
// CHECK-LABEL: func.func @single_op
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK:       %[[R:.*]] = arith.addi
// CHECK:       return %[[R]] : i32
func.func @single_op(%x: i32, %y: i32) -> i32 {
  %0 = arith.addi %x, %y : i32
  return %0 : i32
}

// -----

// Test 18: Vector type.
// addi(addi(x, c3), c5) on vector type → addi(x, c8)
// CHECK-LABEL: func.func @vector_type
// CHECK-SAME:  (%[[X:.*]]: vector<4xi32>)
// CHECK-DAG:   %[[C8:.*]] = arith.constant dense<8> : vector<4xi32>
// CHECK:       %[[R:.*]] = arith.addi %[[X]], %[[C8]] : vector<4xi32>
// CHECK:       return %[[R]] : vector<4xi32>
func.func @vector_type(%x: vector<4xi32>) -> vector<4xi32> {
  %c3 = arith.constant dense<3> : vector<4xi32>
  %c5 = arith.constant dense<5> : vector<4xi32>
  %0 = arith.addi %x, %c3 : vector<4xi32>
  %1 = arith.addi %0, %c5 : vector<4xi32>
  return %1 : vector<4xi32>
}

// -----

// Test 19: Duplicate grouping.
// addi(addi(x, x), x) → muli(x, 3)
// CHECK-LABEL: func.func @duplicate_grouping
// CHECK-SAME:  (%[[X:.*]]: i32)
// CHECK-DAG:   %[[C3:.*]] = arith.constant 3 : i32
// CHECK:       %[[R:.*]] = arith.muli %[[X]], %[[C3]] : i32
// CHECK:       return %[[R]] : i32
func.func @duplicate_grouping(%x: i32) -> i32 {
  %0 = arith.addi %x, %x : i32
  %1 = arith.addi %0, %x : i32
  return %1 : i32
}

// -----

// Test 20: Already canonical — the tree structure may be adjusted but the
// functional result is the same.
// CHECK-LABEL: func.func @already_canonical
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK:       arith.addi
// CHECK:       arith.addi
func.func @already_canonical(%x: i32, %y: i32) -> i32 {
  %c1 = arith.constant 1 : i32
  %0 = arith.addi %x, %y : i32
  %1 = arith.addi %0, %c1 : i32
  return %1 : i32
}

// -----

// Test 21: LLVM dialect constant grouping for add.
// llvm.add(llvm.add(x, c1), c2) -> llvm.add(x, llvm.add(c1, c2))
// Constants are grouped together at the leaf of the expression tree.
// CHECK-LABEL: func.func @llvm_constant_grouping_add
// CHECK-SAME:  (%[[X:.*]]: i32)
// CHECK-DAG:   %[[C1:.*]] = llvm.mlir.constant(1 : i32) : i32
// CHECK-DAG:   %[[C2:.*]] = llvm.mlir.constant(2 : i32) : i32
// CHECK:       %[[SUM:.*]] = llvm.add %{{.*}}, %{{.*}} : i32
// CHECK:       %[[R:.*]] = llvm.add %[[X]], %[[SUM]] : i32
// CHECK:       return %[[R]] : i32
func.func @llvm_constant_grouping_add(%arg0: i32) -> i32 {
  %c1 = llvm.mlir.constant(1 : i32) : i32
  %c2 = llvm.mlir.constant(2 : i32) : i32
  %0 = llvm.add %arg0, %c1 : i32
  %1 = llvm.add %0, %c2 : i32
  return %1 : i32
}

// -----

// Test 22: LLVM dialect XOR annihilation.
// llvm.xor(llvm.xor(x, y), x) -> y
// CHECK-LABEL: func.func @llvm_xor_annihilate
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK:       return %[[Y]] : i32
func.func @llvm_xor_annihilate(%arg0: i32, %arg1: i32) -> i32 {
  %0 = llvm.xor %arg0, %arg1 : i32
  %1 = llvm.xor %0, %arg0 : i32
  return %1 : i32
}

// -----

// Test 23: LLVM dialect AND complement annihilation.
// llvm.and(x, llvm.xor(x, -1)) -> 0
// CHECK-LABEL: func.func @llvm_and_complement
// CHECK-SAME:  (%[[X:.*]]: i32)
// CHECK:       %[[ZERO:.*]] = llvm.mlir.constant(0 : i32) : i32
// CHECK:       return %[[ZERO]] : i32
func.func @llvm_and_complement(%arg0: i32) -> i32 {
  %allones = llvm.mlir.constant(-1 : i32) : i32
  %not_a = llvm.xor %arg0, %allones : i32
  %0 = llvm.and %arg0, %not_a : i32
  return %0 : i32
}

// -----

// Test 24: LLVM dialect multiply constant grouping.
// llvm.mul(llvm.mul(x, c3), c4) -> llvm.mul(x, llvm.mul(c3, c4))
// Constants are grouped together at the leaf of the expression tree.
// CHECK-LABEL: func.func @llvm_constant_grouping_mul
// CHECK-SAME:  (%[[X:.*]]: i32)
// CHECK-DAG:   %[[C3:.*]] = llvm.mlir.constant(3 : i32) : i32
// CHECK-DAG:   %[[C4:.*]] = llvm.mlir.constant(4 : i32) : i32
// CHECK:       %[[PROD:.*]] = llvm.mul %{{.*}}, %{{.*}} : i32
// CHECK:       %[[R:.*]] = llvm.mul %[[X]], %[[PROD]] : i32
// CHECK:       return %[[R]] : i32
func.func @llvm_constant_grouping_mul(%arg0: i32) -> i32 {
  %c3 = llvm.mlir.constant(3 : i32) : i32
  %c4 = llvm.mlir.constant(4 : i32) : i32
  %0 = llvm.mul %arg0, %c3 : i32
  %1 = llvm.mul %0, %c4 : i32
  return %1 : i32
}

// -----

// Test 25: LLVM dialect sub-to-add conversion.
// llvm.sub is converted to llvm.add + negation during reassociation.
// CHECK-LABEL: func.func @llvm_sub_to_add
// CHECK-SAME:  (%[[X:.*]]: i32, %[[Y:.*]]: i32)
// CHECK:       llvm.add
// CHECK:       llvm.add
func.func @llvm_sub_to_add(%arg0: i32, %arg1: i32) -> i32 {
  %0 = llvm.add %arg0, %arg1 : i32
  %1 = llvm.sub %0, %arg1 : i32
  return %1 : i32
}
