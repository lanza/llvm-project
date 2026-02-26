// RUN: mlir-opt %s --speculative-execution --split-input-file | FileCheck %s
// RUN: mlir-opt %s --speculative-execution='max-speculation-cost=2' --split-input-file | FileCheck %s --check-prefix=BUDGET
// RUN: mlir-opt %s --speculative-execution='max-not-hoisted=1' --split-input-file | FileCheck %s --check-prefix=NOTHOIST

// -----

// Test 1: Basic if-then triangle. A pure op in succ0 is hoisted before the
// conditional branch in the predecessor.
// CHECK-LABEL: func.func @if_then_hoist
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    cf.br ^[[BB2]]
// CHECK:       ^[[BB2]]:
func.func @if_then_hoist(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 2: If-else triangle (reversed). A pure op in succ1 is hoisted.
// CHECK-LABEL: func.func @if_else_hoist
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         arith.muli %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    return
// CHECK:       ^[[BB2]]:
// CHECK-NEXT:    cf.br ^[[BB1]]
func.func @if_else_hoist(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  return %arg0 : i32
^bb2:
  %mul = arith.muli %arg0, %arg1 : i32
  cf.br ^bb1
}

// -----

// Test 3: Diamond where one arm is empty (only a terminator) -> effectively a
// triangle. Ops from the non-empty arm are hoisted.
// CHECK-LABEL: func.func @diamond_one_empty
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    cf.br ^[[JOIN:.*]]
// CHECK:       ^[[BB2]]:
// CHECK-NEXT:    cf.br ^[[JOIN]]
// CHECK:       ^[[JOIN]]:
func.func @diamond_one_empty(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  cf.br ^bb3
^bb2:
  %add = arith.addi %arg0, %arg1 : i32
  cf.br ^bb3
^bb3:
  return %arg0 : i32
}

// -----

// Test 4: True diamond (both arms have ops). No hoisting occurs because
// neither arm is empty.
// CHECK-LABEL: func.func @diamond_both_nonempty
// CHECK:         cf.cond_br
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    arith.addi
// CHECK-NEXT:    cf.br
// CHECK:       ^[[BB2:.*]]:
// CHECK-NEXT:    arith.muli
// CHECK-NEXT:    cf.br
func.func @diamond_both_nonempty(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  cf.br ^bb3
^bb2:
  %mul = arith.muli %arg0, %arg1 : i32
  cf.br ^bb3
^bb3:
  return %arg0 : i32
}

// -----

// Test 5: Operand dependency chain. Both ops in the chain are pure, so
// both are hoisted together preserving their order.
// CHECK-LABEL: func.func @operand_dependency
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         %[[ADD:.*]] = arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    arith.muli %[[ADD]], %[[ARG1]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    cf.br ^[[BB2]]
// CHECK:       ^[[BB2]]:
func.func @operand_dependency(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  %mul = arith.muli %add, %arg1 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 6: Op depends on a non-hoistable op (memory effect). Neither can be
// hoisted because the dependency is tainted.
// CHECK-LABEL: func.func @operand_not_hoistable
// CHECK:         cf.cond_br
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    memref.load
// CHECK-NEXT:    arith.addi
// CHECK-NEXT:    cf.br
func.func @operand_not_hoistable(%arg0: i32, %mem: memref<i32>, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %loaded = memref.load %mem[] : memref<i32>
  %add = arith.addi %loaded, %arg0 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 7: Op with memory effects (store) cannot be hoisted. The pure op
// before it can be hoisted since it doesn't depend on the store.
// CHECK-LABEL: func.func @side_effect_blocks
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[MEM:.*]]: memref<i32>, %[[COND:.*]]: i1)
// CHECK:         arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.br ^[[BB2]]
func.func @side_effect_blocks(%arg0: i32, %arg1: i32, %mem: memref<i32>, %cond: i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  memref.store %add, %mem[] : memref<i32>
  cf.br ^bb2
^bb2:
  return
}

// -----

// Test 8: Budget exceeded (using BUDGET prefix with max-speculation-cost=2).
// Three pure ops exceed the cost budget, so nothing is hoisted.
// BUDGET-LABEL: func.func @budget_exceeded
// BUDGET:         cf.cond_br
// BUDGET:       ^[[BB1:.*]]:
// BUDGET-NEXT:    arith.addi
// BUDGET-NEXT:    arith.muli
// BUDGET-NEXT:    arith.subi
// BUDGET-NEXT:    cf.br
func.func @budget_exceeded(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  %mul = arith.muli %add, %arg1 : i32
  %sub = arith.subi %mul, %arg0 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 9: A single non-hoistable op within budget. The pure op is hoisted
// while the non-hoistable (load) stays.
// CHECK-LABEL: func.func @non_hoistable_within_budget
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[MEM:.*]]: memref<i32>, %[[COND:.*]]: i1)
// CHECK:         arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    memref.load
// CHECK-NEXT:    cf.br ^[[BB2]]
func.func @non_hoistable_within_budget(%arg0: i32, %arg1: i32, %mem: memref<i32>, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  %loaded = memref.load %mem[] : memref<i32>
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 10: Self-loop is rejected. Block branches to itself as one successor,
// so no triangle pattern is detected (identical successors).
// CHECK-LABEL: func.func @self_loop_rejected
// CHECK:         cf.cond_br %{{.*}}, ^[[BB1:.*]], ^[[BB1]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    arith.addi
// CHECK-NEXT:    cf.br ^[[BB2:.*]]
func.func @self_loop_rejected(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb1
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 11: LLVM dialect basic integer arithmetic ops are hoisted correctly.
// CHECK-LABEL: llvm.func @llvm_int_arith
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.add %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.sub %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.mul %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_int_arith(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = llvm.add %arg0, %arg1 : i32
  %sub = llvm.sub %arg0, %arg1 : i32
  %mul = llvm.mul %arg0, %arg1 : i32
  llvm.br ^bb2
^bb2:
  llvm.return %arg0 : i32
}

// -----

// Test 12: LLVM dialect bitwise ops are hoisted.
// CHECK-LABEL: llvm.func @llvm_bitwise
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.and %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.or %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.xor %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.shl %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.lshr %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.ashr %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_bitwise(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %and = llvm.and %arg0, %arg1 : i32
  %or = llvm.or %arg0, %arg1 : i32
  %xor = llvm.xor %arg0, %arg1 : i32
  %shl = llvm.shl %arg0, %arg1 : i32
  %lshr = llvm.lshr %arg0, %arg1 : i32
  %ashr = llvm.ashr %arg0, %arg1 : i32
  llvm.br ^bb2
^bb2:
  llvm.return %arg0 : i32
}

// -----

// Test 13: LLVM dialect floating-point ops are hoisted.
// fadd, fsub, fmul, fneg cost 1 each = 4 total (within budget 7).
// fdiv and frem cost 4 each (TCC_Expensive), so they must be in a separate
// test to avoid exceeding the budget.
// CHECK-LABEL: llvm.func @llvm_fp_arith
// CHECK-SAME:    (%[[ARG0:.*]]: f32, %[[ARG1:.*]]: f32, %[[COND:.*]]: i1)
// CHECK:         llvm.fadd %[[ARG0]], %[[ARG1]] : f32
// CHECK-NEXT:    llvm.fsub %[[ARG0]], %[[ARG1]] : f32
// CHECK-NEXT:    llvm.fmul %[[ARG0]], %[[ARG1]] : f32
// CHECK-NEXT:    llvm.fneg %[[ARG0]] : f32
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_fp_arith(%arg0: f32, %arg1: f32, %cond: i1) -> f32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %fadd = llvm.fadd %arg0, %arg1 : f32
  %fsub = llvm.fsub %arg0, %arg1 : f32
  %fmul = llvm.fmul %arg0, %arg1 : f32
  %fneg = llvm.fneg %arg0 : f32
  llvm.br ^bb2
^bb2:
  llvm.return %arg0 : f32
}

// -----

// Test 14: LLVM dialect comparisons are hoisted.
// CHECK-LABEL: llvm.func @llvm_cmp
// CHECK-SAME:    (%[[IARG0:.*]]: i32, %[[IARG1:.*]]: i32, %[[FARG0:.*]]: f32, %[[FARG1:.*]]: f32, %[[COND:.*]]: i1)
// CHECK:         llvm.icmp "eq" %[[IARG0]], %[[IARG1]] : i32
// CHECK-NEXT:    llvm.fcmp "oeq" %[[FARG0]], %[[FARG1]] : f32
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_cmp(%iarg0: i32, %iarg1: i32, %farg0: f32, %farg1: f32, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %icmp = llvm.icmp "eq" %iarg0, %iarg1 : i32
  %fcmp = llvm.fcmp "oeq" %farg0, %farg1 : f32
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 15: LLVM dialect cast ops are hoisted.
// CHECK-LABEL: llvm.func @llvm_casts
// CHECK-SAME:    (%[[I32:.*]]: i32, %[[I64:.*]]: i64, %[[F32:.*]]: f32, %[[F64:.*]]: f64, %[[COND:.*]]: i1)
// CHECK:         llvm.trunc %[[I64]] : i64 to i32
// CHECK-NEXT:    llvm.zext %[[I32]] : i32 to i64
// CHECK-NEXT:    llvm.sext %[[I32]] : i32 to i64
// CHECK-NEXT:    llvm.fptoui %[[F32]] : f32 to i32
// CHECK-NEXT:    llvm.fptosi %[[F32]] : f32 to i32
// CHECK-NEXT:    llvm.uitofp %[[I32]] : i32 to f32
// CHECK-NEXT:    llvm.sitofp %[[I32]] : i32 to f32
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_casts(%i32: i32, %i64: i64, %f32: f32, %f64: f64, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %trunc = llvm.trunc %i64 : i64 to i32
  %zext = llvm.zext %i32 : i32 to i64
  %sext = llvm.sext %i32 : i32 to i64
  %fptoui = llvm.fptoui %f32 : f32 to i32
  %fptosi = llvm.fptosi %f32 : f32 to i32
  %uitofp = llvm.uitofp %i32 : i32 to f32
  %sitofp = llvm.sitofp %i32 : i32 to f32
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 16: LLVM dialect float size casts and pointer casts are hoisted.
// CHECK-LABEL: llvm.func @llvm_fp_and_ptr_casts
// CHECK-SAME:    (%[[F32:.*]]: f32, %[[F64:.*]]: f64, %[[PTR:.*]]: !llvm.ptr, %[[I64:.*]]: i64, %[[COND:.*]]: i1)
// CHECK:         llvm.fpext %[[F32]] : f32 to f64
// CHECK-NEXT:    llvm.fptrunc %[[F64]] : f64 to f32
// CHECK-NEXT:    llvm.ptrtoint %[[PTR]] : !llvm.ptr to i64
// CHECK-NEXT:    llvm.inttoptr %[[I64]] : i64 to !llvm.ptr
// CHECK-NEXT:    llvm.addrspacecast %[[PTR]] : !llvm.ptr to !llvm.ptr<1>
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_fp_and_ptr_casts(%f32: f32, %f64: f64, %ptr: !llvm.ptr, %i64: i64, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %fpext = llvm.fpext %f32 : f32 to f64
  %fptrunc = llvm.fptrunc %f64 : f64 to f32
  %ptrtoint = llvm.ptrtoint %ptr : !llvm.ptr to i64
  %inttoptr = llvm.inttoptr %i64 : i64 to !llvm.ptr
  %addrspacecast = llvm.addrspacecast %ptr : !llvm.ptr to !llvm.ptr<1>
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 17: LLVM dialect GEP, select, and freeze are hoisted.
// CHECK-LABEL: llvm.func @llvm_gep_select_freeze
// CHECK-SAME:    (%[[PTR:.*]]: !llvm.ptr, %[[IDX:.*]]: i64, %[[VAL0:.*]]: i32, %[[VAL1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.getelementptr %[[PTR]][%[[IDX]]] : (!llvm.ptr, i64) -> !llvm.ptr, i8
// CHECK-NEXT:    llvm.select %[[COND]], %[[VAL0]], %[[VAL1]] : i1, i32
// CHECK-NEXT:    llvm.freeze %[[VAL0]] : i32
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_gep_select_freeze(%ptr: !llvm.ptr, %idx: i64, %val0: i32, %val1: i32, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %gep = llvm.getelementptr %ptr[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  %sel = llvm.select %cond, %val0, %val1 : i1, i32
  %frz = llvm.freeze %val0 : i32
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 18: LLVM dialect vector ops are hoisted.
// CHECK-LABEL: llvm.func @llvm_vector_ops
// CHECK-SAME:    (%[[VEC:.*]]: vector<4xi32>, %[[VAL:.*]]: i32, %[[IDX:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.extractelement %[[VEC]][%[[IDX]] : i32] : vector<4xi32>
// CHECK-NEXT:    llvm.insertelement %[[VAL]], %[[VEC]][%[[IDX]] : i32] : vector<4xi32>
// CHECK-NEXT:    llvm.shufflevector %[[VEC]], %[[VEC]] [0, 1, 2, 3] : vector<4xi32>
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_vector_ops(%vec: vector<4xi32>, %val: i32, %idx: i32, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %extract = llvm.extractelement %vec[%idx : i32] : vector<4xi32>
  %insert = llvm.insertelement %val, %vec[%idx : i32] : vector<4xi32>
  %shuffle = llvm.shufflevector %vec, %vec [0, 1, 2, 3] : vector<4xi32>
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 19: LLVM dialect aggregate ops (extractvalue, insertvalue) are hoisted.
// CHECK-LABEL: llvm.func @llvm_aggregate_ops
// CHECK-SAME:    (%[[AGG:.*]]: !llvm.struct<(i32, f32)>, %[[VAL:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.extractvalue %[[AGG]][0] : !llvm.struct<(i32, f32)>
// CHECK-NEXT:    llvm.insertvalue %[[VAL]], %[[AGG]][0] : !llvm.struct<(i32, f32)>
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_aggregate_ops(%agg: !llvm.struct<(i32, f32)>, %val: i32, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %extract = llvm.extractvalue %agg[0] : !llvm.struct<(i32, f32)>
  %insert = llvm.insertvalue %val, %agg[0] : !llvm.struct<(i32, f32)>
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 20: LLVM dialect load is NOT hoisted (memory effect).
// CHECK-LABEL: llvm.func @llvm_load_not_hoisted
// CHECK:         llvm.cond_br
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    llvm.load
// CHECK-NEXT:    llvm.br
llvm.func @llvm_load_not_hoisted(%ptr: !llvm.ptr, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %val = llvm.load %ptr : !llvm.ptr -> i32
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 21: LLVM dialect store is NOT hoisted (memory effect).
// CHECK-LABEL: llvm.func @llvm_store_not_hoisted
// CHECK:         llvm.cond_br
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    llvm.store
// CHECK-NEXT:    llvm.br
llvm.func @llvm_store_not_hoisted(%val: i32, %ptr: !llvm.ptr, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  llvm.store %val, %ptr : i32, !llvm.ptr
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 22: LLVM dialect call is NOT hoisted (no speculatability interface).
// CHECK-LABEL: llvm.func @llvm_call_not_hoisted
// CHECK:         llvm.cond_br
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    llvm.call @external
// CHECK-NEXT:    llvm.br
llvm.func @external() -> i32
llvm.func @llvm_call_not_hoisted(%cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %r = llvm.call @external() : () -> i32
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 23: Source block has only a terminator. Nothing to hoist.
// CHECK-LABEL: func.func @already_empty
// CHECK:         cf.cond_br %{{.*}}, ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    cf.br ^[[BB2]]
// CHECK:       ^[[BB2]]:
// CHECK-NEXT:    return
func.func @already_empty(%cond: i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  cf.br ^bb2
^bb2:
  return
}

// -----

// Test 24: Multiple ops hoisted, all pure, verifying order preservation.
// CHECK-LABEL: func.func @multiple_ops_hoisted
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         %[[ADD:.*]] = arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    arith.muli %[[ADD]], %[[ARG0]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    cf.br ^[[BB2]]
func.func @multiple_ops_hoisted(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  %mul = arith.muli %add, %arg0 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 25: Terminator counts as not-hoisted (matching LLVM).
// With max-not-hoisted=1, the terminator consumes the budget, so even
// zero non-hoistable payload ops would be at the limit. A single
// non-hoistable payload op pushes it over.
// NOTHOIST-LABEL: func.func @terminator_counts_as_not_hoisted
// NOTHOIST:         cf.cond_br
// NOTHOIST:       ^[[BB1:.*]]:
// NOTHOIST-NEXT:    arith.addi
// NOTHOIST-NEXT:    memref.load
// NOTHOIST-NEXT:    cf.br
func.func @terminator_counts_as_not_hoisted(%arg0: i32, %arg1: i32, %mem: memref<i32>, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  %loaded = memref.load %mem[] : memref<i32>
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 26: Diamond back-edge rejected. Both arms branch back to the header
// block, forming a loop. No hoisting should occur.
// CHECK-LABEL: func.func @diamond_back_edge_rejected
// CHECK:         cf.cond_br
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    arith.addi
// CHECK-NEXT:    cf.br ^{{.*}}
// CHECK:       ^[[BB2:.*]]:
// CHECK-NEXT:    cf.br ^{{.*}}
func.func @diamond_back_edge_rejected(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  cf.br ^bb0
^bb2:
  cf.br ^bb0
^bb0:
  cf.cond_br %cond, ^bb1, ^bb2
}

// -----

// Test 27: Hoistable op independent of non-hoistable op. The arith.addi
// doesn't depend on the load, so it can be hoisted even though the load
// stays behind.
// CHECK-LABEL: func.func @hoist_if_not_past_def
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[MEM:.*]]: memref<i32>, %[[COND:.*]]: i1)
// CHECK:         arith.addi %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    memref.load
// CHECK-NEXT:    cf.br ^[[BB2]]
func.func @hoist_if_not_past_def(%arg0: i32, %arg1: i32, %mem: memref<i32>, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %loaded = memref.load %mem[] : memref<i32>
  %add = arith.addi %arg0, %arg1 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 28: LLVM dialect with dependency chain - ops with dependencies are
// hoisted together maintaining order.
// CHECK-LABEL: llvm.func @llvm_dependency_chain
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         %[[ADD:.*]] = llvm.add %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    %[[MUL:.*]] = llvm.mul %[[ADD]], %[[ARG1]] : i32
// CHECK-NEXT:    llvm.xor %[[MUL]], %[[ARG0]] : i32
// CHECK-NEXT:    llvm.cond_br %[[COND]], ^[[BB1:.*]], ^[[BB2:.*]]
// CHECK:       ^[[BB1]]:
// CHECK-NEXT:    llvm.br ^[[BB2]]
llvm.func @llvm_dependency_chain(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = llvm.add %arg0, %arg1 : i32
  %mul = llvm.mul %add, %arg1 : i32
  %xor = llvm.xor %mul, %arg0 : i32
  llvm.br ^bb2
^bb2:
  llvm.return %arg0 : i32
}

// -----

// Test 29: Block with only non-hoistable ops (all side-effecting).
// Nothing is hoisted (totalCost == 0 early return).
// CHECK-LABEL: func.func @all_non_hoistable
// CHECK:         cf.cond_br
// CHECK:       ^[[BB1:.*]]:
// CHECK-NEXT:    memref.load
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.br
func.func @all_non_hoistable(%val: i32, %mem: memref<i32>, %cond: i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %loaded = memref.load %mem[] : memref<i32>
  memref.store %val, %mem[] : memref<i32>
  cf.br ^bb2
^bb2:
  return
}

// -----

// Test 30: Block where predecessor branches to itself. Reject because
// &block == succ0.
// CHECK-LABEL: func.func @block_self_loop
// CHECK:         cf.br
// CHECK:         arith.addi
// CHECK-NEXT:    cf.cond_br
func.func @block_self_loop(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.br ^bb1
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  cf.cond_br %cond, ^bb1, ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 31: Op using a block argument of the source block cannot be hoisted.
// Block arguments are the MLIR equivalent of PHI nodes. Since the block
// argument is only defined within the source block, hoisting would violate
// SSA dominance.
// CHECK-LABEL: func.func @block_arg_not_hoisted
// CHECK:         cf.cond_br
// CHECK:       ^[[BB1:.*]]({{.*}}):
// CHECK-NEXT:    arith.addi
// CHECK-NEXT:    cf.br
func.func @block_arg_not_hoisted(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1(%arg0 : i32), ^bb2
^bb1(%phi: i32):
  %add = arith.addi %phi, %arg1 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 32: Op that does NOT use block arguments CAN be hoisted from a block
// that has block arguments. Only the block-arg-dependent ops stay.
// CHECK-LABEL: func.func @block_arg_independent_hoisted
// CHECK-SAME:    (%[[ARG0:.*]]: i32, %[[ARG1:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         arith.muli %[[ARG0]], %[[ARG1]] : i32
// CHECK-NEXT:    cf.cond_br %[[COND]], ^[[BB1:.*]](%[[ARG0]] : i32), ^[[BB2:.*]]
// CHECK:       ^[[BB1]]({{.*}}):
// CHECK-NEXT:    arith.addi
// CHECK-NEXT:    cf.br ^[[BB2]]
func.func @block_arg_independent_hoisted(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1(%arg0 : i32), ^bb2
^bb1(%phi: i32):
  %mul = arith.muli %arg0, %arg1 : i32
  %add = arith.addi %phi, %arg1 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 33: LLVM dialect with block arguments - op using block arg stays.
// CHECK-LABEL: llvm.func @llvm_block_arg_not_hoisted
// CHECK:         llvm.cond_br
// CHECK:       ^[[BB1:.*]]({{.*}}):
// CHECK-NEXT:    llvm.add
// CHECK-NEXT:    llvm.br
llvm.func @llvm_block_arg_not_hoisted(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  llvm.cond_br %cond, ^bb1(%arg0 : i32), ^bb2
^bb1(%phi: i32):
  %add = llvm.add %phi, %arg1 : i32
  llvm.br ^bb2
^bb2:
  llvm.return %arg0 : i32
}

// -----

// Test 34: Op uses block argument transitively (depends on op that uses
// block arg). Neither should be hoisted.
// CHECK-LABEL: func.func @block_arg_transitive_dep
// CHECK:         cf.cond_br
// CHECK:       ^[[BB1:.*]]({{.*}}):
// CHECK-NEXT:    arith.addi
// CHECK-NEXT:    arith.muli
// CHECK-NEXT:    cf.br
func.func @block_arg_transitive_dep(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1(%arg0 : i32), ^bb2
^bb1(%phi: i32):
  %add = arith.addi %phi, %arg1 : i32
  %mul = arith.muli %add, %arg1 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 35: Cost model differentiates between cheap and expensive ops.
// With max-speculation-cost=2, two adds (cost 1 each = 2 total) fit the
// budget, so they ARE hoisted.
// BUDGET-LABEL: func.func @cheap_ops_hoisted
// BUDGET:         arith.addi
// BUDGET-NEXT:    arith.addi
// BUDGET-NEXT:    cf.cond_br
func.func @cheap_ops_hoisted(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add1 = arith.addi %arg0, %arg1 : i32
  %add2 = arith.addi %add1, %arg0 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 36: Cost model returns Free (0) for bitcasts and constants.
// Free ops don't consume speculation budget, so even with a tight budget
// they don't prevent hoisting.
// BUDGET-LABEL: llvm.func @free_ops_no_cost
// BUDGET:         llvm.bitcast
// BUDGET-NEXT:    llvm.freeze
// BUDGET-NEXT:    llvm.cond_br
llvm.func @free_ops_no_cost(%arg0: i32, %cond: i1) {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %bc = llvm.bitcast %arg0 : i32 to f32
  %frz = llvm.freeze %arg0 : i32
  llvm.br ^bb2
^bb2:
  llvm.return
}

// -----

// Test 37: Non-speculatable ops (like divui) are not hoisted regardless of
// cost. The pure add IS hoisted (cost 1 within budget), while divui stays
// because isPure returns false for it (division by zero is UB).
// BUDGET-LABEL: func.func @non_speculatable_stays
// BUDGET:         arith.addi
// BUDGET-NEXT:    cf.cond_br
// BUDGET:       ^{{.*}}:
// BUDGET-NEXT:    arith.divui
// BUDGET-NEXT:    cf.br
func.func @non_speculatable_stays(%arg0: i32, %arg1: i32, %cond: i1) -> i32 {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  %add = arith.addi %arg0, %arg1 : i32
  %div = arith.divui %add, %arg1 : i32
  cf.br ^bb2
^bb2:
  return %arg0 : i32
}

// -----

// Test 38: FP division costs 4 (TCC_Expensive), matching LLVM's
// TargetTransformInfoImplBase. A single fdiv (cost 4) fits the default
// budget of 7, so it IS hoisted.
// CHECK-LABEL: llvm.func @fdiv_expensive_but_fits_budget
// CHECK:         llvm.fdiv
// CHECK-NEXT:    llvm.cond_br
llvm.func @fdiv_expensive_but_fits_budget(%arg0: f32, %arg1: f32, %cond: i1) -> f32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %div = llvm.fdiv %arg0, %arg1 : f32
  llvm.br ^bb2
^bb2:
  llvm.return %arg0 : f32
}

// -----

// Test 39: With max-speculation-cost=2, fdiv (cost 4) exceeds the budget,
// so nothing is hoisted.
// BUDGET-LABEL: llvm.func @fdiv_exceeds_tight_budget
// BUDGET:         llvm.cond_br
// BUDGET:       ^{{.*}}:
// BUDGET-NEXT:    llvm.fdiv
// BUDGET-NEXT:    llvm.br
llvm.func @fdiv_exceeds_tight_budget(%arg0: f32, %arg1: f32, %cond: i1) -> f32 {
  llvm.cond_br %cond, ^bb1, ^bb2
^bb1:
  %div = llvm.fdiv %arg0, %arg1 : f32
  llvm.br ^bb2
^bb2:
  llvm.return %arg0 : f32
}
