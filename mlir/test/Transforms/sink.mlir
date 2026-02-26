// RUN: mlir-opt %s --sink --split-input-file -allow-unregistered-dialect | FileCheck %s

// Test 1: Basic sink — a pure op used only in one successor is sunk there.
// CHECK-LABEL: func.func @basic_sink
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         cf.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    return %[[X]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    %[[ADD:.*]] = arith.addi %[[X]], %[[Y]]
// CHECK-NEXT:    return %[[ADD]]
func.func @basic_sink(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = arith.addi %x, %y : i32
  cf.cond_br %cond, ^left, ^right
^left:
  return %x : i32
^right:
  return %add : i32
}

// -----

// Test 2: Diamond sink — op sunk to NCD of uses in diamond pattern.
// The only use is in the join block, so the op is sunk there.
// CHECK-LABEL: func.func @diamond_sink_to_join
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         cf.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    cf.br ^[[JOIN:.*]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    cf.br ^[[JOIN]]
// CHECK:       ^[[JOIN]]:
// CHECK:         arith.addi %[[X]], %[[Y]]
func.func @diamond_sink_to_join(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = arith.addi %x, %y : i32
  cf.cond_br %cond, ^left, ^right
^left:
  cf.br ^join
^right:
  cf.br ^join
^join:
  return %add : i32
}

// -----

// Test 3: Store not sunk — operations that write memory are never moved.
// CHECK-LABEL: func.func @no_sink_store
// CHECK:         memref.store
// CHECK-NEXT:    cf.cond_br
func.func @no_sink_store(%val: i32, %mem: memref<i32>, %cond: i1) {
  memref.store %val, %mem[] : memref<i32>
  cf.cond_br %cond, ^left, ^right
^left:
  return
^right:
  return
}

// -----

// Test 4: Load not sunk past aliasing store — a load that may alias a store
// below it cannot be moved.
// CHECK-LABEL: func.func @no_sink_load_aliased
// CHECK:         memref.load
// CHECK-NEXT:    memref.store
// CHECK-NEXT:    cf.cond_br
func.func @no_sink_load_aliased(%mem: memref<i32>, %val: i32, %cond: i1) -> i32 {
  %v = memref.load %mem[] : memref<i32>
  memref.store %val, %mem[] : memref<i32>
  cf.cond_br %cond, ^left, ^right
^left:
  return %val : i32
^right:
  return %v : i32
}

// -----

// Test 5: Load with store below — default conservative AA (MayAlias) prevents
// sinking the load past the store.
// CHECK-LABEL: func.func @load_with_store_below
// CHECK:         memref.load
// CHECK:         memref.store
// CHECK-NEXT:    cf.cond_br
func.func @load_with_store_below(%mem1: memref<i32>, %mem2: memref<i32>, %val: i32, %cond: i1) -> i32 {
  %v = memref.load %mem1[] : memref<i32>
  memref.store %val, %mem2[] : memref<i32>
  cf.cond_br %cond, ^left, ^right
^left:
  return %val : i32
^right:
  return %v : i32
}

// -----

// Test 6: Do not sink a memory-reading op across a critical edge. The target
// has multiple predecessors (critical edge), and the op reads memory.
// CHECK-LABEL: func.func @no_sink_critical_edge_read
// CHECK:         memref.load
// CHECK-NEXT:    cf.cond_br
func.func @no_sink_critical_edge_read(%mem: memref<i32>, %cond: i1) -> i32 {
  %v = memref.load %mem[] : memref<i32>
  cf.cond_br %cond, ^left, ^right
^left:
  return %v : i32
^right:
  cf.br ^left
}

// -----

// Test 7: Do not sink an op from outside a loop into the loop body.
// The op is used inside the loop, and its NCD is the loop body block.
// Sinking would introduce the op into a loop it isn't already in.
// CHECK-LABEL: func.func @no_sink_into_loop
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         %[[ADD:.*]] = arith.addi %[[X]], %[[Y]]
// CHECK-NEXT:    cf.br
func.func @no_sink_into_loop(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = arith.addi %x, %y : i32
  cf.br ^header
^header:
  cf.cond_br %cond, ^loop_body, ^exit
^loop_body:
  "test.use"(%add) : (i32) -> ()
  cf.br ^header
^exit:
  return %x : i32
}

// -----

// Test 8: Sink within same loop — an op used only in a successor within
// the same loop can be sunk.
// CHECK-LABEL: func.func @sink_within_loop
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         cf.cond_br %[[COND]]
// CHECK:         arith.addi %[[X]], %[[Y]]
// CHECK:         "test.use"
func.func @sink_within_loop(%x: i32, %y: i32, %cond: i1) -> i32 {
  cf.br ^header
^header:
  %add = arith.addi %x, %y : i32
  cf.cond_br %cond, ^body, ^exit
^body:
  "test.use"(%add) : (i32) -> ()
  cf.br ^header
^exit:
  return %x : i32
}

// -----

// Test 9: Sink out of loop — an op in the loop header used only after the
// loop exits. The exit block's unique predecessor is the header, so this
// is not a critical edge and sinking is allowed.
// CHECK-LABEL: func.func @sink_out_of_loop
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         cf.cond_br %[[COND]]
// CHECK:         cf.br
// CHECK:         %[[ADD:.*]] = arith.addi %[[X]], %[[Y]]
// CHECK-NEXT:    return %[[ADD]]
func.func @sink_out_of_loop(%x: i32, %y: i32, %cond: i1) -> i32 {
  cf.br ^header
^header:
  %add = arith.addi %x, %y : i32
  cf.cond_br %cond, ^body, ^exit
^body:
  cf.br ^header
^exit:
  return %add : i32
}

// -----

// Test 10: Terminators are never sunk.
// CHECK-LABEL: func.func @no_sink_terminator
// CHECK:         cf.cond_br
// CHECK-NOT:     cf.cond_br
func.func @no_sink_terminator(%cond: i1) {
  cf.cond_br %cond, ^bb1, ^bb2
^bb1:
  return
^bb2:
  return
}

// -----

// Test 11: Unregistered ops without MemoryEffectOpInterface are conservatively
// treated as writing to memory and are not sunk.
// CHECK-LABEL: func.func @no_sink_unknown_op
// CHECK:         "test.multi_result"
// CHECK-NEXT:    cf.cond_br
func.func @no_sink_unknown_op(%x: i32, %cond: i1) -> i32 {
  %a, %b = "test.multi_result"(%x) : (i32) -> (i32, i32)
  cf.cond_br %cond, ^left, ^right
^left:
  return %x : i32
^right:
  %sum = arith.addi %a, %b : i32
  return %sum : i32
}

// -----

// Test 12: No-use op (dead code) — not sunk. DCE should handle it.
// CHECK-LABEL: func.func @no_sink_all_dead
// CHECK:         arith.addi
// CHECK-NEXT:    cf.cond_br
func.func @no_sink_all_dead(%x: i32, %y: i32, %cond: i1) {
  %add = arith.addi %x, %y : i32
  cf.cond_br %cond, ^left, ^right
^left:
  return
^right:
  return
}

// -----

// Test 13: Iterative sink — sinking one op enables sinking another.
// %mul depends on %add. After %add is sunk to ^right, %mul can also be sunk.
// CHECK-LABEL: func.func @iterative_sink
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         cf.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    return %[[X]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    %[[ADD:.*]] = arith.addi %[[X]], %[[Y]]
// CHECK-NEXT:    %[[MUL:.*]] = arith.muli %[[ADD]], %[[X]]
// CHECK-NEXT:    return %[[MUL]]
func.func @iterative_sink(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = arith.addi %x, %y : i32
  %mul = arith.muli %add, %x : i32
  cf.cond_br %cond, ^left, ^right
^left:
  return %x : i32
^right:
  return %mul : i32
}

// -----

// Test 14: Op with nested region is not sunk (has regions).
// CHECK-LABEL: func.func @no_sink_op_with_region
// CHECK:         "test.region_op"
// CHECK:         cf.cond_br
func.func @no_sink_op_with_region(%x: i32, %cond: i1) -> i32 {
  %r = "test.region_op"(%x) ({
    ^bb0(%arg: i32):
      "test.yield"(%arg) : (i32) -> ()
  }) : (i32) -> i32
  cf.cond_br %cond, ^left, ^right
^left:
  return %x : i32
^right:
  return %r : i32
}

// -----

// Test 15: Single-block region — nothing to do.
// CHECK-LABEL: func.func @single_block_noop
// CHECK:         arith.addi
// CHECK-NEXT:    return
func.func @single_block_noop(%x: i32, %y: i32) -> i32 {
  %add = arith.addi %x, %y : i32
  return %add : i32
}

// -----

// Test 16: Multiple ops sinkable to different blocks.
// CHECK-LABEL: func.func @sink_to_different_blocks
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         cf.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    arith.addi %[[X]], %[[Y]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    arith.muli %[[X]], %[[Y]]
func.func @sink_to_different_blocks(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = arith.addi %x, %y : i32
  %mul = arith.muli %x, %y : i32
  cf.cond_br %cond, ^left, ^right
^left:
  return %add : i32
^right:
  return %mul : i32
}

// -----

// Test 17: Op used in both successors — stays where it is (NCD is the
// current block).
// CHECK-LABEL: func.func @no_sink_used_in_both
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         arith.addi %[[X]], %[[Y]]
// CHECK-NEXT:    cf.cond_br
func.func @no_sink_used_in_both(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = arith.addi %x, %y : i32
  cf.cond_br %cond, ^left, ^right
^left:
  return %add : i32
^right:
  return %add : i32
}

// -----

// Test 18: LLVM dialect ops are sunk correctly.
// CHECK-LABEL: llvm.func @llvm_dialect_sink
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    llvm.return %[[X]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    %[[ADD:.*]] = llvm.add %[[X]], %[[Y]]
// CHECK-NEXT:    llvm.return %[[ADD]]
llvm.func @llvm_dialect_sink(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = llvm.add %x, %y : i32
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %x : i32
^right:
  llvm.return %add : i32
}

// -----

// Test 19: LLVM dialect — llvm.load is sunk to the use block when there
// are no stores below it.
// CHECK-LABEL: llvm.func @llvm_load_sink
// CHECK-SAME:    (%[[PTR:.*]]: !llvm.ptr, %[[COND:.*]]: i1)
// CHECK:         llvm.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    llvm.return %[[COND]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    %[[V:.*]] = llvm.load %[[PTR]]
// CHECK-NEXT:    llvm.return %[[V]]
llvm.func @llvm_load_sink(%ptr: !llvm.ptr, %cond: i1) -> i1 {
  %v = llvm.load %ptr : !llvm.ptr -> i1
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %cond : i1
^right:
  llvm.return %v : i1
}

// -----

// Test 20: LLVM dialect — llvm.store is never sunk (writes memory).
// CHECK-LABEL: llvm.func @llvm_store_no_sink
// CHECK:         llvm.store
// CHECK-NEXT:    llvm.cond_br
llvm.func @llvm_store_no_sink(%val: i32, %ptr: !llvm.ptr, %cond: i1) {
  llvm.store %val, %ptr : i32, !llvm.ptr
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return
^right:
  llvm.return
}

// -----

// Test 21: LLVM dialect — llvm.call is never sunk (no MemoryEffectOpInterface,
// conservatively treated as writing).
// CHECK-LABEL: llvm.func @llvm_call_no_sink
// CHECK:         llvm.call @extern
// CHECK-NEXT:    llvm.cond_br
llvm.func @extern(i32) -> i32
llvm.func @llvm_call_no_sink(%x: i32, %cond: i1) -> i32 {
  %r = llvm.call @extern(%x) : (i32) -> i32
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %x : i32
^right:
  llvm.return %r : i32
}

// -----

// Test 22: LLVM dialect — llvm.load blocked by llvm.store below it (alias).
// CHECK-LABEL: llvm.func @llvm_load_blocked_by_store
// CHECK:         llvm.load
// CHECK-NEXT:    llvm.store
// CHECK-NEXT:    llvm.cond_br
llvm.func @llvm_load_blocked_by_store(%ptr: !llvm.ptr, %val: i32, %cond: i1) -> i32 {
  %v = llvm.load %ptr : !llvm.ptr -> i32
  llvm.store %val, %ptr : i32, !llvm.ptr
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %val : i32
^right:
  llvm.return %v : i32
}

// -----

// Test 23: LLVM dialect — llvm.getelementptr (pure) is sunk.
// CHECK-LABEL: llvm.func @llvm_gep_sink
// CHECK-SAME:    (%[[PTR:.*]]: !llvm.ptr, %[[IDX:.*]]: i64, %[[COND:.*]]: i1)
// CHECK:         llvm.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    llvm.return %[[PTR]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    %[[GEP:.*]] = llvm.getelementptr %[[PTR]][%[[IDX]]]
llvm.func @llvm_gep_sink(%ptr: !llvm.ptr, %idx: i64, %cond: i1) -> !llvm.ptr {
  %gep = llvm.getelementptr %ptr[%idx] : (!llvm.ptr, i64) -> !llvm.ptr, i8
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %ptr : !llvm.ptr
^right:
  llvm.return %gep : !llvm.ptr
}

// -----

// Test 24: LLVM dialect — multiple pure ops sunk to different successors.
// CHECK-LABEL: llvm.func @llvm_multi_sink
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    llvm.add %[[X]], %[[Y]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    llvm.sub %[[X]], %[[Y]]
llvm.func @llvm_multi_sink(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = llvm.add %x, %y : i32
  %sub = llvm.sub %x, %y : i32
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %add : i32
^right:
  llvm.return %sub : i32
}

// -----

// Test 25: LLVM dialect — iterative sink with dependent ops.
// CHECK-LABEL: llvm.func @llvm_iterative_sink
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    llvm.return %[[X]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    %[[ADD:.*]] = llvm.add %[[X]], %[[Y]]
// CHECK-NEXT:    %[[MUL:.*]] = llvm.mul %[[ADD]], %[[X]]
// CHECK-NEXT:    llvm.return %[[MUL]]
llvm.func @llvm_iterative_sink(%x: i32, %y: i32, %cond: i1) -> i32 {
  %add = llvm.add %x, %y : i32
  %mul = llvm.mul %add, %x : i32
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %x : i32
^right:
  llvm.return %mul : i32
}

// -----

// Test 26: LLVM dialect — cast ops (pure) are sunk.
// CHECK-LABEL: llvm.func @llvm_cast_sink
// CHECK-SAME:    (%[[X:.*]]: i32, %[[Y:.*]]: i32, %[[COND:.*]]: i1)
// CHECK:         llvm.cond_br %[[COND]], ^[[LEFT:.*]], ^[[RIGHT:.*]]
// CHECK:       ^[[LEFT]]:
// CHECK-NEXT:    %[[XEXT:.*]] = llvm.sext %[[X]]
// CHECK-NEXT:    llvm.return %[[XEXT]]
// CHECK:       ^[[RIGHT]]:
// CHECK-NEXT:    %[[YEXT:.*]] = llvm.sext %[[Y]]
// CHECK-NEXT:    llvm.return %[[YEXT]]
llvm.func @llvm_cast_sink(%x: i32, %y: i32, %cond: i1) -> i64 {
  %ext = llvm.sext %y : i32 to i64
  %xext = llvm.sext %x : i32 to i64
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %xext : i64
^right:
  llvm.return %ext : i64
}

// -----

// Test 27: LLVM dialect — no sink into loop from outside.
// CHECK-LABEL: llvm.func @llvm_no_sink_into_loop
// CHECK:         %[[ADD:.*]] = llvm.add
// CHECK-NEXT:    llvm.br
llvm.func @use_i32(i32) -> ()
llvm.func @llvm_no_sink_into_loop(%x: i32, %y: i32, %cond: i1) {
  %add = llvm.add %x, %y : i32
  llvm.br ^header
^header:
  llvm.cond_br %cond, ^body, ^exit
^body:
  llvm.call @use_i32(%add) : (i32) -> ()
  llvm.br ^header
^exit:
  llvm.return
}

// -----

// Test 28: LLVM dialect — no sink of load across critical edge (load reads
// memory and target has multiple predecessors).
// CHECK-LABEL: llvm.func @llvm_load_critical_edge
// CHECK:         llvm.load
// CHECK-NEXT:    llvm.cond_br
llvm.func @llvm_load_critical_edge(%ptr: !llvm.ptr, %cond: i1) -> i32 {
  %v = llvm.load %ptr : !llvm.ptr -> i32
  llvm.cond_br %cond, ^left, ^right
^left:
  llvm.return %v : i32
^right:
  llvm.br ^left
}
