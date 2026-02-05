; RUN: llvm-profdata merge %S/Inputs/multi-scenario-no-synthesized-counts.proftext -o %t.profdata
; RUN: opt < %s -passes=pgo-instr-use -pgo-test-profile-file=%t.profdata -pgo-instr-select=true -S | FileCheck %s

; =============================================================================
; COMPREHENSIVE TEST: Verify NO counts are synthesized or invented by PGO
; =============================================================================
;
; This test ensures that multi-scenario PGO ONLY uses counts from actual
; profile data and NEVER:
;   - Synthesizes a count of 1 as a "default"
;   - Creates equal weights (1, 1) as a fallback
;   - Invents any profile data that wasn't collected
;
; Test methodology:
; 1. Use carefully chosen PRIME NUMBERS as profile counts
; 2. These distinctive values are unlikely to be synthesized accidentally
; 3. Every branch weight in the output is verified against expected values
; 4. CHECK-NOT patterns catch any suspicious synthesized patterns
;
; Profile values used (all primes or distinctive):
;   test_branch:      then=701, else=296 (entry=997)
;   test_select:      true=503, false=506 (entry=1009)
;   test_switch:      default=786, case1=307, case2=401, case3=509 (entry=2003)
;   test_complex:     outer_then=1889, outer_else=1112
;                     inner1_then=1013, inner1_else=876
;                     inner2_then=601, inner2_else=511
;                     select_true=409, select_false=703
;   test_multi_select: sel1=2017/2986, sel2=1601/3402, sel3=907/4096 (entry=5003)
;
; =============================================================================

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; =============================================================================
; TEST 1: Simple conditional branch
; Profile: if.then=701, if.else=296, entry=997
; =============================================================================
define i32 @test_branch(i32 %x) {
; CHECK-LABEL: @test_branch(
; CHECK-SAME: !prof ![[BRANCH_ENTRY:[0-9]+]]
entry:
  %cmp = icmp sgt i32 %x, 0
  br i1 %cmp, label %if.then, label %if.else
; CHECK: br i1 %cmp, label %if.then, label %if.else, !prof ![[BRANCH_BW:[0-9]+]]

if.then:
  %add = add i32 %x, 10
  br label %merge

if.else:
  %sub = sub i32 %x, 5
  br label %merge

merge:
  %result = phi i32 [ %add, %if.then ], [ %sub, %if.else ]
  ret i32 %result
}

; =============================================================================
; TEST 2: Select instruction
; Profile: entry=1009, select_true=503, select_false=506
; =============================================================================
define i32 @test_select(i32 %a, i32 %b) {
; CHECK-LABEL: @test_select(
; CHECK-SAME: !prof ![[SELECT_ENTRY:[0-9]+]]
entry:
  %cmp = icmp sgt i32 %a, %b
  %result = select i1 %cmp, i32 %a, i32 %b
; CHECK: %result = select i1 %cmp, i32 %a, i32 %b, !prof ![[SELECT_BW:[0-9]+]]

  ret i32 %result
}

; =============================================================================
; TEST 3: Switch statement with 3 cases + default
; Profile: case1=307, case2=401, case3=509, default=786, entry=2003
; =============================================================================
define i32 @test_switch(i32 %val) {
; CHECK-LABEL: @test_switch(
; CHECK-SAME: !prof ![[SWITCH_ENTRY:[0-9]+]]
entry:
  switch i32 %val, label %sw.default [
    i32 1, label %sw.case1
    i32 2, label %sw.case2
    i32 3, label %sw.case3
  ]
; CHECK: switch i32 %val, label %sw.default [
; CHECK:   i32 1, label %sw.case1
; CHECK:   i32 2, label %sw.case2
; CHECK:   i32 3, label %sw.case3
; CHECK: ], !prof ![[SWITCH_BW:[0-9]+]]

sw.case1:
  br label %sw.end

sw.case2:
  br label %sw.end

sw.case3:
  br label %sw.end

sw.default:
  br label %sw.end

sw.end:
  %r = phi i32 [ 100, %sw.case1 ], [ 200, %sw.case2 ], [ 300, %sw.case3 ], [ 0, %sw.default ]
  ret i32 %r
}

; =============================================================================
; TEST 4: Complex nested control flow with branches and select
; Profile: See proftext comments for detailed counter layout
; =============================================================================
define i32 @test_complex(i32 %a, i32 %b, i32 %c) {
; CHECK-LABEL: @test_complex(
; CHECK-SAME: !prof ![[COMPLEX_ENTRY:[0-9]+]]
entry:
  %outer_cmp = icmp sgt i32 %a, 0
  br i1 %outer_cmp, label %outer.then, label %outer.else
; CHECK: br i1 %outer_cmp, label %outer.then, label %outer.else, !prof ![[COMPLEX_OUTER_BW:[0-9]+]]

outer.then:
  %inner_cmp1 = icmp sgt i32 %b, 10
  br i1 %inner_cmp1, label %inner.then1, label %inner.else1
; CHECK: br i1 %inner_cmp1, label %inner.then1, label %inner.else1, !prof ![[COMPLEX_INNER1_BW:[0-9]+]]

inner.then1:
  %val1 = add i32 %a, 100
  br label %outer.merge

inner.else1:
  %val2 = add i32 %a, 50
  br label %outer.merge

outer.else:
  %inner_cmp2 = icmp sgt i32 %c, 20
  br i1 %inner_cmp2, label %inner.then2, label %inner.else2
; CHECK: br i1 %inner_cmp2, label %inner.then2, label %inner.else2, !prof ![[COMPLEX_INNER2_BW:[0-9]+]]

inner.then2:
  %val3 = sub i32 %a, 100
  br label %select.block

inner.else2:
  %val4 = sub i32 %a, 50
  br label %select.block

select.block:
  %sel_val = phi i32 [ %val3, %inner.then2 ], [ %val4, %inner.else2 ]
  %sel_cmp = icmp slt i32 %b, %c
  %sel_result = select i1 %sel_cmp, i32 %sel_val, i32 0
; CHECK: %sel_result = select i1 %sel_cmp, i32 %sel_val, i32 0, !prof ![[COMPLEX_SELECT_BW:[0-9]+]]
  br label %outer.merge

outer.merge:
  %final = phi i32 [ %val1, %inner.then1 ], [ %val2, %inner.else1 ], [ %sel_result, %select.block ]
  ret i32 %final
}

; =============================================================================
; TEST 5: Multiple selects in sequence
; Profile: entry=5003, sel1_true=2017, sel2_true=1601, sel3_true=907
; =============================================================================
define i32 @test_multi_select(i32 %x, i32 %y, i32 %z) {
; CHECK-LABEL: @test_multi_select(
; CHECK-SAME: !prof ![[MULTI_ENTRY:[0-9]+]]
entry:
  %cmp1 = icmp sgt i32 %x, 0
  %sel1 = select i1 %cmp1, i32 10, i32 20
; CHECK: %sel1 = select i1 %cmp1, i32 10, i32 20, !prof ![[MULTI_SEL1_BW:[0-9]+]]

  %cmp2 = icmp sgt i32 %y, 0
  %sel2 = select i1 %cmp2, i32 30, i32 40
; CHECK: %sel2 = select i1 %cmp2, i32 30, i32 40, !prof ![[MULTI_SEL2_BW:[0-9]+]]

  %cmp3 = icmp sgt i32 %z, 0
  %sel3 = select i1 %cmp3, i32 50, i32 60
; CHECK: %sel3 = select i1 %cmp3, i32 50, i32 60, !prof ![[MULTI_SEL3_BW:[0-9]+]]

  %sum1 = add i32 %sel1, %sel2
  %sum2 = add i32 %sum1, %sel3
  ret i32 %sum2
}

; =============================================================================
; METADATA VERIFICATION
; =============================================================================
; Verify exact branch weights match profile data (no synthesized values)

; test_branch: then=701, else=296, entry=997
; CHECK-DAG: ![[BRANCH_ENTRY]] = !{!"function_entry_count", i64 997}
; CHECK-DAG: ![[BRANCH_BW]] = !{!"branch_weights", i32 701, i32 296}

; test_select: true=503, false=506, entry=1009
; CHECK-DAG: ![[SELECT_ENTRY]] = !{!"function_entry_count", i64 1009}
; CHECK-DAG: ![[SELECT_BW]] = !{!"branch_weights", i32 503, i32 506}

; test_switch: default=786, case1=307, case2=401, case3=509, entry=2003
; CHECK-DAG: ![[SWITCH_ENTRY]] = !{!"function_entry_count", i64 2003}
; CHECK-DAG: ![[SWITCH_BW]] = !{!"branch_weights", i32 786, i32 307, i32 401, i32 509}

; test_complex: outer=1889/1112, inner1=1013/876, inner2=601/511, select=409/703
; CHECK-DAG: ![[COMPLEX_ENTRY]] = !{!"function_entry_count", i64 3001}
; CHECK-DAG: ![[COMPLEX_OUTER_BW]] = !{!"branch_weights", i32 1889, i32 1112}
; CHECK-DAG: ![[COMPLEX_INNER1_BW]] = !{!"branch_weights", i32 1013, i32 876}
; CHECK-DAG: ![[COMPLEX_INNER2_BW]] = !{!"branch_weights", i32 601, i32 511}
; CHECK-DAG: ![[COMPLEX_SELECT_BW]] = !{!"branch_weights", i32 409, i32 703}

; test_multi_select: sel1=2017/2986, sel2=1601/3402, sel3=907/4096, entry=5003
; CHECK-DAG: ![[MULTI_ENTRY]] = !{!"function_entry_count", i64 5003}
; CHECK-DAG: ![[MULTI_SEL1_BW]] = !{!"branch_weights", i32 2017, i32 2986}
; CHECK-DAG: ![[MULTI_SEL2_BW]] = !{!"branch_weights", i32 1601, i32 3402}
; CHECK-DAG: ![[MULTI_SEL3_BW]] = !{!"branch_weights", i32 907, i32 4096}

; =============================================================================
; NEGATIVE CHECKS: Ensure no synthesized/fabricated weights appear
; These patterns would indicate profile data was invented rather than read
; =============================================================================
; CHECK-NOT: !{!"branch_weights", i32 1, i32 1}
; CHECK-NOT: !{!"branch_weights", i32 1, i32 1, i32 1}
; CHECK-NOT: !{!"branch_weights", i32 1, i32 1, i32 1, i32 1}
; CHECK-NOT: !{!"branch_weights", i32 0, i32 0}
