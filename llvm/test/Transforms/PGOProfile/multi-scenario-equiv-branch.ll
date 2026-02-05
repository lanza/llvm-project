; Test that multi-scenario PGO with a single scenario produces IDENTICAL branch
; weight metadata to single-profile PGO mode.
;
; This test verifies that when using multi-scenario PGO with only one scenario,
; the resulting !prof branch_weights metadata is identical to single-profile mode.
; When there's only one scenario, the metadata should be standard !prof, NOT !prof.scenario.

; RUN: llvm-profdata merge %S/Inputs/multi-scenario-equiv-branch.proftext -o %t.profdata

; Single-profile mode
; RUN: opt < %s -passes=pgo-instr-use -pgo-test-profile-file=%t.profdata -S -o %t.single.ll

; Multi-scenario mode with single scenario (must produce identical output)
; RUN: opt < %s -passes=pgo-instr-use -pgo-scenario-profiles=startup:%t.profdata -pgo-primary-scenario=startup -S -o %t.multi.ll

; Verify branch weights are IDENTICAL between single and multi-scenario modes using FileCheck
; RUN: FileCheck %s --check-prefix=SINGLE < %t.single.ll
; RUN: FileCheck %s --check-prefix=MULTI < %t.multi.ll

; Verify outputs are byte-for-byte identical by extracting and comparing branch_weights
; RUN: grep "branch_weights" %t.single.ll | sort > %t.single.weights
; RUN: grep "branch_weights" %t.multi.ll | sort > %t.multi.weights
; RUN: diff %t.single.weights %t.multi.weights

; Verify function_entry_count metadata is identical
; RUN: grep "function_entry_count" %t.single.ll | sort > %t.single.counts
; RUN: grep "function_entry_count" %t.multi.ll | sort > %t.multi.counts
; RUN: diff %t.single.counts %t.multi.counts

; Verify NO !prof.scenario metadata exists (single scenario should use standard !prof)
; RUN: not grep "prof.scenario" %t.single.ll
; RUN: not grep "prof.scenario" %t.multi.ll

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Function with a simple if-else branch
define i32 @test_simple_branch(i32 %x) {
; SINGLE-LABEL: @test_simple_branch
; SINGLE-SAME: !prof ![[SIMPLE_ENTRY:[0-9]+]]
; MULTI-LABEL: @test_simple_branch
; MULTI-SAME: !prof ![[SIMPLE_ENTRY:[0-9]+]]
entry:
  %cmp = icmp sgt i32 %x, 0
  br i1 %cmp, label %if.then, label %if.else
; SINGLE: br i1 %cmp, label %if.then, label %if.else
; SINGLE-SAME: !prof ![[SIMPLE_BR:[0-9]+]]
; MULTI: br i1 %cmp, label %if.then, label %if.else
; MULTI-SAME: !prof ![[SIMPLE_BR:[0-9]+]]

if.then:
  %add = add nsw i32 %x, 10
  br label %if.end

if.else:
  %sub = sub nsw i32 %x, 5
  br label %if.end

if.end:
  %result = phi i32 [ %add, %if.then ], [ %sub, %if.else ]
  ret i32 %result
}

; Function with nested branches
define i32 @test_nested_branch(i32 %x, i32 %y) {
; SINGLE-LABEL: @test_nested_branch
; SINGLE-SAME: !prof ![[NESTED_ENTRY:[0-9]+]]
; MULTI-LABEL: @test_nested_branch
; MULTI-SAME: !prof ![[NESTED_ENTRY:[0-9]+]]
entry:
  %cmp1 = icmp sgt i32 %x, 0
  br i1 %cmp1, label %outer.then, label %outer.else
; SINGLE: br i1 %cmp1, label %outer.then, label %outer.else
; SINGLE-SAME: !prof ![[NESTED_OUTER:[0-9]+]]
; MULTI: br i1 %cmp1, label %outer.then, label %outer.else
; MULTI-SAME: !prof ![[NESTED_OUTER:[0-9]+]]

outer.then:
  %cmp2 = icmp sgt i32 %y, 0
  br i1 %cmp2, label %inner.then, label %inner.else
; SINGLE: br i1 %cmp2, label %inner.then, label %inner.else
; SINGLE-SAME: !prof ![[NESTED_INNER1:[0-9]+]]
; MULTI: br i1 %cmp2, label %inner.then, label %inner.else
; MULTI-SAME: !prof ![[NESTED_INNER1:[0-9]+]]

inner.then:
  %res1 = add nsw i32 %x, %y
  br label %return

inner.else:
  %res2 = sub nsw i32 %x, %y
  br label %return

outer.else:
  %cmp3 = icmp slt i32 %y, 0
  br i1 %cmp3, label %inner2.then, label %inner2.else
; SINGLE: br i1 %cmp3, label %inner2.then, label %inner2.else
; SINGLE-SAME: !prof ![[NESTED_INNER2:[0-9]+]]
; MULTI: br i1 %cmp3, label %inner2.then, label %inner2.else
; MULTI-SAME: !prof ![[NESTED_INNER2:[0-9]+]]

inner2.then:
  %res3 = mul nsw i32 %x, %y
  br label %return

inner2.else:
  %res4 = sdiv i32 %x, 2
  br label %return

return:
  %retval = phi i32 [ %res1, %inner.then ], [ %res2, %inner.else ], [ %res3, %inner2.then ], [ %res4, %inner2.else ]
  ret i32 %retval
}

; Function with switch statement
define i32 @test_switch_branch(i32 %x) {
; SINGLE-LABEL: @test_switch_branch
; SINGLE-SAME: !prof ![[SWITCH_ENTRY:[0-9]+]]
; MULTI-LABEL: @test_switch_branch
; MULTI-SAME: !prof ![[SWITCH_ENTRY:[0-9]+]]
entry:
  switch i32 %x, label %sw.default [
    i32 1, label %sw.case1
    i32 2, label %sw.case2
    i32 3, label %sw.case3
  ]
; SINGLE: ]
; SINGLE-SAME: !prof ![[SWITCH_BR:[0-9]+]]
; MULTI: ]
; MULTI-SAME: !prof ![[SWITCH_BR:[0-9]+]]

sw.case1:
  br label %sw.end

sw.case2:
  br label %sw.end

sw.case3:
  br label %sw.end

sw.default:
  br label %sw.end

sw.end:
  %retval = phi i32 [ 10, %sw.case1 ], [ 20, %sw.case2 ], [ 30, %sw.case3 ], [ 0, %sw.default ]
  ret i32 %retval
}

; Verify exact branch_weights values for SINGLE mode
; SINGLE-DAG: ![[SIMPLE_ENTRY]] = !{!"function_entry_count", i64 1000}
; SINGLE-DAG: ![[SIMPLE_BR]] = !{!"branch_weights", i32 800, i32 200}
; SINGLE-DAG: ![[NESTED_ENTRY]] = !{!"function_entry_count", i64 2000}
; SINGLE-DAG: ![[NESTED_OUTER]] = !{!"branch_weights", i32 1200, i32 800}
; SINGLE-DAG: ![[NESTED_INNER1]] = !{!"branch_weights", i32 900, i32 300}
; SINGLE-DAG: ![[NESTED_INNER2]] = !{!"branch_weights", i32 500, i32 300}
; SINGLE-DAG: ![[SWITCH_ENTRY]] = !{!"function_entry_count", i64 500}
; SINGLE-DAG: ![[SWITCH_BR]] = !{!"branch_weights", i32 50, i32 150, i32 200, i32 100}

; Verify exact branch_weights values for MULTI mode - MUST be identical
; MULTI-DAG: ![[SIMPLE_ENTRY]] = !{!"function_entry_count", i64 1000}
; MULTI-DAG: ![[SIMPLE_BR]] = !{!"branch_weights", i32 800, i32 200}
; MULTI-DAG: ![[NESTED_ENTRY]] = !{!"function_entry_count", i64 2000}
; MULTI-DAG: ![[NESTED_OUTER]] = !{!"branch_weights", i32 1200, i32 800}
; MULTI-DAG: ![[NESTED_INNER1]] = !{!"branch_weights", i32 900, i32 300}
; MULTI-DAG: ![[NESTED_INNER2]] = !{!"branch_weights", i32 500, i32 300}
; MULTI-DAG: ![[SWITCH_ENTRY]] = !{!"function_entry_count", i64 500}
; MULTI-DAG: ![[SWITCH_BR]] = !{!"branch_weights", i32 50, i32 150, i32 200, i32 100}
