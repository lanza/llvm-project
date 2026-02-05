; Test that different branch types preserve their correct weight counts across scenarios.
;
; Different branch types have different numbers of weights:
; - Conditional branch: 2 weights (true, false)
; - Switch with 3 cases: 4 weights (default + 3 cases)
;
; This test verifies that each instruction type gets the correct number of weights
; per scenario, with no truncation or padding.
;
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-mixed-weight-counts-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-mixed-weight-counts-steady.proftext -o %t.steady.profdata
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:     -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:     -pgo-primary-scenario=startup \
; RUN:     -S -o %t.out.ll
; RUN: FileCheck %s < %t.out.ll

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; =============================================================================
; Function with a conditional branch (2 successors -> 2 weights per scenario)
; =============================================================================
; The conditional branch should get exactly 2 weights in each scenario's metadata.

define i32 @func_with_branch(i32 %x) {
; CHECK-LABEL: define {{.*}}@func_with_branch
entry:
  %cmp = icmp sgt i32 %x, 0
  br i1 %cmp, label %if.then, label %if.else
; CHECK: br i1 %cmp, label %if.then, label %if.else
; CHECK-SAME: !prof ![[BRANCH_PROF:[0-9]+]]
; CHECK-SAME: !prof.scenario ![[BRANCH_SCENARIO:[0-9]+]]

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

; =============================================================================
; Function with a switch statement (3 cases + default -> 4 weights per scenario)
; =============================================================================
; The switch should get exactly 4 weights in each scenario's metadata.

define i32 @func_with_switch(i32 %x) {
; CHECK-LABEL: define {{.*}}@func_with_switch
entry:
  switch i32 %x, label %sw.default [
    i32 1, label %sw.case1
    i32 2, label %sw.case2
    i32 3, label %sw.case3
  ]
; CHECK: switch i32 %x, label %sw.default [
; CHECK-NEXT:   i32 1, label %sw.case1
; CHECK-NEXT:   i32 2, label %sw.case2
; CHECK-NEXT:   i32 3, label %sw.case3
; CHECK-NEXT: ], !prof ![[SWITCH_PROF:[0-9]+]], !prof.scenario ![[SWITCH_SCENARIO:[0-9]+]]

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

; =============================================================================
; Verify weight count correctness for branches (exactly 2 weights)
; =============================================================================

; Branch primary profile: 2 weights (80 true, 20 false from startup)
; CHECK-DAG: ![[BRANCH_PROF]] = !{!"branch_weights", i32 80, i32 20}

; Branch scenario metadata: startup references ![[BRANCH_PROF]] (same as primary),
; steady has different weights. Both scenarios have exactly 2 weights.
; CHECK-DAG: ![[BRANCH_SCENARIO]] = !{!"startup", ![[BRANCH_PROF]], !"steady", ![[BRANCH_STEADY:[0-9]+]]}

; Steady branch weights: exactly 2 values (30 true, 70 false)
; CHECK-DAG: ![[BRANCH_STEADY]] = !{!"branch_weights", i32 30, i32 70}

; =============================================================================
; Verify weight count correctness for switch (exactly 4 weights)
; =============================================================================

; Switch primary profile: 4 weights (default=10, case1=50, case2=30, case3=10 from startup)
; CHECK-DAG: ![[SWITCH_PROF]] = !{!"branch_weights", i32 10, i32 50, i32 30, i32 10}

; Switch scenario metadata: startup references ![[SWITCH_PROF]] (same as primary),
; steady has different weights. Both scenarios have exactly 4 weights.
; CHECK-DAG: ![[SWITCH_SCENARIO]] = !{!"startup", ![[SWITCH_PROF]], !"steady", ![[SWITCH_STEADY:[0-9]+]]}

; Steady switch weights: exactly 4 values (default=5, case1=15, case2=60, case3=20)
; CHECK-DAG: ![[SWITCH_STEADY]] = !{!"branch_weights", i32 5, i32 15, i32 60, i32 20}
