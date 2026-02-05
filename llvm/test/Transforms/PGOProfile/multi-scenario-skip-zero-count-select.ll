; Test that multi-scenario PGO skips select instructions with zero counts in a scenario.
;
; When a select instruction has all-zero counts (MaxCount == 0) in a scenario,
; that scenario should be SKIPPED and not get !prof.scenario metadata with fake weights.
; This is consistent with single-profile behavior where zero-count selects don't get !prof metadata.
;
; The steady profile has all-zero counts, so it should be skipped for the select,
; branch, and function entry count's !prof.scenario metadata.

; RUN: llvm-profdata merge %S/Inputs/multi-scenario-zero-select-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-zero-select-steady.proftext -o %t.steady.profdata

; Run with multi-scenario profiles: startup has real counts, steady has all zeros
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:     -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:     -pgo-primary-scenario=startup \
; RUN:     -pgo-instr-select=true -S | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define i32 @test_select(i32 %n) {
; CHECK-LABEL: define i32 @test_select(i32 %n)
; CHECK-SAME: !prof ![[ENTRY_COUNT:[0-9]+]]
; CHECK-SAME: !prof.scenario ![[FUNC_SCENARIO:[0-9]+]]
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop ]
  %sum = phi i32 [ 0, %entry ], [ %add, %loop ]
  %cmp.select = icmp sgt i32 %sum, 10
  ; The select should get !prof metadata from the primary profile (startup),
  ; and !prof.scenario metadata ONLY for startup (not steady, since steady has zero counts)
  %cond = select i1 %cmp.select, i32 20, i32 -10
; CHECK: %cond = select i1 %cmp.select, i32 20, i32 -10, !prof ![[SELECT_PROF:[0-9]+]], !prof.scenario ![[SELECT_SCENARIO:[0-9]+]]
  %add = add nsw i32 %sum, %cond
  %inc = add nsw i32 %i, 1
  %cmp.loop = icmp slt i32 %inc, %n
  br i1 %cmp.loop, label %loop, label %exit
; CHECK: br i1 %cmp.loop, label %{{[^,]+}}, label %exit, !prof ![[BR_PROF:[0-9]+]], !prof.scenario ![[BR_SCENARIO:[0-9]+]]

exit:
  ret i32 %sum
}

; Verify function entry count from the primary (startup) profile
; CHECK-DAG: ![[ENTRY_COUNT]] = !{!"function_entry_count", i64 800}

; The function's !prof.scenario only contains startup (steady has zero entry count)
; CHECK-DAG: ![[FUNC_SCENARIO]] = !{!"startup", ![[ENTRY_COUNT]]}

; Verify the select's !prof metadata from the primary profile
; CHECK-DAG: ![[SELECT_PROF]] = !{!"branch_weights", i32 300, i32 505}

; KEY TEST: Verify that the select's !prof.scenario metadata only contains "startup", not "steady"
; because steady has all-zero counts (MaxCount == 0). This is the behavior we're testing.
; CHECK-DAG: ![[SELECT_SCENARIO]] = !{!"startup", ![[SELECT_PROF]]}

; Verify the branch's !prof metadata from the primary profile
; CHECK-DAG: ![[BR_PROF]] = !{!"branch_weights", i32 5, i32 800}

; Verify that the branch's !prof.scenario metadata also only contains "startup"
; because steady has all-zero counts for the entire function
; CHECK-DAG: ![[BR_SCENARIO]] = !{!"startup", ![[BR_PROF]]}
