; Test that branches with zero counts in a scenario do NOT get that scenario's metadata.
;
; When a branch has all-zero edge counts in a scenario (MaxCount == 0), that scenario
; should be SKIPPED from the !prof.scenario metadata. This prevents fake weights from
; being synthesized for scenarios where the function was never executed.
;
; The startup profile has real counts: function called 100 times, branch taken 80 times.
; The steady profile has ZERO counts: function was never called during steady state.
;
; Expected behavior:
; - The branch should get !prof metadata from startup (primary scenario)
; - The branch should get !prof.scenario metadata with ONLY the startup scenario
; - The steady scenario should NOT appear in !prof.scenario

; RUN: llvm-profdata merge %S/Inputs/multi-scenario-zero-branch-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-zero-branch-steady.proftext -o %t.steady.profdata
; RUN: opt < %s -passes=pgo-instr-use -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata -pgo-primary-scenario=startup -S | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Function that is called during startup but NOT during steady state.
; This is a common pattern for initialization code.
define i32 @startup_only_func(i32 %i) {
; CHECK-LABEL: define {{.*}} @startup_only_func(i32 %i)
; CHECK-SAME: !prof ![[FUNC_ENTRY:[0-9]+]]
; CHECK-SAME: !prof.scenario ![[FUNC_SCENARIO:[0-9]+]]
entry:
  %cmp = icmp sgt i32 %i, 0
  br i1 %cmp, label %if.then, label %if.end
; CHECK: br i1 %cmp, label %if.then, label %if.end
; CHECK-SAME: !prof ![[BRANCH_WEIGHTS:[0-9]+]]
; CHECK-SAME: !prof.scenario ![[SCENARIO_WEIGHTS:[0-9]+]]

if.then:
  %add = add nsw i32 %i, 2
  br label %if.end

if.end:
  %retv = phi i32 [ %add, %if.then ], [ %i, %entry ]
  ret i32 %retv
}

; Verify the function entry count comes from startup profile (100 calls)
; CHECK-DAG: ![[FUNC_ENTRY]] = !{!"function_entry_count", i64 100}

; Verify the branch weights from primary scenario (startup): 80 taken, 20 not taken
; CHECK-DAG: ![[BRANCH_WEIGHTS]] = !{!"branch_weights", i32 80, i32 20}

; Verify scenario metadata contains ONLY startup, NOT steady (since steady has zero counts).
; The metadata format is: !{!"scenario_name", !{branch_weights_node}}
; The branch scenario should reference the startup scenario with its branch weights.
; CHECK-DAG: ![[SCENARIO_WEIGHTS]] = !{!"startup", ![[BRANCH_WEIGHTS]]}

; Verify the function scenario metadata also only contains startup.
; CHECK-DAG: ![[FUNC_SCENARIO]] = !{!"startup", ![[FUNC_ENTRY]]}

; Verify steady scenario does NOT appear in any metadata.
; A zero-count scenario should be skipped entirely, not synthesized with fake weights.
; CHECK-NOT: !"steady"
