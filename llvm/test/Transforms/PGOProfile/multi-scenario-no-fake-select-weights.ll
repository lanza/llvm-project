; Test that multi-scenario PGO does NOT add fake (1,1) weights to select
; instructions when a scenario has zero counts.
;
; The fix in setScenarioSelectWeightsFromCounts() (lines 1647-1655 in
; PGOInstrumentation.cpp) ensures that when MaxCount == 0, no scenario
; metadata is added for that scenario.
;
; This test verifies:
; 1. When a function has REAL counts in a scenario, proper weights are added
; 2. When a function has ZERO counts in a scenario, NO weights are added
;    (specifically, no fake i32 1, i32 1 weights)

; Create the profile data files
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-no-fake-select-weights-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-no-fake-select-weights-steady.proftext -o %t.steady.profdata

; Run multi-scenario PGO with both profiles
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:   -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:   -pgo-instr-select=true -S -o %t.out.ll

; Check the output - verify NO fake (1,1) weights appear
; RUN: FileCheck %s --input-file=%t.out.ll

; CRITICAL: Verify NO fake (1,1) weights appear ANYWHERE in the output
; If the bug existed, we would see: !{!"branch_weights", i32 1, i32 1}
; This pattern should NEVER appear in a properly functioning implementation
; RUN: not grep -q 'branch_weights.*i32 1, i32 1' %t.out.ll

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Function with select that has counts in BOTH scenarios
; Should have !prof.scenario metadata with both startup and steady weights
define i32 @func_both_scenarios(i32 %x, i32 %y) {
; CHECK-LABEL: define i32 @func_both_scenarios(
; CHECK: %sel = select i1 %cmp, i32 %x, i32 %y, !prof ![[PROF_BOTH:[0-9]+]], !prof.scenario ![[SCEN_BOTH:[0-9]+]]
entry:
  %cmp = icmp sgt i32 %x, 0
  %sel = select i1 %cmp, i32 %x, i32 %y
  ret i32 %sel
}

; Function with select that has counts ONLY in startup (zero in steady)
; Should ONLY have startup weights in !prof.scenario
; CRITICAL: Should NOT have i32 1, i32 1 fake weights for steady
define i32 @func_startup_only(i32 %a, i32 %b) {
; CHECK-LABEL: define i32 @func_startup_only(
; CHECK: %sel = select i1 %cmp, i32 %a, i32 %b, !prof ![[PROF_STARTUP:[0-9]+]], !prof.scenario ![[SCEN_STARTUP:[0-9]+]]
entry:
  %cmp = icmp eq i32 %a, 0
  %sel = select i1 %cmp, i32 %a, i32 %b
  ret i32 %sel
}

; Function with select that has counts ONLY in steady (zero in startup)
; Should ONLY have steady weights in !prof.scenario
; CRITICAL: Should NOT have i32 1, i32 1 fake weights for startup
define i32 @func_steady_only(i32 %c, i32 %d) {
; CHECK-LABEL: define i32 @func_steady_only(
; The select should have !prof.scenario but NOT !prof (no primary select weights when startup has zero counts)
; CHECK: %sel = select i1 %cmp, i32 %c, i32 %d, !prof.scenario ![[SCEN_STEADY:[0-9]+]]
entry:
  %cmp = icmp slt i32 %c, 100
  %sel = select i1 %cmp, i32 %c, i32 %d
  ret i32 %sel
}

; Function with select that has ZERO counts in BOTH scenarios
; Should NOT have any !prof.scenario metadata at all
define i32 @func_no_counts(i32 %e, i32 %f) {
; CHECK-LABEL: define i32 @func_no_counts(
; CHECK: %sel = select i1 %cmp, i32 %e, i32 %f{{$}}
entry:
  %cmp = icmp ne i32 %e, %f
  %sel = select i1 %cmp, i32 %e, i32 %f
  ret i32 %sel
}

; Verify the metadata definitions
; The !prof.scenario for func_both_scenarios should have BOTH startup and steady
; CHECK-DAG: ![[SCEN_BOTH]] = !{!"startup", ![[STARTUP_WEIGHTS_BOTH:[0-9]+]], !"steady", ![[STEADY_WEIGHTS_BOTH:[0-9]+]]}
; CHECK-DAG: ![[STARTUP_WEIGHTS_BOTH]] = !{!"branch_weights", i32 700, i32 300}
; CHECK-DAG: ![[STEADY_WEIGHTS_BOTH]] = !{!"branch_weights", i32 200, i32 600}

; The !prof.scenario for func_startup_only should have ONLY startup (no steady fake weights)
; CHECK-DAG: ![[SCEN_STARTUP]] = !{!"startup", ![[STARTUP_WEIGHTS_ONLY:[0-9]+]]}
; CHECK-DAG: ![[STARTUP_WEIGHTS_ONLY]] = !{!"branch_weights", i32 3500, i32 1500}

; The !prof.scenario for func_steady_only should have ONLY steady (no startup fake weights)
; CHECK-DAG: ![[SCEN_STEADY]] = !{!"steady", ![[STEADY_WEIGHTS_ONLY:[0-9]+]]}
; CHECK-DAG: ![[STEADY_WEIGHTS_ONLY]] = !{!"branch_weights", i32 4000, i32 6000}
