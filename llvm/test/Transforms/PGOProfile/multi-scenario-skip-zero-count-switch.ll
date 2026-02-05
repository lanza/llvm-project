; Test that switch instructions with all-zero counts in a scenario do not get
; that scenario's metadata. This prevents fake equal weights like (1,1,1,...).
;
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-zero-switch-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-zero-switch-steady.proftext -o %t.steady.profdata
; RUN: opt < %s -passes=pgo-instr-use -pgo-instrument-entry=false \
; RUN:   -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:   -pgo-primary-scenario=startup -S | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

define void @test_switch_scenario(i32 %i) {
entry:
  switch i32 %i, label %sw.default [
    i32 1, label %sw.bb
    i32 2, label %sw.bb1
    i32 3, label %sw.bb2
  ]
; CHECK: switch i32 %i, label %sw.default [
; CHECK-NEXT:   i32 1, label %sw.bb
; CHECK-NEXT:   i32 2, label %sw.bb1
; CHECK-NEXT:   i32 3, label %sw.bb2
; The switch gets regular !prof metadata from the primary (startup) profile:
; The switch should also get !prof.scenario metadata:
; CHECK-NEXT: ], !prof ![[BW_SWITCH:[0-9]+]], !prof.scenario ![[SCENARIO:[0-9]+]]

sw.bb:
  br label %sw.epilog

sw.bb1:
  br label %sw.epilog

sw.bb2:
  br label %sw.epilog

sw.default:
  br label %sw.epilog

sw.epilog:
  ret void
}

; Verify the !prof metadata has the expected branch weights from startup:
; CHECK: ![[BW_SWITCH]] = !{!"branch_weights", i32 {{[0-9]+}}, i32 {{[0-9]+}}, i32 {{[0-9]+}}, i32 {{[0-9]+}}}

; Verify the !prof.scenario metadata contains ONLY startup scenario
; (no steady scenario since all its counts were zero).
; The metadata should have exactly 2 operands: "startup" and its weights.
; The STARTUP_WEIGHTS reference in SCENARIO should point to BW_SWITCH.
; CHECK: ![[SCENARIO]] = !{!"startup", ![[BW_SWITCH]]}

; Verify NO steady scenario is present (all its counts were zero):
; CHECK-NOT: !"steady"

; Verify NO fake equal weights like i32 1, i32 1, i32 1, i32 1 from zero-count scenario:
; CHECK-NOT: i32 1, i32 1, i32 1, i32 1}
