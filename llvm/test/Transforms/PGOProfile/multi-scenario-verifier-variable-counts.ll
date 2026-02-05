; Test that the IR Verifier accepts variable scenario counts per instruction.
;
; Different instructions can have different numbers of scenarios in their
; !prof.scenario metadata:
; - Branch A: only startup (1 scenario)
; - Branch B: only steady (1 scenario)
; - Branch C: both startup and steady (2 scenarios)
;
; The verifier should NOT require all instructions to have the same number
; of scenarios. This is valid because functions may be called in different
; scenarios, and branches within those functions may have profile data from
; only some scenarios.
;
; This test uses hand-crafted metadata to directly test verifier behavior.
;
; Edge cases tested:
; - Single scenario (startup only, or steady only)
; - Two scenarios (startup + steady)
; - Different instruction types with varying weight counts:
;   * Branches: 2 weights (true/false)
;   * Switches: N weights (default + cases)
;   * Selects: 2 weights (true/false)
;
; Note: Empty scenario lists are NOT allowed per the verifier, which requires
; at least 2 operands (scenario name + weights).

; RUN: opt -passes=verify -S < %s | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; =============================================================================
; Test 1: Function with branches that have different scenario counts
; =============================================================================
; CHECK-LABEL: define void @test_variable_scenario_counts(
define void @test_variable_scenario_counts(i32 %x, i32 %y, i32 %z) !prof !0 !prof.scenario !1 {
entry:
  ; Branch A: only startup scenario (1 scenario)
  %cmp1 = icmp sgt i32 %x, 0
; CHECK: br i1 %cmp1, label %block1, label %block2, !prof {{![0-9]+}}, !prof.scenario {{![0-9]+}}
  br i1 %cmp1, label %block1, label %block2, !prof !4, !prof.scenario !5

block1:
  ; Branch B: only steady scenario (1 scenario, different from A)
  %cmp2 = icmp sgt i32 %y, 0
; CHECK: br i1 %cmp2, label %block3, label %block4, !prof {{![0-9]+}}, !prof.scenario {{![0-9]+}}
  br i1 %cmp2, label %block3, label %block4, !prof !7, !prof.scenario !8

block2:
  ; Branch C: both startup and steady scenarios (2 scenarios)
  %cmp3 = icmp sgt i32 %z, 0
; CHECK: br i1 %cmp3, label %block3, label %block4, !prof {{![0-9]+}}, !prof.scenario {{![0-9]+}}
  br i1 %cmp3, label %block3, label %block4, !prof !10, !prof.scenario !11

block3:
  br label %exit

block4:
  br label %exit

exit:
  ret void
}

; =============================================================================
; Test 2: Switch instruction with single scenario
; =============================================================================
; CHECK-LABEL: define i32 @test_switch_single_scenario(
define i32 @test_switch_single_scenario(i32 %sel) !prof !14 !prof.scenario !15 {
entry:
  ; Switch with only startup scenario (4 weights for default + 3 cases)
; CHECK: switch i32 %sel, label %default [
; CHECK-NEXT:   i32 1, label %case1
; CHECK-NEXT:   i32 2, label %case2
; CHECK-NEXT:   i32 3, label %case3
; CHECK-NEXT: ], !prof {{![0-9]+}}, !prof.scenario {{![0-9]+}}
  switch i32 %sel, label %default [
    i32 1, label %case1
    i32 2, label %case2
    i32 3, label %case3
  ], !prof !17, !prof.scenario !18

case1:
  ret i32 10

case2:
  ret i32 20

case3:
  ret i32 30

default:
  ret i32 0
}

; =============================================================================
; Test 3: Switch instruction with two scenarios (different weight count from branches)
; =============================================================================
; CHECK-LABEL: define i32 @test_switch_two_scenarios(
define i32 @test_switch_two_scenarios(i32 %sel) !prof !20 !prof.scenario !21 {
entry:
  ; Switch with both startup and steady scenarios
; CHECK: switch i32 %sel, label %default [
; CHECK-NEXT:   i32 1, label %case1
; CHECK-NEXT: ], !prof {{![0-9]+}}, !prof.scenario {{![0-9]+}}
  switch i32 %sel, label %default [
    i32 1, label %case1
  ], !prof !24, !prof.scenario !25

case1:
  ret i32 10

default:
  ret i32 0
}

; =============================================================================
; Test 4: Select instructions with different scenario counts
; =============================================================================
; CHECK-LABEL: define i32 @test_select_variable_scenarios(
define i32 @test_select_variable_scenarios(i1 %cond1, i1 %cond2, i32 %a, i32 %b) !prof !28 {
entry:
  ; Select with 1 scenario (needs 2 weights for true/false)
; CHECK: %sel1 = select i1 %cond1, i32 %a, i32 %b, !prof {{![0-9]+}}, !prof.scenario {{![0-9]+}}
  %sel1 = select i1 %cond1, i32 %a, i32 %b, !prof !29, !prof.scenario !30

  ; Select with 2 scenarios
; CHECK: %sel2 = select i1 %cond2, i32 %sel1, i32 %a, !prof {{![0-9]+}}, !prof.scenario {{![0-9]+}}
  %sel2 = select i1 %cond2, i32 %sel1, i32 %a, !prof !32, !prof.scenario !33

  ret i32 %sel2
}

; =============================================================================
; Verify scenario metadata structures in output
; =============================================================================
; Verify single-scenario metadata exists (name + weights pair = 2 operands)
; CHECK-DAG: !{!"startup", !{{[0-9]+}}}
; CHECK-DAG: !{!"steady", !{{[0-9]+}}}

; Verify two-scenario metadata exists (2 name + weights pairs = 4 operands)
; CHECK-DAG: !{!"startup", !{{[0-9]+}}, !"steady", !{{[0-9]+}}}

; Verify branch_weights metadata exists with different weight counts
; CHECK-DAG: !{!"branch_weights", i32 {{[0-9]+}}, i32 {{[0-9]+}}}
; CHECK-DAG: !{!"branch_weights", i32 {{[0-9]+}}, i32 {{[0-9]+}}, i32 {{[0-9]+}}, i32 {{[0-9]+}}}

; =============================================================================
; Metadata definitions
; =============================================================================
; Function entry metadata for @test_variable_scenario_counts
!0 = !{!"function_entry_count", i64 1000}
!1 = !{!"startup", !2, !"steady", !3}
!2 = !{!"function_entry_count", i64 100}
!3 = !{!"function_entry_count", i64 900}

; Branch A: ONLY startup scenario (1 scenario)
!4 = !{!"branch_weights", i32 70, i32 30}
!5 = !{!"startup", !6}
!6 = !{!"branch_weights", i32 70, i32 30}

; Branch B: ONLY steady scenario (1 scenario)
!7 = !{!"branch_weights", i32 800, i32 200}
!8 = !{!"steady", !9}
!9 = !{!"branch_weights", i32 800, i32 200}

; Branch C: BOTH startup AND steady scenarios (2 scenarios)
!10 = !{!"branch_weights", i32 600, i32 400}
!11 = !{!"startup", !12, !"steady", !13}
!12 = !{!"branch_weights", i32 50, i32 50}
!13 = !{!"branch_weights", i32 550, i32 350}

; Function entry metadata for @test_switch_single_scenario
!14 = !{!"function_entry_count", i64 500}
!15 = !{!"startup", !16}
!16 = !{!"function_entry_count", i64 500}

; Switch A: ONLY startup scenario (needs 4 weights for 4 successors)
!17 = !{!"branch_weights", i32 10, i32 100, i32 200, i32 190}
!18 = !{!"startup", !19}
!19 = !{!"branch_weights", i32 10, i32 100, i32 200, i32 190}

; Function entry metadata for @test_switch_two_scenarios
!20 = !{!"function_entry_count", i64 300}
!21 = !{!"startup", !22, !"steady", !23}
!22 = !{!"function_entry_count", i64 100}
!23 = !{!"function_entry_count", i64 200}

; Switch B: BOTH scenarios (needs 2 weights for 2 successors)
!24 = !{!"branch_weights", i32 150, i32 150}
!25 = !{!"startup", !26, !"steady", !27}
!26 = !{!"branch_weights", i32 50, i32 50}
!27 = !{!"branch_weights", i32 100, i32 100}

; Function entry metadata for @test_select_variable_scenarios
!28 = !{!"function_entry_count", i64 200}

; Select A: ONLY startup scenario (needs 2 weights for true/false)
!29 = !{!"branch_weights", i32 80, i32 20}
!30 = !{!"startup", !31}
!31 = !{!"branch_weights", i32 80, i32 20}

; Select B: BOTH startup AND steady scenarios (2 scenarios)
!32 = !{!"branch_weights", i32 150, i32 50}
!33 = !{!"startup", !34, !"steady", !35}
!34 = !{!"branch_weights", i32 30, i32 10}
!35 = !{!"branch_weights", i32 120, i32 40}
