; Test that multi-scenario PGO with a single scenario produces IDENTICAL results
; to single-profile PGO for select instructions.
;
; This verifies that using multi-scenario mode with only one scenario is a
; complete NOOP compared to single-profile mode - no extra metadata, no
; behavioral differences.

; RUN: split-file %s %t

; First, run single-profile mode (the reference):
; RUN: llvm-profdata merge %t/select.proftext -o %t.profdata
; RUN: opt < %t/select.ll -passes=pgo-instr-use -pgo-test-profile-file=%t.profdata \
; RUN:     -pgo-instr-select=true -S -o %t.single.ll

; Second, run multi-scenario mode with a single scenario:
; RUN: opt < %t/select.ll -passes=pgo-instr-use -pgo-test-profile-file=%t.profdata \
; RUN:     -pgo-scenario-profiles=only:%t.profdata -pgo-primary-scenario=only \
; RUN:     -pgo-instr-select=true -S -o %t.multi.ll

; Third, verify IDENTICAL output (diff should produce no output):
; RUN: diff %t.single.ll %t.multi.ll

; Additionally, verify expected !prof metadata on select instructions:
; RUN: FileCheck %s --check-prefix=CHECK-SELECT < %t.single.ll
; RUN: FileCheck %s --check-prefix=CHECK-SELECT < %t.multi.ll

; Verify NO !prof.scenario metadata (since there's only one scenario):
; RUN: FileCheck %s --check-prefix=CHECK-NO-SCENARIO < %t.single.ll
; RUN: FileCheck %s --check-prefix=CHECK-NO-SCENARIO < %t.multi.ll

;--- select.ll
target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; Function with multiple select instructions to test profile annotation.
define i32 @test_select(i32 %n, i1 %cond1, i1 %cond2) {
entry:
  br label %loop

loop:
  %i = phi i32 [ 0, %entry ], [ %inc, %loop.latch ]
  %sum = phi i32 [ 0, %entry ], [ %new_sum, %loop.latch ]
  %cmp_loop = icmp slt i32 %i, %n
  br i1 %cmp_loop, label %loop.body, label %exit

loop.body:
  ; First select: condition is biased toward true (75% true, 25% false)
  %val1 = select i1 %cond1, i32 10, i32 5
  ; Second select: condition is biased toward false (25% true, 75% false)
  %val2 = select i1 %cond2, i32 3, i32 7
  %add = add i32 %val1, %val2
  br label %loop.latch

loop.latch:
  %new_sum = add i32 %sum, %add
  %inc = add i32 %i, 1
  br label %loop

exit:
  ret i32 %sum
}

; CHECK-SELECT-LABEL: define i32 @test_select
; CHECK-SELECT: select i1 %cond1, i32 10, i32 5, !prof ![[BW1:[0-9]+]]
; CHECK-SELECT: select i1 %cond2, i32 3, i32 7, !prof ![[BW2:[0-9]+]]
; CHECK-SELECT: ![[BW1]] = !{!"branch_weights", i32 75, i32 25}
; CHECK-SELECT: ![[BW2]] = !{!"branch_weights", i32 25, i32 75}

; Verify no scenario-specific metadata is added when using single scenario:
; CHECK-NO-SCENARIO-NOT: !prof.scenario
; CHECK-NO-SCENARIO-NOT: !"scenario"

;--- select.proftext
# IR level Instrumentation Flag
:ir
:entry_first
test_select
# Func Hash:
959085193078201244
# Num Counters:
4
# Counter Values:
1
100
75
25

