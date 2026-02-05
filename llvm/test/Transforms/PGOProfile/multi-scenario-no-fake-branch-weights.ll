; RUN: llvm-profdata merge %S/Inputs/multi-scenario-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-steady.proftext -o %t.steady.profdata
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:     -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:     -pgo-primary-scenario=startup \
; RUN:     -S -o %t.out.ll
; RUN: FileCheck %s < %t.out.ll
; RUN: FileCheck %s --check-prefix=NO-FAKE < %t.out.ll
;
; REGRESSION TEST: Verify NO fake (1,1) or (1,1,1,...) branch weights are
; synthesized for zero-count scenarios.
;
; Background:
; -----------
; A previous bug caused branches with zero counts in a scenario to get fake
; weights like {i32 1, i32 1} implying 50/50 probability. This was WRONG
; because we had NO DATA for that scenario, not "equal probability" data.
;
; The correct behavior is:
; - When a function is NOT called in a scenario (all counts zero), do NOT add
;   scenario weights for that scenario
; - Only add scenario weights when we have REAL profile data (non-zero counts)
;
; Test structure:
; ---------------
; - func_startup_only: Called in startup, NOT in steady
;   -> should have startup scenario weights ONLY
; - func_steady_only: Called in steady, NOT in startup
;   -> should have steady scenario weights ONLY
; - func_both_scenarios: Called in both with real data
;   -> should have BOTH scenario weights
; - func_with_switch: Switch, called only in startup
;   -> should have startup scenario weights ONLY
;
; Profile data:
; -------------
; startup.proftext:
;   func_startup_only:    entry=100, if.then=80 (real data)
;   func_steady_only:     entry=0,   if.then=0  (NO DATA)
;   func_both_scenarios:  if.then=30, if.else=20 (real data)
;   func_with_switch:     case1=20, case2=30, case3=10, default=0 (real data)
;
; steady.proftext:
;   func_startup_only:    entry=0,   if.then=0  (NO DATA)
;   func_steady_only:     entry=200, if.then=150 (real data)
;   func_both_scenarios:  if.then=20, if.else=80 (real data, different)
;   func_with_switch:     all=0 (NO DATA)

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; =============================================================================
; GLOBAL NEGATIVE ASSERTION: No fake (1,1) or (1,1,1) weights anywhere
; =============================================================================
; The bug would manifest as synthesized equal weights. These patterns must
; NEVER appear in the output:
;
; NO-FAKE-NOT: , i32 1, i32 1}
; NO-FAKE-NOT: , i32 1, i32 1, i32 1}
; NO-FAKE-NOT: , i32 1, i32 1, i32 1, i32 1}

; =============================================================================
; Function A: Called ONLY in startup scenario (zero in steady)
; =============================================================================
; Expected: startup scenario weights present, NO steady scenario weights

define i32 @func_startup_only(i32 %i) {
; CHECK-LABEL: define {{.*}}@func_startup_only
entry:
  %cmp = icmp sgt i32 %i, 0
  br i1 %cmp, label %if.then, label %if.end
; The branch should have !prof.scenario metadata
; CHECK: br i1 %cmp, label %if.then, label %if.end
; CHECK-SAME: !prof.scenario ![[A_SCEN:[0-9]+]]

if.then:
  %add = add nsw i32 %i, 1
  br label %if.end

if.end:
  %retv = phi i32 [ %add, %if.then ], [ %i, %entry ]
  ret i32 %retv
}

; =============================================================================
; Function B: Called ONLY in steady scenario (zero in startup)
; =============================================================================
; Expected: steady scenario weights present, NO startup scenario weights

define i32 @func_steady_only(i32 %i) {
; CHECK-LABEL: define {{.*}}@func_steady_only
entry:
  %cmp = icmp sgt i32 %i, 10
  br i1 %cmp, label %if.then, label %if.end
; The branch should have !prof.scenario with ONLY steady
; CHECK: br i1 %cmp, label %if.then, label %if.end
; CHECK-SAME: !prof.scenario ![[B_SCEN:[0-9]+]]

if.then:
  %mul = mul nsw i32 %i, 2
  br label %if.end

if.end:
  %retv = phi i32 [ %mul, %if.then ], [ %i, %entry ]
  ret i32 %retv
}

; =============================================================================
; Function C: Called in BOTH scenarios with different real weights
; =============================================================================
; Expected: BOTH startup AND steady scenario weights

define i32 @func_both_scenarios(i32 %i, i32 %j) {
; CHECK-LABEL: define {{.*}}@func_both_scenarios
entry:
  %cmp = icmp sgt i32 %i, %j
  br i1 %cmp, label %if.then, label %if.else
; The branch should have both scenarios
; CHECK: br i1 %cmp, label %if.then, label %if.else
; CHECK-SAME: !prof.scenario ![[C_SCEN:[0-9]+]]

if.then:
  %add = add nsw i32 %i, %j
  br label %if.end

if.else:
  %sub = sub nsw i32 %i, %j
  br label %if.end

if.end:
  %retv = phi i32 [ %add, %if.then ], [ %sub, %if.else ]
  ret i32 %retv
}

; =============================================================================
; Function D: Switch statement - called ONLY in startup
; =============================================================================
; Expected: startup scenario switch weights, NO steady scenario weights

define i32 @func_with_switch(i32 %i) {
; CHECK-LABEL: define {{.*}}@func_with_switch
entry:
  switch i32 %i, label %sw.default [
    i32 1, label %sw.case1
    i32 2, label %sw.case2
    i32 3, label %sw.case3
  ]
; The switch should have !prof.scenario metadata with ONLY startup
; CHECK: switch i32 %i, label %sw.default
; CHECK: !prof.scenario ![[D_SCEN:[0-9]+]]

sw.case1:
  br label %sw.epilog

sw.case2:
  br label %sw.epilog

sw.case3:
  br label %sw.epilog

sw.default:
  br label %sw.epilog

sw.epilog:
  %retv = phi i32 [ 1, %sw.case1 ], [ 2, %sw.case2 ], [ 3, %sw.case3 ], [ 0, %sw.default ]
  ret i32 %retv
}

; =============================================================================
; Metadata verification - all CHECK-DAG patterns grouped at the end
; =============================================================================
; These patterns verify the scenario metadata structure at the end of the file.
; They must be grouped here because metadata appears after all function definitions.

; Function A: startup-only scenario metadata
; CHECK-DAG: ![[A_SCEN]] = !{!"startup", ![[A_WEIGHTS:[0-9]+]]}
; CHECK-DAG: ![[A_WEIGHTS]] = !{!"branch_weights",

; Function B: steady-only scenario metadata
; CHECK-DAG: ![[B_SCEN]] = !{!"steady", ![[B_WEIGHTS:[0-9]+]]}
; CHECK-DAG: ![[B_WEIGHTS]] = !{!"branch_weights",

; Function C: both scenarios metadata
; CHECK-DAG: ![[C_SCEN]] = !{!"startup", !{{[0-9]+}}, !"steady", !{{[0-9]+}}}

; Function D: startup-only switch scenario metadata
; CHECK-DAG: ![[D_SCEN]] = !{!"startup", ![[D_WEIGHTS:[0-9]+]]}
; CHECK-DAG: ![[D_WEIGHTS]] = !{!"branch_weights",
