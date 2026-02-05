; Test functions called ONLY during steady state have correct metadata.
;
; Some functions (like request handlers, main loop processors) are only called
; during steady state and have zero counts during startup. This test verifies:
; - Function entry count and branch weights from the primary scenario
; - prof.scenario metadata contains only scenarios with non-zero data
; - When primary has zero counts, branches don't get !prof weights
;
; This test creates a "steady_only" function that simulates a request handler
; with branches that are exercised during steady state but never during startup.
;
; Test with BOTH primary scenarios to ensure behavior is correct regardless
; of which scenario is primary.

; Test 1: Startup as primary scenario
; The function gets entry count of 0 from startup (primary) and branches have
; no !prof weights (only !prof.scenario with steady data)
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-steady-only-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-steady-only-steady.proftext -o %t.steady.profdata
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:     -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:     -pgo-primary-scenario=startup -S | FileCheck %s --check-prefix=CHECK-STARTUP-PRIMARY

; Test 2: Steady as primary scenario
; The function gets entry count directly from the primary (steady) profile
; and branches have !prof weights plus !prof.scenario
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:     -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:     -pgo-primary-scenario=steady -S | FileCheck %s --check-prefix=CHECK-STEADY-PRIMARY

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@request_count = global i64 0, align 8
@error_count = global i64 0, align 8

; Steady-only request handler function.
; Called 500 times during steady state (entry), 350 times taking the then-branch.
; Never called during startup.
define i32 @steady_only_func(i32 %request_type) {
; CHECK-STARTUP-PRIMARY-LABEL: define i32 @steady_only_func(
; When startup is primary but has 0 count, entry count is 0 from primary
; CHECK-STARTUP-PRIMARY-SAME: !prof ![[FUNC_ENTRY_SP:[0-9]+]]
; CHECK-STARTUP-PRIMARY-SAME: !prof.scenario ![[FUNC_SCENARIO_SP:[0-9]+]]

; CHECK-STEADY-PRIMARY-LABEL: define i32 @steady_only_func(
; When steady is primary, entry count comes from steady (sum of counters = 850)
; CHECK-STEADY-PRIMARY-SAME: !prof ![[FUNC_ENTRY_SDP:[0-9]+]]
; CHECK-STEADY-PRIMARY-SAME: !prof.scenario ![[FUNC_SCENARIO_SDP:[0-9]+]]

entry:
  ; Check if request is valid (type > 0)
  %is_valid = icmp sgt i32 %request_type, 0
  br i1 %is_valid, label %process_request, label %reject_request

; When startup is primary with zero counts, branch has NO !prof, only !prof.scenario
; CHECK-STARTUP-PRIMARY: br i1 %is_valid, label %process_request, label %reject_request, !prof.scenario ![[BR1_SCENARIO_SP:[0-9]+]]

; When steady is primary, branch has both !prof and !prof.scenario
; CHECK-STEADY-PRIMARY: br i1 %is_valid, label %process_request, label %reject_request, !prof ![[BR1_WEIGHTS_SDP:[0-9]+]], !prof.scenario ![[BR1_SCENARIO_SDP:[0-9]+]]

process_request:
  ; Increment request counter
  %curr_count = load i64, ptr @request_count, align 8
  %new_count = add i64 %curr_count, 1
  store i64 %new_count, ptr @request_count, align 8
  br label %exit

reject_request:
  ; Increment error counter
  %curr_err = load i64, ptr @error_count, align 8
  %new_err = add i64 %curr_err, 1
  store i64 %new_err, ptr @error_count, align 8
  br label %exit

exit:
  %result = phi i32 [ 0, %process_request ], [ -1, %reject_request ]
  ret i32 %result
}

; ============================================================================
; CHECK-STARTUP-PRIMARY verifications
; ============================================================================

; Function entry count is 0 (from startup, the primary scenario)
; CHECK-STARTUP-PRIMARY-DAG: ![[FUNC_ENTRY_SP]] = !{!"function_entry_count", i64 0}

; Function scenario metadata has only steady (startup has zero, so not included)
; The steady entry count is the sum of all counters (500 + 350 = 850)
; CHECK-STARTUP-PRIMARY-DAG: ![[FUNC_SCENARIO_SP]] = !{!"steady", ![[FUNC_STEADY_ENTRY_SP:[0-9]+]]}
; CHECK-STARTUP-PRIMARY-DAG: ![[FUNC_STEADY_ENTRY_SP]] = !{!"function_entry_count", i64 850}

; Branch scenario metadata has only steady with weights 500 (then) and 350 (else)
; CHECK-STARTUP-PRIMARY-DAG: ![[BR1_SCENARIO_SP]] = !{!"steady", ![[BR1_STEADY_BW_SP:[0-9]+]]}
; CHECK-STARTUP-PRIMARY-DAG: ![[BR1_STEADY_BW_SP]] = !{!"branch_weights", i32 500, i32 350}

; Verify NO startup scenario appears (function was never called in startup)
; CHECK-STARTUP-PRIMARY-NOT: !"startup"

; ============================================================================
; CHECK-STEADY-PRIMARY verifications
; ============================================================================

; Function entry count is 850 (sum of counters from steady, the primary scenario)
; CHECK-STEADY-PRIMARY-DAG: ![[FUNC_ENTRY_SDP]] = !{!"function_entry_count", i64 850}

; Function scenario metadata has steady with the same entry count
; CHECK-STEADY-PRIMARY-DAG: ![[FUNC_SCENARIO_SDP]] = !{!"steady", ![[FUNC_ENTRY_SDP]]}

; Branch weights from steady: 500 then, 350 else
; CHECK-STEADY-PRIMARY-DAG: ![[BR1_WEIGHTS_SDP]] = !{!"branch_weights", i32 500, i32 350}

; Branch scenario metadata has steady with the same weights
; CHECK-STEADY-PRIMARY-DAG: ![[BR1_SCENARIO_SDP]] = !{!"steady", ![[BR1_WEIGHTS_SDP]]}

; Verify NO startup scenario appears (function was never called in startup)
; CHECK-STEADY-PRIMARY-NOT: !"startup"
