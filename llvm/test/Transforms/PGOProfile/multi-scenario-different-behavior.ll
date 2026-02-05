; Test that multi-scenario PGO correctly captures DIFFERENT branch behavior across scenarios.
;
; Some functions behave differently in startup vs steady state:
; - During startup: may take error paths more often (e.g., config validation, initialization errors)
; - During steady: takes the hot/success path most of the time
;
; This test verifies that the branch weights correctly reflect this behavioral difference
; per scenario, with distinct weights in the !prof.scenario metadata.
;
; Test case: validate_and_process function
; - Startup: error path taken 80% (80 errors, 20 success) - lots of config validation failures
; - Steady: success path taken 95% (5 errors, 95 success) - normal operation, rarely fails
;
; Expected: !prof.scenario contains BOTH scenarios with DIFFERENT weights reflecting actual behavior

; RUN: llvm-profdata merge %S/Inputs/multi-scenario-different-behavior-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-different-behavior-steady.proftext -o %t.steady.profdata
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:     -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:     -pgo-primary-scenario=startup \
; RUN:     -S -o - | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; =============================================================================
; validate_and_process: Different behavior in startup vs steady
; =============================================================================
;
; This function represents a common pattern where:
; - During startup: configuration validation fails frequently (80% error rate)
; - During steady-state: normal operation with rare errors (5% error rate)
;
; The !prof.scenario metadata should capture these DISTINCT behavioral patterns.

define i32 @validate_and_process(i32 %input) {
; CHECK-LABEL: @validate_and_process
; CHECK-SAME: !prof ![[FUNC_ENTRY:[0-9]+]]
entry:
  %has_error = icmp slt i32 %input, 0
  br i1 %has_error, label %error_handler, label %process
; CHECK: br i1 %has_error, label %error_handler, label %process
; Primary scenario (startup) weights: 80 errors, 20 success
; CHECK-SAME: !prof ![[BRANCH_WEIGHTS:[0-9]+]]
; Scenario metadata with BOTH scenarios having DIFFERENT weights:
; CHECK-SAME: !prof.scenario ![[SCENARIO_WEIGHTS:[0-9]+]]

error_handler:
  ; Handle error case - common during startup (config validation)
  %error_code = sub nsw i32 0, %input
  br label %exit

process:
  ; Normal processing - the hot path during steady state
  %result = mul nsw i32 %input, 2
  br label %exit

exit:
  %retval = phi i32 [ %error_code, %error_handler ], [ %result, %process ]
  ret i32 %retval
}

; =============================================================================
; METADATA VERIFICATION
; =============================================================================

; Function is called 100 times in startup (primary scenario)
; CHECK-DAG: ![[FUNC_ENTRY]] = !{!"function_entry_count", i64 100}

; Primary branch weights from startup: 80 error path, 20 success path
; CHECK-DAG: ![[BRANCH_WEIGHTS]] = !{!"branch_weights", i32 80, i32 20}

; =============================================================================
; SCENARIO WEIGHTS VERIFICATION - The key test!
; =============================================================================
;
; The !prof.scenario metadata should contain BOTH scenarios with DIFFERENT weights:
; - startup: 80/20 split (error-heavy during initialization)
; - steady: 5/95 split (success-heavy during normal operation)
;
; This demonstrates that multi-scenario PGO correctly captures behavioral differences.

; Verify scenario metadata has BOTH startup AND steady with different weight references
; The startup scenario references !BRANCH_WEIGHTS (same as primary !prof), and
; steady scenario has a DIFFERENT metadata node with weights reflecting normal operation.
; CHECK-DAG: ![[SCENARIO_WEIGHTS]] = !{!"startup", ![[BRANCH_WEIGHTS]], !"steady", ![[STEADY_BW:[0-9]+]]}

; Verify the steady scenario has DIFFERENT weights: 5% error path (5, 95)
; This is the key assertion - steady state behavior is dramatically different from startup!
; CHECK-DAG: ![[STEADY_BW]] = !{!"branch_weights", i32 5, i32 95}

; =============================================================================
; NEGATIVE CHECKS: Verify no fake weights
; =============================================================================

; No fake (1,1) equal weights should be synthesized
; CHECK-NOT: i32 1, i32 1}
