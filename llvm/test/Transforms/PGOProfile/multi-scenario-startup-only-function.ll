; Test functions called ONLY during startup have correct metadata.
;
; Some functions (like initialization, config loading) are only called during
; startup and have zero counts in steady state. These should:
; - Have startup scenario in !prof.scenario for function and branches
; - NOT have steady scenario anywhere (skipped when all counts are zero)
; - Have correct entry count from startup profile
; - Have correct branch weights from startup profile
;
; This test creates a "startup_only" function that simulates initialization code
; with branches that are exercised during startup but never during steady state.

; RUN: llvm-profdata merge %S/Inputs/multi-scenario-startup-only-startup.proftext -o %t.startup.profdata
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-startup-only-steady.proftext -o %t.steady.profdata
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:     -pgo-scenario-profiles=startup:%t.startup.profdata,steady:%t.steady.profdata \
; RUN:     -pgo-primary-scenario=startup -S | FileCheck %s

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@config_loaded = global i32 0, align 4
@debug_mode = global i32 0, align 4

; Startup-only initialization function.
; Called 100 times during startup, never during steady state.
; Has varied branch weights from startup profile.
define void @startup_only(i32 %config_flags) {
; CHECK-LABEL: define void @startup_only(
; Function should have entry count from startup (100 calls)
; CHECK-SAME: !prof ![[FUNC_ENTRY:[0-9]+]]
; CHECK-SAME: !prof.scenario ![[FUNC_SCENARIO:[0-9]+]]
entry:
  ; Check if config is already loaded (fast path check)
  %already_loaded = load i32, ptr @config_loaded, align 4
  %need_init = icmp eq i32 %already_loaded, 0
  br i1 %need_init, label %do_init, label %exit
; CHECK: br i1 %need_init, label %do_init, label %exit
; Branch weights from startup: 70 took init path, 30 skipped
; CHECK-SAME: !prof ![[BR1_WEIGHTS:[0-9]+]]
; Scenario metadata should have ONLY startup, NOT steady
; CHECK-SAME: !prof.scenario ![[BR1_SCENARIO:[0-9]+]]

do_init:
  ; Parse config flags
  %is_debug = and i32 %config_flags, 1
  %debug_enabled = icmp ne i32 %is_debug, 0
  br i1 %debug_enabled, label %enable_debug, label %skip_debug
; CHECK: br i1 %debug_enabled, label %enable_debug, label %skip_debug
; Branch weights from startup: 20 enabled debug, 50 skipped debug
; CHECK-SAME: !prof ![[BR2_WEIGHTS:[0-9]+]]
; Scenario metadata should have ONLY startup
; CHECK-SAME: !prof.scenario ![[BR2_SCENARIO:[0-9]+]]

enable_debug:
  store i32 1, ptr @debug_mode, align 4
  br label %finish_init

skip_debug:
  br label %finish_init

finish_init:
  ; Mark config as loaded
  store i32 1, ptr @config_loaded, align 4
  br label %exit

exit:
  ret void
}

; Verify function entry count comes from startup profile (100 calls)
; CHECK-DAG: ![[FUNC_ENTRY]] = !{!"function_entry_count", i64 100}

; Verify function-level scenario metadata has ONLY startup (steady skipped due to all-zero)
; When all profile counts are zero, the scenario is entirely skipped.
; The scenario metadata references the same node as !prof.
; CHECK-DAG: ![[FUNC_SCENARIO]] = !{!"startup", ![[FUNC_ENTRY]]}

; Verify first branch weights from startup: 70 init, 30 skip
; CHECK-DAG: ![[BR1_WEIGHTS]] = !{!"branch_weights", i32 70, i32 30}

; Verify first branch scenario metadata has ONLY startup (steady has all-zero counts)
; When a scenario has all-zero profile counts, it is entirely skipped.
; The scenario metadata references the same node as !prof.
; CHECK-DAG: ![[BR1_SCENARIO]] = !{!"startup", ![[BR1_WEIGHTS]]}

; Verify second branch weights from startup: 20 debug, 50 no-debug
; CHECK-DAG: ![[BR2_WEIGHTS]] = !{!"branch_weights", i32 20, i32 50}

; Verify second branch scenario metadata has ONLY startup
; The scenario metadata references the same node as !prof.
; CHECK-DAG: ![[BR2_SCENARIO]] = !{!"startup", ![[BR2_WEIGHTS]]}

; Verify steady scenario does NOT appear anywhere.
; Because the steady profile has all-zero counts, the scenario is entirely skipped
; at both function and branch level.
; CHECK-NOT: !"steady"

; Verify no fake (1,1) weights are synthesized for steady state
; CHECK-NOT: !{!"branch_weights", i32 1, i32 1}
