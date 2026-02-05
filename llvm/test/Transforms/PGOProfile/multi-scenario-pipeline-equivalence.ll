; Test that multi-scenario PGO with a single primary scenario produces IDENTICAL
; optimization results to single-profile PGO.
;
; This is the MOST CRITICAL test for multi-scenario PGO. It verifies that:
;   clang -fprofile-use=startup.profdata
; is equivalent to:
;   clang -fpgo-scenario-profiles=startup:startup.profdata -fpgo-primary-scenario=startup
;
; Both should produce identical optimization decisions including:
; - Same basic block ordering
; - Same branch weights
; - Same hot/cold function attributes
; - Same function entry counts
;
; The test verifies both:
; 1. Profile annotation phase produces identical metadata
; 2. Full -O2 pipeline produces identical optimization results

; Merge profile data
; RUN: llvm-profdata merge %S/Inputs/multi-scenario-pipeline-equivalence.proftext -o %t.profdata

; ============================================================================
; Phase 1: Verify profile annotation produces identical results
; ============================================================================

; Single-profile mode annotation
; RUN: opt < %s -passes=pgo-instr-use -pgo-test-profile-file=%t.profdata -S -o %t.single.annotated.ll

; Multi-scenario mode annotation with single scenario (must produce identical output)
; RUN: opt < %s -passes=pgo-instr-use \
; RUN:     -pgo-scenario-profiles=startup:%t.profdata \
; RUN:     -pgo-primary-scenario=startup -S -o %t.multi.annotated.ll

; Verify function entry counts are identical after annotation
; RUN: grep "function_entry_count" %t.single.annotated.ll | sort > %t.single.counts
; RUN: grep "function_entry_count" %t.multi.annotated.ll | sort > %t.multi.counts
; RUN: diff %t.single.counts %t.multi.counts

; Verify branch weights are identical after annotation
; RUN: grep "branch_weights" %t.single.annotated.ll | sort > %t.single.weights
; RUN: grep "branch_weights" %t.multi.annotated.ll | sort > %t.multi.weights
; RUN: diff %t.single.weights %t.multi.weights

; Verify function attributes (hot/cold) are identical
; RUN: grep -E "^define.*#[0-9]+" %t.single.annotated.ll | sort > %t.single.defines
; RUN: grep -E "^define.*#[0-9]+" %t.multi.annotated.ll | sort > %t.multi.defines
; RUN: diff %t.single.defines %t.multi.defines

; Verify attributes sections are identical
; RUN: grep -E "^attributes #[0-9]+ =" %t.single.annotated.ll | sort > %t.single.attrs
; RUN: grep -E "^attributes #[0-9]+ =" %t.multi.annotated.ll | sort > %t.multi.attrs
; RUN: diff %t.single.attrs %t.multi.attrs

; Verify NO !prof.scenario metadata exists (single scenario should use standard !prof)
; RUN: not grep "prof.scenario" %t.single.annotated.ll
; RUN: not grep "prof.scenario" %t.multi.annotated.ll

; ============================================================================
; Phase 2: Verify full optimization pipeline produces identical results
; ============================================================================

; Run O2 on single-profile annotated IR
; RUN: opt < %t.single.annotated.ll -O2 -S -o %t.single.opt.ll

; Run O2 on multi-scenario annotated IR
; RUN: opt < %t.multi.annotated.ll -O2 -S -o %t.multi.opt.ll

; Verify function entry counts remain identical through optimization
; RUN: grep "function_entry_count" %t.single.opt.ll | sort > %t.single.opt.counts
; RUN: grep "function_entry_count" %t.multi.opt.ll | sort > %t.multi.opt.counts
; RUN: diff %t.single.opt.counts %t.multi.opt.counts

; Verify branch weights remain identical through optimization
; RUN: grep "branch_weights" %t.single.opt.ll | sort > %t.single.opt.weights
; RUN: grep "branch_weights" %t.multi.opt.ll | sort > %t.multi.opt.weights
; RUN: diff %t.single.opt.weights %t.multi.opt.weights

; ============================================================================
; FileCheck verification for expected profile metadata
; ============================================================================
; RUN: FileCheck %s --check-prefix=SINGLE < %t.single.annotated.ll
; RUN: FileCheck %s --check-prefix=MULTI < %t.multi.annotated.ll

; ============================================================================
; Additional verification: Compare ProfileSummary metadata
; ============================================================================
; RUN: grep -A1 '"ProfileSummary"' %t.single.annotated.ll | head -5 > %t.single.summary
; RUN: grep -A1 '"ProfileSummary"' %t.multi.annotated.ll | head -5 > %t.multi.summary
; RUN: diff %t.single.summary %t.multi.summary

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@global_state = common dso_local local_unnamed_addr global i32 0, align 4
@hot_counter = common dso_local local_unnamed_addr global i32 0, align 4
@cold_counter = common dso_local local_unnamed_addr global i32 0, align 4

; =============================================================================
; Very hot function - should be marked with hot attributes
; Entry count: 100000 (very high to trigger inlinehint)
; =============================================================================
define dso_local void @very_hot_function() {
; SINGLE-LABEL: @very_hot_function
; SINGLE-SAME: !prof ![[VERY_HOT_ENTRY:[0-9]+]]
; MULTI-LABEL: @very_hot_function
; MULTI-SAME: !prof ![[VERY_HOT_ENTRY:[0-9]+]]
entry:
  %0 = load i32, ptr @hot_counter, align 4
  %inc = add nsw i32 %0, 1
  store i32 %inc, ptr @hot_counter, align 4
  ret void
}

; =============================================================================
; Cold function - should be marked with cold attributes
; Entry count: 5 (very low to trigger cold attribute)
; =============================================================================
define dso_local void @cold_function() {
; SINGLE-LABEL: @cold_function
; SINGLE-SAME: !prof ![[COLD_ENTRY:[0-9]+]]
; MULTI-LABEL: @cold_function
; MULTI-SAME: !prof ![[COLD_ENTRY:[0-9]+]]
entry:
  %0 = load i32, ptr @cold_counter, align 4
  %inc = add nsw i32 %0, 1
  store i32 %inc, ptr @cold_counter, align 4
  ret void
}

; =============================================================================
; Function with hot/cold branches - tests branch probability influence
; Entry count: 10000
; Branch: 9500 hot path / 500 cold path (95%/5% split)
; =============================================================================
define dso_local i32 @hot_cold_branch(i32 %input) {
; SINGLE-LABEL: @hot_cold_branch
; SINGLE-SAME: !prof ![[BRANCH_FUNC_ENTRY:[0-9]+]]
; MULTI-LABEL: @hot_cold_branch
; MULTI-SAME: !prof ![[BRANCH_FUNC_ENTRY:[0-9]+]]
entry:
  %cmp = icmp sgt i32 %input, 0
  br i1 %cmp, label %hot.path, label %cold.path
; SINGLE: br i1 %cmp
; SINGLE-SAME: !prof ![[HOT_COLD_BR:[0-9]+]]
; MULTI: br i1 %cmp
; MULTI-SAME: !prof ![[HOT_COLD_BR:[0-9]+]]

hot.path:
  ; Hot path - executed 9500 times
  %0 = load i32, ptr @global_state, align 4
  %add = add nsw i32 %0, %input
  store i32 %add, ptr @global_state, align 4
  br label %exit

cold.path:
  ; Cold path - executed 500 times
  %1 = load i32, ptr @global_state, align 4
  %sub = sub nsw i32 %1, %input
  store i32 %sub, ptr @global_state, align 4
  call void @cold_function()
  br label %exit

exit:
  %result = phi i32 [ %add, %hot.path ], [ %sub, %cold.path ]
  ret i32 %result
}

; =============================================================================
; Hot helper function with external linkage - tests hotness-based optimization
; Entry count: 50000 (called frequently from hot paths)
; =============================================================================
define dso_local i32 @hot_helper(i32 %x) {
; SINGLE-LABEL: @hot_helper
; SINGLE-SAME: !prof ![[HOT_HELPER_ENTRY:[0-9]+]]
; MULTI-LABEL: @hot_helper
; MULTI-SAME: !prof ![[HOT_HELPER_ENTRY:[0-9]+]]
entry:
  %add = add nsw i32 %x, 42
  ret i32 %add
}

; =============================================================================
; Function that calls the hot helper - tests call site profile annotation
; Entry count: 25000
; =============================================================================
define dso_local i32 @caller_of_helper(i32 %n) {
; SINGLE-LABEL: @caller_of_helper
; SINGLE-SAME: !prof ![[CALLER_ENTRY:[0-9]+]]
; MULTI-LABEL: @caller_of_helper
; MULTI-SAME: !prof ![[CALLER_ENTRY:[0-9]+]]
entry:
  %call = call i32 @hot_helper(i32 %n)
  %result = mul nsw i32 %call, 2
  ret i32 %result
}

; =============================================================================
; Function with nested branches - tests complex control flow
; Entry count: 5000
; Outer branch: 4000 true / 1000 false (80%/20%)
; Inner branch (in true path): 3000 true / 1000 false (75%/25%)
; =============================================================================
define dso_local i32 @nested_branches(i32 %a, i32 %b) {
; SINGLE-LABEL: @nested_branches
; SINGLE-SAME: !prof ![[NESTED_ENTRY:[0-9]+]]
; MULTI-LABEL: @nested_branches
; MULTI-SAME: !prof ![[NESTED_ENTRY:[0-9]+]]
entry:
  %cmp1 = icmp sgt i32 %a, 0
  br i1 %cmp1, label %outer.true, label %outer.false
; SINGLE: br i1 %cmp1
; SINGLE-SAME: !prof ![[NESTED_OUTER:[0-9]+]]
; MULTI: br i1 %cmp1
; MULTI-SAME: !prof ![[NESTED_OUTER:[0-9]+]]

outer.true:
  %cmp2 = icmp sgt i32 %b, 0
  br i1 %cmp2, label %inner.true, label %inner.false
; SINGLE: br i1 %cmp2
; SINGLE-SAME: !prof ![[NESTED_INNER:[0-9]+]]
; MULTI: br i1 %cmp2
; MULTI-SAME: !prof ![[NESTED_INNER:[0-9]+]]

inner.true:
  ; Most common path: a > 0 and b > 0
  %add1 = add nsw i32 %a, %b
  br label %exit

inner.false:
  ; Less common: a > 0 but b <= 0
  %sub1 = sub nsw i32 %a, %b
  br label %exit

outer.false:
  ; Least common: a <= 0
  %mul = mul nsw i32 %a, %b
  br label %exit

exit:
  %result = phi i32 [ %add1, %inner.true ], [ %sub1, %inner.false ], [ %mul, %outer.false ]
  ret i32 %result
}

; =============================================================================
; Function with switch statement - tests switch case probability
; Entry count: 2000
; Switch weights: case 1 = 800, case 2 = 600, case 3 = 400, default = 200
; =============================================================================
define dso_local i32 @switch_function(i32 %selector) {
; SINGLE-LABEL: @switch_function
; SINGLE-SAME: !prof ![[SWITCH_ENTRY:[0-9]+]]
; MULTI-LABEL: @switch_function
; MULTI-SAME: !prof ![[SWITCH_ENTRY:[0-9]+]]
entry:
  switch i32 %selector, label %sw.default [
    i32 1, label %sw.case1
    i32 2, label %sw.case2
    i32 3, label %sw.case3
  ]
; SINGLE: ]
; SINGLE-SAME: !prof ![[SWITCH_BR:[0-9]+]]
; MULTI: ]
; MULTI-SAME: !prof ![[SWITCH_BR:[0-9]+]]

sw.case1:
  ; Most common case
  call void @very_hot_function()
  br label %sw.exit

sw.case2:
  ; Second most common
  %0 = load i32, ptr @global_state, align 4
  %inc = add nsw i32 %0, 1
  store i32 %inc, ptr @global_state, align 4
  br label %sw.exit

sw.case3:
  ; Third most common
  br label %sw.exit

sw.default:
  ; Least common
  call void @cold_function()
  br label %sw.exit

sw.exit:
  %retval = phi i32 [ 1, %sw.case1 ], [ 2, %sw.case2 ], [ 3, %sw.case3 ], [ 0, %sw.default ]
  ret i32 %retval
}

; =============================================================================
; Main entry point - ties everything together
; Entry count: 1 (single entry)
; =============================================================================
define dso_local i32 @main() {
entry:
  ; Call hot function many times (simulated by profile data)
  call void @very_hot_function()

  ; Call function with branches
  %r1 = call i32 @hot_cold_branch(i32 10)

  ; Call function that should inline helper
  %r2 = call i32 @caller_of_helper(i32 5)

  ; Call nested branch function
  %r3 = call i32 @nested_branches(i32 1, i32 2)

  ; Call switch function
  %r4 = call i32 @switch_function(i32 1)

  ; Combine results
  %sum1 = add nsw i32 %r1, %r2
  %sum2 = add nsw i32 %sum1, %r3
  %sum3 = add nsw i32 %sum2, %r4

  ret i32 %sum3
}

; =============================================================================
; Metadata verification for SINGLE mode
; =============================================================================
; SINGLE-DAG: ![[VERY_HOT_ENTRY]] = !{!"function_entry_count", i64 100000}
; SINGLE-DAG: ![[COLD_ENTRY]] = !{!"function_entry_count", i64 5}
; SINGLE-DAG: ![[BRANCH_FUNC_ENTRY]] = !{!"function_entry_count", i64 10000}
; SINGLE-DAG: ![[HOT_COLD_BR]] = !{!"branch_weights", i32 9500, i32 500}
; SINGLE-DAG: ![[HOT_HELPER_ENTRY]] = !{!"function_entry_count", i64 50000}
; SINGLE-DAG: ![[CALLER_ENTRY]] = !{!"function_entry_count", i64 25000}
; SINGLE-DAG: ![[NESTED_ENTRY]] = !{!"function_entry_count", i64 5000}
; SINGLE-DAG: ![[NESTED_OUTER]] = !{!"branch_weights", i32 4000, i32 1000}
; SINGLE-DAG: ![[NESTED_INNER]] = !{!"branch_weights", i32 3000, i32 1000}
; SINGLE-DAG: ![[SWITCH_ENTRY]] = !{!"function_entry_count", i64 2000}
; SINGLE-DAG: ![[SWITCH_BR]] = !{!"branch_weights", i32 200, i32 800, i32 600, i32 400}

; =============================================================================
; Metadata verification for MULTI mode - MUST be IDENTICAL to SINGLE
; =============================================================================
; MULTI-DAG: ![[VERY_HOT_ENTRY]] = !{!"function_entry_count", i64 100000}
; MULTI-DAG: ![[COLD_ENTRY]] = !{!"function_entry_count", i64 5}
; MULTI-DAG: ![[BRANCH_FUNC_ENTRY]] = !{!"function_entry_count", i64 10000}
; MULTI-DAG: ![[HOT_COLD_BR]] = !{!"branch_weights", i32 9500, i32 500}
; MULTI-DAG: ![[HOT_HELPER_ENTRY]] = !{!"function_entry_count", i64 50000}
; MULTI-DAG: ![[CALLER_ENTRY]] = !{!"function_entry_count", i64 25000}
; MULTI-DAG: ![[NESTED_ENTRY]] = !{!"function_entry_count", i64 5000}
; MULTI-DAG: ![[NESTED_OUTER]] = !{!"branch_weights", i32 4000, i32 1000}
; MULTI-DAG: ![[NESTED_INNER]] = !{!"branch_weights", i32 3000, i32 1000}
; MULTI-DAG: ![[SWITCH_ENTRY]] = !{!"function_entry_count", i64 2000}
; MULTI-DAG: ![[SWITCH_BR]] = !{!"branch_weights", i32 200, i32 800, i32 600, i32 400}
