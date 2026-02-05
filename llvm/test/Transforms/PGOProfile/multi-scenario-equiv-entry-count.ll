; Test that multi-scenario PGO with a single scenario produces IDENTICAL function
; entry counts to single-profile PGO mode.
;
; This test verifies that when using multi-scenario PGO with only one scenario,
; the resulting function_entry_count metadata is identical to single-profile mode.

; RUN: llvm-profdata merge %S/Inputs/multi-scenario-equiv-entry-count.proftext -o %t.profdata

; Single-profile mode
; RUN: opt < %s -passes=pgo-instr-use -pgo-test-profile-file=%t.profdata -S -o %t.single.ll

; Multi-scenario mode with single scenario (scenario name: "default")
; RUN: opt < %s -passes=pgo-instr-use -pgo-scenario-profiles=default:%t.profdata -S -o %t.multi.ll

; Verify function entry counts are IDENTICAL between single and multi-scenario modes
; RUN: FileCheck %s --check-prefix=SINGLE < %t.single.ll
; RUN: FileCheck %s --check-prefix=MULTI < %t.multi.ll

; Verify that the outputs are identical by comparing the key metadata
; Extract function_entry_count values and compare
; RUN: grep "function_entry_count" %t.single.ll | sort > %t.single.counts
; RUN: grep "function_entry_count" %t.multi.ll | sort > %t.multi.counts
; RUN: diff %t.single.counts %t.multi.counts

; Extract ProfileSummary and compare (excluding any scenario-specific metadata)
; RUN: grep -A1 '"ProfileSummary"' %t.single.ll | head -20 > %t.single.summary
; RUN: grep -A1 '"ProfileSummary"' %t.multi.ll | head -20 > %t.multi.summary
; RUN: diff %t.single.summary %t.multi.summary

; Verify hot/cold attributes are identical
; RUN: grep -E "^define.*#[0-9]+" %t.single.ll | sort > %t.single.attrs
; RUN: grep -E "^define.*#[0-9]+" %t.multi.ll | sort > %t.multi.attrs
; RUN: diff %t.single.attrs %t.multi.attrs

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

@s = common dso_local local_unnamed_addr global i32 0, align 4

; Very hot function - 50000 entry count
define void @very_hot_func() {
; SINGLE-LABEL: define void @very_hot_func()
; SINGLE-SAME: #[[HOT_ATTR:[0-9]+]]
; SINGLE-SAME: !prof ![[VERY_HOT_COUNT:[0-9]+]]
; MULTI-LABEL: define void @very_hot_func()
; MULTI-SAME: #[[HOT_ATTR:[0-9]+]]
; MULTI-SAME: !prof ![[VERY_HOT_COUNT:[0-9]+]]
entry:
  %0 = load i32, ptr @s, align 4
  %add = add nsw i32 %0, 1
  store i32 %add, ptr @s, align 4
  ret void
}

; Hot function - 9000 entry count
define void @hot_func() {
; SINGLE-LABEL: define void @hot_func()
; SINGLE-SAME: #[[HOT_ATTR]]
; SINGLE-SAME: !prof ![[HOT_COUNT:[0-9]+]]
; MULTI-LABEL: define void @hot_func()
; MULTI-SAME: #[[HOT_ATTR]]
; MULTI-SAME: !prof ![[HOT_COUNT:[0-9]+]]
entry:
  %0 = load i32, ptr @s, align 4
  %add = add nsw i32 %0, 4
  store i32 %add, ptr @s, align 4
  ret void
}

; Medium function - 500 entry count
define void @med_func() {
; SINGLE-LABEL: define void @med_func()
; SINGLE-NOT: #{{[0-9]+}}
; SINGLE-SAME: !prof ![[MED_COUNT:[0-9]+]]
; MULTI-LABEL: define void @med_func()
; MULTI-NOT: #{{[0-9]+}}
; MULTI-SAME: !prof ![[MED_COUNT:[0-9]+]]
entry:
  store i32 2, ptr @s, align 4
  ret void
}

; Cold function - 10 entry count
define void @cold_func() {
; SINGLE-LABEL: define void @cold_func()
; SINGLE-SAME: #[[COLD_ATTR:[0-9]+]]
; SINGLE-SAME: !prof ![[COLD_COUNT:[0-9]+]]
; MULTI-LABEL: define void @cold_func()
; MULTI-SAME: #[[COLD_ATTR:[0-9]+]]
; MULTI-SAME: !prof ![[COLD_COUNT:[0-9]+]]
entry:
  store i32 0, ptr @s, align 4
  ret void
}

; Verify exact function_entry_count values for SINGLE mode
; SINGLE-DAG: attributes #[[HOT_ATTR]] = { inlinehint }
; SINGLE-DAG: attributes #[[COLD_ATTR]] = { cold }
; SINGLE-DAG: ![[COLD_COUNT]] = !{!"function_entry_count", i64 10}
; SINGLE-DAG: ![[MED_COUNT]] = !{!"function_entry_count", i64 500}
; SINGLE-DAG: ![[HOT_COUNT]] = !{!"function_entry_count", i64 9000}
; SINGLE-DAG: ![[VERY_HOT_COUNT]] = !{!"function_entry_count", i64 50000}

; Verify exact function_entry_count values for MULTI mode - MUST be identical
; MULTI-DAG: attributes #[[HOT_ATTR]] = { inlinehint }
; MULTI-DAG: attributes #[[COLD_ATTR]] = { cold }
; MULTI-DAG: ![[COLD_COUNT]] = !{!"function_entry_count", i64 10}
; MULTI-DAG: ![[MED_COUNT]] = !{!"function_entry_count", i64 500}
; MULTI-DAG: ![[HOT_COUNT]] = !{!"function_entry_count", i64 9000}
; MULTI-DAG: ![[VERY_HOT_COUNT]] = !{!"function_entry_count", i64 50000}

; Verify ProfileSummary metadata is present
; SINGLE-DAG: !{i32 1, !"ProfileSummary", !{{[0-9]+}}}
; MULTI-DAG: !{i32 1, !"ProfileSummary", !{{[0-9]+}}}
