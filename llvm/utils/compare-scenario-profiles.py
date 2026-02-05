#!/usr/bin/env python3
"""
Compare !prof metadata across single-profile and multi-scenario IRPGO outputs.

This script analyzes LLVM IR files and generates a detailed report comparing
profile metadata between:
1. Single startup profile
2. Single steady profile
3. Multi-scenario profile (with one as primary)

Usage:
    compare-scenario-profiles.py <startup_ir> <steady_ir> <multi_ir>
    compare-scenario-profiles.py --generate <source_ll> <startup_prof> <steady_prof> [--opt PATH]

Examples:
    # Compare existing IR files:
    ./compare-scenario-profiles.py startup.ll steady.ll multi.ll

    # Generate IR files and compare:
    ./compare-scenario-profiles.py --generate source.ll startup.profdata steady.profdata

    # Filter by function and profile kind:
    ./compare-scenario-profiles.py startup.ll steady.ll multi.ll --function warm_cache --prof_kind entry_count
"""

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class ProfMetadata:
    """Represents a !prof or !prof.scenario metadata entry."""
    kind: str  # "branch_weights", "function_entry_count", "VP", etc.
    values: list
    raw: str

    def __str__(self):
        if self.kind == "branch_weights":
            return f"branch_weights [{', '.join(map(str, self.values))}]"
        elif self.kind == "function_entry_count":
            return f"entry_count {self.values[0]}"
        elif self.kind == "VP":
            return f"VP [{len(self.values)} entries]"
        return self.raw


@dataclass
class ScenarioMetadata:
    """Represents !prof.scenario with per-scenario data."""
    scenarios: dict  # scenario_name -> ProfMetadata
    raw: str

    def __str__(self):
        parts = []
        for name, meta in self.scenarios.items():
            parts.append(f"{name}: {meta}")
        return "; ".join(parts)


@dataclass
class InstructionProf:
    """Profile data for a single instruction or function."""
    location: str  # function name or "func:instruction"
    instruction: str  # the instruction text
    prof: Optional[ProfMetadata] = None
    prof_scenario: Optional[ScenarioMetadata] = None


@dataclass
class ReportEntry:
    """A single entry in the comparison report."""
    index: int
    location: str
    instruction: str
    startup_single: Optional[ProfMetadata]
    steady_single: Optional[ProfMetadata]
    multi_primary: Optional[ProfMetadata]
    multi_scenario: Optional[ScenarioMetadata]
    issues: list = field(default_factory=list)


def parse_prof_metadata(md_str: str) -> Optional[ProfMetadata]:
    """Parse a !prof metadata node string."""
    # Match: !{!"branch_weights", i32 80, i32 20}
    bw_match = re.search(r'!\{!"branch_weights"(?:_expect)?(?:, i32 (\d+))+\}', md_str)
    if bw_match:
        weights = re.findall(r'i32 (\d+)', md_str)
        return ProfMetadata("branch_weights", [int(w) for w in weights], md_str)

    # Match: !{!"function_entry_count", i64 1000}
    ec_match = re.search(r'!\{!"function_entry_count", i64 (\d+)\}', md_str)
    if ec_match:
        return ProfMetadata("function_entry_count", [int(ec_match.group(1))], md_str)

    # Match: !{!"VP", i32 0, i64 count, ...}
    vp_match = re.search(r'!\{!"VP"', md_str)
    if vp_match:
        values = re.findall(r'i64 (\d+)', md_str)
        return ProfMetadata("VP", [int(v) for v in values], md_str)

    return None


def parse_scenario_metadata(md_str: str, md_map: dict) -> Optional[ScenarioMetadata]:
    """Parse a !prof.scenario metadata node."""
    # Format: !{!"startup", !N1, !"steady", !N2}
    scenarios = {}
    # Find scenario entries: !"name", !N pairs
    pattern = r'!"(\w+)", !(\d+)'
    for match in re.finditer(pattern, md_str):
        scenario_name = match.group(1)
        ref_id = match.group(2)
        if ref_id in md_map:
            prof = parse_prof_metadata(md_map[ref_id])
            if prof:
                scenarios[scenario_name] = prof
    if scenarios:
        return ScenarioMetadata(scenarios, md_str)
    return None


def extract_metadata_map(ir_content: str) -> dict:
    """Extract all metadata definitions from IR."""
    md_map = {}
    # Match: !N = !{...} or !N = distinct !{...}
    for match in re.finditer(r'^!(\d+) = (?:distinct )?(!.*?)$', ir_content, re.MULTILINE):
        md_id = match.group(1)
        md_value = match.group(2)
        md_map[md_id] = md_value
    return md_map


def extract_profs_from_ir(ir_content: str) -> list:
    """Extract all !prof entries from IR with their locations."""
    entries = []
    md_map = extract_metadata_map(ir_content)

    current_func = None
    lines = ir_content.split('\n')

    for line in lines:
        # Track current function
        func_match = re.match(r'define\s+.*?@(\w+)\s*\(', line)
        if func_match:
            current_func = func_match.group(1)

            # Check for function-level !prof
            prof_match = re.search(r'!prof !(\d+)', line)
            scenario_match = re.search(r'!prof\.scenario !(\d+)', line)

            if prof_match or scenario_match:
                entry = InstructionProf(
                    location=current_func,
                    instruction=f"define @{current_func}"
                )
                if prof_match and prof_match.group(1) in md_map:
                    entry.prof = parse_prof_metadata(md_map[prof_match.group(1)])
                if scenario_match and scenario_match.group(1) in md_map:
                    entry.prof_scenario = parse_scenario_metadata(
                        md_map[scenario_match.group(1)], md_map
                    )
                entries.append(entry)
            continue

        # Check for instruction-level !prof
        if current_func and ('!prof ' in line or '!prof.scenario ' in line):
            # Extract instruction
            instr = line.strip()
            if instr.startswith(';'):
                continue

            prof_match = re.search(r'!prof !(\d+)', line)
            scenario_match = re.search(r'!prof\.scenario !(\d+)', line)

            entry = InstructionProf(
                location=f"{current_func}",
                instruction=instr[:60] + "..." if len(instr) > 60 else instr
            )

            if prof_match and prof_match.group(1) in md_map:
                entry.prof = parse_prof_metadata(md_map[prof_match.group(1)])
            if scenario_match and scenario_match.group(1) in md_map:
                entry.prof_scenario = parse_scenario_metadata(
                    md_map[scenario_match.group(1)], md_map
                )

            if entry.prof or entry.prof_scenario:
                entries.append(entry)

    return entries


def generate_ir_files(source_ll: str, startup_prof: str, steady_prof: str,
                      opt_path: str = "opt") -> tuple:
    """Generate the three IR files for comparison."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir = Path(tmpdir)

        startup_ir = tmpdir / "startup_single.ll"
        steady_ir = tmpdir / "steady_single.ll"
        multi_ir = tmpdir / "multi_scenario.ll"

        # Generate startup-only IR
        cmd = [opt_path, source_ll, "-passes=pgo-instr-use",
               f"-pgo-test-profile-file={startup_prof}", "-S", "-o", str(startup_ir)]
        subprocess.run(cmd, check=True, capture_output=True)

        # Generate steady-only IR
        cmd = [opt_path, source_ll, "-passes=pgo-instr-use",
               f"-pgo-test-profile-file={steady_prof}", "-S", "-o", str(steady_ir)]
        subprocess.run(cmd, check=True, capture_output=True)

        # Generate multi-scenario IR (steady as primary)
        cmd = [opt_path, source_ll, "-passes=pgo-instr-use",
               f"-pgo-scenario-profiles=startup:{startup_prof},steady:{steady_prof}",
               "-pgo-primary-scenario=steady",
               f"-pgo-test-profile-file={steady_prof}",
               "-S", "-o", str(multi_ir)]
        subprocess.run(cmd, check=True, capture_output=True)

        return (startup_ir.read_text(), steady_ir.read_text(), multi_ir.read_text())


def correlate_entries(startup_entries: list, steady_entries: list,
                      multi_entries: list, primary: str = "steady") -> list:
    """Correlate entries across the three files."""
    # Build lookup maps
    def make_key(entry):
        # Use function + truncated instruction as key for better matching
        # Include enough of the instruction to distinguish different branches
        instr = entry.instruction if entry.instruction else ""
        # Extract a meaningful identifier from the instruction
        # For branches: use the condition variable (e.g., %tobool41.not)
        # For defines: use the function name
        if instr.startswith("define"):
            key_part = "define"
        elif instr.startswith("br "):
            # Extract the condition or first label for uniqueness
            key_part = instr[:80]  # Use more of the instruction
        elif instr.startswith("select "):
            key_part = instr[:80]
        else:
            key_part = instr.split()[0] if instr else ""
        return (entry.location, key_part)

    all_keys = set()
    startup_map = {}
    steady_map = {}
    multi_map = {}

    for e in startup_entries:
        key = make_key(e)
        startup_map[key] = e
        all_keys.add(key)

    for e in steady_entries:
        key = make_key(e)
        steady_map[key] = e
        all_keys.add(key)

    for e in multi_entries:
        key = make_key(e)
        multi_map[key] = e
        all_keys.add(key)

    # Generate report entries
    report = []
    for idx, key in enumerate(sorted(all_keys), 1):
        startup = startup_map.get(key)
        steady = steady_map.get(key)
        multi = multi_map.get(key)

        # Determine instruction text
        instr = ""
        if multi:
            instr = multi.instruction
        elif startup:
            instr = startup.instruction
        elif steady:
            instr = steady.instruction

        entry = ReportEntry(
            index=idx,
            location=key[0],
            instruction=instr,
            startup_single=startup.prof if startup else None,
            steady_single=steady.prof if steady else None,
            multi_primary=multi.prof if multi else None,
            multi_scenario=multi.prof_scenario if multi else None,
        )

        # Detect issues
        detect_issues(entry, primary)
        report.append(entry)

    return report


def detect_issues(entry: ReportEntry, primary: str = "steady"):
    """Detect potential issues in the entry."""
    issues = []

    # Issue 1: Missing !prof.scenario when single profiles exist
    if (entry.startup_single or entry.steady_single) and not entry.multi_scenario:
        if entry.multi_primary:
            issues.append("MISSING_SCENARIO: Has !prof but no !prof.scenario")

    # Issue 2: !prof.scenario doesn't match single profile values
    # Note: A missing scenario in !prof.scenario is VALID if the single profile
    # had all-zero counts for that function (the new correct behavior).
    # We only flag it as an issue if the single profile had non-zero counts.
    if entry.multi_scenario:
        if entry.startup_single:
            startup_scen = entry.multi_scenario.scenarios.get("startup")
            if startup_scen:
                if startup_scen.values != entry.startup_single.values:
                    issues.append(f"STARTUP_MISMATCH: scenario={startup_scen.values} vs single={entry.startup_single.values}")
            else:
                # Scenario missing - only an issue if single profile had non-zero data
                if entry.startup_single.kind == "branch_weights":
                    if any(v > 0 for v in entry.startup_single.values):
                        issues.append("STARTUP_MISSING: startup scenario not in !prof.scenario but single has non-zero data")
                    # else: valid - single profile had all zeros, so scenario correctly omitted
                elif entry.startup_single.kind == "function_entry_count":
                    if entry.startup_single.values[0] > 0:
                        issues.append("STARTUP_MISSING: startup scenario not in !prof.scenario but single has non-zero entry count")

        if entry.steady_single:
            steady_scen = entry.multi_scenario.scenarios.get("steady")
            if steady_scen:
                if steady_scen.values != entry.steady_single.values:
                    issues.append(f"STEADY_MISMATCH: scenario={steady_scen.values} vs single={entry.steady_single.values}")
            else:
                # Scenario missing - only an issue if single profile had non-zero data
                if entry.steady_single.kind == "branch_weights":
                    if any(v > 0 for v in entry.steady_single.values):
                        issues.append("STEADY_MISSING: steady scenario not in !prof.scenario but single has non-zero data")
                    # else: valid - single profile had all zeros, so scenario correctly omitted
                elif entry.steady_single.kind == "function_entry_count":
                    if entry.steady_single.values[0] > 0:
                        issues.append("STEADY_MISSING: steady scenario not in !prof.scenario but single has non-zero entry count")

    # Issue 3: Primary profile doesn't match expected single profile
    if entry.multi_primary:
        if primary == "steady" and entry.steady_single:
            if entry.multi_primary.values != entry.steady_single.values:
                issues.append(f"PRIMARY_MISMATCH: primary={entry.multi_primary.values} vs steady={entry.steady_single.values}")
        elif primary == "startup" and entry.startup_single:
            if entry.multi_primary.values != entry.startup_single.values:
                issues.append(f"PRIMARY_MISMATCH: primary={entry.multi_primary.values} vs startup={entry.startup_single.values}")

    # Issue 4: Entry count issues
    if entry.startup_single and entry.startup_single.kind == "function_entry_count":
        if entry.multi_scenario:
            startup_scen = entry.multi_scenario.scenarios.get("startup")
            if startup_scen and startup_scen.kind == "function_entry_count":
                if startup_scen.values[0] != entry.startup_single.values[0]:
                    issues.append(f"ENTRY_COUNT_MISMATCH: startup scenario={startup_scen.values[0]} vs single={entry.startup_single.values[0]}")

    # Issue 5: Branch direction inversion
    if entry.startup_single and entry.startup_single.kind == "branch_weights":
        if len(entry.startup_single.values) == 2:
            single_direction = "true-heavy" if entry.startup_single.values[0] > entry.startup_single.values[1] else "false-heavy"
            if entry.multi_scenario:
                startup_scen = entry.multi_scenario.scenarios.get("startup")
                if startup_scen and startup_scen.kind == "branch_weights" and len(startup_scen.values) == 2:
                    scen_direction = "true-heavy" if startup_scen.values[0] > startup_scen.values[1] else "false-heavy"
                    if single_direction != scen_direction:
                        issues.append(f"DIRECTION_INVERTED: single={single_direction}, scenario={scen_direction}")

    # Issue 6: Suspicious equal weights in scenarios (indicates zero-count default)
    # When a scenario has all equal weights like [1, 1] or [1, 1, 1], this COULD be:
    # 1. Legitimate: the branch was profiled with equal counts
    # 2. Bug: the old code defaulted to [1, 1, ...] for zero-count scenarios
    #
    # We only flag it as suspicious if the corresponding single profile has
    # DIFFERENT (non-equal) weights, which would indicate data was lost.
    # If the single profile also has [1, 1], that's legitimate profiling data.
    if entry.multi_scenario:
        for scen_name, scen_prof in entry.multi_scenario.scenarios.items():
            if scen_prof.kind == "branch_weights" and len(scen_prof.values) >= 2:
                # Check if all weights are equal (potentially suspicious pattern)
                if len(set(scen_prof.values)) == 1 and scen_prof.values[0] == 1:
                    # All weights are 1 - check if single profile differs
                    single_prof = None
                    if scen_name == "startup" and entry.startup_single:
                        single_prof = entry.startup_single
                    elif scen_name == "steady" and entry.steady_single:
                        single_prof = entry.steady_single

                    if single_prof and single_prof.kind == "branch_weights":
                        # Only flag if single profile has different weights
                        if single_prof.values != scen_prof.values:
                            issues.append(f"EQUAL_WEIGHTS: {scen_name} scenario has all-equal weights {scen_prof.values} but single profile has {single_prof.values}")
                    elif single_prof is None:
                        # No single profile to compare - this is suspicious
                        issues.append(f"EQUAL_WEIGHTS: {scen_name} scenario has all-equal weights {scen_prof.values} with no single profile to verify")

    entry.issues = issues


def filter_report(report: list, function_filter: str = None,
                  prof_kind_filter: str = None) -> list:
    """Filter report entries by function name and/or profile kind."""
    filtered = []

    # Map user-friendly names to internal kind names
    kind_map = {
        "entry_count": "function_entry_count",
        "branch_weights": "branch_weights",
        "VP": "VP",
    }

    internal_kind = kind_map.get(prof_kind_filter) if prof_kind_filter else None

    for entry in report:
        # Filter by function name
        if function_filter and entry.location != function_filter:
            continue

        # Filter by profile kind
        if internal_kind:
            # Check if any of the profile metadata matches the kind
            kinds_present = set()
            if entry.startup_single:
                kinds_present.add(entry.startup_single.kind)
            if entry.steady_single:
                kinds_present.add(entry.steady_single.kind)
            if entry.multi_primary:
                kinds_present.add(entry.multi_primary.kind)
            if entry.multi_scenario:
                for scen_prof in entry.multi_scenario.scenarios.values():
                    kinds_present.add(scen_prof.kind)

            if internal_kind not in kinds_present:
                continue

        filtered.append(entry)

    return filtered


def format_report(report: list, show_all: bool = False) -> str:
    """Format the report as a readable string."""
    lines = []
    lines.append("=" * 100)
    lines.append("MULTI-SCENARIO PROFILE COMPARISON REPORT")
    lines.append("=" * 100)
    lines.append("")

    # Summary
    total = len(report)
    with_issues = sum(1 for e in report if e.issues)
    lines.append(f"Total entries: {total}")
    lines.append(f"Entries with issues: {with_issues}")
    lines.append("")

    # Issue summary
    issue_counts = {}
    for entry in report:
        for issue in entry.issues:
            issue_type = issue.split(":")[0]
            issue_counts[issue_type] = issue_counts.get(issue_type, 0) + 1

    if issue_counts:
        lines.append("Issue Summary:")
        for issue_type, count in sorted(issue_counts.items()):
            lines.append(f"  {issue_type}: {count}")
        lines.append("")

    lines.append("-" * 100)
    lines.append("")

    # Detailed entries
    for entry in report:
        if not show_all and not entry.issues:
            continue

        lines.append(f"[{entry.index}] {entry.location}")
        lines.append(f"    Instruction: {entry.instruction}")
        lines.append("")

        lines.append(f"    Startup (single):  {entry.startup_single or 'N/A'}")
        lines.append(f"    Steady (single):   {entry.steady_single or 'N/A'}")
        lines.append(f"    Multi (!prof):     {entry.multi_primary or 'N/A'}")
        lines.append(f"    Multi (scenario):  {entry.multi_scenario or 'N/A'}")

        if entry.issues:
            lines.append("")
            lines.append("    ISSUES:")
            for issue in entry.issues:
                lines.append(f"      - {issue}")

        lines.append("")
        lines.append("-" * 100)
        lines.append("")

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Compare !prof metadata across single and multi-scenario IRPGO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )

    parser.add_argument("--generate", action="store_true",
                        help="Generate IR files from source and profiles")
    parser.add_argument("--opt", default="opt",
                        help="Path to opt binary (default: opt)")
    parser.add_argument("--all", action="store_true",
                        help="Show all entries, not just those with issues")
    parser.add_argument("--output", "-o", type=str,
                        help="Output file (default: stdout)")
    parser.add_argument("--function", type=str,
                        help="Filter to only show entries from this function")
    parser.add_argument("--prof_kind", type=str,
                        choices=["entry_count", "branch_weights", "VP"],
                        help="Filter to only show entries of this profile kind")
    parser.add_argument("--primary", type=str, default="steady",
                        choices=["startup", "steady"],
                        help="Which profile is the primary (default: steady)")
    parser.add_argument("files", nargs="+",
                        help="IR files or source + profiles")

    args = parser.parse_args()

    if args.generate:
        if len(args.files) != 3:
            parser.error("--generate requires: <source.ll> <startup.profdata> <steady.profdata>")
        startup_ir, steady_ir, multi_ir = generate_ir_files(
            args.files[0], args.files[1], args.files[2], args.opt
        )
    else:
        if len(args.files) != 3:
            parser.error("Requires 3 IR files: <startup_ir> <steady_ir> <multi_ir>")
        startup_ir = Path(args.files[0]).read_text()
        steady_ir = Path(args.files[1]).read_text()
        multi_ir = Path(args.files[2]).read_text()

    # Extract profile entries
    startup_entries = extract_profs_from_ir(startup_ir)
    steady_entries = extract_profs_from_ir(steady_ir)
    multi_entries = extract_profs_from_ir(multi_ir)

    print(f"Extracted: {len(startup_entries)} startup, {len(steady_entries)} steady, {len(multi_entries)} multi",
          file=sys.stderr)

    # Correlate and generate report
    report = correlate_entries(startup_entries, steady_entries, multi_entries, args.primary)

    # Apply filters if specified
    if args.function or args.prof_kind:
        report = filter_report(report, args.function, args.prof_kind)
        filter_desc = []
        if args.function:
            filter_desc.append(f"function={args.function}")
        if args.prof_kind:
            filter_desc.append(f"prof_kind={args.prof_kind}")
        print(f"Filtered by: {', '.join(filter_desc)} ({len(report)} entries remaining)",
              file=sys.stderr)

    # Format output
    output = format_report(report, show_all=args.all)

    if args.output:
        Path(args.output).write_text(output)
        print(f"Report written to {args.output}", file=sys.stderr)
    else:
        print(output)

    # Exit with error code if issues found
    issues_found = any(e.issues for e in report)
    sys.exit(1 if issues_found else 0)


if __name__ == "__main__":
    main()
