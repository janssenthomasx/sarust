#!/usr/bin/env python3
"""Validate a closed inventory of compiler differential receipts (stdlib only)."""

import argparse
import json
import sys
from pathlib import Path


GREEN = frozenset({"match", "expected_reject"})
NON_GREEN = frozenset({
    "mismatch", "silent_accept", "false_reject", "unsupported", "trap",
    "timeout", "tool_error", "blocked", "not_run",
})
OUTPUT_PAIRS = (
    ("stdout", "oracle_stdout_path", "candidate_stdout_path"),
    ("stderr", "oracle_stderr_path", "candidate_stderr_path"),
)
CHUNK_SIZE = 64 * 1024


def unique_fields(entries):
    result = {}
    for key, value in entries:
        if key in result:
            raise ValueError(f"duplicate JSON field {key!r}")
        result[key] = value
    return result


def decode(text):
    return json.loads(text, object_pairs_hook=unique_fields)


def valid_id(value):
    return (isinstance(value, str) and bool(value) and value == value.strip()
            and all(ord(char) >= 32 and ord(char) != 127 for char in value))


def read_manifest(path, issues):
    try:
        manifest = decode(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        issues.append(f"manifest: {exc}")
        return set()
    if not isinstance(manifest, list) or not manifest:
        issues.append("manifest: expected a non-empty JSON list of case IDs")
        return set()
    expected = set()
    for index, item in enumerate(manifest, 1):
        case_id = item.get("case_id") if isinstance(item, dict) else item
        if not valid_id(case_id):
            issues.append(f"manifest entry {index}: missing or invalid case_id")
        elif case_id in expected:
            issues.append(f"manifest entry {index}: duplicate case_id {case_id!r}")
        else:
            expected.add(case_id)
    return expected


def check_phases(phases, label, issues):
    if not isinstance(phases, list):
        issues.append(f"{label}: phases must be a list")
        return
    names = set()
    for index, phase in enumerate(phases, 1):
        if not isinstance(phase, dict) or not valid_id(name := phase.get("name")):
            issues.append(f"{label}: phase {index} is missing a valid name")
            continue
        if name in names:
            issues.append(f"{label}: duplicate phase {name!r}")
        names.add(name)
        status = phase.get("status")
        if status is not None:
            kind = status if status in ("timeout", "tool_error") else "invalid status"
            issues.append(f"{label}: phase {name!r} did not complete ({kind})")
            continue
        actual = phase.get("returncode")
        expected = phase.get("expected_returncode", 0)
        if type(actual) is not int or type(expected) is not int or expected < 0:
            issues.append(f"{label}: phase {name!r} requires integer returncode "
                          "and non-negative integer expected_returncode")
        elif actual != expected:
            issues.append(f"{label}: phase {name!r} returned {actual}, expected {expected}")


def output_path(base, value):
    if not isinstance(value, str) or not value:
        raise ValueError("output path must be a nonempty string")
    result = (base / value).resolve(strict=True)
    if not result.is_relative_to(base) or not result.is_file():
        raise ValueError("output path must identify a regular file under the results directory")
    return result


def first_difference(left, right):
    offset = 0
    with left.open("rb") as oracle, right.open("rb") as candidate:
        while True:
            a, b = oracle.read(CHUNK_SIZE), candidate.read(CHUNK_SIZE)
            if a != b:
                prefix = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y),
                              min(len(a), len(b)))
                return offset + prefix
            if not a:
                return None
            offset += len(a)


def check_outputs(row, base, label, issues):
    for stream, oracle_key, candidate_key in OUTPUT_PAIRS:
        if oracle_key not in row and candidate_key not in row:
            continue
        if oracle_key not in row or candidate_key not in row:
            issues.append(f"{label}: {stream} comparison requires both output paths")
            continue
        try:
            offset = first_difference(output_path(base, row[oracle_key]),
                                      output_path(base, row[candidate_key]))
        except (OSError, RuntimeError, ValueError) as exc:
            issues.append(f"{label}: cannot compare {stream}: {exc}")
            continue
        if offset is not None:
            issues.append(f"{label}: {stream} bytes differ at offset {offset}")


def validate(manifest_path, results_path):
    issues = []
    expected = read_manifest(manifest_path, issues)
    seen = set()
    try:
        base = results_path.parent.resolve()
        with results_path.open(encoding="utf-8") as records:
            for number, line in enumerate(records, 1):
                if not line.strip():
                    continue
                label = f"results line {number}"
                try:
                    row = decode(line)
                except ValueError as exc:
                    issues.append(f"{label}: {exc}")
                    continue
                if not isinstance(row, dict) or not valid_id(case_id := row.get("case_id")):
                    issues.append(f"{label}: missing or invalid case_id")
                    continue
                label += f" ({case_id!r})"
                if case_id in seen:
                    issues.append(f"{label}: duplicate result case_id")
                seen.add(case_id)
                if case_id not in expected:
                    issues.append(f"{label}: unexpected case_id")

                outcome = row.get("outcome")
                if not isinstance(outcome, str) or outcome not in GREEN | NON_GREEN:
                    issues.append(f"{label}: unknown or missing outcome {outcome!r}")
                elif outcome in NON_GREEN:
                    issues.append(f"{label}: non-green outcome {outcome!r}")

                if "phases" in row:
                    check_phases(row["phases"], label, issues)
                check_outputs(row, base, label, issues)
    except (OSError, RuntimeError, ValueError) as exc:
        issues.append(f"results: {exc}")
    for case_id in sorted(expected - seen):
        issues.append(f"results: missing case_id {case_id!r}")
    return len(expected), issues


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path,
                        help="UTF-8 JSON list of expected case IDs")
    parser.add_argument("--results", required=True, type=Path,
                        help="UTF-8 JSONL observed receipts")
    args = parser.parse_args(argv)
    count, issues = validate(args.manifest, args.results)
    if issues:
        for message in issues:
            print(f"diff gate: {message}", file=sys.stderr)
        print(f"diff gate: FAIL ({len(issues)} issue(s))", file=sys.stderr)
        return 1
    print(f"diff gate: PASS ({count} case(s))")
    return 0


if __name__ == "__main__":
    sys.exit(main())
