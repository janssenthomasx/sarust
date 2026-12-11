#!/usr/bin/env python3
"""Run reviewed compiler-test argv pairs and validate binary receipts."""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import diff_gate


def read_cases(path):
    items = diff_gate.decode(path.read_text(encoding="utf-8"))
    if not isinstance(items, list) or not items:
        raise ValueError("config must be a non-empty JSON list")
    cases, seen = [], set()
    allowed = {
        "case_id", "oracle", "candidate", "oracle_exit", "candidate_exit",
        "compare_stdout", "compare_stderr", "timeout_s", "oracle_phase", "candidate_phase",
    }
    for index, item in enumerate(items, 1):
        if not isinstance(item, dict) or not diff_gate.valid_id(case_id := item.get("case_id")):
            raise ValueError(f"config entry {index}: missing or invalid case_id")
        if case_id in seen:
            raise ValueError(f"config entry {index}: duplicate case_id {case_id!r}")
        seen.add(case_id)
        unknown = item.keys() - allowed
        if unknown:
            raise ValueError(f"{case_id!r}: unknown fields {sorted(unknown)!r}")
        case = {**item}
        for arm in ("oracle", "candidate"):
            argv = item.get(arm)
            if (not isinstance(argv, list) or not argv
                    or not all(isinstance(arg, str) and "\0" not in arg for arg in argv)
                    or not argv[0]):
                raise ValueError(f"{case_id!r}: {arm} must be a nonempty argv string list")
            key = f"{arm}_exit"
            code = item.get(key, 0)
            if type(code) is not int or code < 0:
                raise ValueError(f"{case_id!r}: {key} must be a non-negative integer")
            case[key] = code
            key = f"{arm}_phase"
            case[key] = item.get(key, f"{arm}_run")
            if not diff_gate.valid_id(case[key]):
                raise ValueError(f"{case_id!r}: invalid {key}")
        if case["oracle_phase"] == case["candidate_phase"]:
            raise ValueError(f"{case_id!r}: phase names must be distinct")
        for key, default in (("compare_stdout", True), ("compare_stderr", False)):
            case[key] = item.get(key, default)
            if type(case[key]) is not bool:
                raise ValueError(f"{case_id!r}: {key} must be a boolean")
        timeout = item.get("timeout_s", 30)
        if type(timeout) not in (int, float) or not 0 < timeout <= 86400:
            raise ValueError(f"{case_id!r}: timeout_s must be numeric and in (0, 86400]")
        case["timeout_s"] = timeout
        cases.append(case)
    return cases


def execute(case, arm, cwd, folder, number):
    stem = f"{number:05d}.{arm}"
    paths = {stream: f"streams/{stem}.{stream}" for stream in ("stdout", "stderr")}
    phase = {"name": case[f"{arm}_phase"], "expected_returncode": case[f"{arm}_exit"]}
    with (folder / paths["stdout"]).open("wb") as stdout, (folder / paths["stderr"]).open("wb") as stderr:
        try:
            result = subprocess.run(case[arm], cwd=cwd, stdin=subprocess.DEVNULL,
                                    stdout=stdout, stderr=stderr, timeout=case["timeout_s"],
                                    shell=False, check=False)
        except subprocess.TimeoutExpired:
            phase.update(status="timeout", detail=f"after {case['timeout_s']} seconds")
        except (OSError, ValueError) as exc:
            phase.update(status="tool_error", detail=str(exc))
        else:
            phase["returncode"] = result.returncode
    return phase, paths


def observe(case, cwd, folder, number):
    oracle, oracle_paths = execute(case, "oracle", cwd, folder, number)
    candidate, candidate_paths = execute(case, "candidate", cwd, folder, number)
    row = {"case_id": case["case_id"], "phases": [oracle, candidate]}
    if "status" in oracle or "status" in candidate:
        row["outcome"] = "timeout" if "timeout" in {oracle.get("status"), candidate.get("status")} else "tool_error"
        return row, True
    if oracle["returncode"] != oracle["expected_returncode"]:
        row["outcome"] = "tool_error"
        return row, True
    if candidate["returncode"] < 0:
        outcome = "trap"
    elif candidate["returncode"] != candidate["expected_returncode"]:
        outcome = "mismatch"
    else:
        outcome = "match"
    for stream in ("stdout", "stderr"):
        if case[f"compare_{stream}"]:
            reference = oracle_paths[stream]
            actual = candidate_paths[stream]
            row[f"oracle_{stream}_path"], row[f"candidate_{stream}_path"] = reference, actual
            if outcome == "match" and diff_gate.first_difference(folder / reference, folder / actual) is not None:
                outcome = "mismatch"
    row["outcome"] = outcome
    return row, False


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path, help="reviewed JSON test definitions")
    parser.add_argument("--out", required=True, type=Path, help="new or empty directory for receipts")
    args = parser.parse_args(argv)
    try:
        cases = read_cases(args.config)
        cwd = Path.cwd()
        out = args.out.resolve()
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError("--out must be a new or empty directory")
        (out / "streams").mkdir()
        expected = out / "expected.json"
        expected.write_text(json.dumps([case["case_id"] for case in cases], ensure_ascii=False) + "\n",
                            encoding="utf-8")
        results = out / "observed.jsonl"
        incomplete = False
        with results.open("w", encoding="utf-8", newline="\n") as records:
            for index, case in enumerate(cases, 1):
                row, infra = observe(case, cwd, out, index)
                records.write(json.dumps(row, ensure_ascii=False) + "\n")
                records.flush()
                incomplete |= infra
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"diff runner: {exc}", file=sys.stderr)
        return 2
    code = diff_gate.main(["--manifest", str(expected), "--results", str(results)])
    return 2 if incomplete else code


if __name__ == "__main__":
    sys.exit(main())
