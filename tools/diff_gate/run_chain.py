#!/usr/bin/env python3
"""Run pinned native compiler smoke cases and retain every phase's raw output."""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from diff_gate import decode, validate


def require(condition, message):
    if not condition:
        raise ValueError(message)


def resolve_arg(arg, source, repo, side):
    if arg.startswith("@env:"):
        key, sep, fallback = arg[5:].partition(":")
        require(bool(sep and fallback and re.fullmatch(r"[A-Z][A-Z0-9_]*", key)),
                f"invalid tool selector {arg!r}")
        return os.environ.get(key) or fallback
    if arg == "@python":
        return sys.executable
    return arg.replace("{source}", str(source)).replace("{repo}", str(repo)).replace("{side}", str(side))


def validate_suite(value, base):
    require(isinstance(value, list) and bool(value), "suite must be a nonempty array")
    ids = set()
    for case in value:
        require(isinstance(case, dict), "case must be an object")
        key = case.get("case_id")
        require(isinstance(key, str) and bool(re.fullmatch(r"[a-z0-9][a-z0-9_-]*", key)),
                f"invalid case_id {key!r}")
        require(key not in ids, f"duplicate case_id {key}")
        ids.add(key)
        source = case.get("source")
        require(isinstance(source, str), f"{key}: missing source filename")
        src = (base / source).resolve()
        require(src.is_relative_to(base) and src.is_file(), f"{key}: missing suite-local source")
        require(type(case.get("compare_stderr", False)) is bool, f"{key}: invalid compare_stderr")
        for side in ("oracle", "candidate"):
            stages = case.get(side)
            require(isinstance(stages, list) and bool(stages), f"{key}: missing {side} stages")
            seen = set()
            for step in stages:
                require(isinstance(step, dict), f"{key}: invalid step")
                name = step.get("name")
                require(isinstance(name, str) and bool(re.fullmatch(r"[a-z][a-z0-9_]*", name)),
                        f"{key}: invalid named stage")
                require(name not in seen, f"{key}: duplicate {side} stage {name}")
                seen.add(name)
                argv = step.get("argv")
                require(isinstance(argv, list) and len(argv) and all(isinstance(x, str) for x in argv)
                        and bool(argv[0]), f"{key}: {side}.{name} requires an argv list")
                code = step.get("expected_returncode", 0)
                require(type(code) is int and 0 <= code <= 255, f"{key}: invalid exit code")
                timeout = step.get("timeout_s", 60)
                require(type(timeout) is int and 1 <= timeout <= 600, f"{key}: invalid timeout")
                outfile = step.get("stdout_to")
                require(outfile is None or (isinstance(outfile, str) and
                        bool(re.fullmatch(r"artifact\.[a-z]+", outfile))), f"{key}: invalid artifact name")
            require(stages[-1]["name"] == "run", f"{key}: {side} must end at runtime")
    return value


def run_side(case, side, base, repo, case_dir, row):
    cwd = case_dir / side
    cwd.mkdir()
    source = cwd / Path(case["source"]).name
    shutil.copyfile((base / case["source"]).resolve(), source)
    env = dict(os.environ)
    env.update(LC_ALL="C", TZ="UTC", SLA_NO_FRESHNESS_CACHE="1")
    env.setdefault("GOCACHE", str(cwd / "go-cache"))
    for step in case[side]:
        label = step["name"]
        name = f"{side}.{label}"
        stdout, stderr = cwd / (label + ".stdout"), cwd / (label + ".stderr")
        argv = [resolve_arg(arg, source, repo, cwd) for arg in step["argv"]]
        try:
            result = subprocess.run(argv, cwd=cwd, env=env, stdin=subprocess.DEVNULL,
                                    capture_output=True, timeout=step.get("timeout_s", 60))
            code, out, err = result.returncode, result.stdout, result.stderr
        except subprocess.TimeoutExpired as exc:
            stdout.write_bytes(exc.stdout or b"")
            stderr.write_bytes(exc.stderr or b"")
            return "timeout"
        except OSError as exc:
            stdout.write_bytes(b"")
            stderr.write_text(str(exc), encoding="utf-8")
            return "tool_error"
        stdout.write_bytes(out)
        stderr.write_bytes(err)
        expected = step.get("expected_returncode", 0)
        row["phases"].append({"name": name, "returncode": code, "expected_returncode": expected})
        if code != expected:
            if side == "oracle":
                return "tool_error"
            if code < 0:
                return "trap"
            if label == "run":
                return "mismatch"
            if label in {"lower", "sla_check", "sla_lower", "sa_check"}:
                return "false_reject"
            return "tool_error"
        if "stdout_to" in step:
            (cwd / step["stdout_to"]).write_bytes(out)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=Path(__file__).with_name("native-suite.json"))
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    suite = options.suite.resolve()
    out = options.out.resolve()
    base, repo = suite.parent, Path(__file__).resolve().parents[2]
    try:
        cases = validate_suite(decode(suite.read_text(encoding="utf-8")), base)
        out.mkdir(parents=True, exist_ok=True)
        require(not any(out.iterdir()), f"output directory not empty: {out}")
        expected = out / "expected.json"
        expected.write_text(json.dumps([case["case_id"] for case in cases]) + "\n", encoding="utf-8")
        observed = out / "observed.jsonl"
        with observed.open("x", encoding="utf-8") as log:
            for case in cases:
                key = case["case_id"]
                case_dir = out / key
                case_dir.mkdir()
                row = {"case_id": key, "phases": []}
                state = run_side(case, "oracle", base, repo, case_dir, row)
                if state is None:
                    state = run_side(case, "candidate", base, repo, case_dir, row)
                row["outcome"] = state or "match"
                if state is None:
                    for stream in ["stdout"] + (["stderr"] if case.get("compare_stderr") else []):
                        paths = [case_dir / side / ("run." + stream) for side in ("oracle", "candidate")]
                        if paths[0].read_bytes() != paths[1].read_bytes():
                            row["outcome"] = "mismatch"
                        for side, path in zip(("oracle", "candidate"), paths):
                            row[f"{side}_{stream}_path"] = str(path.relative_to(out))
                log.write(json.dumps(row) + "\n")
        _, issues = validate(expected, observed)
        if issues:
            print("\n".join(issues), file=sys.stderr)
            return 1
        print(f"Native differential gate: {len(cases)} case(s) verified")
        return 0
    except (OSError, ValueError) as exc:
        print(f"Native differential gate setup: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
