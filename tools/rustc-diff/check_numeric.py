#!/usr/bin/env python3
"""RSA release arithmetic: full-chain parity and separately labeled traps.

Run under the normal SA/SLA environment, using the same tool variables as
check_format_eval.py. Raw stage evidence is preserved. Arithmetic panic
fixtures compare termination category and output *before* the panic; their
different process codes and stderr envelopes are reported, not called exact.
"""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import require, run, tool


CASES = (
    ("release_values", "exact", None),
    ("literal_shift_overflow", "reject", None),
    ("rebound_zero_divisor", "trap", 1804),
    ("rebound_zero_remainder", "trap", 1805),
    ("min_signed_divisor", "trap", 1806),
    ("min_signed_remainder", "trap", 1807),
)
MESSAGES = {
    1804: b"attempt to divide by zero",
    1805: b"attempt to calculate the remainder with a divisor of zero",
    1806: b"attempt to divide with overflow",
    1807: b"attempt to calculate the remainder with overflow",
}


def check(case, policy, code, tools, fixture_dir, out):
    rustc, rsa, sla, sa = tools
    d = out / case
    d.mkdir()
    source = (fixture_dir / (case + ".rsa")).read_bytes()
    (d / "case.rs").write_bytes(source)
    (d / "case.rsa").write_bytes(source)
    r = run("rustc", [rustc, "--edition", "2021", "-O", "case.rs", "-o", "oracle"], d)
    f = run("rsa", [rsa, "--emit-sla", "case.rsa", "case.sla"], d)
    if policy == "reject":
        require(r, r.returncode == 1 and b"arithmetic operation will overflow" in r.stderr,
                "rustc did not reject the literal overflow")
        require(f, f.returncode == 1 and b"literal shift count" in f.stderr
                and not (d / "case.sla").exists(), "RSA did not reject the literal shift before SLA")
        return "frontends rejected the invalid literal shift"
    require(r, r.returncode == 0, "oracle compile failed")
    require(f, f.returncode == 0, "RSA lowering failed")
    gold = run("oracle", [str(d / "oracle")], d)
    for stage, cmd in (
        ("sla-check", [sla, "check", "case.sla"]),
        ("sla-build", [sla, "build", "case.sla", "--out", "case.sa"]),
        ("sa-check", [sa, "check", "case.sa"]),
        ("sa-build", [sa, "build-exe", "case.sa", "--no-incremental", "-o", "translated"]),
    ):
        s = run(stage, cmd, d)
        require(s, s.returncode == 0, stage + " failed")
    actual = run("translated", [str(d / "translated")], d)
    if policy == "exact":
        require(gold, gold.returncode == 0 and gold.stdout, "oracle failed or empty")
        require(actual, (actual.returncode, actual.stdout, actual.stderr)
                == (gold.returncode, gold.stdout, gold.stderr), "native rc/stdout/stderr mismatch")
        return (f"exact native rc/stdout/stderr, {len(gold.stdout)} bytes, "
                f"sha256={hashlib.sha256(gold.stdout).hexdigest()}")

    require(gold, gold.returncode == 101 and MESSAGES[code] in gold.stderr and b"after" not in gold.stdout,
            "oracle did not panic as specified")
    require(actual, actual.returncode == 128 + (code & 127)
            and f"PANIC: code={code}\n".encode() == actual.stderr and actual.stdout == gold.stdout,
            "target did not stop with matching arithmetic trap and exact pre-trap stdout")
    return (f"TRAP-CLASS ONLY: exact pre-trap stdout, rustc rc={gold.returncode}, "
            f"RSA rc={actual.returncode}; stderr/exit envelopes differ")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = p.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-numeric-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixtures = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "numeric"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    passed = 0
    for name, policy, code in CASES:
        try:
            detail = check(name, policy, code, tools, fixtures, out)
            print(f"PASS {name}: {detail}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"verified policies: {passed}/{len(CASES)}; evidence: {out}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
