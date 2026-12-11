#!/usr/bin/env python3
"""Compare ordinary Rust field initializers and updates at the right stage.

Uses the same RUSTC, R2A, SLA_BIN and SA_EXE settings as check_format_eval.py.
Invalid cases must be rejected by rust2asm itself, with the correct member
and error category, before any SLA output. The positive fixture goes through
both checkers and native execution; only exact rc/stdout/stderr counts.
"""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import require, run, tool


REJECT = (
    ("bool_named", b"Counter.n", b"E0308"),
    ("bool_tuple", b"Counter.0", b"E0308"),
    ("bool_update", b"Counter.n", b"E0308"),
    ("bool_enum_field", b"Switch.mode", b"E0308"),
    ("u32_literal_range", b"Counter.n", b"literal out of range for `u32`"),
    ("wrong_nominal", b"Envelope.item", b"E0308"),
    ("wrong_definition_alias", b"Boxed.n", b"E0308"),
)


def check(case, member, reason, fixtures, out, tools):
    rustc, rsa, sla, sa = tools
    d = out / case
    d.mkdir()
    source = (fixtures / (case + ".rsa")).read_bytes()
    (d / "case.rs").write_bytes(source)
    (d / "case.rsa").write_bytes(source)
    rust = run("rustc", [rustc, "--edition", "2021", "-O", "case.rs", "-o", "oracle"], d)
    front = run("rsa", [rsa, "--emit-sla", "case.rsa", "case.sla"], d)
    if member is not None:
        require(rust, rust.returncode == 1 and reason in rust.stderr,
                "rustc did not reject the fixture with its declared reason")
        require(
            front,
            front.returncode == 1 and reason in front.stderr and member in front.stderr
            and not (d / "case.sla").exists(),
            "rust2asm did not report the same category and field before emitting SLA",
        )
        return f"rejected before SLA: {member.decode()} / {reason.decode()}"

    require(rust, rust.returncode == 0, "oracle compile failed")
    require(front, front.returncode == 0 and (d / "case.sla").is_file(), "RSA lowering failed")
    oracle = run("oracle", [str(d / "oracle")], d)
    require(oracle, oracle.returncode == 0 and oracle.stdout, "positive oracle failed or produced no output")
    for stage, command in (
        ("sla-check", [sla, "check", "case.sla"]),
        ("sla-build", [sla, "build", "case.sla", "--out", "case.sa"]),
        ("sa-check", [sa, "check", "case.sa"]),
        ("sa-build", [sa, "build-exe", "case.sa", "--no-incremental", "-o", "translated"]),
    ):
        res = run(stage, command, d)
        require(res, res.returncode == 0, stage + " failed")
    actual = run("translated", [str(d / "translated")], d)
    require(
        actual, (actual.returncode, actual.stdout, actual.stderr)
        == (oracle.returncode, oracle.stdout, oracle.stderr),
        "native rc/stdout/stderr mismatch",
    )
    return f"exact native comparison, {len(oracle.stdout)} bytes, sha256={hashlib.sha256(oracle.stdout).hexdigest()}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, help="new evidence directory")
    args = p.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-fields-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixtures = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "field_types"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = (("positive", None, None), ("plain_control", None, None), *REJECT)
    passed = 0
    for name, member, reason in cases:
        try:
            print(f"PASS {name}: {check(name, member, reason, fixtures, out, tools)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"verified field/type policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
