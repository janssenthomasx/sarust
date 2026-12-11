#!/usr/bin/env python3
"""Check bounded scalar function tails with the same source for both compilers.

Uses RUSTC, R2A, SLA_BIN and SA_EXE, as in check_format_eval.py. Positive
cases require both checks/builds and exact native rc/stdout/stderr; Rust
rejections and intentional subset limits are reported separately.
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
    ("wrong_scalar", "fn f() -> i32 { true }", b"E0308", b"E0308"),
    ("semicolon_discards", "fn f() -> i32 { 3; }", b"E0308", b"E0308"),
    ("absent_else", "fn f(x: bool) -> i32 { if x { 3 } }", b"E0317", b"E0317"),
    ("typed_branch", "fn f(x: bool) -> i32 { if x { 3 } else { true } }", b"E0308", b"E0308"),
    ("wrong_condition", "fn f() -> i32 { if 1 { 3 } else { 4 } }", b"E0308", b"E0308"),
    ("unit_branch", "fn f(x: bool) -> i32 { if x { 3 } else { 4; } }",
     b"E0308", b"each reachable branch"),
    ("literal_range", "fn f() -> u32 { 4294967296 }",
     b"literal out of range for `u32`", b"literal out of range for `u32`"),
)

SUBSET_LIMIT = (
    ("discarded_if", "fn f(x: bool) -> i32 { if x { 3 } else { 4 }; 5 }",
     b"only as a scalar function tail"),
    ("alias_return", "type Value = i32; fn f() -> Value { 3 }",
     b"unsupported tail expression"),
)


def check(out, name, source, tools, rust_reason=None, rsa_reason=None):
    rustc, rsa, sla, sa = tools
    d = out / name
    d.mkdir()
    (d / "case.rs").write_bytes(source)
    (d / "case.rsa").write_bytes(source)
    oracle = run("rustc", [rustc, "--edition", "2021", "-O", "case.rs", "-o", "oracle"], d)
    front = run("rsa", [rsa, "--emit-sla", "case.rsa", "case.sla"], d)
    if rsa_reason is not None:
        if rust_reason is None:
            require(oracle, oracle.returncode == 0, "declared subset limit was not accepted by Rust")
        else:
            require(oracle, oracle.returncode == 1 and rust_reason in oracle.stderr,
                    "rustc did not reject with the declared category")
        require(front, front.returncode == 1 and rsa_reason in front.stderr
                and not (d / "case.sla").exists(),
                "RSA did not diagnose the declared reason before making SLA")
        if rust_reason is None:
            return "explicit subset diagnostic (Rust accepts; no native-equivalence claim)"
        return f"source rejected by both: Rust {rust_reason.decode()} / RSA {rsa_reason.decode()}"

    require(oracle, oracle.returncode == 0, "reference compilation failed")
    require(front, front.returncode == 0 and (d / "case.sla").is_file(), "RSA lowering failed")
    for label, command in (
        ("sla-check", [sla, "check", "case.sla"]),
        ("sla-build", [sla, "build", "case.sla", "--out", "case.sa"]),
        ("sa-check", [sa, "check", "case.sa"]),
        ("sa-build", [sa, "build-exe", "case.sa", "--no-incremental", "-o", "translated"]),
    ):
        child = run(label, command, d)
        require(child, child.returncode == 0, label + " failed")
    expected = run("oracle", [str(d / "oracle")], d)
    actual = run("translated", [str(d / "translated")], d)
    require(expected, expected.returncode == 0 and expected.stdout,
            "oracle control did not run successfully or produced no output")
    require(actual, (actual.returncode, actual.stdout, actual.stderr)
            == (expected.returncode, expected.stdout, expected.stderr), "native result differs from Rust")
    return f"exact native {len(actual.stdout)} stdout bytes, sha256={hashlib.sha256(actual.stdout).hexdigest()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-scalar-tail-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "scalar_tail"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [
        (name, (root / (name + ".rsa")).read_bytes(), None, None)
        for name in ("scalars", "branches", "explicit_control")
    ]
    cases.extend((name, (body + "\nfn main() {}\n").encode(), rust, rsa)
                 for name, body, rust, rsa in REJECT)
    cases.extend((name, (body + "\nfn main() {}\n").encode(), None, rsa)
                 for name, body, rsa in SUBSET_LIMIT)
    passed = 0
    for name, source, rust_reason, rsa_reason in cases:
        try:
            print(f"PASS {name}: {check(out, name, source, tools, rust_reason, rsa_reason)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"scalar tail policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
