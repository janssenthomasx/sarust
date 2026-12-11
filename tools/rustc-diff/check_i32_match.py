#!/usr/bin/env python3
"""Check the bounded Rust i32 literal statement match against native output."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("ordered_cases", "minimum_and_fallback", "early_return", "both_arms_return", "enum_control")
REJECT = (
    ("nonexhaustive", "fn main() { let x:i32 = 1; match x { 1 => {} } }",
     b"E0004", b"non-exhaustive integer match"),
    ("outside_literal_range", "fn main() { let x:i32 = 1; match x { 2147483648 => {}, _ => {} } }",
     b"literal out of range for `i32`", b"literal out of range for `i32`"),
    ("wrong_scrutinee", "fn main() { let x:bool = true; match x { 1 => {}, _ => {} } }",
     b"E0308", b"requires a proven i32 local or literal scrutinee"),
    ("extra_separator", "fn main() { let x:i32 = 1; match x { 1 => {},, _ => {} } }",
     b"expected pattern", b"unexpected extra ','"),
    ("invalid_arm", "fn main() { let x:i32 = 1; match x { 1 => {}, _ => { let y:bool = 4; } } }",
     b"E0308", b"expected `bool`"),
)
SUBSET = (
    ("duplicate_literals", "fn main() { let x:i32 = 1; match x { 1 => {}, 01i32 => {}, _ => {} } }",
     b"duplicate integer match pattern"),
    ("early_wildcard", "fn main() { let x:i32 = 1; match x { _ => {}, 1 => {} } }",
     b"integer match wildcard must be last"),
    ("other_width", "fn main() { let x:i64 = 1; match x { 1 => {}, _ => {} } }",
     b"requires a proven i32 local or literal scrutinee"),
    ("computed_scrutinee", "fn x() -> i32 { 1 } fn main() { match x() { 1 => {}, _ => {} } }",
     b"requires a proven i32 local or literal scrutinee"),
    ("untyped_value_match", "fn main() { let x:i32 = 1; let n = match x { 1 => 3, _ => 4 }; }",
     b"integer match statement arms must be blocks without tail values"),
    ("nondecimal_literal", "fn main() { let x:i32 = 1; match x { 0x1 => {}, _ => {} } }",
     b"need decimal i32 literals"),
    ("guard", "fn main() { let x:i32 = 1; match x { 1 if true => {}, _ => {} } }",
     b"match guards are rejected"),
    ("direct_arm_assignment",
     'fn main() { let x:i32 = 1; let mut y:i32 = 0; match x { 1 => { y += 1; }, _ => {} } println!("{}", y); }',
     b"expected ';' after expression statement"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-i32-match-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "i32_match"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (root / (name + ".rsa")).read_bytes(), None, None) for name in NATIVE]
    cases.extend((name, source.encode(), rust, rsa) for name, source, rust, rsa in REJECT)
    cases.extend((name, source.encode(), None, rsa) for name, source, rsa in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source, tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"integer match statement policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
