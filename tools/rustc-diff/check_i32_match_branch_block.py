#!/usr/bin/env python3
"""Compare lexical blocks in explicitly typed i32-literal match results."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("basic", "lexical_siblings", "once_and_lazy", "widths", "old_control")
REJECT = (
    ("sibling_read", "fn main() { let n:i32 = match 1 { 1 => { let v:i32 = 4; v }, _ => v }; }",
     b"E0425", b"needs a literal, a proven scalar local"),
    ("wrong_late_tail", "fn main() { let n:i32 = match 1 { 1 => 4, _ => { let v:bool = true; v } }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_inner_type", "fn main() { let n:i32 = match 1 { 1 => { let v:i32 = true; v }, _ => 4 }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("empty_result", "fn main() { let n:i32 = match 1 { 1 => { let v:i32 = 3; v; }, _ => 4 }; }",
     b"E0308", b"each arm must contain one value without a semicolon"),
    ("unsigned_negative", "fn main() { let n:u32 = match 1 { 1 => 4, _ => { let v:u32 = 0; -0 } }; }",
     b"E0600", b"E0600"),
    ("missing_fallback", "fn main() { let n:i32 = match 1 { 1 => { let v:i32 = 4; v } }; }",
     b"E0004", b"non-exhaustive integer match"),
    ("constructor_binding", "fn main() { let n:i32 = match 1 { 1 => { let None:i32 = 4; 5 }, _ => 6 }; }",
     b"E0308", b"ordinary binding name, not `None`"),
)
SUBSET = (
    ("untyped_binding", "fn main() { let n:i32 = match 1 { 1 => { let v = 4; v }, _ => 5 }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("mutable_binding", "fn main() { let n:i32 = match 1 { 1 => { let mut v:i32 = 4; v }, _ => 5 }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("computed_scrutinee",
     "fn choose()->i32 { 1 } fn main() { let n:i32 = match choose() { 1 => { let v:i32 = 3; v }, _ => 4 }; }",
     b"requires a proven i32 local or literal scrutinee"),
    ("first_wildcard", "fn main() { let n:i32 = match 1 { _ => 2, 1 => { let v:i32 = 3; v } }; }",
     b"wildcard must be last"),
    ("duplicate_pattern",
     "fn main() { let n:i32 = match 1 { 1 => { let v:i32 = 4; v }, 1 => 5, _ => 6 }; }",
     b"duplicate integer match pattern"),
    ("plain_statement_inside",
     'fn main() { let n:i32 = match 1 { 1 => { println!("first"); 3 }, _ => 4 }; }',
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("guard",
     "fn main() { let n:i32 = match 1 { 1 if true => { let v:i32 = 3; v }, _ => 4 }; }",
     b"match guards are rejected"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-match-branch-block-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "i32_match_branch_block"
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
    print(f"integer match branch block policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
