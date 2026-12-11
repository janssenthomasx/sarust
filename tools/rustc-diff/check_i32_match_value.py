#!/usr/bin/env python3
"""Check bounded scalar let initializers with i32 literal patterns."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("literals", "laziness", "widths_and_locals", "radix_and_minimum", "enum_control")
REJECT = (
    ("missing_wildcard", "fn main() { let n:i32 = match 1 { 1 => 2 }; }",
     b"E0004", b"non-exhaustive integer match"),
    ("wrong_scrutinee", "fn main() { let n:i32 = match true { 1 => 2, _ => 3 }; }",
     b"E0308", b"requires a proven i32 local or literal scrutinee"),
    ("incompatible_untaken_arm", "fn main() { let n:i32 = match 1 { 1 => 2, _ => false }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("concrete_wrong_width", "fn main() { let k:i64 = 2; let n:i32 = match 1 { 1 => 3, _ => k }; }",
     b"E0308", b"expected `i32`, found `i64`"),
    ("unsigned_out_of_range", "fn main() { let n:u32 = match 1 { 1 => 2, _ => 4294967296 }; }",
     b"literal out of range for `u32`", b"literal out of range for `u32`"),
    ("unsigned_negative_zero", "fn main() { let n:u32 = match 1 { 1 => 2, _ => -0 }; }",
     b"E0600", b"E0600"),
    ("bad_suffix", "fn main() { let n:i32 = match 1 { 1 => 2, _ => 3fooi32 }; }",
     b"invalid suffix", b"invalid scalar match arm integer literal"),
    ("malformed_scrutinee", "fn main() { let n:i32 = match 1_i_32 { 1 => 2, _ => 3 }; }",
     b"invalid suffix", b"invalid i32 match scrutinee literal"),
    ("discarded_value", "fn main() { let n:i32 = match 1 { 1 => { 2; }, _ => 3 }; }",
     b"E0308", b"each arm must contain one value without a semicolon"),
    ("missing_fn", "fn main() { let n:i32 = match 1 { 1 => 2, _ => unknown() }; }",
     b"E0425", b"known zero-argument scalar function"),
    ("private_fn", "mod m { fn f() -> i32 { 2 } } "
                   "fn main() { let n:i32 = match 1 { 1 => 2, _ => m::f() }; }",
     b"E0603", b"known zero-argument scalar function"),
    ("shadowed_fn", "fn f() -> i32 { 3 } "
                    "fn main() { let f:i32 = 2; let n:i32 = match 1 { 1 => 2, _ => f() }; }",
     b"E0618", b"expected a function, found local binding `f`"),
    ("shadowed_type", "struct bool { n: i32 } "
                      "fn main() { let n:bool = match 1 { 1 => true, _ => false }; }",
     b"E0308", b"is not an unshadowed source primitive"),
    ("extra_separator", "fn main() { let n:i32 = match 1 { 1 => 2,, _ => 3 }; }",
     b"expected pattern", b"unexpected extra ','"),
)
SUBSET = (
    ("inferred_result", "fn main() { let n = match 1 { 1 => 2, _ => 3 }; }",
     b"integer match statement arms must be blocks without tail values"),
    ("aliased_result", "type N = i32; fn main() { let n:N = match 1 { 1 => 2, _ => 3 }; }",
     b"integer match statement arms must be blocks without tail values"),
    ("parenthesized", "fn main() { let n:i32 = (match 1 { 1 => 2, _ => 3 }); }",
     b"integer match statement arms must be blocks without tail values"),
    ("suffixed_signed_minimum", "fn main() { let n:i32 = match 1 { 1 => -2147483648i32, _ => 3 }; }",
     b"literal out of range for `i32`"),
    ("computed_scrutinee", "fn f() -> i32 { 1 } "
                           "fn main() { let n:i32 = match f() { 1 => 2, _ => 3 }; }",
     b"requires a proven i32 local or literal scrutinee"),
    ("arm_with_statements", 'fn main() { let n:i32 = match 1 { 1 => { println!("start"); 2 }, _ => 3 }; }',
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("guard", "fn main() { let n:i32 = match 1 { 1 if true => 2, _ => 3 }; }",
     b"match guards are rejected"),
    ("duplicate", "fn main() { let n:i32 = match 1 { 1 => 2, 1i32 => 3, _ => 4 }; }",
     b"duplicate integer match pattern"),
    ("early_wildcard", "fn main() { let n:i32 = match 1 { _ => 2, 1 => 3 }; }",
     b"integer match wildcard must be last"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-i32-match-value-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "i32_match_value"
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
    print(f"integer match value policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
