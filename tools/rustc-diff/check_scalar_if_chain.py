#!/usr/bin/env python3
"""Check scalar else-if chains in direct typed Rust let initializers."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("lazy_order", "widths_and_locals", "qualified_calls", "old_control")
REJECT = (
    ("wrong_late_condition",
     "fn main() { let n: i32 = if true { 1 } else if 2 { 3 } else { 4 }; }",
     b"E0308", b"expected `bool`"),
    ("incompatible_untaken_arm",
     "fn main() { let n: i32 = if true { 1 } else if true { false } else { 4 }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("different_fallback_width",
     "fn main() { let t: i64 = 1; let n: i32 = if true { 1 } else if true { 2 } else { t }; }",
     b"E0308", b"expected `i32`, found `i64`"),
    ("missing_final_else",
     "fn main() { let n: i32 = if true { 1 } else if false { 2 }; }",
     b"E0317", b"needs an explicit `else { value }`"),
    ("discarded_middle",
     "fn main() { let n: i32 = if true { 1 } else if true { 2; } else { 4 }; }",
     b"E0308", b"one value without a semicolon"),
    ("unsigned_out_of_range",
     "fn main() { let n: u32 = if true { 1 } else if true { 4294967296 } else { 4 }; }",
     b"literal out of range for `u32`", b"literal out of range for `u32`"),
    ("unsigned_negative_zero",
     "fn main() { let n: u32 = if true { 1 } else if true { -0 } else { 4 }; }",
     b"E0600", b"E0600"),
    ("unsigned_negative_zero_comparison",
     "fn main() { let x: u32 = 1; let n: i32 = if true { 1 } else if -0 == x { 3 } else { 4 }; }",
     b"E0277", b"E0600"),
    ("bad_suffix",
     "fn main() { let n: i32 = if true { 1 } else if true { 2_i_32 } else { 3 }; }",
     b"invalid suffix", b"invalid scalar if integer literal"),
    ("shadowed_condition",
     "fn test() -> bool { true } fn main() { let test: i32 = 2; "
     "let n: i32 = if true { 3 } else if test() { 4 } else { 5 }; }",
     b"E0618", b"expected a function, found local binding `test`"),
    ("private_arm",
     "mod m { fn val() -> i32 { 2 } } fn main() { "
     "let n: i32 = if true { 3 } else if false { m::val() } else { 5 }; }",
     b"E0603", b"known zero-argument scalar function"),
)
SUBSET = (
    ("inferred_chain",
     "fn main() { let n = if true { 1 } else if false { 2 } else { 3 }; }",
     b"unsupported tail expression"),
    ("aliased_chain",
     "type N = i32; fn main() { let n: N = if true { 1 } else if false { 2 } else { 3 }; }",
     b"unsupported tail expression"),
    ("with_arm_statements",
     "fn main() { let n: i32 = if true { 1 } else if false { let x = 2; x } else { 3 }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("with_computed_arm",
     "fn main() { let n: i32 = if true { 1 } else if false { 2 + 3 } else { 3 }; }",
     b"needs a literal, a proven scalar local"),
    ("with_argument_in_arm",
     "fn id(n: i32) -> i32 { n } fn main() { "
     "let n: i32 = if true { 1 } else if false { id(2) } else { 3 }; }",
     b"known zero-argument scalar function"),
    ("parenthesized_chain",
     "fn main() { let n: i32 = (if true { 1 } else if false { 2 } else { 3 }); }",
     b"unsupported tail expression"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-scalar-if-chain-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "scalar_if_chain"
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
    print(f"scalar if chain policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
