#!/usr/bin/env python3
"""Compare bounded scalar if expressions in typed let initializers."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    "literals", "locals", "widths", "comparison_widths", "evaluation_order", "control",
    "known_module_call",
)
REJECT = (
    ("wrong_condition", "fn main() { let n: i32 = if 1 { 3 } else { 4 }; }",
     b"E0308", b"expected `bool`"),
    ("wrong_arm", "fn main() { let n: i32 = if true { false } else { 4 }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_integer_type", "fn main() { let x: i32 = 1; let n: u32 = if true { x } else { 4 }; }",
     b"E0308", b"expected `u32`, found `i32`"),
    ("discarded_arm", "fn main() { let n: i32 = if true { 3; } else { 4 }; }",
     b"E0308", b"one value without a semicolon"),
    ("missing_else", "fn main() { let n: i32 = if true { 3 }; }",
     b"E0317", b"needs an explicit `else { value }`"),
    ("parenthesized_discard", "fn main() { let n: i32 = (if true { 3; } else { 4; }); }",
     b"E0308", b"`if` as a value lands in M2"),
    ("shadowed_annotation",
     "struct i32 { n: bool } fn main() { let n: i32 = if true { 3 } else { 4 }; }",
     b"E0308", b"is not an unshadowed source primitive"),
    ("shadowed_callee",
     "fn pick() -> i32 { 3 } fn main() { let pick: i32 = 1; let n: i32 = if true { pick() } else { 4 }; }",
     b"E0618", b"expected a function, found local binding `pick`"),
    ("out_of_range", "fn main() { let n: u32 = if true { 4294967296 } else { 4 }; }",
     b"literal out of range for `u32`", b"literal out of range for `u32`"),
    ("unresolved_callee", "fn main() { let n: i32 = if true { missing() } else { 4 }; }",
     b"E0425", b"known zero-argument scalar function"),
)
SUBSET = (
    ("inferred_binding", "fn main() { let n = if true { 3 } else { 4 }; }",
     b"unsupported tail expression"),
    ("aliased_binding", "type Int = i32; fn main() { let n: Int = if true { 3 } else { 4 }; }",
     b"unsupported tail expression"),
    ("statement_in_arm", "fn main() { let n: i32 = if true { let local = 3; local } else { 4 }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("call_with_arguments",
     "fn pick(x: i32) -> i32 { x } fn main() { let n: i32 = if true { pick(3) } else { 4 }; }",
     b"known zero-argument scalar function"),
    ("parenthesized_else_if", "fn main() { let n: i32 = (if false { 3 } else if true { 4 } else { 5 }); }",
     b"unsupported tail expression"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-scalar-if-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "scalar_if_init"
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
    print(f"scalar if initializer policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
