#!/usr/bin/env python3
"""Check Rust loop-header brace boundaries and preserve loop type checks."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    "while_paths", "range_bound", "range_wildcard", "nonempty_control",
    "nested_struct", "parenthesized_struct",
)
REJECT = (
    (
        "integer_condition",
        "fn main() { let wrong: i32 = 0; while wrong {} }",
        b"E0308",
        b"expected `bool`",
    ),
    (
        "integer_iterable",
        "fn main() { let limit: i32 = 3; for _value in limit {} }",
        b"E0277",
        b"`i32` is not an iterator",
    ),
    (
        "mismatched_range_bound",
        "fn main() { let limit: u32 = 3; for _value in 0i32..limit {} }",
        b"E0308",
        b"expected `i32`, found `u32`",
    ),
    (
        "bare_while_struct_literal",
        "struct Flag { enabled: bool } fn main() { while Flag { enabled: false }.enabled {} }",
        b"struct literals are not allowed here",
        b"struct literals are not allowed here without parentheses",
    ),
    (
        "bare_for_struct_literal",
        "struct Count { limit: i32 } fn main() { for _i in 0..Count { limit: 1 }.limit {} }",
        b"struct literals are not allowed here",
        b"struct literals are not allowed here without parentheses",
    ),
)
SUBSET = (
    (
        "inclusive_range",
        "fn main() { let limit: i32 = 3; for _value in 0..=limit {} }",
        b"inclusive range '..=' is rejected",
    ),
    (
        "rhs_block_value",
        'fn main() { let x = true && { println!("branch"); true }; }',
        b"unsupported tail expression outside a scalar function body",
    ),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-loop-headers-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)

    fixtures = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "loop_headers"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixtures / (name + ".rsa")).read_bytes(), None, None) for name in NATIVE]
    cases.extend((name, source.encode(), rust_reason, rsa_reason)
                 for name, source, rust_reason, rsa_reason in REJECT)
    cases.extend((name, source.encode(), None, rsa_reason) for name, source, rsa_reason in SUBSET)

    passed = 0
    for name, source, rust_reason, rsa_reason in cases:
        try:
            print(f"PASS {name}: {check(out, name, source, tools, rust_reason, rsa_reason)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"loop-header policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
