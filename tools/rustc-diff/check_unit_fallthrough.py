#!/usr/bin/env python3
"""Check unit fallthrough versus explicit and value-returning function tails."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("frozen", "empty_arms", "early_return", "all_return", "scalar_return", "explicit_unit")
REJECT = (
    ("value_return_from_unit", "fn main() { if true { return 7; } else {} }",
     b"E0308", b"expected `()`"),
    ("value_return_from_explicit_unit", "fn main() -> () { if true { return 7; } else {} }",
     b"E0308", b"expected `()`"),
    ("wrong_condition", "fn main() { if 1 { println!(\"not a bool\"); } else {} }",
     b"E0308", b"expected `bool`"),
    ("scalar_disguised_as_unit", "fn value() -> i32 { if true {} else {} } fn main() {}",
     b"E0308", b"expected `i32`, found `()`"),
    ("nominal_disguised_as_unit",
     "struct Value { entry: i32 } fn main() -> Value { if true {} else {} }",
     b"E0308", b"expected `Value`, found `()`"),
    ("branch_value_not_unit", "fn main() { if true { 2 } else { 3 } }",
     b"E0308", b"unsupported tail expression outside a scalar function body"),
    ("unexpected_entry_parameter", "fn main(flag: bool) { if flag {} else {} }",
     b"E0580", b"must not declare parameters"),
    ("unexpected_explicit_unit_entry_parameter", "fn main(flag: bool) -> () { if flag {} else {} }",
     b"E0580", b"must not declare parameters"),
)
SUBSET = (
    ("result_main", "fn unit() {} fn main() -> Result<(), i32> { return Ok(unit()); }",
     b"has no SLA mapping"),
    ("unit_alias", "type Unit = (); fn main() -> Unit { if true {} else {} }",
     b"has no SLA mapping"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for raw stage evidence")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-unit-fallthrough-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "unit_fallthrough"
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
    print(f"unit fallthrough policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
