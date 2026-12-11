#!/usr/bin/env python3
"""Compare a bounded, validated literal suffix after direct unit return."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("frozen", "straight_line", "explicit_unit", "conditional_return", "scalar_return")
REJECT = (
    ("dead_wrong_binding", "fn main() { return; let n: i32 = false; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("dead_wrong_condition", 'fn main() { return; if 1 { println!("dead"); } }',
     b"E0308", b"expected `bool`"),
    ("dead_nonunit_return", "fn main() { return; if true { return 7; } }",
     b"E0308", b"expected `()`"),
    ("dead_unresolved_call", "fn main() { return; missing(); }",
     b"E0425", b"unresolved function 'missing'"),
    ("dead_unused_format_arg", 'fn main() { return; println!("dead", 1); }',
     b"argument never used", b"argument never used"),
)
SUBSET = (
    ("dead_bare_block", 'fn main() { return; { println!("dead"); } }',
     b"bare block as a statement is not in the M1 preview slice"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-dead-unit-tail-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "dead_unit_tail"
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
    print(f"dead unit tail policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
