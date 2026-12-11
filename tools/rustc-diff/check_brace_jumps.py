#!/usr/bin/env python3
"""Check Rust's closing-brace spelling of return, break and continue."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    "bare_return", "scalar_return", "explicit_unit", "loop_jumps",
    "match_return", "semicolon_control",
)
REJECT = (
    ("break_outside_loop", "fn main() { break }",
     b"E0268", b"outside a loop"),
    ("continue_outside_loop", "fn main() { continue }",
     b"E0268", b"outside a loop"),
    ("unit_return_in_scalar", "fn f() -> i32 { return } fn main() {}",
     b"E0069", b"expected `i32`, found `()`"),
    ("scalar_return_in_unit", "fn main() { return 7 }",
     b"E0308", b"expected `()`"),
    ("wrong_scalar", "fn f() -> bool { return 7 } fn main() {}",
     b"E0308", b"expected `bool`"),
    ("nonterminal_return", "fn main() { return 7 let rest = 1; }",
     b"expected one of", b"expected ';' after `return`"),
    ("break_with_value_in_while", "fn main() { while false { break 7 } }",
     b"E0571", b"`break` with a value"),
)
SUBSET = (
    ("value_carrying_loop", "fn main() { let n = loop { break 7 }; println!(\"{}\", n); }",
     b"`break` with a value"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for raw stage evidence")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-brace-jumps-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixtures = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "brace_jumps"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixtures / (name + ".rsa")).read_bytes(), None, None) for name in NATIVE]
    cases.extend((name, source.encode(), rust, rsa) for name, source, rust, rsa in REJECT)
    cases.extend((name, source.encode(), None, rsa) for name, source, rsa in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source, tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"brace-terminated jump policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
