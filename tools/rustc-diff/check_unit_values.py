#!/usr/bin/env python3
"""Check only proven unit results through the existing RSA unit ABI."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    "unit_literal", "explicit_unit_return", "print_tail", "explicit_print_return",
    "known_call", "scalar_control",
)
REJECT = (
    ("unit_in_scalar", "fn f() -> i32 { return (); } fn main() {}",
     b"E0308", b"expected `i32`, found `()`"),
    ("nonempty_tuple", "fn main() { return (1,); }",
     b"E0308", b"expected `()`"),
    ("unit_print_in_scalar", 'fn f() -> i32 { println!("not an int") } fn main() {}',
     b"E0308", b"expected `i32`, found `()`"),
    ("scalar_call_in_unit", "fn scalar() -> i32 { return 7; } fn main() { scalar() }",
     b"E0308", b"expected `()`"),
    ("shadowed_callee", "fn show() {} fn main() { let show: i32 = 1; show() }",
     b"E0618", b"expected a function, found local binding `show`"),
    ("wrong_callee_arity", "fn show(n: i32) {} fn main() { show() }",
     b"E0061", b"needs a known zero-argument unit function"),
    ("unresolved_callee", "fn main() { missing() }",
     b"E0425", b"needs a known zero-argument unit function"),
    ("qualified_print_lookalike", 'fn main() { other::println!("wrong macro") }',
     b"E0433", b"a returned `println!` must be unqualified"),
    ("returned_print_lookalike", 'fn main() { return other::println!("wrong macro"); }',
     b"E0433", b"a returned `println!` must be unqualified"),
)
SUBSET = (
    ("qualified_builtin", 'fn main() { std::println!("valid Rust") }',
     b"a returned `println!` must be unqualified"),
    ("general_value_block", 'fn main() { { println!("valid Rust"); () } }',
     b"unsupported tail expression outside a scalar function body"),
    ("entry_point_as_callee", 'fn delegate() { main() } fn main() { println!("entry"); }',
     b"needs a known zero-argument unit function"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for raw stage evidence")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-unit-values-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixtures = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "unit_values"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixtures / (name + ".rsa")).read_bytes(), None, None) for name in NATIVE]
    # Preserve the exact formerly refused source as a native case.
    promoted = fixtures.parent / "unit_tail_arguments" / "original_tail_arg.rsa"
    cases.append(("call_with_arguments", promoted.read_bytes(), None, None))
    cases.extend((name, source.encode(), rust, rsa) for name, source, rust, rsa in REJECT)
    cases.extend((name, source.encode(), None, rsa) for name, source, rsa in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source, tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"unit result policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
