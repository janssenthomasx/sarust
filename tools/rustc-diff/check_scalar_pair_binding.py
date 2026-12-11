#!/usr/bin/env python3
"""Compare explicit two-scalar tuple-literal bindings with Rust."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("basic", '''
fn main() {
    let (left, right): (i32, i32) = (2, 3);
    println!("{} {}", left, right);
}
'''),
    ("widths", '''
fn main() {
    let (wide, unsigned): (i64, u32) = (3_000_000_000, 4_000_000_000);
    let (flag, negative): (bool, i32) = (true, -4);
    println!("{} {} {} {}", wide, unsigned, flag, negative);
}
'''),
    ("once_left_to_right", '''
fn first() -> i32 { println!("first"); return 3; }
fn second() -> i32 { println!("second"); return 5; }
fn main() {
    let (a, b): (i32, i32) = (first(), second());
    println!("{b} {a} {b}");
}
'''),
    ("outer_reads_and_names", '''
fn main() {
    let base: i32 = 4;
    let __rsa_scalar_block_0_pair_slot: i32 = 3;
    let (a, b): (i32, bool) = (base + __rsa_scalar_block_0_pair_slot, base > 2);
    println!("{} {} {} {}", a, b, base, __rsa_scalar_block_0_pair_slot);
}
'''),
    ("trailing_commas", '''
fn show() -> () {
    let (a, b,): (i32, i32,) = (6, 7,);
    println!("{} {}", a, b);
}
fn main() { show(); }
'''),
    ("prior_early_return", '''
fn begin() -> i32 { println!("pair"); return 3; }
fn show(skip: bool) {
    if skip { return; }
    let (a, b): (i32, i32) = (begin(), 5);
    println!("{} {}", a, b);
}
fn main() { show(true); show(false); }
'''),
    ("old_scalar_control", '''
fn main() {
    let a:i32 = 2;
    { let a:i32 = a+1; println!("{}", a); }
    println!("{}", a);
}
'''),
    # Keep the exact formerly unsupported source as a native control
    # for closed local tuple projections, separate from destructuring.
    ("old_tuple_value_control", 'fn main() { let value: (i32,i32) = (2,3); println!("{} {}", value.0, value.1); }'),
)

REJECT = (
    ("duplicate", "fn main() { let (a,a): (i32,i32) = (3,4); }",
     b"E0416", b"bound more than once"),
    ("wrong_left", "fn main() { let (a,b): (i32,i32) = (true,4); }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_right", "fn main() { let (a,b): (i32,u32) = (1,4i64); }",
     b"E0308", b"expected `u32`, found `i64`"),
    ("read_before_binding", "fn main() { let (a,b): (i32,i32) = (1,a); }",
     b"E0425", b"`a` is not a proven initialized scalar local"),
    ("out_of_range", "fn main() { let (a,b): (i32,u32) = (1,4294967296); }",
     b"literal out of range for `u32`", b"literal out of range for `u32`"),
    ("constructor_name", "struct one(i32); fn main() { let (one,b): (i32,i32) = (1,2); }",
     b"E0530", b"tuple binding `one` conflicts with a source item"),
    ("wrong_arity", "fn main() { let (a,b): (i32,i32) = (1,2,3); }",
     b"E0308", b"tuple binding needs exactly two literal elements"),
    ("prelude_pattern", "fn main() { let (None,b): (i32,i32) = (1,2); }",
     b"E0308", b"tuple binding needs an ordinary immutable local name"),
)

SUBSET = (
    ("inferred_types", "fn main() { let (a,b) = (1,2); }",
     b"tuple binding needs an explicit two-scalar type"),
    ("computed_pair", "fn pair()->(i32,i32) { return (1,2); } fn main() { let (a,b): (i32,i32) = pair(); }",
     b"tuple binding needs a direct two-element tuple literal"),
    ("outer_shadow", "fn main() { let a:i32 = 3; let (a,b): (i32,i32) = (2,a); }",
     b"tuple binding `a` must be a fresh local"),
    ("item_shadow", "fn a()->i32 { 3 } fn main() { let (a,b): (i32,i32) = (a(),2); }",
     b"tuple binding `a` conflicts with a source item"),
    ("mutable_pattern", "fn main() { let (mut a,b): (i32,i32) = (1,2); }",
     b"tuple binding needs an ordinary immutable local name"),
    ("aliased_type", "type N=i32; fn main() { let (a,b): (N,N) = (1,2); }",
     b"tuple binding needs explicit primitive scalar types"),
    ("wildcard", "fn main() { let (_,b): (i32,i32) = (1,2); }",
     b"tuple binding needs an ordinary immutable local name"),
    ("nested_scope", "fn main() { if true { let (a,b): (i32,i32) = (1,2); } }",
     b"expected identifier but found '('"),
    ("owned_type", 'fn main() { let (a,b): (String,i32) = (String::from("a"),2); }',
     b"tuple binding needs explicit primitive scalar types"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-scalar-pair-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, source, None, None) for name, source in NATIVE]
    cases.extend(REJECT)
    cases.extend((name, source, None, rsa) for name, source, rsa in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source.encode(), tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"scalar pair binding policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
