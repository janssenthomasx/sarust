#!/usr/bin/env python3
"""Compare direct i32 inclusive for loops with Rust and bound the subset."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("ascending", '''
fn main() {
    for n in 1..=3 { println!("{}", n); }
}
'''),
    ("limits", '''
fn main() {
    for n in -2147483648i32..=-2147483647 { println!("{}", n); }
    for n in 2147483646..=2147483647i32 { println!("{}", n); continue; }
}
'''),
    ("call_order_and_empty", '''
fn first() -> i32 { println!("first"); return 2; }
fn last() -> i32 { println!("last"); return 3; }
fn reversed() -> i32 { println!("reversed"); return 4; }
fn main() {
    for n in first()..=last() { println!("{}", n); }
    for _ in reversed()..=last() { println!("unreachable"); }
    println!("done");
}
'''),
    ("bound_snapshot", '''
fn main() {
    let mut end: i32 = 3;
    for n in 1..=end {
        println!("{}", n);
        end = 1;
    }
    println!("end {}", end);
}
'''),
    ("jumps", '''
fn main() {
    for n in 0..=4 {
        if n == 1 { continue; }
        for m in 0..=1 {
            if m == 0 { continue; }
            if n == 2 { break; }
            println!("{} {}", n, m);
        }
        if n == 3 { break; }
    }
    println!("done");
}
'''),
    ("wildcard_and_equal", '''
fn main() {
    for _ in (-1)..=(-1) { println!("once"); }
    for _ in 3..=2 { println!("unreachable"); }
    println!("done");
}
'''),
    ("scopes_and_names", '''
fn visit(limit: i32) {
    let __rsa_inclusive_cursor_1: i32 = 9;
    let n: i32 = 2;
    for n in n..=limit { println!("{}", n); }
    println!("{} {}", n, __rsa_inclusive_cursor_1);
}
fn main() { visit(3); }
'''),
    ("radix_and_width", '''
fn typed(n: i32) -> i32 { return n; }
fn main() {
    for n in 0x_1i32..=0b_11i32 { println!("{}", typed(n)); }
}
'''),
    ("half_open_control", '''
fn main() {
    let end: i32 = 3;
    for n in 1..end { println!("{}", n); }
    for _ in 4..end { println!("unreachable"); }
}
'''),
)

REJECT = (
    ("untaken_body_type", "fn main() { for _ in 3..=2 { let wrong:i32 = false; } }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("different_widths", "fn main() { for _ in 0i32..=3u32 {} }",
     b"E0308", b"expected `i32`, found `u32`"),
    ("boolean", "fn main() { for _ in false..=true {} }",
     b"E0277", b"boolean endpoints do not implement the step operation"),
    ("too_large", "fn main() { for _ in 2147483648i32..=2147483647 {} }",
     b"literal out of range for `i32`", b"literal out of range for `i32`"),
    ("too_small", "fn main() { for _ in -2147483649..=1i32 {} }",
     b"literal out of range for `i32`", b"literal out of range for `i32`"),
    ("chain", "fn main() { for _ in 0..=1..2 {} }",
     b"expected", b"inclusive for range needs exactly two bounds"),
    ("written_binding", "fn main() { for n in 1..=3 { n = 7; } }",
     b"E0384", b"cannot assign to immutable inclusive for binding `n`"),
    ("shadowed_callee", "fn f()->i32 { 3 } fn main() { let f:i32 = 3; for _ in 0..=f() {} }",
     b"E0618", b"expected a function, found local binding `f`"),
    ("uninitialized_endpoint", "fn main() { let end:i32; for _ in 0..=end {} }",
     b"E0381", b"is not a proven initialized inclusive for endpoint"),
)

SUBSET = (
    ("i64", "fn main() { for n in 0i64..=2i64 { println!(\"{}\", n); } }",
     b"inclusive for range currently supports only i32 endpoints"),
    ("width_from_body", 'fn main() { for n in 0..=2 { let wide:i64 = n; println!("{}", wide); } }',
     b"expected `i64`, found `i32`"),
    ("u32", "fn main() { for n in 0u32..=2u32 { println!(\"{}\", n); } }",
     b"inclusive for range currently supports only i32 endpoints"),
    ("range_value", "fn main() { let saved = 1..=3; for _ in saved {} }",
     b"inclusive range '..=' is supported only in a direct for header"),
    ("parenthesized_range", "fn main() { for _ in (1..=3) {} }",
     b"inclusive range '..=' is supported only in a direct for header"),
    ("computed_endpoint", "fn main() { let v:i32 = 2; for _ in 0..=v+1 {} }",
     b"inclusive for endpoint needs an i32 literal, initialized local, or known zero-argument function"),
    ("delayed_initialization", "fn main() { let v:i32; v = 2; for _ in 0..=v {} }",
     b"is not a proven initialized inclusive for endpoint"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-inclusive-range-"))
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
    print(f"inclusive range policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
