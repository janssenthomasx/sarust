#!/usr/bin/env python3
"""Compare direct, explicitly typed scalar function tail blocks with Rust."""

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
fn answer() -> i32 {
    {
        let base: i32 = 4;
        base
    }
}
fn main() { println!("{}", answer()); }
'''),
    ("widths", '''
fn wide() -> i64 {
    { let n: i64 = 3_000_000_000; n + 2 }
}
fn unsigned() -> u32 {
    { let n: u32 = 4_000_000_000; n }
}
fn flag() -> bool {
    { let n: i32 = 2; n < 4 }
}
fn main() {
    println!("{} {} {}", wide(), unsigned(), flag());
}
'''),
    ("shadow", '''
fn answer(base: i32) -> i32 {
    let __rsa_scalar_block_0_base: i32 = 10;
    {
        let base: i32 = base + 1;
        let next: i32 = base + __rsa_scalar_block_0_base;
        let base: i32 = next + 2;
        base
    }
}
fn main() { println!("{}", answer(3)); }
'''),
    ("early_return", '''
fn note() -> i32 { println!("tail"); return 8; }
fn answer(skip: bool) -> i32 {
    if skip { return 7; }
    { let n: i32 = note(); n }
}
fn main() {
    println!("{}", answer(true));
    println!("{}", answer(false));
}
'''),
    ("ordered_calls", '''
fn first() -> i32 { println!("first"); return 3; }
fn second() -> i32 { println!("second"); return 5; }
fn last() -> u32 { println!("last"); return 9; }
fn answer() -> u32 {
    {
        let a: i32 = first();
        let b: i32 = second();
        let sum: i32 = a + b;
        last()
    }
}
fn main() { println!("{}", answer()); }
'''),
    ("single_value", '''
fn answer() -> i32 { { 5 } }
fn main() { println!("{}", answer()); }
'''),
    ("ordinary_tail_control", '''
type Scalar = i32;
fn sum(n: i32) -> Scalar {
    if n > 2 { n + 1 } else { 2 }
}
fn main() { println!("{} {}", sum(3), sum(0)); }
'''),
    ("explicit_return_block", '''
fn value() -> i32 { return { let n:i32 = 4; n }; }
fn main() { println!("{}", value()); }
'''),
    ("typed_let_control", '''
fn answer() -> i32 { let result:i32 = { let n:i32 = 4; n + 1 }; result }
fn main() { println!("{}", answer()); }
'''),
)

REJECT = (
    ("wrong_local", "fn value()->i32 { { let n:i32 = true; n } }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_result", "fn value()->i32 { { let n:bool = true; n } }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_width", "fn value()->i32 { { let n:i64 = 4; n } }",
     b"E0308", b"expected `i32`, found `i64`"),
    ("too_large", "fn value()->u32 { { let n:u32 = 4; 4294967296 } }",
     b"literal out of range for `u32`", b"literal out of range for `u32`"),
    ("discarded_result", "fn value()->i32 { { let n:i32 = 4; n; } }",
     b"E0308", b"scalar function tail block needs a value without a semicolon"),
    ("callee_shadow", "fn pick()->i32 { 3 } fn value()->i32 { { let pick:i32 = 4; pick() } }",
     b"E0618", b"expected a function, found local binding `pick`"),
    ("read_before_binding", "fn value()->i32 { { let n:i32 = later; let later:i32 = 4; n } }",
     b"E0425", b"`later` is not a proven initialized scalar local"),
    ("constructor_pattern", "fn value()->i32 { { let None:i32 = 4; 3 } }",
     b"E0308", b"ordinary binding name, not `None`"),
)

SUBSET = (
    ("alias_return", "type Scalar = i32; fn value()->Scalar { { let n:i32 = 4; n } }",
     b"unsupported tail expression"),
    ("generic_function", "fn value<T>()->i32 { { let n:i32 = 4; n } }",
     b"unsupported tail expression"),
    ("indirect_block_tail", "fn value(c:bool)->i32 { if c { { let n:i32 = 4; n } } else { 2 } }",
     b"unsupported tail expression"),
    ("nonterminal_block", "fn value()->i32 { { let n:i32 = 4; n }; 7 }",
     b"unsupported tail expression"),
    ("inferred_binding", "fn value()->i32 { { let n = 4; n } }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("mutable_binding", "fn value()->i32 { { let mut n:i32 = 4; n } }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("owned_binding", 'fn value()->i32 { { let s:String = String::from("x"); 3 } }',
     b"scalar block needs immutable explicitly typed scalar bindings"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-tail-block-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, source, None, None) for name, source in NATIVE]
    cases.extend((name, body + "\nfn main() {}\n", rust, rsa) for name, body, rust, rsa in REJECT)
    cases.extend((name, body + "\nfn main() {}\n", None, rsa) for name, body, rsa in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source.encode(), tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"scalar function tail block policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
