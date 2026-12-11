#!/usr/bin/env python3
"""Compare ordinary typed scalar statement blocks with Rust."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("shadow", '''
fn main() {
    let n: i32 = 9;
    {
        let n: i32 = n + 1;
        println!("{}", n);
    }
    println!("{}", n);
}
'''),
    ("siblings", '''
fn main() {
    let n: i32 = 3;
    let __rsa_scalar_block_0_n: i32 = 10;
    { let n: i32 = n + 2; println!("{}", n); };
    { let n: i32 = n + 3; println!("{}", n); }
    println!("{} {}", n, __rsa_scalar_block_0_n);
}
'''),
    ("interleaved", '''
fn first() -> i32 { println!("first"); return 7; }
fn main() {
    {
        let n: i32 = first();
        println!("n={}", n);
        let n: i32 = n + 1;
        println!("n={}", n);
    }
    println!("after");
}
'''),
    ("widths_and_positions", '''
fn show() -> () {
    {
        let wide: i64 = 3_000_000_000;
        let unsigned: u32 = 4_000_000_000;
        let same: bool = wide > 2;
        println!("{2} {0} {1} {2}", wide, unsigned, same);
    }
}
fn main() { show(); }
'''),
    ("literal_braces", '''
fn main() {
    { let n: bool = true; println!("{{ok}} {}", n); }
}
'''),
    ("normal_early_return", '''
fn show(skip: bool) {
    if skip { return; }
    { let n: i32 = 6; println!("{}", n); }
    println!("done");
}
fn main() { show(true); show(false); }
'''),
    ("old_tail_control", '''
fn answer() -> i32 { { let n:i32 = 2; n + 1 } }
fn main() { println!("{}", answer()); }
'''),
    ("old_if_scope_control", '''
fn main() {
    let n:i32 = 2;
    if n > 0 { let k:i32 = n + 1; println!("{}", k); }
    println!("{}", n);
}
'''),
)

REJECT = (
    ("wrong_binding", 'fn main() { { let n:i32 = false; println!("{}", n); } }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("unknown_initializer", 'fn main() { { let n:i32 = missing; println!("{}", n); } }',
     b"E0425", b"`missing` is not a proven initialized scalar local"),
    ("scope_does_not_leak", 'fn main() { { let n:i32 = 4; println!("{}", n); } println!("{}", n); }',
     b"E0425", b"unresolved name 'n'"),
    ("constructor_binding", 'struct number(i32); fn main() { { let number:i32 = 4; } }',
     b"E0530", b"scalar block binding `number` conflicts with a source item"),
    ("callee_shadow", 'fn f()->i32 { 7 } fn main() { { let f:i32 = 4; let n:i32 = f(); } }',
     b"E0618", b"expected a function, found local binding `f`"),
    ("nonunit_tail", "fn main() { { let n:i32 = 4; n } }",
     b"E0308", b"unsupported tail expression"),
    ("unused_format_argument", 'fn main() { { let n:i32 = 4; println!("literal", n); } }',
     b"argument never used", b"argument never used"),
    ("missing_format_argument", 'fn main() { { let n:i32 = 4; println!("{}",); } }',
     b"1 positional argument", b"not enough arguments for format string"),
)

SUBSET = (
    ("named_capture", 'fn main() { { let n:i32 = 4; println!("{n}"); } }',
     b"scalar statement block supports only plain positional println! formats"),
    ("formatted_width", 'fn main() { { let n:i32 = 4; println!("{:04}", n); } }',
     b"scalar statement block supports only plain positional println! formats"),
    ("outer_print_operand", 'fn main() { let n:i32 = 3; { let m:i32 = 4; println!("{}", n); } }',
     b"println! operands in a scalar statement block need locals declared in that block"),
    ("nonunit_function_statement", 'fn f()->i32 { { let n:i32 = 4; println!("{}", n); } return 7; } fn main() {}',
     b"bare block as a statement"),
    ("inside_if", 'fn main() { if true { { let n:i32 = 4; println!("{}", n); } } }',
     b"bare block as a statement"),
    ("inferred_local", 'fn main() { { let n = 4; println!("{}", n); } }',
     b"bare block as a statement"),
    ("owned_local", 'fn main() { { let s:String = String::from("text"); println!("{}", s); } }',
     b"bare block as a statement"),
    ("return_inside", 'fn main() { { let n:i32 = 4; return; } }',
     b"bare block as a statement"),
    ("after_direct_return", 'fn main() { return; { let n:i32 = 4; println!("{}", n); } }',
     b"bare block as a statement"),
    ("qualified_macro", 'fn main() { { let n:i32 = 4; std::println!("{}", n); } }',
     b"bare block as a statement"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-statement-scope-"))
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
    print(f"scalar statement scope policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
