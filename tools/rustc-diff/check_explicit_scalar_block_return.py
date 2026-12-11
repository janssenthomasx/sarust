#!/usr/bin/env python3
"""Compare direct final explicit scalar block returns with Rust."""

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
    return { let n: i32 = 4; n };
}
fn main() { println!("{}", answer()); }
'''),
    ("widths", '''
fn signed() -> i64 { return { let n:i64 = 3_000_000_000; n + 2 }; }
fn unsigned() -> u32 { return { let n:u32 = 4_000_000_000; n }; }
fn flag() -> bool { return { let n:i32 = 4; n > 3 }; }
fn main() { println!("{} {} {}", signed(), unsigned(), flag()); }
'''),
    ("shadow", '''
fn answer(n:i32) -> i32 {
    let __rsa_scalar_block_0_n:i32 = 10;
    return {
        let n:i32 = n + 1;
        let next:i32 = n + __rsa_scalar_block_0_n;
        let n:i32 = next + 2;
        n
    };
}
fn main() { println!("{}", answer(3)); }
'''),
    ("early_return", '''
fn note() -> i32 { println!("tail"); return 8; }
fn choose(skip:bool) -> i32 {
    if skip { return 7; }
    return { let n:i32 = note(); n };
}
fn main() {
    println!("{}", choose(true));
    println!("{}", choose(false));
}
'''),
    ("once_and_order", '''
fn first() -> i32 { println!("first"); return 3; }
fn second() -> i32 { println!("second"); return 5; }
fn last() -> i32 { println!("last"); return 9; }
fn answer() -> i32 {
    return {
        let a:i32 = first();
        let b:i32 = second();
        let sum:i32 = a + b;
        last()
    };
}
fn main() { println!("{}", answer()); }
'''),
    ("no_outer_semicolon", '''
fn answer() -> i32 { return { let n:i32 = 6; n } }
fn main() { println!("{}", answer()); }
'''),
    ("implicit_tail_control", '''
fn answer() -> i32 { { let n:i32 = 4; n + 1 } }
fn main() { println!("{}", answer()); }
'''),
    ("plain_return_control", '''
fn answer() -> i32 { return 7; }
fn main() {
    let (a,b):(i32,i32) = (answer(),3);
    println!("{} {}", a,b);
}
'''),
)

REJECT = (
    ("wrong_binding", "fn answer()->i32 { return { let n:i32 = false; n }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_result", "fn answer()->i32 { return { let n:bool = false; n }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_width", "fn answer()->i32 { return { let n:i64 = 4; n }; }",
     b"E0308", b"expected `i32`, found `i64`"),
    ("discarded_value", "fn answer()->i32 { return { let n:i32 = 4; n; }; }",
     b"E0308", b"scalar return block needs a value without a semicolon"),
    ("nominal_lookalike", "struct i32 { field:bool } fn answer()->i32 { return { let n:bool = true; n }; }",
     b"E0308", b"scalar block result type `i32` is not an unshadowed source primitive"),
    ("read_before_binding", "fn answer()->i32 { return { let n:i32 = later; let later:i32=4; n }; }",
     b"E0425", b"`later` is not a proven initialized scalar local"),
    ("shadowed_callee", "fn pick()->i32 { 3 } fn answer()->i32 { return { let pick:i32=4; pick() }; }",
     b"E0618", b"expected a function, found local binding `pick`"),
    ("literal_range", "fn answer()->u32 { return { let n:u32 = 4; 4294967296 }; }",
     b"literal out of range for `u32`", b"literal out of range for `u32`"),
)

SUBSET = (
    ("alias_return", "type Scalar=i32; fn answer()->Scalar { return { let n:i32=4; n }; }",
     b"unsupported tail expression"),
    ("generic_return", "fn answer<T>()->i32 { return { let n:i32=4; n }; }",
     b"unsupported tail expression"),
    ("computed_return", "fn answer()->i32 { return { let n:i32=4; n } + 1; }",
     b"unsupported tail expression"),
    ("later_statement", 'fn answer()->i32 { return { let n:i32=4; n }; println!("unreachable"); }',
     b"unsupported tail expression"),
    ("after_direct_exit", "fn answer()->i32 { return 5; return { let n:i32=4; n }; }",
     b"unsupported tail expression"),
    ("after_exhaustive_exit", "fn answer(f:bool)->i32 { if f { return 6; } else { return 5; } return { let n:i32=4; n }; }",
     b"unsupported tail expression"),
    ("nested_return", "fn answer(f:bool)->i32 { if f { return { let n:i32=4; n }; } return 5; }",
     b"unsupported tail expression"),
    ("inferred_local", "fn answer()->i32 { return { let n=4; n }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("owned_local", 'fn answer()->i32 { return { let s:String=String::from("x"); 4 }; }',
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("unit_return", 'fn answer() { return { let n:i32=4; println!("{}", n); }; }',
     b"block as a value is not in the M1 preview slice"),
    ("inner_return", "fn answer()->i32 { return { return 4; }; }",
     b"scalar return block needs a value without a semicolon"),
    ("mutable_local", "fn answer()->i32 { return { let mut n:i32=4; n }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-explicit-return-"))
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
    print(f"explicit scalar block return policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
