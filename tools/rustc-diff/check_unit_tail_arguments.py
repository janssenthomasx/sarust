#!/usr/bin/env python3
"""Check direct known scalar-argument calls as unit function tails."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


FILES = ("original_tail_arg", "verbatim_explicit_return", "statement_control",
         "effect_arg_tail", "effect_arg_statement")
NATIVE = (
    ("two_effectful", """
fn left() -> i32 { println!("left"); return 4; }
fn right() -> i32 { println!("right"); return 9; }
fn report(a:i32,b:i32) -> () { println!("values {} {}", a, b); }
fn main() { report(left(), right()) }
"""),
    ("two_effectful_explicit", """
fn left() -> i32 { println!("left"); return 4; }
fn right() -> i32 { println!("right"); return 9; }
fn report(a:i32,b:i32) -> () { println!("values {} {}", a, b); }
fn main() { return report(left(), right()); }
"""),
    ("mixed_parameters", """
fn report(n:i64, ready:bool) -> () { println!("{} {}", n, ready); }
fn main() { let wide:i64 = 4000000000; report(wide, 3 < 4) }
"""),
    ("u32_and_arithmetic", """
fn report(n:u32, delta:i32) { println!("{} {}", n, delta); }
fn main() { let base:i32 = 2; report(401, base + 3) }
"""),
    ("same_callee_twice", """
fn next() -> i32 { println!("next"); return 4; }
fn report(a:i32,b:i32) { println!("{} {}", a, b); }
fn main() { report(next(), next()) }
"""),
    ("nested_scope_local", """
fn show(n:i32) { println!("function {}", n); }
fn main() {
    let count:i32 = 7;
    if true { let show:i32 = 9; println!("local {}", show); }
    show(count)
}
"""),
    ("qualified_same_spelling", """
mod printer { pub fn show(n:i32) { println!("function {}", n); } }
fn main() { let show:i32 = 9; printer::show(show) }
"""),
    ("terminating_helper_recursion", """
fn step(again:bool) {
    if !again { println!("base"); return; }
    println!("step");
    step(false)
}
fn main() { step(true) }
"""),
    ("conditional_early_return", """
fn report(n:i32) { println!("tail {}", n); }
fn relay(skip:bool) -> () { if skip { println!("early"); return; } report(7) }
fn main() { relay(true); relay(false); }
"""),
)

REJECT = (
    ("wrong_scalar", "fn show(n:i32) {} fn main() { show(true) }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_width", "fn show(n:i32) {} fn main() { let n:i64 = 7; show(n) }",
     b"E0308", b"expected `i32`, found `i64`"),
    ("second_wrong_scalar", "fn show(n:i32, flag:bool) {} fn main() { show(7, 4) }",
     b"E0308", b"expected `bool`, found `integer literal`"),
    ("too_few", "fn show(n:i32, m:i32) {} fn main() { show(7) }",
     b"E0061", b"expects 2 arguments, found 1"),
    ("too_many", "fn show(n:i32) {} fn main() { show(7, 9) }",
     b"E0061", b"expects 1 argument, found 2"),
    ("zero_parameter_callee", "fn show() {} fn main() { show(7) }",
     b"E0061", b"expects 0 arguments, found 1"),
    ("wrong_unit_result", "fn show(n:i32) -> i32 { return n; } fn main() { show(7) }",
     b"E0308", b"expected `()`, found `i32`"),
    ("shadowed_by_scalar", "fn show(n:i32) {} fn main() { let show:i32=7; show(9) }",
     b"E0618", b"expected a function, found local binding `show`"),
    ("const_is_not_callable", "fn main() { SHOW(9) } const SHOW:i32=7;",
     b"E0618", b"known non-generic unit function"),
    ("duplicate_constant_name", "const show:i32=7; fn show(n:i32) {} fn main() { show(9) }",
     b"E0428", b"const 'show'"),
    ("unknown_callee", "fn main() { missing(7) }",
     b"E0425", b"known non-generic unit function"),
    ("range", "fn show(n:i32) {} fn main() { show(2147483648) }",
     b"literal out of range for `i32`", b"literal out of range for `i32`"),
)

SUBSET = (
    ("generic_callee", "fn show<T>(n:T) {} fn main() { show(7) }",
     b"known non-generic unit function"),
    ("generic_caller", "fn show(n:i32) {} fn relay<T>(n:T) { show(7) } fn main() { relay(true); }",
     b"unsupported tail expression"),
    ("alias_parameter", "type Number = i32; fn show(n:Number) {} fn main() { show(7) }",
     b"known non-generic unit function"),
    ("constant_argument_name", "fn show(n:i32) {} fn main() { show(ARG) } const ARG:i32=7;",
     b"`ARG` is not a proven initialized scalar local"),
    ("mapped_char_parameter", "fn show(n:char) {} fn main() { let n:char='a'; show(n) }",
     b"known non-generic unit function"),
    ("owned_parameter", 'fn show(n:String) {} fn main() { let n=String::from("text"); show(n) }',
     b"known non-generic unit function"),
    ("inferred_local_callable", 'fn show(n:i32) {} fn main() { let callback=show; callback(7) }',
     b"not a local callable"),
    ("entry_as_callee", 'fn relay() { main() } fn main() { println!("entry"); }',
     b"needs a known zero-argument unit function"),
    ("tail_in_branch", "fn show(n:i32) {} fn main() { if true { show(7) } }",
     b"unsupported tail expression"),
    ("more_than_two", "fn show(a:i32,b:i32,c:i32) {} fn main() { show(1, 2, 3) }",
     b"unsupported tail expression"),
    ("argument_call_with_parameters", "fn arg(n:i32) -> i32 { return n; } fn show(n:i32) {} "
     "fn main() { show(arg(7)) }", b"scalar unit call tail arguments"),
    ("after_definite_return", "fn show(n:i32) {} fn main() { return; show(7) }",
     b"scalar unit call tail after a definite exit"),
    ("builtin_looking_path", "mod Vec { pub fn new(n:i32) {} } fn main() { Vec::new(7) }",
     b"known non-generic unit function"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-unit-tail-arguments-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "unit_tail_arguments"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixture / (name + ".rsa")).read_bytes(), None, None) for name in FILES]
    cases.extend((name, source.encode(), None, None) for name, source in NATIVE)
    cases.extend((name, source.encode(), rust, rsa) for name, source, rust, rsa in REJECT)
    cases.extend((name, source.encode(), None, rsa) for name, source, rsa in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source, tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"unit tail scalar arguments policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
