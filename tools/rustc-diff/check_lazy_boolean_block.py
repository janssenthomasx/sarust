#!/usr/bin/env python3
"""Compare lazy Boolean operands with bounded scalar right-hand blocks."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("both_operators", '''
fn probe() -> i32 { println!("rhs"); return 4; }
fn and(ready: bool) -> bool {
    return ready && { let n: i32 = probe(); n > 2 };
}
fn or(skip: bool) -> bool {
    return skip || { let n: i32 = probe(); n < 2 };
}
fn main() {
    println!("{}", and(false));
    println!("{}", and(true));
    println!("{}", or(true));
    println!("{}", or(false));
}
'''),
    ("left_once", '''
fn left_false()->bool { println!("left false"); return false; }
fn left_true()->bool { println!("left true"); return true; }
fn probe()->i32 { println!("right"); return 7; }
fn main() {
    let a:bool = left_false() && { let n:i32=probe(); n>2 };
    let b:bool = left_true() && { let n:i32=probe(); n>2 };
    println!("{} {}", a,b);
}
'''),
    ("literal_edges", '''
fn probe()->i32 { println!("right"); return 7; }
fn main() {
    let a:bool = false && { let n:i32=probe(); n>2 };
    let b:bool = true || { let n:i32=probe(); n>2 };
    let c:bool = true && { let n:i32=probe(); n>2 };
    let d:bool = false || { let n:i32=probe(); n<2 };
    println!("{} {} {} {}", a,b,c,d);
}
'''),
    ("precedence", '''
fn probe()->i32 { println!("right"); return 4; }
fn main() {
    let a:bool = false && { let n:i32=probe(); n>2 } || true;
    let b:bool = true || (true && { let n:i32=probe(); n<2 });
    let c:bool = false || true && { let n:i32=probe(); n<2 };
    let d:bool = false && { let n:i32=probe(); n<2 } || { let n:i32=probe(); n>2 };
    println!("{} {} {} {}", a,b,c,d);
}
'''),
    ("shadow", '''
fn main() {
    let n:i32=7;
    let __rsa_scalar_block_0_n:i32=2;
    let a:bool = true && { let n:i32=n+1; n>__rsa_scalar_block_0_n };
    println!("{} {} {}", a,n,__rsa_scalar_block_0_n);
}
'''),
    ("if_header", '''
fn probe()->i32 { println!("right"); return 7; }
fn try_case(ready:bool) {
    if ready && { let n:i32=probe(); n>2 } { println!("then"); }
    else { println!("else"); }
}
fn main() { try_case(false); try_case(true); }
'''),
    ("while_header", '''
fn probe()->i32 { println!("right"); return 4; }
fn main() {
    let mut keep:bool=true;
    while keep && { let n:i32=probe(); n>2 } {
        println!("body");
        keep=false;
    }
    println!("done");
}
'''),
    ("ordinary_condition_control", '''
fn probe() -> i32 { println!("rhs"); return 4; }
fn and(ready: bool) -> bool {
    if ready { let n: i32 = probe(); return n > 2; }
    return false;
}
fn or(skip: bool) -> bool {
    if skip { return true; }
    let n: i32 = probe();
    return n < 2;
}
fn main() {
    println!("{}", and(false));
    println!("{}", and(true));
    println!("{}", or(true));
    println!("{}", or(false));
}
'''),
)

REJECT = (
    ("wrong_left", 'fn main() { let b:bool = 5 && { let n:i32=4; n>2 }; }',
     b"E0308", b"expected `bool`"),
    ("wrong_skipped_value", 'fn main() { let b:bool = false && { let n:i32=4; n }; }',
     b"E0308", b"expected `bool`, found `i32`"),
    ("wrong_skipped_binding", 'fn main() { let b:bool = true || { let n:i32=true; n>2 }; }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("discarded_value", 'fn main() { let b:bool = false && { let n:i32=4; n>2; }; }',
     b"E0308", b"lazy Boolean RHS block needs a value without a semicolon"),
    ("unknown_initializer", 'fn main() { let b:bool = true && { let n:i32=missing; n>2 }; }',
     b"E0425", b"`missing` is not a proven initialized scalar local"),
    ("no_left_initial_value", 'fn main() { let flag:bool; let b:bool = flag && { let n:i32=4; n>2 }; }',
     b"E0381", b"`flag` is not a proven initialized scalar local"),
    ("local_does_not_leak", 'fn main() { let b:bool = true && { let n:i32=4; n>2 }; println!("{}",n); }',
     b"E0425", b"unresolved name 'n'"),
    ("literal_range", 'fn main() { let b:bool = true || { let n:u32=4294967296; n>2 }; }',
     b"literal out of range for `u32`", b"literal out of range for `u32`"),
)

SUBSET = (
    ("existing_general_block", 'fn main() { let b = true && { println!("branch"); true }; }',
     b"unsupported tail expression"),
    ("inferred_local", 'fn main() { let b:bool = true && { let n=4; n>2 }; }',
     b"unsupported tail expression"),
    ("owned_local", 'fn main() { let b:bool = true && { let n:String=String::from("x"); true }; }',
     b"unsupported tail expression"),
    ("mutable_local", 'fn main() { let b:bool = true && { let mut n:i32=4; n>2 }; }',
     b"unsupported tail expression"),
    ("grouped_rhs_block", 'fn main() { let b:bool = true && ({ let n:i32=4; n>2 }); }',
     b"unsupported tail expression"),
    ("higher_precedence_after_block", 'fn main() { let b:bool = true || { let n:i32=4; n>2 } && false; }',
     b"unsupported tail expression"),
    ("postfix_on_rhs_block", 'fn main() { let b:bool = true && { let n:i32=4; n>2 }.clone(); }',
     b"unsupported tail expression"),
    ("rhs_statement", 'fn main() { let b:bool = true && { let n:i32=4; println!("{}",n); n>2 }; }',
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("non_scalar_lhs_shape", 'struct Flags { ready:bool } fn main() { let f=Flags {ready:true}; let b:bool = f.ready && { let n:i32=4; n>2 }; }',
     b"Boolean RHS block needs a checked scalar left operand"),
    ("discarded_operator_statement", 'fn main() { true && { let n:i32=4; n>2 }; }',
     b"unsupported tail expression"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-lazy-bool-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, source, None, None) for name, source in NATIVE]
    cases.extend(REJECT)
    cases.extend((name, body, None, rsa) for name, body, rsa in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source.encode(), tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"lazy Boolean block policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
