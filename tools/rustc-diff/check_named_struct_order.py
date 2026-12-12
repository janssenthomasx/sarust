#!/usr/bin/env python3
"""Compare actual Rust named-pair field evaluation and target layout."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("noncommutative_field_mapping", """
struct Packet { x: i32, y: i32 }
fn left()->i32 { println!("left"); return 3; }
fn right()->i32 { println!("right"); return 8; }
fn main() {
    let p:Packet = Packet { y:left(), x:right() };
    println!("{}", p.x * 10 - p.y);
}
"""),
    ("unread_field_still_runs", """
struct Packet { x: i32, y: i32 }
fn left()->i32 { println!("left"); return 3; }
fn right()->i32 { println!("right"); return 8; }
fn main() {
    let p:Packet = Packet { y:left(), x:right() };
    println!("{}", p.x);
}
"""),
    ("mixed_local_and_call", """
struct Packet { x: i32, y: i32 }
fn left()->i32 { println!("left"); return 3; }
fn main() {
    let base:i32 = 8;
    let p:Packet = Packet { y:left(), x:base };
    println!("{}", p.x * 10 - p.y);
}
"""),
    ("multiple_declarations_and_slot_hygiene", """
struct Packet { x: i32, y: i32 }
fn __rsa_ordered_field_0() { println!("authored"); }
fn left()->i32 { println!("left"); return 3; }
fn right()->i32 { println!("right"); return 8; }
fn main() {
    let __rsa_ordered_field_1:i32 = 42;
    __rsa_ordered_field_0();
    let first:Packet = Packet { y:left(), x:right() };
    let second:Packet = Packet { y:right(), x:left() };
    println!("{} {} {}", first.x - first.y, second.x - second.y, __rsa_ordered_field_1);
}
"""),
    ("no_hoisting_past_early_return", """
struct Packet { x: i32, y: i32 }
fn left()->i32 { println!("left"); return 3; }
fn right()->i32 { println!("right"); return 8; }
fn report(skip:bool) {
    println!("enter");
    if skip { return; }
    let p:Packet = Packet { y:left(), x:right() };
    println!("{}", p.x * 10 - p.y);
}
fn main() { report(true); report(false); }
"""),
    ("same_module_resolution", """
mod report {
    struct Packet { x: i32, y: i32 }
    fn left()->i32 { println!("left"); return 3; }
    fn right()->i32 { println!("right"); return 8; }
    pub fn run() {
        let p:Packet = Packet { y:left(), x:right() };
        println!("{}", p.x * 10 - p.y);
    }
}
fn main() { report::run(); }
"""),
    ("declaration_order_control", """
struct Pair { x: i32, y: i32 }
fn first()->i32 { println!("first"); return 4; }
fn second()->i32 { println!("second"); return 7; }
fn main() {
    let pair:Pair = Pair { x:first(), y:second() };
    println!("{} {}", pair.x, pair.y);
}
"""),
    ("reversed_no_effect_control", """
struct Pair { x: i32, y: i32 }
fn main() {
    let a:i32 = 4;
    let b:i32 = 7;
    let pair:Pair = Pair { y:a, x:b };
    println!("{}", pair.x * 10 - pair.y);
}
"""),
    ("existing_parameter_call_with_pure_other_field",
     'struct Pair { x:i32, y:i32 } fn value(n:i32)->i32 { println!("{}",n); return n; } fn main(){ let p:Pair = Pair {y:value(4), x:2}; println!("{}", p.x); }'),
    ("declaration_order_type_alias_control", """
struct Pair { x: i32, y: i32 }
type Alias = Pair;
fn first()->i32 { println!("first"); return 4; }
fn second()->i32 { println!("second"); return 7; }
fn main() {
    let pair:Alias = Pair { x:first(), y:second() };
    println!("{} {}", pair.x, pair.y);
}
"""),
)

REJECT = (
    ("wrong_type",
     'struct Pair { x:i32, y:i32 } fn value()->bool { return false; } fn main(){ let p:Pair = Pair {y:value(), x:2}; println!("{}", p.x); }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("unknown_field",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let p:Pair = Pair {z:value(), x:2}; println!("{}", p.x); }',
     b"E0560", b"unknown field"),
    ("duplicate_field",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let p:Pair = Pair {y:value(), y:2, x:3}; println!("{}", p.x); }',
     b"E0062", b"repeats field"),
    ("missing_field",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let p:Pair = Pair {y:value()}; println!("{}", p.y); }',
     b"E0063", b"missing field"),
    ("callee_arity",
     'struct Pair { x:i32, y:i32 } fn value(argument:i32)->i32 { return argument; } fn main(){ let p:Pair = Pair {y:value(), x:2}; println!("{}", p.x); }',
     b"E0061", b"ordered struct fields need checked i32 values"),
    ("local_integer_is_not_a_callee",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let value:i32=8; let p:Pair = Pair {y:value(), x:2}; println!("{}", p.x); }',
     b"E0618", b"expected a function, found local binding"),
    ("uninitialized_numeric_local",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let x:i32; let p:Pair = Pair {y:value(), x}; println!("{}", p.x); }',
     b"E0381", b"is not a proven initialized scalar local"),
)

SUBSET = (
    ("record_binding_shadow_outside_proof",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let p:Pair = Pair {y:value(), x:2}; println!("{}", p.x); let p:i32=9; println!("{}", p); }',
     b"ordered struct initializer needs a fresh local"),
    ("result_if_let_remains_separate",
     'fn main(){ let result:Result<i32,i32> = Ok(7); if let Ok(n)=result { println!("{}",n); } }'.replace(">=", "> ="),
     b"if let statement needs a qualified unit variant without bindings"),
    ("nominal_payload_if_let_remains_separate",
     'enum State { Idle, Ready(i32) } fn main(){ let value:State=State::Ready(9); if let State::Ready(n)=value { println!("{}",n); } }',
     b"if let statement needs a qualified unit variant without bindings"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-ordered-field-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "named_struct_order"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixture / (name + ".rsa")).read_bytes(), None, None)
             for name in ("frozen-field-order", "result-match", "option-if-let", "nominal-enum-match")]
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
    print(f"named struct field order policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
