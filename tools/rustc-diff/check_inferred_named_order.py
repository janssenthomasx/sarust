#!/usr/bin/env python3
"""Check that inferred same-module records retain written field evaluation."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("noncommutative_inferred_fields", """
struct Packet { x: i32, y: i32 }
fn left()->i32 { println!("left"); return 3; }
fn right()->i32 { println!("right"); return 8; }
fn main() {
    let p = Packet { y:left(), x:right() };
    println!("{}", p.x * 10 - p.y);
}
"""),
    ("unused_inferred_field_evaluates", """
struct Packet { x: i32, y: i32 }
fn left()->i32 { println!("left"); return 3; }
fn right()->i32 { println!("right"); return 8; }
fn main() {
    let p = Packet { y:left(), x:right() };
    println!("{}", p.x);
}
"""),
    ("inferred_mixed_local_and_call", """
struct Packet { x: i32, y: i32 }
fn left()->i32 { println!("left"); return 3; }
fn main() {
    let base:i32 = 8;
    let p = Packet { y:left(), x:base };
    println!("{}", p.x * 10 - p.y);
}
"""),
    ("multiple_inferred_declarations", """
struct Packet { x: i32, y: i32 }
fn __rsa_ordered_field_0() { println!("authored"); }
fn left()->i32 { println!("left"); return 3; }
fn right()->i32 { println!("right"); return 8; }
fn main() {
    let __rsa_ordered_field_1:i32 = 42;
    __rsa_ordered_field_0();
    let first = Packet { y:left(), x:right() };
    let second = Packet { y:right(), x:left() };
    println!("{} {} {}", first.x - first.y, second.x - second.y, __rsa_ordered_field_1);
}
"""),
    ("inferred_declaration_after_early_return", """
struct Packet { x: i32, y: i32 }
fn left()->i32 { println!("left"); return 3; }
fn right()->i32 { println!("right"); return 8; }
fn report(skip:bool) {
    println!("enter");
    if skip { return; }
    let p = Packet { y:left(), x:right() };
    println!("{}", p.x * 10 - p.y);
}
fn main() { report(true); report(false); }
"""),
    ("inference_in_the_defining_module", """
mod report {
    struct Packet { x: i32, y: i32 }
    fn left()->i32 { println!("left"); return 3; }
    fn right()->i32 { println!("right"); return 8; }
    pub fn run() {
        let p = Packet { y:left(), x:right() };
        println!("{}", p.x * 10 - p.y);
    }
}
fn main() { report::run(); }
"""),
    ("inferred_record_typed_scalar_reads", """
struct Pair { key:i32, weight:i32 }
fn weight()->i32 { println!("weight"); return -4; }
fn key()->i32 { println!("key"); return 3; }
fn main() {
    let pair = Pair { weight:weight(), key:key() };
    let k:i32 = pair.key;
    let w:i32 = pair.weight;
    println!("{} {} {}", k, w, k * 10 + w);
}
"""),
    ("inferred_declaration_order_control", """
struct Pair { x:i32, y:i32 }
fn first()->i32 { println!("first"); return 4; }
fn second()->i32 { println!("second"); return 7; }
fn main() { let p = Pair { x:first(), y:second() }; println!("{} {}", p.x, p.y); }
"""),
    ("inferred_reversed_pure_control", """
struct Pair { x:i32, y:i32 }
fn main() {
    let a:i32 = 4;
    let b:i32 = 7;
    let p = Pair { y:a, x:b };
    println!("{}", p.x * 10 - p.y);
}
"""),
    ("existing_parameter_call_with_pure_companion",
     'struct Pair { x:i32, y:i32 } fn value(n:i32)->i32 { println!("{}",n); return n; } fn main(){ let p = Pair {y:value(4), x:2}; println!("{}", p.x); }'),
    ("declaration_order_type_alias_control", """
struct Pair { x:i32, y:i32 }
type Alias = Pair;
fn first()->i32 { println!("first"); return 4; }
fn second()->i32 { println!("second"); return 7; }
fn main() { let p:Alias = Pair { x:first(), y:second() }; println!("{} {}", p.x, p.y); }
"""),
    ("different_field_type_remains_ordinary", """
struct Named { x:i32, y:bool }
fn answer()->i32 { println!("answer"); return 7; }
fn main() { let found = Named { x:answer(), y:true }; println!("{} {}", found.x, found.y); }
"""),
)

REJECT = (
    ("wrong_field_type",
     'struct Pair { x:i32, y:i32 } fn value()->bool { return false; } fn main(){ let p = Pair {y:value(), x:2}; println!("{}", p.x); }',
     b"E0308", b"expected \x60i32\x60, found \x60bool\x60"),
    ("unknown_field",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let p = Pair {z:value(), x:2}; println!("{}", p.x); }',
     b"E0560", b"unknown field"),
    ("duplicate_field",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let p = Pair {y:value(), y:2, x:3}; println!("{}", p.x); }',
     b"E0062", b"repeats field"),
    ("callee_arity",
     'struct Pair { x:i32, y:i32 } fn value(argument:i32)->i32 { return argument; } fn main(){ let p = Pair {y:value(), x:2}; println!("{}", p.x); }',
     b"E0061", b"ordered struct fields need checked i32 values"),
    ("local_integer_is_not_a_callee",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let value:i32=8; let p = Pair {y:value(), x:2}; println!("{}", p.x); }',
     b"E0618", b"expected a function, found local binding"),
    ("uninitialized_scalar_read",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let x:i32; let p = Pair {y:value(), x}; println!("{}", p.x); }',
     b"E0381", b"is not a proven initialized scalar local"),
    ("out_of_range_field_literal",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let p = Pair {y:value(), x:2147483648}; println!("{}", p.x); }',
     b"literal out of range for \x60i32\x60", b"literal out of range for \x60i32\x60"),
)

SUBSET = (
    ("inferred_result_name_shadow_outside_proof",
     'struct Pair { x:i32, y:i32 } fn value()->i32 { return 4; } fn main(){ let p = Pair {y:value(), x:2}; println!("{}", p.x); let p:i32=9; println!("{}", p); }',
     b"ordered struct initializer needs a fresh local"),
    ("result_if_let_is_independent",
     'fn main(){ let r:Result<i32,i32> = Ok(7); if let Ok(n)=r { println!("{}", n); } }',
     b"if let statement needs a qualified unit variant without bindings"),
    ("nominal_payload_if_let_is_independent",
     'enum State { Idle, Ready(i32) } fn main(){ let value:State=State::Ready(9); if let State::Ready(n)=value { println!("{}",n); } }',
     b"if let statement needs a qualified unit variant without bindings"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-inferred-field-order-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixtures = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "inferred_named_struct_order"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixtures / (name + ".rsa")).read_bytes(), None, None)
             for name in ("frozen-inferred-field-order", "typed-field-order-control")]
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
    print(f"inferred named struct order policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
