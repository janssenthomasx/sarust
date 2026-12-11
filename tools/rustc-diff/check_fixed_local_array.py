#!/usr/bin/env python3
"""Check lexical scalar storage for one immutable local [i32; 2]."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


FILES = ("exact_typed_read", "direct_literal_control")
NATIVE = (
    # Promote the exact formerly refused fixed length-three source.
    ("larger_array",
     'fn main() { let values:[i32;3] = [4,9,12]; println!("{}", values[1]); }'),
    ("declaration_then_effects", """
fn left() -> i32 { println!("left"); return 4; }
fn right() -> i32 { println!("right"); return 9; }
fn main() {
    let values:[i32;2] = [left(), right()];
    println!("middle");
    println!("{} {}", values[1], values[0]);
    println!("again {}", values[1]);
}
"""),
    ("typed_getter", """
fn main() {
    let base:i32 = 3;
    let values:[i32;2] = [base + 1, base + 6];
    let first:i32 = values[0usize];
    println!("first {}", first);
    let second:i32 = values[1usize];
    println!("{} {}", second, values[0]);
}
"""),
    ("unselected_still_once", """
fn hidden() -> i32 { println!("also"); return 20; }
fn selected() -> i32 { println!("selected"); return 5; }
fn main() {
    let values:[i32;2] = [selected(), hidden()];
    println!("{} {}", values[0], values[0]);
}
"""),
    ("slot_hygiene", """
fn main() {
    let __rsa_fixed_array_slot_0_0:i32 = 18;
    let values:[i32;2] = [__rsa_fixed_array_slot_0_0, 9];
    println!("{} {} {}", values[0], values[1], __rsa_fixed_array_slot_0_0);
}
"""),
    ("earlier_and_intervening_code", """
fn main() {
    println!("start");
    let values:[i32;2] = [4, 9];
    if true { println!("intervening"); }
    println!("{}", values[1]);
}
"""),
    ("known_helper", """
fn inspect(n:i32) -> () {
    let values:[i32;2] = [n, n + 1];
    println!("array {}", values[1]);
}
fn main() { inspect(4); inspect(9); }
"""),
)

REJECT = (
    ("wrong_unselected_type",
     'fn main() { let values:[i32;2] = [4, false]; println!("{}", values[0]); }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_arity",
     'fn main() { let values:[i32;2] = [4]; println!("{}", values[0]); }',
     b"E0308", b"has no SLA mapping"),
    ("wrong_index_type",
     'fn main() { let values:[i32;2] = [4,9]; println!("{}", values[1i32]); }',
     b"E0277", b"needs direct reads at index 0 or 1"),
    ("write_element",
     'fn main() { let values:[i32;2] = [4,9]; values[0] = 1; println!("{}", values[1]); }',
     b"E0594", b"needs direct reads at index 0 or 1"),
    ("write_before_binding",
     'fn main() { values = [7,8]; let values:[i32;2] = [4,9]; println!("{}", values[1]); }',
     b"E0425", b"may not be assigned"),
    ("write_generated_slot_name",
     'fn main() { __rsa_fixed_array_slot_0_0 = 7; let values:[i32;2] = [4,9]; println!("{}", values[1]); }',
     b"E0425", b"protected storage `__rsa_fixed_array_slot_0_0` may not be assigned"),
    ("read_before_binding",
     'fn main() { println!("{}", values[1]); let values:[i32;2] = [4,9]; println!("{}", values[1]); }',
     b"E0425", b"read before its declaration"),
    ("wrong_element_local",
     'fn main() { let values:[i32;2] = [4,missing]; println!("{}", values[1]); }',
     b"E0425", b"`missing` is not a proven initialized scalar local"),
)

SUBSET = (
    ("mutable_array",
     'fn main() { let mut values:[i32;2] = [4,9]; println!("{}", values[1]); }',
     b"has no SLA mapping"),
    ("inferred_array",
     'fn main() { let values = [4,9]; println!("{}", values[1]); }',
     b"array literal lowering lands in M3"),
    ("dynamic_index",
     'fn main() { let i = 1; let values:[i32;2] = [4, 9]; println!("{}", values[i]); }',
     b"needs direct reads at index 0 or 1"),
    ("whole_array_copy",
     'fn main() { let values:[i32;2] = [4,9]; let copied = values; println!("{}", copied[1]); }',
     b"needs direct reads at index 0 or 1"),
    ("borrow_element",
     'fn main() { let values:[i32;2] = [4,9]; let borrowed:&i32 = &values[1]; println!("{}", borrowed); }',
     b"needs direct reads at index 0 or 1"),
    ("nested_read",
     'fn main() { let values:[i32;2] = [4,9]; if true { println!("{}", values[1]); } }',
     b"needs direct reads at index 0 or 1"),
    ("computed_read",
     'fn main() { let values:[i32;2] = [4,9]; println!("{}", values[1] + 1); }',
     b"needs direct reads at index 0 or 1"),
    ("shadow_array",
     'fn main() { let values:[i32;2] = [4,9]; if true { let values:i32=7; println!("{}", values); } '
     'println!("{}", values[1]); }',
     b"needs a fresh nonconflicting binding"),
    ("qualified_print",
     'fn main() { let values:[i32;2] = [4,9]; std::println!("{}", values[1]); }',
     b"needs unqualified println!"),
    ("inferred_result",
     'fn main() { let values:[i32;2] = [4,9]; let n=values[1]; println!("{}", n); }',
     b"needs direct reads at index 0 or 1"),
    ("two_array_locals",
     'fn main() { let values:[i32;2] = [4,9]; let other:[i32;2] = [1,2]; println!("{} {}", values[1], other[0]); }',
     b"only one checked fixed local array"),
    ("builtin_looking_element_call",
     'mod Vec { pub fn new() -> i32 { return 4; } } '
     'fn main() { let values:[i32;2] = [9,Vec::new()]; println!("{}", values[0]); }',
     b"needs ordinary zero-argument scalar element calls"),
    ("element_call_with_argument",
     'fn select(n:i32) -> i32 { return n; } fn main() { '
     'let values:[i32;2] = [select(4),9]; println!("{}", values[0]); }',
     b"needs ordinary zero-argument scalar element calls"),
    ("named_whole_array_read",
     'fn main() { let values:[i32;2] = [4,9]; println!("{}", values[1]); println!("{values:?}"); }',
     b"`{:?}` on type '[i32;2]' is not in the v1 slice"),
    ("no_read",
     'fn main() { let values:[i32;2] = [4,9]; println!("unused"); }',
     b"needs at least one direct read"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-fixed-local-array-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "fixed_local_array"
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
    print(f"fixed local array policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
