#!/usr/bin/env python3
"""Check a closed immutable local [i32; 3], not a general array ABI."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("all_elements_in_source_order", """
fn first() -> i32 { println!("first"); return 2; }
fn second() -> i32 { println!("second"); return 4; }
fn third() -> i32 { println!("third"); return 6; }
fn main() {
    let values:[i32;3] = [first(), second(), third()];
    println!("middle");
    println!("{} {} {}", values[2], values[0], values[1]);
    println!("again {}", values[2]);
}
"""),
    ("unselected_third_still_runs", """
fn first() -> i32 { println!("first"); return 2; }
fn second() -> i32 { println!("second"); return 4; }
fn third() -> i32 { println!("third"); return 6; }
fn main() {
    let values:[i32;3] = [first(), second(), third()];
    println!("{} {}", values[0], values[0]);
}
"""),
    ("typed_last_getter", """
fn main() {
    let base:i32 = 2;
    let values:[i32;3] = [base, base + 2, base + 4];
    let last:i32 = values[2usize];
    let first:i32 = values[0usize];
    println!("{} {} {}", last, first, values[1usize]);
}
"""),
    ("third_slot_hygiene", """
fn main() {
    let __rsa_fixed_array_slot_0_2:i32 = 17;
    let values:[i32;3] = [2, 4, __rsa_fixed_array_slot_0_2];
    println!("{} {} {}", values[0], values[2], __rsa_fixed_array_slot_0_2);
}
"""),
    ("helper_scope", """
fn inspect(base:i32) {
    let values:[i32;3] = [base, base + 2, base + 4];
    println!("{}", values[2]);
}
fn main() { inspect(2); inspect(10); }
"""),
    ("two_element_control", """
fn main() { let values:[i32;2] = [4,9]; println!("{} {}", values[1], values[0]); }
"""),
)

REJECT = (
    ("wrong_unselected_third_type",
     'fn main() { let values:[i32;3] = [2,4,false]; println!("{}", values[0]); }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_declared_length",
     'fn main() { let values:[i32;3] = [2,4]; println!("{}", values[0]); }',
     b"E0308", b"has no SLA mapping"),
    # These are compile-only language diagnostics. No invalid program
    # is lowered to SLA or executed by the differential harness.
    ("third_extent_bound",
     'fn main() { let values:[i32;3] = [2,4,6]; println!("{}", values[3]); }',
     b"unconditional_panic", b"needs direct reads at index 0, 1 or 2"),
    ("second_extent_bound",
     'fn main() { let values:[i32;2] = [2,4]; println!("{}", values[2usize]); }',
     b"unconditional_panic", b"needs direct reads at index 0 or 1"),
    ("last_index_wrong_type",
     'fn main() { let values:[i32;3] = [2,4,6]; println!("{}", values[2i32]); }',
     b"E0277", b"needs direct reads at index 0, 1 or 2"),
    ("write_last",
     'fn main() { let values:[i32;3] = [2,4,6]; values[2] = 7; println!("{}", values[2]); }',
     b"E0594", b"needs direct reads at index 0, 1 or 2"),
    ("missing_third_name",
     'fn main() { let values:[i32;3] = [2,4,missing]; println!("{}", values[0]); }',
     b"E0425", b"`missing` is not a proven initialized scalar local"),
)

SUBSET = (
    ("known_dynamic_in_bound",
     'fn main() { let i = 2; let values:[i32;3] = [2,4,6]; println!("{}", values[i]); }',
     b"needs direct reads at index 0, 1 or 2"),
    ("whole_array_read",
     'fn main() { let values:[i32;3] = [2,4,6]; println!("{:?}", values); }',
     b"needs direct reads at index 0, 1 or 2"),
    ("nested_read",
     'fn main() { let values:[i32;3] = [2,4,6]; if true { println!("{}", values[2]); } }',
     b"needs direct reads at index 0, 1 or 2"),
    ("larger_extent",
     'fn main() { let values:[i32;4] = [2,4,6,8]; println!("{}", values[2]); }',
     b"has no SLA mapping"),
    ("inline_literal_unchanged",
     'fn main() { println!("{}", [2,4,6][2]); }',
     b"array literal lowering lands in M3"),
    ("mutability_unchanged",
     'fn main() { let mut values:[i32;3] = [2,4,6]; println!("{}", values[2]); }',
     b"has no SLA mapping"),
    ("wider_elements",
     'fn main() { let values:[i64;3] = [2,4,6]; println!("{}", values[2]); }',
     b"has no SLA mapping"),
    ("both_extents_same_scope",
     'fn main() { let a:[i32;2] = [2,4]; let b:[i32;3] = [2,4,6]; println!("{} {}", a[0], b[2]); }',
     b"only one checked fixed local array"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-fixed-three-array-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "fixed_three_array"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [("frozen_c06", (fixture / "frozen_c06.rsa").read_bytes(), None, None)]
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
    print(f"three-element fixed local array policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
