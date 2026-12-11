#!/usr/bin/env python3
"""Check static in-bounds reads of a direct two-element i32 literal."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


FILES = ("effect_index_0", "effect_index_1", "plain_print", "scalar_control")
NATIVE = (
    # Promote the frozen P34 typed local source, without changing it.
    ("typed_local_array",
     'fn main() { let values:[i32; 2] = [4, 9]; println!("{}", values[1]); }'),
    ("typed_initializer", """
fn first() -> i32 { println!("first"); return 4; }
fn second() -> i32 { println!("second"); return 9; }
fn main() {
    let selected:i32 = [first(), second()][1usize];
    println!("selected {}", selected);
}
"""),
    ("element_scope", """
fn main() {
    let __rsa_scalar_block_0_array_element_0:i32 = 7;
    let selected:i32 = [__rsa_scalar_block_0_array_element_0, 4 + 5][0usize];
    println!("{} {}", selected, __rsa_scalar_block_0_array_element_0);
}
"""),
    ("same_callee", """
fn next() -> i32 { println!("next"); return 4; }
fn main() { println!("{}", [next(), next()][0]); }
"""),
    ("not_reached", """
fn first() -> i32 { println!("first"); return 4; }
fn second() -> i32 { println!("second"); return 9; }
fn main() {
    if false { println!("{}", [first(), second()][0]); } else { println!("skipped"); }
    println!("done");
}
"""),
    ("multiple_arguments", """
fn first() -> i32 { println!("first"); return 4; }
fn second() -> i32 { println!("second"); return 9; }
fn main() { println!("{} {}", [first(), second()][0], [second(), first()][1]); }
"""),
    ("nested_fresh", """
fn main() {
    let n:i32 = 8;
    if true {
        let result:i32 = [n, n + 1][1];
        println!("inner {}", result);
    }
    println!("outer {}", n);
}
"""),
    ("nested_print", """
fn main() {
    let n:i32 = 8;
    if true { println!("inner {}", [n, n + 1][1]); }
    println!("outer {}", n);
}
"""),
)

REJECT = (
    ("wrong_index_type",
     'fn main() { println!("{}", [4, 9][1i32]); }',
     b"E0277", b"cannot be indexed by `i32`"),
    ("bool_index",
     'fn main() { let x:i32 = [4, 9][true]; println!("{}", x); }',
     b"E0277", b"cannot be indexed by `bool`"),
    ("wrong_unselected_value",
     'fn main() { println!("{}", [4, true][0]); }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_selected_value",
     'fn main() { let x:i32 = [true, 4][0]; println!("{}", x); }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("width_mismatch",
     'fn main() { println!("{}", [4i32, 9i64][0]); }',
     b"E0308", b"expected `i32`, found `i64`"),
    ("name_unselected",
     'fn main() { let x:i32 = [4, absent][0]; println!("{}", x); }',
     b"E0425", b"`absent` is not a proven initialized scalar local"),
    ("result_type",
     'fn main() { let x:bool = [4, 9][0]; println!("{}", x); }',
     b"E0308", b"expected `bool`, found `integer literal`"),
    ("unused_format_argument",
     'fn main() { println!("no slots", [4, 9][0]); }',
     b"argument never used", b"argument never used"),
)

SUBSET = (
    ("inferred_local_array",
     'fn main() { let values = [4, 9]; println!("{}", values[1]); }',
     b"array literal lowering lands in M3"),
    ("dynamic_index",
     'fn main() { let index = 1; println!("{}", [4, 9][index]); }',
     b"array literal lowering lands in M3"),
    ("third_element",
     'fn main() { println!("{}", [4, 9, 11][1]); }',
     b"array literal lowering lands in M3"),
    ("non_i32_width",
     'fn main() { println!("{}", [4i64, 9i64][1]); }',
     b"direct array reads need checked i32 elements"),
    ("non_i32_bool",
     'fn main() { println!("{}", [true, false][1]); }',
     b"direct array reads need checked i32 elements"),
    ("implicit_initializer",
     'fn main() { let result = [4, 9][1]; println!("{}", result); }',
     b"array literal lowering lands in M3"),
    ("mutable_result",
     'fn main() { let mut result:i32 = [4, 9][1]; result += 1; println!("{}", result); }',
     b"array literal lowering lands in M3"),
    ("lexical_shadow",
     'fn main() { let n:i32 = 8; if true { let n:i32 = [n, n + 1][1]; println!("{}", n); } println!("{}", n); }',
     b"direct array read result `n` needs a fresh local"),
    ("other_call",
     'fn print_value(n:i32) { println!("{}", n); } fn main() { print_value([4, 9][1]); }',
     b"array literal lowering lands in M3"),
    ("nested_operator",
     'fn main() { println!("{}", [4, 9][1] + 1); }',
     b"array literal lowering lands in M3"),
    ("qualified_macro",
     'fn main() { std::println!("{}", [4, 9][1]); }',
     b"array literal lowering lands in M3"),
    ("generic_function",
     'fn show<T>(t:T) { println!("{}", [4, 9][1]); } fn main() { show(4); }',
     b"array literal lowering lands in M3"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-literal-array-read-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "literal_array_read"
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
    print(f"direct literal array read policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
