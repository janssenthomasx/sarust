#!/usr/bin/env python3
"""Check narrowly non-escaping inferred local function item calls."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


FILES = ("local_item_statement", "alias_argument_effect", "direct_argument_effect")
NATIVE = (
    ("two_arguments", """
fn left() -> i32 { println!("left"); return 4; }
fn right() -> i32 { println!("right"); return 9; }
fn show(a:i32, b:i32) { println!("{} {}", a, b); }
fn main() { let callback = show; callback(left(), right()); }
"""),
    ("same_argument_callee", """
fn value() -> i32 { println!("arg"); return 7; }
fn show(a:i32, b:i32) { println!("{} {}", a, b); }
fn main() { let callback = show; callback(value(), value()); }
"""),
    ("known_zero", """
fn show() { println!("zero"); }
fn main() { let callback = show; callback(); }
"""),
    ("typed_scalar_local", """
fn show(n:i32) { println!("{}", n); }
fn helper(n:i32) -> () { let callback = show; callback(n); }
fn main() { helper(9); }
"""),
    ("qualified_item", """
mod reporter { pub fn show(n:i32) { println!("report {}", n); } }
fn main() { let show:i32 = 11; let callback = reporter::show; callback(show); }
"""),
    ("prefix_order", """
fn show(n:i32) { println!("saw {}", n); }
fn main() {
    if true { println!("prefix"); }
    let n:i32 = -7;
    let callback = show;
    callback(n);
}
"""),
    ("helper_early_control", """
fn show(n:i32) { println!("saw {}", n); }
fn relay(stop:bool) {
    if stop { println!("early"); return; }
    let callback = show;
    callback(7);
}
fn main() { relay(true); relay(false); }
"""),
)

REJECT = (
    ("wrong_scalar_type",
     "fn show(n:i32) {} fn main() { let callback=show; callback(false); }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_scalar_width",
     "fn show(n:i32) {} fn main() { let n:i64=7; let callback=show; callback(n); }",
     b"E0308", b"expected `i32`, found `i64`"),
    ("wrong_arity",
     "fn show(n:i32) {} fn main() { let callback=show; callback(7, 9); }",
     b"E0061", b"expects 1 argument, found 2"),
    ("missing_argument",
     "fn show(n:i32) {} fn main() { let callback=show; callback(); }",
     b"E0061", b"expects 1 argument, found 0"),
    ("shadowed_origin_not_callable",
     "fn show(n:i32) {} fn main() { let show:i32=7; let callback=show; callback(7); }",
     b"E0618", b"local function item source `show` is shadowed"),
    ("unresolved_origin",
     "fn main() { let callback=missing; callback(7); }",
     b"E0425", b"known non-generic in-crate unit function"),
    ("before_declaration",
     'fn show(n:i32) {} fn main() { println!("{}", callback); let callback=show; callback(7); }',
     b"E0425", b"must occur only in its declaration and immediate call"),
    ("nested_write_before_declaration",
     "fn show(n:i32) {} fn main() { if false { callback = show; } let callback=show; callback(7); }",
     b"E0425", b"local function item call does not permit assignment to `callback`"),
    ("write_to_origin",
     "fn show(n:i32) {} fn main() { if false { show = show; } let callback=show; callback(7); }",
     b"E0070", b"local function item call does not permit assignment to `show`"),
    ("before_named_capture",
     'fn show(n:i32) {} fn main() { println!("{callback}"); let callback=show; callback(7); }',
     b"E0425", b"named format argument '{callback}' is not a local in scope"),
    ("alias_in_wrong_argument",
     "fn show(n:i32,m:i32) {} fn main() { let callback=show; callback(7, callback); }",
     b"E0308", b"must occur only in its declaration and immediate call"),
    ("literal_out_of_range",
     "fn show(n:i32) {} fn main() { let callback=show; callback(2147483648); }",
     b"literal out of range for `i32`", b"literal out of range for `i32`"),
)

SUBSET = (
    ("nonterminal_pair",
     'fn show(n:i32) {} fn main() { let callback=show; callback(7); println!("after"); }',
     b"unresolved function 'callback'"),
    ("two_uses",
     "fn show(n:i32) {} fn main() { let callback=show; callback(7); callback(9); }",
     b"unresolved function 'callback'"),
    ("mutable_binding",
     "fn show(n:i32) {} fn main() { let mut callback=show; callback(7); }",
     b"unresolved function 'callback'"),
    ("reassigned_binding",
     "fn show(n:i32) {} fn main() { let mut callback=show; callback=show; callback(7); }",
     b"unresolved function 'callback'"),
    ("alias_of_alias",
     "fn show(n:i32) {} fn main() { let first=show; let callback=first; callback(7); }",
     b"local function item source `first` is shadowed"),
    ("nonescaping_only",
     "fn show(n:i32) {} fn transfer() -> fn(i32) { let callback=show; return callback; } "
     "fn main() { transfer()(7); }", b"has no SLA mapping"),
    ("generic_function_item",
     "fn show<T>(n:T) {} fn main() { let callback=show; callback(7); }",
     b"known non-generic in-crate unit function"),
    ("alias_type_context_width",
     "fn show(n:u32) {} fn main() { let callback=show; callback(7); }",
     b"at most two i32 parameters"),
    ("nonunit_function_item",
     "fn show(n:i32) -> i32 { return n; } fn main() { let callback=show; callback(7); }",
     b"known non-generic in-crate unit function"),
    ("name_shadow",
     "fn show(n:i32) {} fn main() { let callback:i32=1; let callback=show; callback(7); }",
     b"needs a fresh nonconflicting alias"),
    ("protected_alias_spelling",
     "fn show(n:i32) {} fn main() { let __callback=show; __callback(7); }",
     b"needs a fresh nonconflicting alias"),
    ("item_name_conflict",
     "fn callback(n:i32) {} fn show(n:i32) {} fn main() { let callback=show; callback(7); }",
     b"needs a fresh nonconflicting alias"),
    ("entry_callee",
     "fn helper() { let callback=main; callback(); } fn main() {}",
     b"known non-generic in-crate unit function"),
    ("self_recursive_alias",
     "fn relay(again:i32) { if again == 0 { return; } let callback=relay; callback(0); } "
     "fn main() { relay(1); }", b"cannot call its own enclosing function"),
    ("computed_argument",
     "fn input(n:i32) -> i32 { return n; } fn show(n:i32) {} "
     "fn main() { let callback=show; callback(input(7)); }",
     b"local function item call needs checked scalar arguments"),
    ("after_definite_exit",
     "fn show(n:i32) {} fn main() { return; let callback=show; callback(7); }",
     b"local function item call after a definite exit"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-local-item-call-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "local_item_call"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixture / (name + ".rsa")).read_bytes(), None, None) for name in FILES]
    cases.extend((name, source.encode(), None, None) for name, source in NATIVE)
    cases.extend((name, source.encode(), rust, rsa) for name, source, rust, rsa in REJECT)
    cases.extend((name, source.encode(), None, rsa) for name, source, rsa in SUBSET)
    for name, reason in (
        ("explicit_function_type", b"has no SLA mapping"),
        ("local_item_tail", b"not a local callable"),
    ):
        cases.append((name, (fixture / (name + ".rsa")).read_bytes(), None, reason))
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source, tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"local item call policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
