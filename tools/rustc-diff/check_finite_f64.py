#!/usr/bin/env python3
"""Check actual native f64 literal storage and Rust default decimal output."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("signed_integral_zero_and_tail", """
fn main() {
    let x:f64 = 20.0;
    let y:f64 = -7.0;
    let z:f64 = 0.0;
    println!("{}", x);
    println!("{}", y);
    println!("{}", z)
}
"""),
    ("suffix_precision_repeated_and_scope", """
fn report() {
    let value:f64 = -0.015625f64;
    println!("{}", (value));
    println!("{}", value)
}
fn main() {
    let value:f64 = 999999.500000;
    println!("{}", value);
    report();
    println!("{}", value)
}
"""),
    ("conditional_early_return", """
fn report(skip:bool) {
    println!("enter");
    if skip { return; }
    let value:f64 = 3.125;
    println!("{}", value);
}
fn main() { report(true); report(false); }
"""),
    ("explicit_terminal_print_return",
     'fn main() { let value:f64 = 1.25; return println!("{}", value); }'),
    ("private_printer_name_hygiene", """
fn __rsa_print_f64_0() { println!("authored"); }
fn main() {
    let __rsa_print_f64_1:i32 = 42;
    let value:f64 = 2.0625;
    __rsa_print_f64_0();
    println!("{}", value);
    println!("{}", __rsa_print_f64_1);
}
"""),
)

REJECT = (
    ("explicit_f32_suffix_is_not_f64",
     'fn main() { let value:f64 = 1.25f32; println!("{}", value); }',
     b"E0308", b"an f64 initializer cannot take an f32 literal"),
    ("read_before_declaration",
     'fn main() { println!("{}", value); let value:f64 = 1.25; println!("{}", value); }',
     b"E0425", b"cannot be read before its declaration"),
    ("cannot_change_a_proved_literal",
     'fn main() { let value:f64 = 1.25; value = 2 as f64; println!("{}", value); }',
     b"E0384", b"checked f64 local 'value' may not be assigned"),
    ("cannot_treat_a_float_as_an_integer",
     'fn main() { let value:f64 = 1.25; let v:i32 = value; println!("{}", v); }',
     b"E0308", b"may only be used as the sole argument"),
)

SUBSET = (
    ("negative_zero_is_not_silently_changed",
     'fn main() { let value:f64 = -0.0; println!("{}", value); }',
     b"negative zero is not yet preserved by both native f64 paths"),
    ("non_dyadic_decimal",
     'fn main() { let value:f64 = 0.1; println!("{}", value); }',
     b"exactly representable binary fraction"),
    ("outside_fraction_bound",
     'fn main() { let value:f64 = 0.0078125; println!("{}", value); }',
     b"at most six fractional decimal places"),
    ("outside_magnitude_bound",
     'fn main() { let value:f64 = 1000000.5; println!("{}", value); }',
     b"f64 literal magnitude must be below 1000000"),
    ("exponent_not_in_the_literal_slice",
     'fn main() { let value:f64 = 1.25e2; println!("{}", value); }',
     b"expected a plain decimal f64 literal"),
    ("inferred_f64_is_unchanged",
     'fn main() { let value = 1.25; println!("{}", value); }',
     b"floating-point literals are rejected in rust2asm v1"),
    ("mutable_f64_is_unchanged",
     'fn main() { let mut value:f64 = 1.25; value = 2.5; println!("{}", value); }',
     b"floating-point literals are rejected in rust2asm v1"),
    ("type_alias_is_not_the_unshadowed_primitive",
     'type f64 = f32; fn main() { let value:f64 = 1.25; println!("{}", value); }',
     b"need the unshadowed source primitive f64"),
    ("direct_float_expression_is_unchanged",
     'fn main() { println!("{}", 1.25); }',
     b"floating-point literals are rejected in rust2asm v1"),
    ("floating_arithmetic_is_not_added",
     'fn main() { let value:f64 = 1.25 + 2.5; println!("{}", value); }',
     b"needs one simple decimal literal, not an expression"),
    ("computed_usage_is_not_a_direct_print",
     'fn main() { let value:f64 = 1.25; println!("{}", value as i32); }',
     b"may only be used as the sole argument"),
    ("f64_parameters_are_outside_the_local_slice",
     'fn show(value:f64) { println!("{}", value); } fn main() { show(2_i32 as f64); }',
     b"has no SLA mapping"),
    ("qualified_print_is_not_the_proved_macro",
     'fn main() { let value:f64 = 1.25; std::println!("{}", value); }',
     b"need unqualified println!"),
    ("width_or_precision_is_not_the_proved_display",
     'fn main() { let value:f64 = 1.25; println!("{:.1}", value); }',
     b"may only be used as the sole argument"),
    ("extra_text_is_not_the_checked_format",
     'fn main() { let value:f64 = 1.25; println!("value = {}", value); }',
     b"may only be used as the sole argument"),
    ("numeric_shadow_is_outside_the_scope",
     'fn main() { let value:f64 = 1.25; println!("{}", value); let value:f64 = 2.5; println!("{}", value); }',
     b"needs a fresh nonconflicting binding"),
    ("hidden_capture_is_not_a_certified_occurrence",
     'fn main() { let value:f64 = 1.25; println!("{}", value); println!("{value}"); }',
     b"gained a named or changed format use"),
    ("nonterminal_print_return_is_not_supported",
     'fn main() { let value:f64 = 1.25; return println!("{}", value); println!("dead"); }',
     b"needs a terminal print return, without later statements"),
    ("existing_native_name_collision",
     'fn sa_fmt_f64() {} fn main() { let value:f64 = 1.25; println!("{}", value); }',
     b"conflicts with existing native interface name"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-finite-f64-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixture = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "finite_f64"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixture / (name + ".rsa")).read_bytes(), None, None)
             for name in ("finite-f64", "explicit-integers", "bool-and-char", "short-text")]
    cases.append(("finite-f32", (fixture / "finite-f32.rsa").read_bytes(), None,
                  b"floating-point literals are rejected in rust2asm v1"))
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
    print(f"finite f64 local policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
