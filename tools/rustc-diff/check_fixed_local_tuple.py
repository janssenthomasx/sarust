#!/usr/bin/env python3
"""Check the closed (i32, i32) local tuple projections, not a tuple ABI."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("unselected_second_still_runs", """
fn first() -> i32 { println!("first"); return 2; }
fn second() -> i32 { println!("second"); return 4; }
fn main() {
    let pair:(i32,i32) = (first(), second());
    println!("{} {}", pair.0, pair.0);
}
"""),
    ("trailing_comma_and_typed_getters", """
fn main() {
    let base:i32 = 2;
    let pair:(i32,i32,) = (base, base + 2,);
    let second:i32 = pair.1;
    let first:i32 = (pair . /* ordinary projection token */ 0);
    println!("{} {} {}", second, first, pair.1);
}
"""),
    ("both_elements_sampled_at_the_declaration", """
fn main() {
    let mut state:i32 = 3;
    let pair:(i32,i32) = (state, state + 1);
    state += 10;
    println!("{} {} {}", state, pair.0, pair.1);
}
"""),
    ("slot_hygiene", """
fn main() {
    let __rsa_fixed_tuple_slot_0_1:i32 = 17;
    let pair:(i32,i32) = (2, __rsa_fixed_tuple_slot_0_1);
    println!("{} {} {}", pair.0, pair.1, __rsa_fixed_tuple_slot_0_1);
}
"""),
    ("separate_helper_scope", """
fn report(base:i32) {
    let pair:(i32,i32) = (base, base + 2);
    println!("{} {}", pair.0, pair.1);
}
fn main() {
    let pair:(i32,i32) = (1, 3);
    report(2);
    report(10);
    println!("{} {}", pair.0, pair.1);
}
"""),
    ("genuine_named_struct_field_control", """
struct Named { __tuple_1:i32 }
fn main() {
    let record:Named = Named { __tuple_1: 7 };
    println!("{}", record.__tuple_1);
}
"""),
)

REJECT = (
    ("named_field_is_not_an_ordinal",
     'fn main() { let pair:(i32,i32) = (2,4); println!("{} {}", pair.0, pair.__tuple_1); }',
     b"E0609", b"requires the exact numeric field tokens .0 or .1"),
    ("padding_does_not_spell_the_second_field",
     'fn main() { let pair:(i32,i32) = (2,4); println!("{} {}", pair.1, pair.01); }',
     b"E0609", b"requires the exact numeric field tokens .0 or .1"),
    ("padding_does_not_spell_the_first_field",
     'fn main() { let pair:(i32,i32) = (2,4); let initial:i32 = pair.00; println!("{}", initial); }',
     b"E0609", b"requires the exact numeric field tokens .0 or .1"),
    ("absent_numeric_field",
     'fn main() { let pair:(i32,i32) = (2,4); println!("{}", pair.2); }',
     b"E0609", b"needs direct reads at field .0 or .1"),
    ("named_field_without_looking_like_the_synthetic_one",
     'fn main() { let pair:(i32,i32) = (2,4); println!("{}", pair.right); }',
     b"E0609", b"needs direct reads at field .0 or .1"),
    ("unselected_element_has_wrong_source_type",
     'fn main() { let pair:(i32,i32) = (2,false); println!("{}", pair.0); }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("element_name_not_in_scope",
     'fn main() { let pair:(i32,i32) = (missing,4); println!("{}", pair.1); }',
     b"E0425", b"`missing` is not a proven initialized scalar local"),
    ("mismatched_tuple_arity",
     'fn main() { let pair:(i32,i32) = (2,4,6); println!("{}", pair.1); }',
     b"E0308", b"rustc E0308"),
    ("incorrect_getter_type",
     'fn main() { let pair:(i32,i32) = (2,4); let second:bool = pair.1; println!("{}", second); }',
     b"E0308", b"needs direct reads at field .0 or .1"),
    ("immutable_field_assignment",
     'fn main() { let pair:(i32,i32) = (2,4); pair.1 = 9; println!("{}", pair.1); }',
     b"E0594", b"needs direct reads at field .0 or .1"),
    ("immutable_base_assignment",
     'fn main() { let pair:(i32,i32) = (2,4); pair = (5,6); println!("{}", pair.1); }',
     b"E0384", b"fixed local tuple or protected storage `pair` may not be assigned"),
    ("generated_local_does_not_resolve_in_rust",
     'fn main() { let pair:(i32,i32) = (2,4); println!("{} {}", pair.0, __rsa_fixed_tuple_slot_0_1); }',
     b"E0425", b"unresolved name '__rsa_fixed_tuple_slot_0_1'"),
)

SUBSET = (
    ("tuple_inference_is_unchanged",
     'fn main() { let pair = (2,4); println!("{}", pair.1); }',
     b"tuple lowering lands in M2"),
    ("direct_temporary_tuple_is_unchanged",
     'fn main() { println!("{}", (2,4).1); }',
     b"tuple lowering lands in M2"),
    ("whole_tuple_value",
     'fn main() { let pair:(i32,i32) = (2,4); println!("{:?}", pair); }',
     b"needs direct reads at field .0 or .1"),
    ("named_capture_of_whole_tuple",
     'fn main() { let pair:(i32,i32) = (2,4); println!("{pair:?} {}", pair.0); }',
     b"`{:?}` on type '(i32,i32)' is not in the v1 slice"),
    ("nested_read",
     'fn main() { let pair:(i32,i32) = (2,4); if true { println!("{}", pair.1); } }',
     b"needs direct reads at field .0 or .1"),
    ("call_argument",
     'fn show(value:i32) { println!("{}", value); } fn main() { let pair:(i32,i32) = (2,4); show(pair.1); }',
     b"needs direct reads at field .0 or .1"),
    ("borrow_is_not_a_scalar_read",
     'fn main() { let pair:(i32,i32) = (2,4); let selected = &pair.1; println!("{}", selected); }',
     b"needs direct reads at field .0 or .1"),
    ("mutable_tuple_is_unchanged",
     'fn main() { let mut pair:(i32,i32) = (2,4); pair.1 = 6; println!("{}", pair.1); }',
     b"has no SLA mapping"),
    ("alias_tuple_is_unchanged",
     'type Pair = (i32,i32); fn main() { let pair:Pair = (2,4); println!("{}", pair.1); }',
     b"has no SLA mapping"),
    ("mixed_component_types_are_unchanged",
     'fn main() { let pair:(i32,i64) = (2,4); println!("{}", pair.1); }',
     b"has no SLA mapping"),
    ("qualified_macro_is_not_the_checked_form",
     'fn main() { let pair:(i32,i32) = (2,4); std::println!("{}", pair.1); }',
     b"needs unqualified println!"),
    ("ordinary_result_shadow_requires_separate_hygiene",
     'fn main() { let selected:i32 = 8; let pair:(i32,i32) = (2,4); let selected:i32 = pair.1; println!("{}", selected); }',
     b"read result `selected` needs a fresh local"),
    ("later_result_shadow_requires_separate_hygiene",
     'fn main() { let pair:(i32,i32) = (2,4); let selected:i32 = pair.1; println!("{}", selected); let selected:i32 = 9; println!("{}", selected); }',
     b"read result `selected` needs a fresh local"),
    ("ambiguous_named_spelling_in_the_same_function",
     'struct Named { __tuple_1:i32 } fn main() { let record:Named = Named { __tuple_1: 7 }; let pair:(i32,i32) = (2,4); println!("{} {}", pair.1, record.__tuple_1); }',
     b"requires the exact numeric field tokens .0 or .1"),
    ("multiple_aggregates_in_one_function",
     'fn main() { let pair:(i32,i32) = (2,4); let values:[i32;2] = [6,8]; println!("{} {}", pair.1, values[0]); }',
     b"only one checked fixed local aggregate"),
    ("repeated_format_placeholder_requires_existing_formatter_type",
     'fn main() { let pair:(i32,i32) = (2,4); println!("{0} {0}", pair.1); }',
     b"repeated format argument 0 needs a proven scalar or string type"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-fixed-tuple-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixtures = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "fixed_local_tuple"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (fixtures / (name + ".rsa")).read_bytes(), None, None)
             for name in ("tuple_typed", "tuple_effects", "tuple_destructure_control")]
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
    print(f"fixed local tuple policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
