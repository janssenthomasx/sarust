#!/usr/bin/env python3
"""Check bounded scalar assignments in Rust i32 statement-match arms."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("direct_total", "mutated_scrutinee", "comparison_and_widths", "existing_control")
REJECT = (
    ("immutable_untaken",
     "fn main() { let x:i32 = 0; match 1 { 1 => {}, _ => { x = 3; } } }",
     b"E0384", b"cannot assign to immutable local `x`"),
    ("immutable_shadow",
     "fn main() { let mut x:i32 = 0; match 1 { 1 => { let x:i32 = 2; x = 3; }, _ => { x = 5; } } }",
     b"E0384", b"cannot assign to immutable local `x`"),
    ("wrong_result_type",
     "fn main() { let mut x:i32 = 0; match 1 { 1 => {}, _ => { x = true; } } }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_comparison_result",
     "fn main() { let mut x:i32 = 0; match 1 { 1 => {}, _ => { x = 2 < 3; } } }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_addend_width",
     "fn main() { let mut x:i32 = 0; let v:i64 = 3; match 1 { 1 => { x += v; }, _ => {} } }",
     b"E0308", b"expected `i32`, found `i64`"),
    ("unknown_local_rhs",
     "fn main() { let mut x:i32 = 0; match 1 { 1 => { let local:i32 = 3; }, _ => { x = local; } } }",
     b"E0425", b"a proven scalar local"),
    ("negative_unsigned",
     "fn main() { let mut x:u32 = 0; match 1 { 1 => {}, _ => { x += -0; } } }",
     b"E0277", b"E0600"),
    ("invalid_suffix",
     "fn main() { let mut x:i32 = 0; match 1 { 1 => {}, _ => { x = 2_i_32; } } }",
     b"invalid suffix", b"invalid integer match assignment literal"),
)
SUBSET = (
    ("unproved_inferred_local",
     "fn main() { let mut x = 0; match 1 { 1 => { x += 3; }, _ => {} } }",
     b"a proven scalar local"),
    ("other_operator",
     "fn main() { let mut x:i32 = 0; match 1 { 1 => { x -= 3; }, _ => {} } }",
     b"match arm assignments support only `=` and `+=`"),
    ("computed_rhs",
     "fn val() -> i32 { 3 } fn main() { let mut x:i32 = 0; match 1 { 1 => { x += val(); }, _ => {} } }",
     b"integer match arm assignments need pure scalar operands"),
    ("projection_target",
     "struct Counter { value: i32 } fn main() { let mut c = Counter { value: 3 }; "
     "match 1 { 1 => { c.value = 5; }, _ => {} } }",
     b"integer match arm assignments need a bare local target"),
    ("target_literal_magnitude",
     "fn main() { let mut x:i64 = 0; match 1 { 1 => { x = -9223372036854775808; }, _ => {} } }",
     b"exceeds the target's signed literal magnitude"),
    ("assignment_tail",
     "fn main() { let mut x:i32 = 0; match 1 { 1 => { x += 3 }, _ => {} } }",
     b"expected ';'"),
    ("inside_value_arm",
     "fn main() { let mut x:i32 = 0; let y:i32 = match 1 { 1 => { x += 3; 4 }, _ => 5 }; }",
     b"expected ';' after expression statement"),
    ("inside_enum_arm",
     "enum E { A, B } fn main() { let mut x:i32 = 0; "
     "match E::A { E::A => { x += 3; }, E::B => {} } }",
     b"expected ';' after expression statement"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-i32-match-assign-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "i32_match_assign"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (root / (name + ".rsa")).read_bytes(), None, None) for name in NATIVE]
    cases.extend((name, source.encode(), rust, rsa) for name, source, rust, rsa in REJECT)
    cases.extend((name, source.encode(), None, rsa) for name, source, rsa in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source, tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"integer match assignment policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
