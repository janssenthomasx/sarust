#!/usr/bin/env python3
"""Compare bounded lexical blocks in direct typed scalar let initializers."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("basic", "shadow_and_collision", "once_and_lazy", "widths", "old_control")
REJECT = (
    ("inner_type", "fn main() { let n:i32 = { let v:i32 = true; v }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("wrong_tail_type", "fn main() { let n:i32 = { let v:bool = true; v }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("discarded_tail", "fn main() { let n:i32 = { let v:i32 = 3; v; }; }",
     b"E0308", b"scalar block initializer needs a tail value without a semicolon"),
    ("never_declared", "fn main() { let n:i32 = { let v:i32 = missing; v }; }",
     b"E0425", b"a proven initialized scalar local"),
    ("block_name_does_not_escape",
     "fn main() { let n:i32 = { let inside:i32 = 4; inside }; println!(\"{}\", inside); }",
     b"E0425", b"unresolved name 'inside'"),
    ("shadowed_callee",
     "fn get() -> i32 { 4 } fn main() { let n:i32 = { let get:i32 = 3; get() }; }",
     b"E0618", b"expected a function, found local binding"),
    ("unsigned_negation", "fn main() { let n:u32 = { let v:u32 = 0; -0 }; }",
     b"E0600", b"E0600"),
    ("bad_suffix", "fn main() { let n:i32 = { let v:i32 = 2_i_32; v }; }",
     b"invalid suffix", b"invalid scalar block integer literal"),
    ("reserved_binding",
     "fn main() { let n:i32 = { let if:i32 = 4; 7 }; }",
     b"expected identifier", b"ordinary binding name, not `if`"),
    ("prelude_variant_pattern",
     "fn main() { let n:i32 = { let None:i32 = 4; 7 }; }",
     b"E0308", b"ordinary binding name, not `None`"),
    ("tuple_constructor_shadow",
     "struct word(i32); fn main() { let n:i32 = { let word:i32 = 4; 7 }; }",
     b"E0530", b"scalar block binding `word` conflicts with a source item"),
    ("literal_sum_overflow",
     "fn main() { let n:i32 = { 2147483647i32 + 1i32 }; }",
     b"arithmetic operation will overflow", b"scalar block literal addition would overflow"),
    ("shadowed_primitive", "struct i32 { n:bool } fn main() { let n:i32 = { 3 }; }",
     b"E0308", b"is not an unshadowed source primitive"),
)
SUBSET = (
    ("inferred_result", "fn main() { let n = { let v:i32 = 3; v }; }",
     b"unsupported tail expression"),
    ("aliased_result", "type N = i32; fn main() { let n:N = { let v:i32 = 3; v }; }",
     b"unsupported tail expression"),
    ("untyped_local", "fn main() { let n:i32 = { let v = 3; v }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("non_scalar_local",
     'fn main() { let n:i32 = { let word:String = String::from("hi"); 3 }; }',
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("ordinary_statement_inside",
     'fn main() { let n:i32 = { println!("first"); 3 }; }',
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("argument_call",
     "fn id(x:i32) -> i32 { x } fn main() { let n:i32 = { let v:i32 = id(3); v }; }",
     b"scalar block needs scalar atoms, bare no-argument calls, or a simple addition or comparison"),
    ("other_operator", "fn main() { let n:i32 = { let v:i32 = 3; v * 2 }; }",
     b"scalar block needs scalar atoms, bare no-argument calls, or a simple addition or comparison"),
    ("target_literal_magnitude", "fn main() { let n:i64 = { -9223372036854775808 }; }",
     b"scalar block literal exceeds the target's signed literal magnitude"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-scalar-block-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "scalar_block_init"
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
    print(f"scalar block initializer policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
