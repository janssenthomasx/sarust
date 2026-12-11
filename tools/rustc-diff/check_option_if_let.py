#!/usr/bin/env python3
"""Check the bounded statement if-let on a direct initialized Option<i32>."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = (
    ("plain", """
fn main() {
    let value: Option<i32> = Some(4);
    if let Some(n) = value { println!("{}", n); }
}
"""),
    ("selected_once", """
fn payload() -> i32 { println!("payload"); return 4; }
fn main() {
    let present: Option<i32> = Some(payload());
    if let Some(n) = present { println!("some {}", n); } else { println!("wrong"); }
    let absent: Option<i32> = None;
    if let Some(n) = absent { println!("wrong {}", n); } else { println!("none"); }
    println!("done");
}
"""),
    ("none_pattern", """
fn main() {
    let __wild:i32 = 17;
    let absent: Option<i32> = None;
    if let None = absent { println!("none"); } else { println!("wrong {}", __wild); }
    let present: Option<i32> = Some(5);
    if let None = present { println!("wrong"); } else { println!("outer {}", __wild); }
}
"""),
    ("shadow_scopes", """
fn main() {
    let n: i32 = 9;
    let present: Option<i32> = Some(4);
    if let Some(n) = present {
        let n:i32 = n + 1;
        println!("branch {}", n);
    } else { println!("wrong {}", n); }
    let absent: Option<i32> = None;
    if let Some(n) = absent { println!("wrong {}", n); } else { println!("else {}", n); }
    println!("outer {}", n);
}
"""),
    ("ignored_payload", """
fn main() {
    let value: Option<i32> = Some(6);
    if let Some(_) = value { println!("some"); }
    let absent: Option<i32> = None;
    if let Some(_) = absent { println!("wrong"); } else { println!("none"); }
}
"""),
    ("lexical_input", """
fn main() {
    let n:i32 = 35;
    if true {
        let value: Option<i32> = Some(n);
        if let Some(n,) = value { let next:i32 = n + 1; println!("{}", next); }
    }
    println!("{}", n);
}
"""),
    ("both_empty", """
fn main() { let value: Option<i32> = Some(4); if let Some(n) = value {} else {} println!("done"); }
"""),
    ("written_match", """
fn main() {
    let value: Option<i32> = Some(4);
    match value { Some(n) => { println!("{}", n); }, None => {}, }
}
"""),
    ("reused_scalar_option", """
fn main() {
    let value: Option<i32> = Some(4);
    if let Some(n) = value { println!("{}", n); }
    if let Some(n) = value { println!("{}", n); }
}
"""),
)

REJECT = (
    ("payload_type", 'fn main() { let value:Option<i32> = Some(false); if let Some(n) = value {} }',
     b"E0308", b"expected `i32`, found `bool`"),
    ("scrutinee_type", 'fn main() { let value:i32=4; if let Some(n) = value {} }',
     b"E0308", b"explicitly typed immutable local"),
    ("uninitialized", 'fn main() { let value:Option<i32>; if let Some(n) = value {} }',
     b"E0381", b"explicitly typed immutable local"),
    ("bad_untaken_arm", 'fn main() { let value:Option<i32> = None; if let Some(n) = value { let b:bool = n; } }',
     b"E0308", b"expected `bool`, found `i32`"),
    ("binding_in_else", 'fn main() { let value:Option<i32> = None; if let Some(n) = value {} '
     'else { println!("{}", n); } }',
     b"E0425", b"`n` is not a proven initialized scalar local"),
    ("binding_after_arm", 'fn main() { let value:Option<i32> = Some(4); if let Some(n) = value {} println!("{}", n); }',
     b"E0425", b"unresolved name 'n'"),
    ("unknown_payload", 'fn main() { let value:Option<i32> = Some(missing); if let Some(n) = value {} }',
     b"E0425", b"explicitly typed immutable local"),
    ("invalid_arm_value", 'fn main() { let value:Option<i32> = None; if let Some(n) = value { n } }',
     b"E0308", b"if let arms need statements"),
)

SUBSET = (
    ("owned_payload", 'fn main() { let value:Option<String> = Some(String::from("ok")); '
     'if let Some(n) = value { println!("{}", n); } }', b"explicitly typed immutable local"),
    ("reference_pattern", 'fn main() { let value:Option<i32> = Some(4); '
     'if let Some(ref n) = value { println!("{}", n); } }', b"ordinary immutable local or"),
    ("mutable_pattern", 'fn main() { let value:Option<i32> = Some(4); '
     'if let Some(mut n) = value { n += 1; println!("{}", n); } }', b"ordinary immutable local or"),
    ("inferred_option", 'fn main() { let value = Some(4); if let Some(n) = value {} }',
     b"explicitly typed immutable local"),
    ("mutable_option", 'fn main() { let mut value:Option<i32> = Some(4); if let Some(n) = value {} }',
     b"explicitly typed immutable local"),
    ("computed_option", 'fn main() { if let Some(n) = Some(4) {} }',
     b"bare enum local"),
    ("alias_option", 'type Maybe = Option<i32>; fn main() { let value:Maybe = Some(4); if let Some(n) = value {} }',
     b"explicitly typed immutable local"),
    ("borrowed_option", 'fn main() { let value:Option<i32> = Some(4); let view = &value; if let Some(n) = view {} }',
     b"explicitly typed immutable local"),
    ("parameter_option", 'fn inspect(value: Option<i32>) { if let Some(n) = value {} } fn main() { inspect(Some(4)); }',
     b"explicitly typed immutable local"),
    ("shadowed_option_type", 'mod model { pub struct Other { x:i32 } } use crate::model::Other as Option; '
     'fn main() { let value = Some(4); if let Some(n) = value {} }',
     b"either a qualified unit variant or the unshadowed prelude"),
    ("shadowed_some_constructor", 'struct Present(i32); use crate::Present as Some; '
     'fn main() { let value = Some(4); if let Some(n) = value { println!("{}", n); } }',
     b"either a qualified unit variant or the unshadowed prelude"),
    ("shadowed_primitive", 'mod model { pub struct Other { x:i32 } } use crate::model::Other as i32; '
     'fn main() { let value:Option<i32> = None; if let None = value {} }',
     b"either a qualified unit variant or the unshadowed prelude"),
    ("qualified_option", 'fn main() { let value:Option<i32> = Some(4); if let Option::Some(n) = value {} }',
     b"qualified unit variant without bindings"),
    ("generic_function", 'fn inspect<T>(t:T) { let value:Option<i32> = Some(4); if let Some(n) = value {} } '
     'fn main() { inspect(3); }', b"non-generic function"),
    ("arm_named_format", 'fn main() { let value:Option<i32> = Some(4); if let Some(n) = value { println!("{n}"); } }',
     b"plain implicit positional println! formats"),
    ("arm_assignment", 'fn main() { let value:Option<i32> = Some(4); let mut n:i32=0; '
     'if let Some(other) = value { n = other; } }', b"expected ';' after expression statement"),
    ("value_pattern", 'fn main() { let value:Option<i32> = Some(4); '
     'let x:i32 = if let Some(n) = value { n } else { 0 }; println!("{}", x); }',
     b"expected '{'"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-option-if-let-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, source, None, None) for name, source in NATIVE]
    cases.extend(REJECT)
    cases.extend((name, source, None, reason) for name, source, reason in SUBSET)
    passed = 0
    for name, source, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, source.encode(), tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"scalar Option if let policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
