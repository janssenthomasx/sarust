#!/usr/bin/env python3
"""Compare statement if-let on an immutable local of an all-unit enum."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("plain", "branches", "qualified", "qualified_builtin_names", "ordinary_match")
REJECT = (
    ("nonexistent_variant",
     "enum Mode { Ready, Waiting } fn main() { let mode = Mode::Ready; if let Mode::Missing = mode {} }",
     b"E0599", b"has no unit variant `Missing`"),
    ("different_nominal",
     "mod a { pub enum Mode { Ready, Waiting } } mod b { pub enum Mode { Ready, Waiting } } "
     "fn main() { let mode = a::Mode::Ready; if let b::Mode::Ready = mode {} }",
     b"E0308", b"expected enum `a::Mode`, found pattern of `b::Mode`"),
    ("not_enum",
     "enum Mode { Ready, Waiting } fn main() { let mode:i32 = 1; if let Mode::Ready = mode {} }",
     b"E0308", b"initialized immutable local with a proven unit enum"),
    ("private_enum",
     "mod m { enum Mode { Ready } } fn main() { let mode = m::Mode::Ready; if let m::Mode::Ready = mode {} }",
     b"E0603", b"private to module"),
    ("tuple_variant_as_unit",
     "enum Mode { Ready(), Waiting } fn main() { let mode = Mode::Waiting; if let Mode::Ready = mode {} }",
     b"E0532", b"enum with only declared unit variants"),
    ("bad_untaken_arm",
     "enum Mode { Ready, Waiting } fn main() { let mode = Mode::Ready; "
     "if let Mode::Ready = mode {} else { let n:bool = 4; } }",
     b"E0308", b"expected `bool`"),
)
SUBSET = (
    ("computed_scrutinee",
     "enum Mode { Ready, Waiting } fn current() -> Mode { return Mode::Ready; } "
     "fn main() { if let Mode::Ready = current() {} }",
     b"if let statement needs a bare enum local"),
    ("enum_with_payload",
     "enum Mode { Ready, Waiting(i32) } fn main() { let mode = Mode::Ready; if let Mode::Ready = mode {} }",
     b"enum with only declared unit variants"),
    ("payload_bindings",
     "enum Mode { Ready(i32), Waiting } fn main() { let mode = Mode::Ready(2); "
     "if let Mode::Ready(code) = mode { println!(\"{}\", code); } }",
     b"qualified unit variant without bindings"),
    ("bare_imported_pattern",
     "enum Mode { Ready, Waiting } use Mode::Ready; fn main() { let mode = Mode::Ready; if let Ready = mode {} }",
     b"qualified unit variant without bindings"),
    ("mutable_scrutinee",
     "enum Mode { Ready, Waiting } fn main() { let mut mode = Mode::Ready; if let Mode::Ready = mode {} }",
     b"initialized immutable local with a proven unit enum"),
    ("enum_reuse",
     "enum Mode { Ready, Waiting } fn inspect(mode:Mode) { "
     'if let Mode::Ready = mode { println!("ready"); } else { println!("other"); } '
     'if let Mode::Waiting = mode { println!("waiting"); } else { println!("still ready"); } '
     "} fn main() { inspect(Mode::Ready); }",
     b"E0382"),
    ("aliased_parameter_call",
     "mod m { pub enum Mode { Ready, Waiting } } use m::Mode as Alias; "
     "fn inspect(mode:Alias) { if let m::Mode::Ready = mode {} } "
     "fn main() { inspect(m::Mode::Ready); }",
     b"expected `Alias`, found `m::Mode`"),
    ("statement_grammar",
     "enum Mode { Ready, Waiting } fn main() { let mode = Mode::Ready; let mut n:i32 = 0; "
     "if let Mode::Ready = mode { n += 3; } println!(\"{}\", n); }",
     b"expected ';' after expression statement"),
    ("value_position",
     "enum Mode { Ready, Waiting } fn main() { let mode = Mode::Ready; "
     "let n:i32 = if let Mode::Ready = mode { 1 } else { 2 }; println!(\"{}\", n); }",
     b"expected '{'"),
    ("else_if_statement",
     "enum Mode { Ready, Waiting } fn main() { let mode = Mode::Ready; "
     "if let Mode::Ready = mode {} else if false {} }",
     b"if let statement needs a brace-delimited else block"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-unit-if-let-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "unit_if_let"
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
    print(f"unit if let policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
