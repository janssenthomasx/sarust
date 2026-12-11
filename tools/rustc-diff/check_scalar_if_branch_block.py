#!/usr/bin/env python3
"""Compare typed scalar if expressions with bounded local branch bindings."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


NATIVE = ("basic", "lexical_siblings", "once_and_lazy", "widths", "old_control")
REJECT = (
    ("sibling_cannot_read",
     "fn main() { let n:i32 = if true { let local:i32 = 4; local } else { local }; }",
     b"E0425", b"needs a literal, a proven scalar local"),
    ("next_guard_cannot_read",
     "fn main() { let n:i32 = if true { let local:i32 = 4; local } else if local > 0 { 5 } else { 6 }; }",
     b"E0425", b"needs a literal, a proven scalar local"),
    ("late_wrong_tail",
     "fn main() { let n:i32 = if true { 3 } else { let local:bool = true; local }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("bad_local_type",
     "fn main() { let n:i32 = if false { let local:i32 = true; local } else { 4 }; }",
     b"E0308", b"expected `i32`, found `bool`"),
    ("discarded_tail",
     "fn main() { let n:i32 = if true { let local:i32 = 3; local; } else { 4 }; }",
     b"E0308", b"one value without a semicolon"),
    ("invalid_shadowed_call",
     "fn val() -> i32 { 3 } fn main() { let n:i32 = if true { let val:i32 = 5; val() } else { 4 }; }",
     b"E0618", b"expected a function, found local binding `val`"),
    ("unsigned_negative_zero",
     "fn main() { let n:u32 = if true { 1 } else { let local:u32 = 3; -0 }; }",
     b"E0600", b"E0600"),
    ("invalid_binding_pattern",
     "fn main() { let n:i32 = if true { let None:i32 = 3; 4 } else { 5 }; }",
     b"E0308", b"ordinary binding name, not `None`"),
)
SUBSET = (
    ("inferred_inner",
     "fn main() { let n:i32 = if true { let local = 3; local } else { 4 }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("owned_inner",
     'fn main() { let n:i32 = if true { let local:String = String::from("hello"); 3 } else { 4 }; }',
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("mutable_inner",
     "fn main() { let n:i32 = if true { let mut local:i32 = 3; local } else { 4 }; }",
     b"scalar block needs immutable explicitly typed scalar bindings"),
    ("argument_call",
     "fn id(x:i32)->i32 { x } fn main() { "
     "let n:i32 = if true { let local:i32 = id(3); local } else { 4 }; }",
     b"scalar block needs scalar atoms, bare no-argument calls, or a simple addition or comparison"),
    ("inferred_result",
     "fn main() { let n = if true { let local:i32 = 3; local } else { 4 }; }",
     b"unsupported tail expression"),
    ("diverging_arm",
     "fn value()->i32 { let n:i32 = if true { return 3; } else { 4 }; return n; } fn main() {}",
     b"one value without a semicolon"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-if-branch-block-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "scalar_if_branch_block"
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
    print(f"scalar if branch block policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
