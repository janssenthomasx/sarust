#!/usr/bin/env python3
"""Differential gate for missing direct names in module type aliases."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


REJECT = (
    ("bare_missing", "type Unused = Missing;", "crate::Unused", "Missing"),
    ("root_missing", "type Unused = crate::Missing;", "crate::Unused", "crate::Missing"),
    ("self_missing", "mod m { type Unused = self::Missing; }", "crate::m::Unused", "self::Missing"),
    ("does_not_use_parent_binding", "type Hidden = i32; mod m { type Unused = Hidden; }",
     "crate::m::Unused", "Hidden"),
    ("does_not_use_child_binding", "mod m { type Hidden = i32; type Unused = crate::Hidden; }",
     "crate::m::Unused", "crate::Hidden"),
    ("chain_leaf_missing", "type First = Second; type Second = Missing;", "crate::Second", "Missing"),
    ("not_a_qualified_primitive", "type Unused = crate::i32;", "crate::Unused", "crate::i32"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-alias-target-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "alias_target"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (root / (name + ".rsa")).read_bytes(), None, None)
             for name in ("known", "ignored_sdk_binding")]
    for name, source, alias, missing in REJECT:
        source = (source + '\nfn main() { println!("healthy"); }\n').encode()
        expected = f"type alias `{alias}`: cannot find type `{missing}`".encode()
        cases.append((name, source, b"E0425", expected))
    passed = 0
    for name, source, rust_reason, rsa_reason in cases:
        try:
            detail = check(out, name, source, tools, rust_reason, rsa_reason)
            print(f"PASS {name}: {detail}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"direct alias target policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
