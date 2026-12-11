#!/usr/bin/env python3
"""Differential gate for the bounded, frontend-only builtin Default derive."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


REJECT = (
    ("unexpected_argument", "#[derive(Default)] struct S { n: i32 }\n"
     "fn main() { let s = S::default(7); }", b"E0061", b"takes 0 arguments"),
    ("duplicate_derive", "#[derive(Default)] #[derive(Default)] struct S { n: i32 }\nfn main() {}",
     b"E0119", b"conflicting `Default` derives"),
    ("no_derive", "struct S { n: i32 }\nfn main() { let s = S::default(); }",
     b"E0599", b"unresolved name"),
    ("derive_on_fn", "#[derive(Default)] fn main() {}", b"E0774", b"derive generates code"),
    ("duplicate_field", "#[derive(Default)] struct S { n: i32, n: i32 }\nfn main() {}",
     b"E0124", b"is declared twice"),
    ("ambiguous_trait", "trait Default { fn default() -> Self; }\n"
     "#[derive(Default)] struct S { n: i32 } "
     "impl Default for S { fn default() -> Self { S { n: 73 } } }\n"
     "fn main() { let s = S::default(); }", b"E0034", b"trait definitions are rejected"),
)

SUBSET_LIMIT = (
    ("other_builtin", "#[derive(Clone, Copy)] struct S { n: i32 }\nfn main() {}",
     b"derive generates code"),
    ("mixed_derives", "#[derive(Default, Debug)] struct S { n: i32 }\nfn main() {}",
     b"derive generates code"),
    ("tuple_derive", "#[derive(Default)] struct S(i32);\nfn main() {}",
     b"needs a nonempty named struct"),
    ("owned_field", "#[derive(Default)] struct S { n: String }\nfn main() {}",
     b"needs directly spelled"),
    ("aliased_field", "type Value = i32; #[derive(Default)] struct S { n: Value }\nfn main() {}",
     b"needs directly spelled"),
    ("nominal_field_lookalike", "#[derive(Default)] struct i32 { ok: bool } "
     "#[derive(Default)] struct S { n: i32 }\nfn main() {}", b"not an unshadowed primitive"),
    ("prelude_lookalike", "mod m { pub(crate) struct X { x: i32 } } use crate::m::X as Default; "
     "#[derive(Default)] struct S { n: i32 }\nfn main() { let s = S::default(); }",
     b"prelude `Default` binding is not proven"),
    ("inherent_precedence", "#[derive(Default)] struct S { n: i32 } "
     "impl S { fn default() -> Self { S { n: 41 } } }\n"
     "fn main() { let s = S::default(); println!(\"{}\", s.n); }", b"impl 'S' lowering"),
    ("trait_qualified", "#[derive(Default)] struct S { n: i32 }\n"
     "fn main() { let s: S = Default::default(); }", b"unresolved name"),
    ("generic_call", "#[derive(Default)] struct S { n: i32 } "
     "fn make<T>(ignored: T) -> i32 { let s = S::default(); return s.n; }\n"
     "fn main() { println!(\"{}\", make::<i32>(7)); }", b"in a generic function"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-derive-default-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "derive_default"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (root / (name + ".rsa")).read_bytes(), None, None)
             for name in ("native", "module_control")]
    cases.extend((name, (source + "\n").encode(), rust, rsa)
                 for name, source, rust, rsa in REJECT)
    cases.extend((name, (source + "\n").encode(), None, rsa)
                 for name, source, rsa in SUBSET_LIMIT)
    passed = 0
    for name, source, rust_reason, rsa_reason in cases:
        try:
            detail = check(out, name, source, tools, rust_reason, rsa_reason)
            print(f"PASS {name}: {detail}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"derive Default policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
