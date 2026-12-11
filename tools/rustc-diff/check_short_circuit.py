#!/usr/bin/env python3
"""Check ordinary scalar short-circuit order and dead-RHS diagnostics."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


REJECT = (
    ("wrong_skipped_type", "let value = false && 5;", b"E0308", b"E0308"),
    ("reachable_division", "let value = true && (10 / 0 == 3);", b"by zero", b"divide by zero"),
    ("reachable_remainder", "let value = false || (10 % 0 == 3);",
     b"divisor of zero", b"divisor of zero"),
    ("restores_after_skipped", "let a = true || (10 % 0 == 3); let b = true && (10 / 0 == 3);",
     b"by zero", b"divide by zero"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-short-circuit-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "short_circuit"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, (root / (name + ".rsa")).read_bytes(), None, None)
             for name in ("skipped_arithmetic", "evaluation_order")]
    cases.extend((name, f"fn main() {{ {body} }}\n".encode(), rust, rsa)
                 for name, body, rust, rsa in REJECT)
    passed = 0
    for name, source, rust_reason, rsa_reason in cases:
        try:
            detail = check(out, name, source, tools, rust_reason, rsa_reason)
            print(f"PASS {name}: {detail}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"short-circuit policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
