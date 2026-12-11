#!/usr/bin/env python3
"""Native comparison of explicit `0` fill and the numeric zero flag."""

import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import tool
from check_scalar_tail import check


CASES = (
    "explicit_zero_int", "explicit_zero_text", "numeric_zero_flag",
    "overrides_fill", "text_ignores_flag", "plain_roundtrip",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-format-padding-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    root = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "format_padding"
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    passed = 0
    for name in CASES:
        try:
            source = (root / (name + ".rsa")).read_bytes()
            detail = check(out, name, source, tools)
            print(f"PASS {name}: {detail}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"format-padding native comparisons: {passed}/{len(CASES)}; evidence: {out}")
    return 0 if passed == len(CASES) else 1


if __name__ == "__main__":
    raise SystemExit(main())
