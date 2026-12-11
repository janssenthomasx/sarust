#!/usr/bin/env python3
"""Full-chain regression for Rust formatting argument evaluation (Python 3.8+).

The Rust oracle is always compiled and executed afresh. By default, outputs
go to a fresh system temp directory. Set R2A, SLA_BIN, SA_EXE, RUSTC to tool
paths if they are not on PATH; configure the SA/SLA standard libraries for
those installations as usual.
"""

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile


def run(stage, argv, cwd):
    env = dict(os.environ, LC_ALL="C", LANG="C")
    result = subprocess.run(argv, cwd=cwd, capture_output=True, timeout=60, env=env)
    (cwd / (stage + ".stdout")).write_bytes(result.stdout)
    (cwd / (stage + ".stderr")).write_bytes(result.stderr)
    (cwd / (stage + ".rc")).write_text(str(result.returncode) + "\n")
    return result


def require(result, condition, message):
    if not condition:
        raise RuntimeError(
            f"{message} (rc={result.returncode}): "
            + result.stderr.decode(errors="replace").strip()
        )


def tool(variable, default):
    path = shutil.which(os.environ.get(variable, default))
    if not path:
        raise RuntimeError(f"{variable} is missing ({default})")
    return str(Path(path).resolve())


def check_case(filename, want_rejection, tools, fixtures, out):
    rustc, rsa, sla, sa = tools
    case = out / Path(filename).stem
    case.mkdir()
    source = (fixtures / filename).read_bytes()
    (case / "case.rs").write_bytes(source)
    (case / "case.rsa").write_bytes(source)
    oracle_compile = run(
        "rustc", [rustc, "--edition", "2021", "-O", "case.rs", "-o", "oracle"], case
    )
    front = run("rsa", [rsa, "--emit-sla", "case.rsa", "case.sla"], case)
    if want_rejection:
        reason = b"argument never used"
        require(
            oracle_compile,
            oracle_compile.returncode == 1 and reason in oracle_compile.stderr,
            "oracle did not reject an unused argument as specified",
        )
        require(
            front,
            front.returncode == 1 and reason in front.stderr and not (case / "case.sla").exists(),
            "rust2asm did not reject an unused argument before emitting SLA",
        )
        return "unused argument rejected by both frontends"

    require(oracle_compile, oracle_compile.returncode == 0, "oracle compilation failed")
    require(front, front.returncode == 0, "rust2asm lowering failed")
    truth = run("oracle", [str(case / "oracle")], case)
    require(truth, truth.returncode == 0 and truth.stdout, "oracle did not run the fixture")
    for stage, argv in [
        ("sla-check", [sla, "check", "case.sla"]),
        ("sla-build", [sla, "build", "case.sla", "--out", "case.sa"]),
        ("sa-check", [sa, "check", "case.sa"]),
        ("sa-build", [sa, "build-exe", "case.sa", "--no-incremental", "-o", "translated"]),
    ]:
        result = run(stage, argv, case)
        require(result, result.returncode == 0, stage + " failed")
    actual = run("translated", [str(case / "translated")], case)
    require(
        actual,
        (actual.returncode, actual.stdout, actual.stderr)
        == (truth.returncode, truth.stdout, truth.stderr),
        "native exit or output differs from rustc (compare oracle.* and translated.*)",
    )
    return (
        f"native rc/stdout/stderr equal; stdout={len(truth.stdout)} bytes "
        f"sha256={hashlib.sha256(truth.stdout).hexdigest()}"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new directory for raw stage evidence")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-format-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    fixtures = Path(__file__).resolve().parents[2] / "rust2asm" / "tests" / "format_eval"
    cases = [
        ("positive.rsa", False),
        ("unicode_width.rsa", False),
        ("unused.rsa", True),
        ("unused_format.rsa", True),
        ("unused_print.rsa", True),
    ]
    tools = (
        tool("RUSTC", "rustc"),
        tool("R2A", "rust2asm"),
        tool("SLA_BIN", "sla"),
        tool("SA_EXE", "sa"),
    )
    bad = []
    for filename, reject in cases:
        try:
            print(f"PASS {filename} {check_case(filename, reject, tools, fixtures, out)}")
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {filename} {error}")
            bad.append(filename)
    print(f"accepted results: {len(cases) - len(bad)}/{len(cases)}; evidence: {out}")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
