#!/usr/bin/env python3
"""Compare static Rust module discovery and preserve the legacy RSA layout."""

import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from check_format_eval import require, run, tool


ENTRY = 'mod helper;\nfn main() { helper::show() }\n'
MODULE = 'pub fn show() { println!("flat module"); }\n'
OTHER = 'pub fn show() { println!("alternate module"); }\n'
NATIVE = (
    (
        "flat_rs",
        "main.rs",
        {"main.rs": ENTRY, "helper.rs": MODULE},
    ),
    (
        "rs_does_not_read_rsa",
        "main.rs",
        {"main.rs": ENTRY, "helper.rs": MODULE,
         "helper.rsa": OTHER, "helper/mod.rsa": OTHER},
    ),
    (
        "standard_nested",
        "custom_entry.rs",
        {
            "custom_entry.rs": (
                "mod lib;\nmod directory;\nmod inline { pub mod leaf; }\n"
                'fn main() { println!("{} {} {}", lib::number(), directory::number(),'
                " inline::leaf::number()); }\n"
            ),
            "lib.rs": "mod leaf;\npub fn number() -> i32 { return leaf::number(); }\n",
            "lib/leaf.rs": "pub fn number() -> i32 { 2 }\n",
            "directory/mod.rs": "mod leaf;\npub fn number() -> i32 { return leaf::number(); }\n",
            "directory/leaf/mod.rs": "pub fn number() -> i32 { 3 }\n",
            "inline/leaf.rs": "pub fn number() -> i32 { 4 }\n",
        },
    ),
    (
        "legacy_flat_first",
        "main.rsa",
        {
            "main.rs": ENTRY, "main.rsa": ENTRY, "helper.rs": MODULE, "helper.rsa": MODULE,
            "helper/mod.rsa": OTHER,
        },
    ),
    (
        "legacy_nested",
        "main.rsa",
        {"main.rs": ENTRY, "main.rsa": ENTRY, "helper/mod.rs": MODULE, "helper/mod.rsa": MODULE},
    ),
    (
        "legacy_inline_base_preserved",
        "main.rsa",
        {
            "main.rs": "mod inline { pub mod helper; }\nfn main() { inline::helper::show() }\n",
            "main.rsa": "mod inline { pub mod helper; }\nfn main() { inline::helper::show() }\n",
            "inline/helper.rs": MODULE, "helper.rsa": MODULE, "inline/helper.rsa": OTHER,
        },
    ),
)
REJECT = (
    (
        "both_rs_formats",
        {"main.rs": ENTRY, "helper.rs": MODULE, "helper/mod.rs": OTHER},
        b"E0761",
        (b"found at both", b"helper.rs", b"helper/mod.rs"),
    ),
    (
        "missing_rs_not_rsa_fallback",
        {"main.rs": ENTRY, "helper.rsa": MODULE},
        b"E0583",
        (b"module 'helper' not found", b"helper.rs", b"helper/mod.rs"),
    ),
    (
        "missing_nested_rs",
        {"main.rs": ENTRY, "helper.rs": "pub mod leaf;\n" + MODULE},
        b"E0583",
        (b"module 'helper::leaf' not found", b"helper/leaf.rs", b"helper/leaf/mod.rs"),
    ),
)
SUBSET = (
    (
        "source_path_attribute_still_unsupported",
        "main.rs",
        {"main.rs": '#[path = "other.rs"] mod helper;\nfn main() { helper::show(); }\n',
         "other.rs": MODULE},
        (b"changes which file a module loads from",),
    ),
    (
        "legacy_does_not_read_rs",
        "main.rsa",
        {"main.rs": ENTRY, "main.rsa": ENTRY, "helper.rs": MODULE},
        (b"module 'helper' not found", b"helper.rsa", b"helper/mod.rsa"),
    ),
)
MANIFEST = '[package]\nname = "rs_module_probe"\nversion = "0.1.0"\nedition = "2021"\n'


def check(out, name, entry, files, tools, reference_error=None, rsa_errors=()):
    rustc, rsa, sla, sa = tools
    d = out / name
    d.mkdir()
    # Keep dependency discovery local to this deliberately known project.
    (d / "Cargo.toml").write_text(MANIFEST)
    for rel, text in files.items():
        file = d / rel
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    oracle_entry = entry if entry.endswith(".rs") else "main.rs"
    oracle = run("rustc", [rustc, "--edition", "2021", "-O", oracle_entry, "-o", "oracle"], d)
    front = run("rsa", [rsa, "--emit-sla", entry, "case.sla"], d)
    if rsa_errors:
        if reference_error is None:
            require(oracle, oracle.returncode == 0, "oracle did not accept a declared subset limit")
        else:
            require(oracle, oracle.returncode == 1 and reference_error in oracle.stderr,
                    "oracle did not deny in the declared category")
        # Raw evidence is retained; only path separators in diagnostic
        # expectations are made host-independent.
        diagnostic = front.stderr.replace(b"\\", b"/")
        require(front, front.returncode == 1 and all(text in diagnostic for text in rsa_errors)
                and not (d / "case.sla").exists(),
                "RSA did not refuse in the declared category before making SLA")
        if reference_error is None:
            return "explicit subset limit (Rust accepted, no native-equivalence claim)"
        return f"rejected before SLA (Rust {reference_error.decode()})"

    require(oracle, oracle.returncode == 0, "oracle compilation failed")
    require(front, front.returncode == 0 and (d / "case.sla").is_file(), "RSA lowering failed")
    for label, command in (
        ("sla-check", [sla, "check", "case.sla"]),
        ("sla-build", [sla, "build", "case.sla", "--out", "case.sa"]),
        ("sa-check", [sa, "check", "case.sa"]),
        ("sa-build", [sa, "build-exe", "case.sa", "--no-incremental", "-o", "translated"]),
    ):
        result = run(label, command, d)
        require(result, result.returncode == 0, label + " failed")
    expected = run("oracle", [str(d / "oracle")], d)
    actual = run("translated", [str(d / "translated")], d)
    require(expected, expected.returncode == 0 and expected.stdout, "oracle output is missing")
    require(actual, (actual.returncode, actual.stdout, actual.stderr)
            == (expected.returncode, expected.stdout, expected.stderr), "native result differs")
    return f"exact native {len(actual.stdout)} bytes, sha256={hashlib.sha256(actual.stdout).hexdigest()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="new raw-evidence directory")
    args = parser.parse_args()
    out = args.out.resolve() if args.out else Path(tempfile.mkdtemp(prefix="rsa-module-files-"))
    if args.out:
        out.mkdir(parents=True, exist_ok=False)
    tools = (tool("RUSTC", "rustc"), tool("R2A", "rust2asm"),
             tool("SLA_BIN", "sla"), tool("SA_EXE", "sa"))
    cases = [(name, entry, files, None, ()) for name, entry, files in NATIVE]
    cases.extend((name, "main.rs", files, rust, rsa) for name, files, rust, rsa in REJECT)
    cases.extend((name, entry, files, None, rsa) for name, entry, files, rsa in SUBSET)
    passed = 0
    for name, entry, files, rust, rsa in cases:
        try:
            print(f"PASS {name}: {check(out, name, entry, files, tools, rust, rsa)}")
            passed += 1
        except (RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            print(f"FAIL {name}: {error}")
    print(f"static module file policies: {passed}/{len(cases)}; evidence: {out}")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
