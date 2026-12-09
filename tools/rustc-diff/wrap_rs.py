#!/usr/bin/env python3
"""Wrap a .rsa probe for the rustc oracle: rename `fn main() -> i32` to
`fn __hark_main() -> i32` and append a shim main that exits with its code.
Same wrapping as the Hark repro (wrap_rs.py), so oracle verdicts are
directly comparable with RESULT-HARK-REPRO.md.
Usage: wrap_rs.py in.rsa out.rs
"""
import sys

src = open(sys.argv[1]).read()
old = "fn main() -> i32 {"
assert old in src, "no fn main() -> i32 in " + sys.argv[1]
src = src.replace(old, "fn __hark_main() -> i32 {", 1)
src += "\nfn main() { std::process::exit(__hark_main()); }\n"
open(sys.argv[2], "w").write(src)
