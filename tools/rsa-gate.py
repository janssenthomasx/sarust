#!/usr/bin/env python3
"""rsa subset gate: refuse what the .rsa subset does not cover, loudly.

The subset (user-fixed, BRIEF.md) covers CLI small tools over args, env,
files, strings and Result + `?`, with only rsa_std's own equivalents of
std. Everything below is OUTSIDE it and must be refused with an explicit
error, never silently compiled around:

  * `macro_rules!` the program defines itself;
  * every attribute macro, including `#[derive(..)]` (a derive is a proc
    macro) -- inert attributes that only carry diagnostics or config
    (`allow`, `warn`, `cfg`, ...) stay allowed;
  * any dependency on a crate outside std/core/alloc/rsa_std, written
    either as `extern crate` or as the first segment of a `use` path.

Why a source gate at all: MIR is *post* macro expansion, so a macro the
program wrote leaves no trace sars could report -- by the time we have
mir.json the construct is already gone. The gate therefore runs BEFORE
rustc, where the text is still the user's own. The std macros the subset
does use (`println!`, `print!`, `vec!`, `format!`, `assert!`, ...) expand
at that same point; their expansion is what mir2sa lowers, and
tools/rsa-link.py maps every std/core callee it reaches (or refuses).

Known limits of a lexical gate, stated rather than hidden: a name
imported into scope (`use std::fmt::Write;`) and then invoked as
`write!(...)` is indistinguishable from a std macro here, so the gate
cannot see *which* macro a call site used; what it does catch is the
definition spellings above. Anything mir2sa cannot lower goes loud in
its own output (UNSUPPORTED=...) and anything without a rsa_std mapping
goes loud in tools/rsa-link.py.
"""
import re
import sys

# Crates the subset may use. Anything else is an external dependency.
ALLOWED_CRATES = ("std", "core", "alloc", "rsa_std", "self", "super", "crate")

# Inert attributes: diagnostics and configuration only, no expansion of
# program shape. Everything else (derive, any proc-macro attribute) is
# refused.
INERT_ATTRS = {
    "allow", "warn", "deny", "forbid", "deprecated", "must_use",
    "cfg", "cfg_attr", "ignore", "test", "should_panic", "cold",
    "track_caller", "inline", "no_mangle", "export_name", "link_section",
    "repr", "path", "macro_use", "macro_export", "used", "default",
}

# std macros the rsa subset's samples may call. Their expansion is lowered
# by mir2sa; the gate does not police which one a call site used (see the
# docstring), it only documents the intent.
STD_MACROS = {
    "println", "print", "eprintln", "eprint", "write", "writeln", "format",
    "format_args", "vec", "assert", "assert_eq", "assert_ne", "debug_assert",
    "panic", "todo", "unimplemented", "unreachable", "matches", "cfg",
    "env", "option_env", "concat", "stringify", "include", "include_str",
    "module_path", "file", "line", "column", "dbg",
}

# Any `macro_rules` word is a user macro definition for the subset, in any
# spelling (tokenized, split across lines). Cheap and total.
MACRO_RULES_RE = re.compile(r"\bmacro_rules\b")


def strip_noise(src):
    """Blank out comments and string/char literals, keeping offsets.

    Replaces every byte inside a comment or literal with a space (newlines
    kept) so a `// macro_rules!` in a comment, or the word in a string,
    cannot trip the gate. Raw strings (`r"..."`, `r#"..."#`) are handled.
    """
    out = list(src)
    i, n = 0, len(src)
    while i < n:
        c = src[i]
        if c == "/" and i + 1 < n and src[i + 1] == "/":
            while i < n and src[i] != "\n":
                out[i] = " "
                i += 1
        elif c == "/" and i + 1 < n and src[i + 1] == "*":
            depth, i = 1, i + 2
            out[i - 2] = " "
            out[i - 1] = " "
            while i < n and depth:
                if src.startswith("/*", i):
                    depth += 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                elif src.startswith("*/", i):
                    depth -= 1
                    out[i] = " "
                    out[i + 1] = " "
                    i += 2
                else:
                    if src[i] != "\n":
                        out[i] = " "
                    i += 1
        elif c == "r" and i + 1 < n and src[i + 1] in "\"#":
            # raw string: r"..." or r#"..."# (hashes optional)
            j = i + 1
            hashes = 0
            while j < n and src[j] == "#":
                hashes += 1
                j += 1
            if j < n and src[j] == '"':
                close = '"' + "#" * hashes
                k = src.find(close, j + 1)
                k = n if k < 0 else k + len(close)
                for t in range(i, k):
                    if src[t] != "\n":
                        out[t] = " "
                i = k
            else:
                i += 1
        elif c in "\"'":
            q = c
            j = i + 1
            while j < n:
                if src[j] == "\\":
                    j += 2
                    continue
                if src[j] == q:
                    j += 1
                    break
                if src[j] == "\n":
                    break
                j += 1
            for t in range(i, min(j, n)):
                if src[t] != "\n":
                    out[t] = " "
            i = j
        else:
            i += 1
    return "".join(out)


def main():
    if len(sys.argv) != 2:
        sys.stderr.write("usage: rsa-gate.py <file.rsa>\n")
        return 2
    path = sys.argv[1]
    try:
        src = open(path).read()
    except OSError as e:
        sys.stderr.write("rsa-gate: cannot read %s: %s\n" % (path, e))
        return 2
    code = strip_noise(src)
    bad = []

    # 1. the program defining its own macro_rules
    if MACRO_RULES_RE.search(code) or re.search(r"\bmacro_rules\s*!", src):
        bad.append("macro_rules!: user-defined macros are outside the rsa subset")

    # 2. attributes: derive and proc-macro attributes out, inert in
    # (`#[..]` outer and `#![..]` inner forms; the name follows the bracket)
    for m in re.finditer(r"#!?\[\s*([A-Za-z_]\w*)", code):
        nm = m.group(1)
        if nm in INERT_ATTRS:
            continue
        if nm in ("derive",):
            bad.append("#[derive(..)]: derive macros are outside the rsa subset")
        elif nm in ("proc_macro", "proc_macro_derive", "proc_macro_attribute"):
            bad.append("#[%s(..)]: procedural macros are outside the rsa subset" % nm)
        elif nm:
            bad.append("#[%s(..)]: attribute macro outside the rsa subset" % nm)
        else:
            bad.append("#[...]: attribute form outside the rsa subset")

    # 3. external crates: `extern crate X` or a `use X::...` head
    for m in re.finditer(r"\bextern\s+crate\s+([A-Za-z_]\w*)", code):
        if m.group(1) not in ALLOWED_CRATES:
            bad.append("extern crate %s: external crates are outside the rsa subset (rsa_std equivalents only)" % m.group(1))
    for m in re.finditer(r"^\s*(?:pub\s+)?use\s+([A-Za-z_]\w*)", code, re.M):
        if m.group(1) not in ALLOWED_CRATES:
            bad.append("use %s::...: external crates are outside the rsa subset (rsa_std equivalents only)" % m.group(1))

    if bad:
        sys.stderr.write("rsa-gate: refusing %s (rsa subset)\n" % path)
        for b in sorted(set(bad)):
            sys.stderr.write("  - %s\n" % b)
        return 1
    sys.stderr.write("rsa-gate: %s within the rsa subset\n" % path)
    return 0


if __name__ == "__main__":
    sys.exit(main())