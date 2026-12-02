#!/usr/bin/env python3
"""rsa link: mir2sa .sa body -> runnable .sa with the rsa_std adapter.

What the rsa pipeline is (see README / REPORT.md):
    .rsa --sars--> mir.json --mir2sa lower--> body.sa --rsa-link--> final.sa
`lower` closes the module with `@extern` decls for every std/core callee
it saw (the sla convention), because at MIR level those bodies live in
another crate. For the rsa subset that is exactly where the rsa_std
adapter steps in: every mapped symbol is implemented in SA in
tools/rsa-std/*.sa (no Zig externs beyond the two vetted sa_std
primitives), so the same linked output runs under `sa run` (interpreter)
and `sa build` (native).

Link step, mechanically:
  1. parse the `@extern` decls of the body;
  2. every decl whose name matches a MAP entry is *renamed* at its call
     sites to the rsa_std symbol and its decl is dropped (the adapter
     defines it, same plain-parameter shape mir2sa used, so call sites
     stay capability-neutral -- no `&`/`^` surgery);
  3. the mapped adapter file(s) are appended after the body. Order is
     body-first: the adapter's label names then cannot collide with the
     body's (SA labels are function-scoped, but `sa build` still rejects
     a duplicate definition, and appending keeps @main last);
  4. any decl that no map entry covers is a LOUD link error -- an rsa
     program that reaches a std/core entry the subset does not cover is
     refused, never silently stubbed (BRIEF: no silent workaround).

Argument records: rustc encodes the `Arguments::new::<N, A>` template as
a byte stream (0xC0 placeholder, 1..127 literal-run length, 0 terminator)
and mir2sa inlines it as a raw `[u8; N]` const buffer. The adapter copies
that buffer, so the literal's own release right after the call is fine.
Every `new::<N, A>` instantiation therefore maps to ONE rsa_std symbol.
"""
import re
import sys

# Mir2sa callee name -> rsa_std symbol. Keys are regexes matched against
# the whole sanitized name (mir2sa's sa_ident: non-word chars -> `_`).
# `Arguments::new::<N, A>` and `Argument::new_display::<T>` carry rustc's
# mangled generics; the regexes pin the argument count / T from the name,
# which is the only place the subtype is still visible after MIR.
# Mir2sa callee name -> rsa_std symbol. Keys are regexes matched against
# the whole sanitized name (mir2sa's sa_ident: non-word chars -> `_`).
# `Arguments::new::<N, A>` and `Argument::new_display::<T>` carry rustc's
# mangled generics; the regexes pin the argument count / T from the name,
# which is the only place the subtype is still visible after MIR.
#
# PARAMS is the call-site capability prefix each rsa_std entry declares,
# positionally. `&` marks a borrow view: the caller keeps ownership of
# the buffer, and the interpreter's release then frees nothing (a plain
# prefix would free the caller's cell / record inside the callee -- that
# is what made a single-argument `Arguments` record die before printing).
# `rsa_print` takes ownership (Rust's `_print` consumes the Arguments).
MAP = [
    (r"^std_io__print$", "rsa_print", [""]),
    (r"^std_fmt_Arguments___from_str$", "rsa_arguments_from_str", ["&"]),
    (r"^std_fmt_Arguments___new_\d+_\d+$", "rsa_arguments_new", ["&", "&"]),
    (r"^core_fmt_rt_Argument___new_display_usize$", "rsa_arg_u64", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_u64$", "rsa_arg_u64", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_u32$", "rsa_arg_u32", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_u8$", "rsa_arg_u8", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_isize$", "rsa_arg_i64", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_i64$", "rsa_arg_i64", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_i32$", "rsa_arg_i32", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_i8$", "rsa_arg_i8", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_bool$", "rsa_arg_bool", ["&"]),
    (r"^core_fmt_rt_Argument___new_display_str$", "rsa_arg_str", ["&"]),
]

ADAPTER = "rsa-std/fmt.sa"


def main():
    if len(sys.argv) != 3:
        sys.stderr.write("usage: rsa-link.py <body.sa> <out.sa>\n")
        return 2
    body_path, out_path = sys.argv[1], sys.argv[2]
    here = __file__.rsplit("/", 1)[0]
    text = open(body_path).read()

    externs = []
    for line in text.splitlines():
        m = re.match(r"^@extern ([A-Za-z_][\w]*)\(", line)
        if m:
            externs.append(m.group(1))
    if not externs:
        sys.stderr.write("rsa-link: no @extern decls in %s -- is this mir2sa output?\n" % body_path)
        return 2

    renames = {}
    prefixes = {}
    unmapped = []
    for name in externs:
        hit = None
        pre = None
        for pat, sym, params in MAP:
            if re.match(pat, name):
                hit = sym
                pre = params
                break
        if hit:
            # Two mir2sa names mapping to one rsa_std symbol is fine (the
            # mangled generic is the same width). A collision where two
            # DIFFERENT rsa_std symbols map from one name is not.
            if name in renames and renames[name] != hit:
                sys.stderr.write("rsa-link: conflicting map for %s\n" % name)
                return 2
            renames[name] = hit
            prefixes[name] = pre
        else:
            unmapped.append(name)
    if unmapped:
        # Loud: the subset does not cover this std/core entry point.
        sys.stderr.write(
            "rsa-link: refusing to link %s\n"
            "  unmapped std/core callee(s): %s\n"
            "  the rsa subset covers args/env/files/strings/Result+? only;\n"
            "  extend tools/rsa-std (and MAP) or narrow the sample."
            % (out_path, ", ".join(sorted(set(unmapped))))
        )
        return 1

    def rewrite_call(src, pre, line):
        """`call @<dst>(args)` -> `call @<dst>(prefix+arg, ...)`."""
        args = re.search(r"call @%s\(([^)]*)\)" % re.escape(renames[src]), line)
        if not args:
            return line
        parts = [a for a in args.group(1).split(", ")] if args.group(1) else []
        if len(parts) != len(pre):
            sys.stderr.write(
                "rsa-link: %s takes %d args, the map declares %d; refusing\n"
                % (src, len(parts), len(pre))
            )
            sys.exit(2)
        out = []
        for i, (a, p) in enumerate(zip(parts, pre)):
            out.append((p + a) if p else a)
        return line.replace(args.group(0), "call @%s(%s)" % (renames[src], ", ".join(out)))

    kept = []
    for line in text.splitlines():
        m = re.match(r"^@extern ([A-Za-z_][\w]*)\(", line)
        if m and m.group(1) in renames:
            continue
        # Borrow-to-address-copy normalization. The interpreter's `&reg`
        # binds a plain pointer with the SAME bits and no borrow_view
        # flag, so the borrow-end `!b` mir2sa emits later frees the
        # borrowed block -- for `&_6` (a register holding a heap record
        # pointer) that frees the record while `_print` still needs it.
        # `x = add y, 0` is the codebase's established address-copy idiom
        # and marks the result interior, so its release is a no-op.
        mb = re.match(r"^(\s+)(\w+) = &(\w+)$", line)
        if mb:
            line = "%s%s = add %s, 0" % (mb.group(1), mb.group(2), mb.group(3))
        for src, dst in renames.items():
            line = re.sub(r"@%s\b" % re.escape(src), "@" + dst, line)
            line = rewrite_call(src, prefixes[src], line)
        kept.append(line)
    out = "\n".join(kept)
    if not out.endswith("\n"):
        out += "\n"
    adapter = open("%s/%s" % (here, ADAPTER)).read()
    out += "\n" + adapter
    open(out_path, "w").write(out)
    sys.stderr.write(
        "rsa-link: %s -> %s mapped=%d %s\n"
        % (
            body_path,
            out_path,
            len(renames),
            " ".join("%s=>%s" % kv for kv in sorted(renames.items())),
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())