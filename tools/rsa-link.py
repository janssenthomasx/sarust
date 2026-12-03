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
  1. parse the `@extern` decls and the function definitions of the body;
  2. decls whose name is defined in the same file are already resolved
     (mir2sa emits both an extern decl and a definition for a crate's own
     functions; sa lets the definition win), so they are dropped as-is;
  3. every remaining decl whose name matches a MAP entry is *renamed* at
     its call sites to the rsa_std symbol, with the MAP's call-site
     capability prefix added per argument (a borrow-view prefix keeps the
     interpreter's `!` from freeing a buffer the caller still owns), and
     its decl is dropped -- the adapter defines it;
  4. the adapter files are appended after the body. Order is body-first:
     `sa build` rejects a duplicate definition, and appending keeps @main
     last. The backend is selected by --channel: `sys_*` built-ins for the
     interpreter (`sa run`), the runtime's exported sa_* symbols for the
     native build (`sa build`); the fmt/result layers are channel-free;
  5. any decl that no map entry covers is a LOUD link error -- an rsa
     program that reaches a std/core entry the subset does not cover is
     refused, never silently stubbed (BRIEF: no silent workaround).

Argument records: rustc encodes the `Arguments::new::<N, A>` template as
a byte stream (0xC0 placeholder, 1..127 literal-run length, 0 terminator)
and mir2sa inlines it as a raw `[u8; N]` const buffer. The adapter copies
that buffer, so the literal's own release right after the call is fine.
Every `new::<N, A>` instantiation therefore maps to ONE rsa_std symbol.

Borrow normalization: the interpreter's `&reg` binds a plain pointer with
the same bits and no borrow_view flag, so the borrow-end `!b` mir2sa
emits later frees the borrowed block. `x = &y` is therefore rewritten to
`x = add y, 0` -- the codebase's established address-copy idiom, whose
result is interior (a no-op release).
"""
import re
import sys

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
    (r"^std_fs_read_to_string_str$", "rsa_read_to_string", ["&"]),
    (r"^std_result_Result_.*_as_std_ops_Try_branch$", "rsa_try_branch", ["&"]),
    (r"^std_result_Result_.*_as_std_ops_FromResidual_.*$", "rsa_from_residual", ["&"]),
    (r"^std_string_String_len$", "rsa_string_len", ["&"]),
    (r"^core_str_impl_str_parse_usize$", "rsa_str_parse_usize", ["&"]),
    (r"^core_str_impl_str_parse_i32$", "rsa_str_parse_i32", ["&"]),
    # mir2sa lowers the checked i64 arithmetic to the sa_std Zig externs; the
    # interpreter cannot call those, so the link step routes them to rsa_std's
    # own pure-SA implementations (same (i64, i64) -> i64 contract, traps
    # on overflow).
    (r"^sa_num_add_checked$", "rsa_add_checked", ["", ""]),
    (r"^sa_num_sub_checked$", "rsa_sub_checked", ["", ""]),
    (r"^sa_num_mul_checked$", "rsa_mul_checked", ["", ""]),
    (r"^std_env_args$", "rsa_env_args", []),
    (r"^std_env_Args_as_std_iter_Iterator_count$", "rsa_env_args_count", ["&"]),
    (r"^std_env_var_str$", "rsa_env_var", ["&"]),
    (r"^std_result_Result_std_string_String_std_env_VarError_is_ok$", "rsa_result_string_is_ok", ["&"]),
    (r"^std_result_Result_usize_std_env_VarError_unwrap_or$", "rsa_unwrap_or_usize_varerror", ["&", ""]),
    (r"^str_as_std_string_ToString_to_string$", "rsa_str_to_string", ["&"]),
    (r"^std_result_Result_std_string_String_std_env_VarError_unwrap_or$", "rsa_result_unwrap_or_string", ["&", "&"]),
    (r"^std_result_Result_usize_std_boxed_Box_dyn_std_error_Error_unwrap_or$", "rsa_result_unwrap_or_usize_boxerr", ["&", ""]),
]

# Channel backends: the interpreter (sa run) resolves the sys_* built-ins and
# the native build (sa build) links the runtime's exported sa_* symbols, so
# the file/env/argv primitives exist in two shapes. The link step appends the
# one matching the channel it is producing for; the other files (fmt, result)
# are channel-independent and always appended.
BACKENDS = {"run": "rsa-std/backend-sys.sa", "native": "rsa-std/backend-sastd.sa"}
BASE_ADAPTERS = ["rsa-std/fmt.sa", "rsa-std/result.sa"]


def main():
    if len(sys.argv) < 3:
        sys.stderr.write("usage: rsa-link.py <body.sa> <out.sa> [--channel run|native]\n")
        return 2
    body_path, out_path, argv = sys.argv[1], sys.argv[2], sys.argv[3:]
    channel = "run"
    if "--channel" in argv:
        i = argv.index("--channel")
        if i + 1 >= len(argv) or argv[i + 1] not in BACKENDS:
            sys.stderr.write("rsa-link: --channel needs run|native\n")
            return 2
        channel = argv[i + 1]
    here = __file__.rsplit("/", 1)[0]
    text = open(body_path).read()

    externs = []
    defined = set()
    for line in text.splitlines():
        m = re.match(r"^@extern ([A-Za-z_][\w]*)\(", line)
        if m:
            externs.append(m.group(1))
        d = re.match(r"^@([A-Za-z_][\w]*)\(", line)
        if d and d.group(1) not in ("extern", "import", "export", "const", "test"):
            defined.add(d.group(1))
    # Call names too: mir2sa emits some callees (the checked-arithmetic
    # sa_num_* helpers) without an @extern decl, relying on the imported
    # sa_std .sai. Those still need routing when rsa_std owns the symbol.
    externs += re.findall(r"call @([A-Za-z_][\w]*)\(", text)
    if not externs:
        sys.stderr.write("rsa-link: no @extern decls in %s -- is this mir2sa output?\n" % body_path)
        return 2

    # Defined-in-file callees: mir2sa emits BOTH an `@extern` decl for every
    # called name and a definition for the crate's own functions (collect_externs
    # does not filter defined names). sa accepts the pair -- the definition wins
    # -- so such a decl is already resolved and must not be renamed or refused.
    local = sorted(set(n for n in externs if n in defined))
    externs = [n for n in externs if n not in defined]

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
        for a, p in zip(parts, pre):
            out.append((p + a) if p else a)
        return line.replace(args.group(0), "call @%s(%s)" % (renames[src], ", ".join(out)))

    kept = []
    for line in text.splitlines():
        m = re.match(r"^@extern ([A-Za-z_][\w]*)\(", line)
        if m and (m.group(1) in renames or m.group(1) in local):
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
    parts = list(BASE_ADAPTERS)
    if channel not in BACKENDS:
        sys.stderr.write("rsa-link: unknown channel %s\n" % channel)
        return 2
    parts.append(BACKENDS[channel])
    out += "".join(open("%s/%s" % (here, p2)).read() + "\n" for p2 in parts)
    open(out_path, "w").write(out)
    sys.stderr.write(
        "rsa-link: %s -> %s channel=%s mapped=%d %s\n"
        % (
            body_path,
            out_path,
            channel,
            len(renames),
            " ".join("%s=>%s" % kv for kv in sorted(renames.items())),
        )
    )
    if local:
        sys.stderr.write("rsa-link: local defs (decl dropped): %s\n" % ", ".join(local))
    return 0


if __name__ == "__main__":
    sys.exit(main())