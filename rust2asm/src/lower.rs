//! `.rsa` AST -> `.sla` source lowering (M1 preview slice + M2).
//!
//! Scope: `fn` items, `let` / `return` / expression statements, scalar
//! expressions, plain calls, `if`/`else` and `while` as statements, the
//! builtin `println!` / `format!` forms, `std::env::args().count()` and
//! `std::process::exit()` as hand-lowered builtins; M2 first slice:
//! struct named fields + literals, enum unit/tuple variants, `Option` /
//! `Result` (builtin, from `sa_std/core/option.sa` / `result.sa`) and
//! `match` with enum-pattern arms. M2 second step: `?` (expanded to a
//! match with an early `return Err(e)`, same-error-type only) and
//! multi-file module trees — items lower under mangled flat names
//! (`helper::double` -> `helper__double`), `use` aliases resolve
//! per module, `pub` / `pub(crate)` visibility is enforced across
//! modules, and `use <pkg>::<module>` lowers to a workspace-internal
//! `@import "<pkg>/<module>.sla"` (muse 32603). M3 first slice: `Vec<T>`
//! (direct SLA `Vec`), `Vec::new()`, the whitelisted methods
//! push/pop/remove/len (m3-vec-probe/REPORT.md), read-only `v[i]`,
//! and `for..in` (`for i in a..b` verbatim; `for x in v` desugared to
//! an index loop over `0..len(v)`). Everything else is a
//! loud error naming the construct — later M2/M3/M4 work, never a
//! silent skip.
//!
//! Provenance (all verified on 25027 before this module was written):
//! - `println("...", ints)` and `format("...", ints) -> String`: SLA
//!   builtins (`sa_std/io/print.sai` + `sa_std/fmt.sai`); see
//!   sla/corpus/demos/basic/381_coprime_sum and the preview probes
//!   (`probe_fmt` prints `fact(10)=3628800` / `a=5 b=6`, rc=0).
//! - `std::env::args().count()`: hand-lowered to `rsa_args_count()`,
//!   which calls the `sla_env_argc()` runtime primitive directly
//!   (cxxvi: the old body counted `"` pairs in `sa_env_args_json()`,
//!   argc = quotes/2, and silently miscounted arguments containing a
//!   literal `"`; proven by preview/probe_args2 (argc=3 with two args,
//!   argc=1 with none, rc=0) and by sala-example quoted-arg runs.
//! - `main() -> i32` return value is the process exit code.
//! - `format!` output is a `String`; printing a `String` variable needs
//!   the `STRING_BUF_AS_STR` macro, which only arrives with
//!   `sla_std/str.sla` — the lowering imports it whenever `format!` is
//!   used (preview_exit first failed without it: trap 1060
//!   UndefinedMacro, then built rc=0 with the import).
//! - Do NOT use the `(*sa_env_buffer_data(buf)) as u64` deref route:
//!   it segfaults (rc=139, probe_args2 first attempt). The safe route is
//!   the `&[u8]` slice view + `Vec<u8>` copy + `str_from_bytes_v`.
//! - `?` expansion shape (`match f() { Ok(v) => { v }, Err(e) => {
//!   return Err(e); }, }`) was probed as raw .sla first
//!   (m2-step-two/probe_try.sla): `use_it(10)` -> 6, `use_it(0)` ->
//!   Err(1) -> -1, rc=0. A match with value arms as a statement is
//!   accepted by SLA too (probe_stmt.sla, rc=0), so `f()?;` needs no
//!   special statement form.

use crate::ast::{
    AssignTarget, EnumVariant, Expr, File, FnItem, IfLetKind, Item, MatchArm, Pattern, Stmt, Vis,
    ORDERED_FORMAT, PRINT_FORMATTED, SCOPED_BOOL, expr_exits_fn, has_i32_match_patterns,
    is_format_builtin, scalar_block_parts, scalar_if_init_parts, scalar_match_init_parts,
    scalar_pair_read, scalar_statement_scope_stmts, SCALAR_LITERAL_ARRAY_READ, SCALAR_STATEMENT_SCOPE,
    source_unit_return,
};
use crate::driver::{Crate, LoadedModule};
use crate::error::{RsaError, RsaResult};
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

pub(crate) mod char_projection;
mod pop_string;

/// Hand-lowered `std::env::args().count()` helper (see module docs).
const ARGS_COUNT_HELPER: &str = r#"fn rsa_args_count() -> u64 {
    return sla_env_argc();
}
"#;

/// Guarded trim helper (D-IMPL-3 N04a, muse 42420): `.trim()` lowers
/// to a call to this helper, emitted once per file when any `.trim()`
/// is used (same pattern as `ARGS_COUNT_HELPER`). The wrap externs
/// give (lo, hi) with hi an END index; an all-whitespace input yields
/// lo > hi, and `str_slice` would underflow (`len: hi - lo` on u64),
/// so the helper returns an empty Str in that case (probed:
/// probes-n p_n04a_trim + p_n04a_helper — `hi`/2, empty/0, `hi`/2,
/// `x`/1).
const TRIM_HELPER: &str = r#"fn rsa_str_trim_guarded(sv: Str) -> Str {
    let lo = sla_str_trim_ascii_start_index(sv.ptr as ptr, sv.len);
    let hi = sla_str_trim_ascii_end_len(sv.ptr as ptr, sv.len);
    if lo >= hi {
        return Str { ptr: sv.ptr, len: 0 };
    };
    return str_slice(sv, lo, hi);
}
"#;

/// Desugar helper for `.split()` (D-IMPL-4, muse 42833): `s.split(sep)`
/// lowers to a call to this helper, emitted once per file when any
/// `.split()` is used (same pattern as `TRIM_HELPER`). The helper is the
/// d2 desugar shape from the D-IMPL-4 prep (probed: dimpl4 d2 — a `Str`
/// accumulator + direct `parts.push(cur)` of Str values, never a `&cur`
/// view): a `str_rune_step` traversal, `str_equal` against the
/// single-rune separator, `str_concat` to grow the accumulator (fresh
/// owned buffer per call, so pushed parts never alias a rewritten
/// buffer). Views are taken only from no-argument `format("")` results
/// (F1: a `format!` result with interpolation args has a wrong
/// `STR_LEN` view — the helper never builds one). Empty input, leading
/// and trailing separators fall out of the final push (`""` -> `[""]`,
/// `"a,"` -> `["a", ""]`, `",a"` -> `["", "a"]`); an empty separator
/// never reaches this helper — it takes `SPLIT_HELPER_EMPTY` below
/// (D-IMPL-4-G2, muse 43115). A multi-rune
/// separator does NOT use this helper — it takes `SPLIT_HELPER_MULTI`
/// below (D-IMPL-4-G1, muse 43115).
const SPLIT_HELPER: &str = r#"fn rsa_str_split_collect(s: Str, sep: Str) -> Vec<Str> {
    let parts: Vec<Str> = Vec::new();
    let __split_view_0 = format("");
    let cur: Str = Str { ptr: STR_PTR(__split_view_0) as u64, len: STR_LEN(__split_view_0) };
    let __split_idx: u64 = 0;
    while __split_idx < str_len(s) {
        let __split_st = str_rune_step(s, __split_idx);
        let c = str_from_rune(__split_st.r);
        if (str_equal(c, sep)) {
            parts.push(cur);
            let __split_view_1 = format("");
            cur = Str { ptr: STR_PTR(__split_view_1) as u64, len: STR_LEN(__split_view_1) };
        } else {
            cur = str_concat(cur, c);
        };
        __split_idx = __split_idx + __split_st.w;
    }
    parts.push(cur);
    return parts;
}
"#;

/// Multi-rune `.split()` helper (D-IMPL-4-G1, muse 43115): the
/// `index_of` arm. A multi-rune separator cannot be compared one rune
/// at a time, so this helper scans with the wrap-string extern
/// `sla_string_index_of` and cuts the parts with `str_slice` (the
/// `p_split_pure` shape from the D-IMPL-4 prep, probed on the current
/// SLA head: `"a::b"` by `"::"` -> `[a, b]`, empty input / leading /
/// trailing separators all correct). D-IMPL-4-G1-R1 (muse 43196):
/// its parts are OWNED COPIES, same shape as the single-rune arm —
/// each `str_slice` is wrapped in `str_concat` with an empty view
/// (`str_concat` returns a fresh owned buffer, probed: dimpl4g1r1
/// `p_r1_owned_copy`, 4/4 `a|b|n=2|` after a receiver rebind), so
/// mutating the receiver after splitting cannot corrupt the parts.
/// The shared-view form stays deferred until the G3 borrow
/// registration lands (split's parts must first be registered as a
/// borrow of the receiver).
/// Empty separators never reach this helper (they take
/// `SPLIT_HELPER_EMPTY`, D-IMPL-4-G2), so `sep.len >= 1` and `start`
/// strictly advances — no infinite loop. Needs the wrap/string.sla import
/// (`uses_str_wrap`) plus the str import (`str_slice` / `str_concat`).
const SPLIT_HELPER_MULTI: &str = r#"fn rsa_str_split_collect_multi(s: Str, sep: Str) -> Vec<Str> {
    let parts: Vec<Str> = Vec::new();
    let __split_empty = format("");
    let __split_empty_str: Str = Str { ptr: STR_PTR(__split_empty) as u64, len: STR_LEN(__split_empty) };
    let start: u64 = 0;
    while true {
        let idx = sla_string_index_of(s.ptr as ptr, s.len, sep.ptr as ptr, sep.len, start);
        if idx < 0 {
            parts.push(str_concat(__split_empty_str, str_slice(s, start, s.len)));
            return parts;
        };
        parts.push(str_concat(__split_empty_str, str_slice(s, start, idx as u64)));
        start = idx as u64 + sep.len;
    }
    return parts;
}
"#;

/// Empty-separator `.split()` helper (D-IMPL-4-G2, muse 43115): the
/// per-rune arm. An empty separator splits per Unicode scalar value
/// (Rust: `"ab".split("") == ["", "a", "b", ""]`, `"".split("") ==
/// `["", ""]`), so this helper walks the receiver with `str_rune_step`
/// and pushes one `str_from_rune` part per rune, with a leading and a
/// trailing empty part (the `p_g2_chars_split` shape from the
/// D-IMPL-4-GAPS-PREP, probed on the current SLA head: `"ab"` -> 4
/// parts, `""` -> 2 parts, both correct). The empty parts are views of
/// the static `""` literal (never a rewritten buffer); the per-rune
/// parts are fresh owned buffers from `str_from_rune` — so mutating
/// the receiver after splitting cannot corrupt the parts (same
/// owned-copy guarantee as the single/multi arms after G1-R1; probed:
/// minim g2h). Takes only the receiver: the separator is always the
/// empty literal, so there is no `sep` parameter and the two call
/// sites build a one-argument call for this arm. Multi-byte receivers
/// are covered by the same `str_rune_step` traversal (S08: it steps by
/// rune, not by byte); the ASCII-first scope means multi-byte
/// behaviour is claimed only where a minim proves it (g2f/g2g).
/// Needs only the str import (`str_len` / `str_rune_step` /
/// `str_from_rune`) plus the Vec import — no wrap import, no `format!`.
const SPLIT_HELPER_EMPTY: &str = r#"fn rsa_str_split_collect_empty(s: Str) -> Vec<Str> {
    let parts: Vec<Str> = Vec::new();
    let empty = Str { ptr: STR_PTR("") as u64, len: STR_LEN("") };
    parts.push(empty);
    let idx: u64 = 0;
    while idx < str_len(s) {
        let st = str_rune_step(s, idx);
        parts.push(str_from_rune(st.r));
        idx = idx + st.w;
    }
    parts.push(empty);
    return parts;
}
"#;

/// Lower a parsed single `.rsa` file to `.sla` source text (no module
/// tree, no packages — the driver entry point below is the one the CLI
/// uses; this stays for tests and for single-file inputs).
pub fn emit_sla(file: &File) -> RsaResult<String> {
    // Inline `mod foo { ... }` blocks expand into submodules, the
    // way the file driver (`driver::load_module`) does: without this
    // the inner items are never registered under `foo` and
    // cross-module calls fail with "unresolved name" (cluster 3,
    // E0616 unit tests).
    let mut modules = Vec::new();
    collect_inline_modules(&mut modules, Vec::new(), file.items.clone());
    let krate = Crate {
        modules,
        packages: Vec::new(),
        pkg_symbols: HashMap::new(),
    };
    emit_sla_crate(&krate)
}

/// Recursively split inline `mod` blocks into `LoadedModule`s
/// (mirrors `driver::load_module` for the in-memory path; `mod foo;`
/// declarations without a body are left in place, as before).
fn collect_inline_modules(out: &mut Vec<LoadedModule>, path: Vec<String>, items: Vec<Item>) {
    out.push(LoadedModule {
        path: path.clone(),
        items: items.clone(),
        file_path: PathBuf::new(),
        dir: PathBuf::new(),
    });
    for item in &items {
        if let Item::Mod {
            name,
            inline: Some(inner),
            ..
        } = item
        {
            let mut child = path.clone();
            child.push(name.clone());
            collect_inline_modules(out, child, inner.clone());
        }
    }
}

/// Lower a whole loaded crate to `.sla` source text.
/// Cluster 6 fmt helpers (muse 44477/44585), verbatim from the
/// probed helpers in /media/vdb/ruili/cluster6/probe/m4_helpers.sla
/// and probe2/q_wrappers.sla. Emitted by `emit_sla_crate` when
/// the scan flags them (see `uses_fmt_*`); SLA accepts unused fns.

const FMT_PAD_STR_HELPER: &str = r#"fn rsa_fmt_pad_str(s: Str, width: u64, fill: i32, align: i32, sign_aware_zero: bool) -> String {
    if width == 0 { return format("{}", s); };
    let bytes = str_len(s);
    let n: u64 = 0;
    let cursor: u64 = 0;
    while cursor < bytes {
        let byte = str_byte_at(s, cursor);
        // Rust's Str inputs contain UTF-8. Each scalar begins at a
        // non-continuation byte, even for combining marks or wide emoji.
        if byte < 128 || byte >= 192 { n = n + 1; };
        cursor = cursor + 1;
    }
    if n >= width {
        return format("{}", s);
    };
    let total = width - n;
    let lpad: u64 = 0;
    let rpad: u64 = 0;
    if align == 0 {
        rpad = total;
    } else {
        if align == 1 {
            lpad = total;
        } else {
            lpad = total / 2;
            rpad = total - lpad;
        };
    };
    if sign_aware_zero && n > 0 {
        if str_byte_at(s, 0) == 45 {
            let rest = str_slice(s, 1, bytes);
            let zeros = format("");
            let i: u64 = 0;
            while i < total {
                zeros = format("{}0", zeros);
                i = i + 1;
            }
            return format("-{}{}", zeros, rest);
        };
    };
    let l = format("");
    let i: u64 = 0;
    while i < lpad {
        l = format("{}{}", l, str_from_rune(fill));
        i = i + 1;
    }
    let r = format("");
    i = 0;
    while i < rpad {
        r = format("{}{}", r, str_from_rune(fill));
        i = i + 1;
    }
    return format("{}{}{}", l, s, r);
}"#;

const FMT_INT_BASE_HELPER: &str = r#"fn rsa_fmt_int_base(v: i64, base: i64, digits: i64, upper: bool, width: u64, fill: i32, align: i32, sign_aware_zero: bool) -> String {
    let acc = format("");
    let neg = v < 0;
    let signed10 = neg && (base == 10);
    if v == 0 {
        acc = format("0");
    } else {
        let n: i64 = v;
        let count: i64 = 0;
        while (neg && !signed10 && (count < digits)) || ((signed10 || !neg) && (n != 0)) {
            let r = n % base;
            let d = r;
            if signed10 {
                if d < 0 {
                    d = 0 - d;
                };
                n = (n - r) / base;
            } else {
                if d < 0 {
                    d = d + base;
                };
                n = (n - d) / base;
            };
            let code = if d < 10 { 48 + d } else { (if upper { 65 } else { 97 }) + (d - 10) };
            acc = format("{}{}", str_from_rune(code as i32), acc);
            count = count + 1;
        }
        if signed10 {
            acc = format("-{}", acc);
        };
    };
    let view = Str { ptr: STR_PTR(STRING_BUF_AS_STR(acc)) as u64, len: STR_LEN(STRING_BUF_AS_STR(acc)) };
    return rsa_fmt_pad_str(view, width, fill, align, sign_aware_zero);
}"#;

const FMT_DEBUG_STR_HELPER: &str = r#"fn rsa_debug_str(s: Str) -> String {
    let out = format("{}", str_from_rune(34));
    let n = str_len(s);
    let i: u64 = 0;
    while i < n {
        let step = str_rune_step(s, i);
        let r = step.r;
        if r == 34 {
            out = format("{}{}", out, str_from_rune(92));
            out = format("{}{}", out, str_from_rune(34));
        } else {
            if r == 92 {
                out = format("{}{}", out, str_from_rune(92));
                out = format("{}{}", out, str_from_rune(92));
            } else {
                if r == 10 {
                    out = format("{}{}", out, str_from_rune(92));
                    out = format("{}{}", out, str_from_rune(110));
                } else {
                    if r == 13 {
                        out = format("{}{}", out, str_from_rune(92));
                        out = format("{}{}", out, str_from_rune(114));
                    } else {
                        if r == 9 {
                            out = format("{}{}", out, str_from_rune(92));
                            out = format("{}{}", out, str_from_rune(116));
                        } else {
                            if r == 0 {
                                out = format("{}{}", out, str_from_rune(92));
                                out = format("{}{}", out, str_from_rune(48));
                            } else {
                                if r < 32 || r == 127 || (r >= 128 && r <= 159) {
                                    let hex = rsa_fmt_int_base(r, 16, 0, false, 0, 32, 1, false);
                                    out = format("{}{}", out, str_from_rune(92));
                                    out = format("{}{}", out, str_from_rune(117));
                                    out = format("{}{}", out, str_from_rune(123));
                                    out = format("{}{}", out, hex);
                                    out = format("{}{}", out, str_from_rune(125));
                                } else {
                                    out = format("{}{}", out, str_from_rune(r));
                                };
                            };
                        };
                    };
                };
            };
        };
        i = i + step.w;
    };
    out = format("{}{}", out, str_from_rune(34));
    return out;
}"#;

const FMT_PAD_STRING_HELPER: &str = r#"fn rsa_fmt_pad_string(s: String, width: u64, fill: i32, align: i32) -> String {
    let view = Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) };
    return rsa_fmt_pad_str(view, width, fill, align, false);
}"#;

const FMT_DEBUG_STRING_HELPER: &str = r#"fn rsa_debug_string(s: String) -> String {
    let view = Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) };
    return rsa_debug_str(view);
}"#;

/// Cluster 7 div/rem helpers (muse 44732, extended muse 44811),
/// probed in /media/vdb/ruili/cluster7/probe/q_panic.sla,
/// s_u64div.sla, p_mindiv.sla, p_mindiv32.sla and p_minrem.sla.
/// SLA `panic(N)` writes `PANIC: code=<N>` to stderr and exits
/// 128 + (N & 0x7F); the codes extend the frozen mir2sa line's 18xx
/// arithmetic panic block (1801/1802/1803 were add/sub/mul overflow;
/// 1804/1805 div/rem-by-zero, 1806/1807 div/rem MIN/-1 overflow).
/// Signed helpers are emitted per width (i8/i16/i32/i64) so the
/// MIN/-1 check can name the width's MIN: the helper takes i64
/// params (callers store narrow values in 64-bit slots, so a narrow
/// MIN arrives sign-extended) and panics 1806 (div) / 1807 (rem)
/// when `b == -1 && a == MIN` — muse 44811 rules MIN/-1 must panic
/// like rustc. The MIN literal is written `(0 - MAX - 1)` (i64:
/// `(-9223372036854775807 - 1)`) so no literal exceeds its range.
/// Emitted by `emit_sla_crate` when the scan flags them (see
/// `uses_arith_div` / `uses_arith_rem`); SLA accepts unused fns.
fn arith_min_expr(bits: u32) -> &'static str {
    match bits {
        8 => "(0 - 127 - 1)",
        16 => "(0 - 32767 - 1)",
        32 => "(0 - 2147483647 - 1)",
        _ => "(-9223372036854775807 - 1)",
    }
}

fn arith_div_helper(bits: u32) -> String {
    format!(
        "fn rsa_div_raw_i{bits}(a: i64, b: i64) -> i64 {{\n    if b == 0 {{ panic(1804); }};\n    if b == -1 {{ if a == {min} {{ panic(1806); }}; }};\n    return a / b;\n}}",
        bits = bits,
        min = arith_min_expr(bits),
    )
}

fn arith_rem_helper(bits: u32) -> String {
    format!(
        "fn rsa_rem_raw_i{bits}(a: i64, b: i64) -> i64 {{\n    if b == 0 {{ panic(1805); }};\n    if b == -1 {{ if a == {min} {{ panic(1807); }}; }};\n    return a % b;\n}}",
        bits = bits,
        min = arith_min_expr(bits),
    )
}

const ARITH_DIV_U_HELPER: &str = r#"fn rsa_div_raw_u(a: u64, b: u64) -> u64 {
    if b == 0 { panic(1804); };
    return a / b;
}"#;

const ARITH_REM_U_HELPER: &str = r#"fn rsa_rem_raw_u(a: u64, b: u64) -> u64 {
    if b == 0 { panic(1805); };
    return a % b;
}"#;

const F64_PRINT_BODY: &str = r#"    let rendered: u64 = sa_fmt_f64(value, places);
    if rendered == 0 { panic(1810); };
    let stdout: u64 = sa_io_stdout();
    let write_result: i32 = sa_fmt_buffer_write_to(rendered, stdout);
    let free_result: i32 = sa_fmt_buffer_free(rendered);
    if write_result != 0 || free_result != 0 { panic(1810); };
    println("");
    return 0;
}

"#;

pub fn emit_sla_crate(krate: &Crate) -> RsaResult<String> {
    // Annotation backstop (muse 35453): the parser already erased every
    // attribute, so any residue here means a code path skipped the erase
    // pass; refuse to lower rather than silently ignore it.
    for m in &krate.modules {
        crate::attr::assert_no_attrs_items(&m.items)?;
    }
    // D11 Step 3 (muse 41060) + Step 4 (muse 41115): monomorphization
    // (turbofish calls, then call-site inference A2) runs between the
    // first `Cx::build` (whose resolution the pass uses) and the
    // summaries; `Cx` is rebuilt from the monomorphized crate so the
    // scan pass, summaries and lowering see only concrete fns.
    let mut cx0 = Cx::build(krate)?;
    cx0.source_scalar_unit_tail_fns = cx0.prove_scalar_unit_tail_fns(krate);
    let local_item_calls = cx0.prove_local_item_calls(krate)?;
    let fixed_scalar_locals = cx0.prove_fixed_scalar_locals(krate)?;
    let f64_locals = cx0.prove_f64_locals(krate)?;
    let ordered_named_locals = cx0.prove_ordered_named_locals(krate)?;
    let crate_root = krate.modules.iter().find(|m| m.path.is_empty());
    let mut normalized = None;
    for (m, module) in krate.modules.iter().enumerate() {
        for (i, item) in module.items.iter().enumerate() {
            if let Item::Fn(f) = item {
                if let Some(ty) = cx0.check_implicit_tail(f, module, crate_root)? {
                    let prepared = normalized.get_or_insert_with(|| krate.clone());
                    let Item::Fn(signature) = &mut prepared.modules[m].items[i] else {
                        unreachable!("normalization only rewrites cloned signatures");
                    };
                    signature.ret = Some(ty);
                }
            }
        }
    }
    // A proved `self::Alias` or `crate::Alias` tail has a primitive source
    // type. Normalize only its return annotation and rebuild the signature
    // table so callers, type checking, arithmetic and codegen agree.
    let mono = match normalized {
        Some(prepared) => monomorphize(&prepared, &Cx::build(&prepared)?)?,
        None => monomorphize(krate, &cx0)?,
    };
    let mut cx = Cx::build(&mono)?;
    // Certify authored function identities from the original source;
    // a generated specialization must not masquerade as a written
    // non-generic scalar-parameter function after monomorphization.
    cx.source_scalar_unit_tail_fns = cx0.source_scalar_unit_tail_fns;
    cx.local_item_calls = local_item_calls;
    cx.fixed_scalar_locals = fixed_scalar_locals;
    cx.f64_locals = f64_locals;
    cx.ordered_named_locals = ordered_named_locals;
    if !cx.f64_locals.is_empty() {
        cx.f64_printer = Some(cx.fresh_f64_printer(&mono)?);
    }
    // Scan pass: import flags (scan_ty/scan_expr need no module info).
    for m in &mono.modules {
        for item in &m.items {
            if let Item::Fn(f) = item {
                cx.scan_fn(f, &m.path);
            }
        }
    }
    // D8 (muse 37928): per-function summaries to a fixpoint over the
    // call graph; the call-result-borrow precheck in `desugar_borrows`
    // consumes them, so they must be ready before the lower loop.
    compute_fn_summaries(&mut cx, &mono);
    // Lower items into the body. All import flags are already set by
    // the scan pass above.
    // Two passes: type declarations (struct/enum) first, then fns.
    // SLA needs an enum type declared before its variant constructors
    // are used (probed: m2_mod failed with `Undefined call: Circle`
    // when the enum came after main; types-first builds and runs).
    // Struct field types still follow module order among types — a
    // field naming a type declared in a later module is a registered
    // gap (see the step REPORT), not silently worked around.
    let mut body = String::new();
    for m in &mono.modules {
        for item in &m.items {
            match item {
                Item::Struct { name, fields, .. } => {
                    body.push_str(&lower_struct(&mangle(&m.path, name), fields, &m.path, &cx)?);
                    body.push('\n');
                }
                Item::Enum { name, variants, .. } => {
                    body.push_str(&lower_enum(&mangle(&m.path, name), variants, &m.path, &cx)?);
                    body.push('\n');
                }
                _ => {}
            }
        }
    }
    for m in &mono.modules {
        for item in &m.items {
            match item {
                Item::Fn(f) => {
                    let mangled = mangle(&m.path, &f.name);
                    body.push_str(&lower_fn(f, &mangled, &m.path, &cx)?);
                    body.push('\n');
                }
                Item::Use { .. } | Item::Mod { .. } | Item::Struct { .. } | Item::Enum { .. } => {
                    /* declarations only, or already emitted above */
                }
                Item::Static { name, .. } => {
                    return Err(RsaError::lower(format!(
                        "static '{name}' lowering is not in the M1 preview slice"
                    )));
                }
                Item::Const { name, .. } => {
                    return Err(RsaError::lower(format!(
                        "const '{name}' lowering lands in M2"
                    )));
                }
                Item::Impl { ty, .. } => {
                    return Err(RsaError::lower(format!(
                        "impl '{ty}' lowering lands in M2"
                    )));
                }
                Item::TypeAlias { .. } => {
                    /* aliases emit nothing; map_ty expands them */
                }
            }
        }
    }
    let mut out = String::new();
    out.push_str("// GENERATED by rust2asm --emit-sla (M3 first slice) -- do not edit by hand.\n");
    out.push_str("// Chain: .rsa -> .sla -> SLA -> SA -> asm (stable only, no rustc/LLVM).\n\n");
    if cx.uses_print {
        out.push_str("@import \"sa_std/io/print.sai\"\n@import \"sa_std/fmt.sai\"\n");
    }
    if cx.uses_format || cx.uses_str || cx.uses_str_view {
        // format! yields String; printing a String variable needs the
        // STRING_BUF_AS_STR macro, which arrives via str.sla. A Str ==
        // Str comparison also lowers to str_equal, which is defined
        // in str.sla (S07 fix, muse 34135). A String->Str view also
        // names the Str struct (S05 fix, muse 34483).
        out.push_str("@import \"sla_std/str.sla\"\n");
    }
    if cx.uses_str_view {
        // S05 fix (muse 34483): a String->Str view is built with the
        // STR_PTR/STR_LEN macros, which arrive via sa_std/string.sa.
        out.push_str("@import \"sa_std/string.sa\"\n");
    }
    if cx.f64_printer.is_some() {
        out.push_str("@import \"sa_std/io/io.sai\"\n");
    }
    if cx.uses_args {
        out.push_str("@import \"sla_std/wrap/env.sla\"\n");
    }
    if cx.uses_str_wrap {
        // D-IMPL-3 N03 (muse 42420): `.contains()` lowers to the
        // wrap-string extern `sla_string_index_of` (>= 0).
        out.push_str("@import \"sla_std/wrap/string.sla\"\n");
    }
    if cx.uses_option {
        out.push_str("@import \"sa_std/core/option.sa\"\n");
    }
    if cx.uses_result {
        out.push_str("@import \"sa_std/core/result.sa\"\n");
    }
    if cx.uses_vec {
        out.push_str("@import \"sa_std/vec.sa\"\n");
    }
    let mut pkg_imports = cx.pkg_imports.clone();
    pkg_imports.sort();
    pkg_imports.dedup();
    for imp in &pkg_imports {
        out.push_str(&format!("@import \"{imp}\"\n"));
    }
    if cx.uses_print || cx.uses_args || cx.uses_format || cx.uses_option || cx.uses_result
        || cx.uses_vec || cx.uses_str || cx.uses_str_view || cx.uses_str_wrap
        || !pkg_imports.is_empty()
    {
        out.push('\n');
    }
    if cx.uses_args {
        out.push_str(ARGS_COUNT_HELPER);
        out.push('\n');
    }
    if cx.uses_trim {
        // D-IMPL-3 N04a (muse 42420): `.trim()` lowers to the
        // guarded helper `rsa_str_trim_guarded` (see TRIM_HELPER).
        out.push_str(TRIM_HELPER);
        out.push('\n');
    }
    if cx.uses_split {
        // D-IMPL-4 (muse 42833): `.split()` lowers to the desugar
        // helper `rsa_str_split_collect` (see SPLIT_HELPER).
        out.push_str(SPLIT_HELPER);
        out.push('\n');
    }
    if cx.uses_split_multi {
        // D-IMPL-4-G1 (muse 43115): a multi-rune literal separator
        // lowers to the `index_of` helper (see SPLIT_HELPER_MULTI).
        out.push_str(SPLIT_HELPER_MULTI);
        out.push('\n');
    }
    if cx.uses_split_empty {
        // D-IMPL-4-G2 (muse 43115): an empty literal separator
        // lowers to the per-rune helper (see SPLIT_HELPER_EMPTY).
        out.push_str(SPLIT_HELPER_EMPTY);
        out.push('\n');
    }
    if cx.uses_fmt_int || cx.uses_fmt_pad_string || cx.uses_fmt_debug_string {
        // Cluster 6 (muse 44477/44585): the fmt helpers (see
        // FMT_*_HELPER). Dependency closure: int_base and pad_string
        // call pad_str; debug_str calls int_base; debug_string calls
        // debug_str.
        out.push_str(FMT_PAD_STR_HELPER);
        out.push('\n');
        if cx.uses_fmt_int || cx.uses_fmt_debug_string {
            out.push_str(FMT_INT_BASE_HELPER);
            out.push('\n');
        }
        if cx.uses_fmt_debug_string {
            out.push_str(FMT_DEBUG_STR_HELPER);
            out.push('\n');
        }
        if cx.uses_fmt_pad_string {
            out.push_str(FMT_PAD_STRING_HELPER);
            out.push('\n');
        }
        if cx.uses_fmt_debug_string {
            out.push_str(FMT_DEBUG_STRING_HELPER);
            out.push('\n');
        }
    }
    if cx.uses_arith_div {
        // Cluster 7 (muse 44732, extended muse 44811): one signed
        // div helper per width (the MIN/-1 check names the width's
        // MIN — see `arith_div_helper`) plus the unsigned helper.
        // All variants are emitted when any `/` is present; SLA
        // accepts unused fns.
        for bits in [8, 16, 32, 64] {
            out.push_str(&arith_div_helper(bits));
            out.push('\n');
        }
        out.push_str(ARITH_DIV_U_HELPER);
        out.push('\n');
    }
    if cx.uses_arith_rem {
        for bits in [8, 16, 32, 64] {
            out.push_str(&arith_rem_helper(bits));
            out.push('\n');
        }
        out.push_str(ARITH_REM_U_HELPER);
        out.push('\n');
    }
    if let Some(printer) = &cx.f64_printer {
        // Use existing f64 formatting and writer operations. The
        // buffer cannot escape, and is freed before the newline.
        out.push_str(&format!("fn {printer}(value: f64, places: u32) -> i32 {{\n"));
        out.push_str(F64_PRINT_BODY);
    }
    out.push_str(&body);
    Ok(out)
}

/// D11 Step 3 (muse 41060): turbofish monomorphization.
///
/// A generic fn is instantiated only by a turbofish call site
/// (`f::<T>(...)`) in the same module; the type arguments come from
/// the call site alone (no call-site inference in this step). The
/// pass runs between the first `Cx::build` (whose resolution the
/// pass uses to find the callee) and `compute_fn_summaries`, and
/// `emit_sla_crate` rebuilds `Cx` from the monomorphized crate so
/// the scan pass, summaries and lowering see only concrete fns:
///
/// - each instantiation becomes a concrete `FnItem` named
///   `<fn>__mono__<arg>(__<arg>)*` (type args sanitized), with the
///   generic parameters substituted in params / return type / body;
/// - every turbofish call site is rewritten to a plain call of the
///   monomorphized name; the template is dropped once instantiated;
/// - a generic fn with no instantiation stays in the crate and is
///   still loudly rejected by `lower_fn` (unchanged behaviour);
/// - D11 Step 4 (muse 41115): a plain call to a generic fn in the
///   same module is instantiated by call-site inference instead — see
///   `MonoState::infer_call` (argument inference, then expected-type
///   inference from an annotated `let`, a `return`, or a
///   known-parameter argument position).
/// - cross-module generic calls, turbofish on a non-generic fn,
///   arity mismatches, recursive generic fns, self-referential
///   type arguments and uninstantiable types are loud rejections.
///   Two different instantiations whose sanitized names collide are
///   a loud duplicate-item error at the second `Cx::build`, never a
///   silent overwrite.
const MONO_MAX_DEPTH: usize = 32;

/// Sanitize one normalized type argument for a monomorphized name:
/// alphanumerics and `_` stay, everything else becomes `_`.
fn mono_arg_name(arg: &str) -> String {
    norm_ty(arg)
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' { c } else { '_' })
        .collect()
}

/// Monomorphized fn name: `id::<i32>` -> `id__mono__i32`,
/// `pair::<i32, String>` -> `pair__mono__i32__String`.
fn mono_name(base: &str, args: &[String]) -> String {
    let parts: Vec<String> = args.iter().map(|a| mono_arg_name(a)).collect();
    format!("{}__mono__{}", base, parts.join("__"))
}

/// `module::name::<arg, ...>` for diagnostics.
fn describe_inst(module: &[String], name: &str, args: &[String]) -> String {
    let mut q = module.join("::");
    if !q.is_empty() {
        q.push_str("::");
    }
    q.push_str(name);
    format!("{}::<{}>", q, args.join(", "))
}

/// Substitute generic parameter names with concrete types in a type
/// string: whole-identifier replacement on the normalized form
/// (`Vec<T>` -> `Vec<i32>`, `&T` -> `&i32`); `TT` does not match `T`.
fn subst_ty(ty: &str, subst: &[(String, String)]) -> String {
    let norm = norm_ty(ty);
    if subst.is_empty() {
        return norm;
    }
    let mut out = String::new();
    let mut cur = String::new();
    for ch in norm.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else {
            if !cur.is_empty() {
                match subst.iter().find(|(p, _)| *p == cur) {
                    Some((_, concrete)) => out.push_str(concrete),
                    None => out.push_str(&cur),
                }
                cur.clear();
            }
            out.push(ch);
        }
    }
    if !cur.is_empty() {
        match subst.iter().find(|(p, _)| *p == cur) {
            Some((_, concrete)) => out.push_str(concrete),
            None => out.push_str(&cur),
        }
    }
    out
}

/// Does normalized type `ty` mention identifier `ident` as a whole
/// identifier (same tokenization as `subst_ty`)?
fn ty_mentions_ident(ty: &str, ident: &str) -> bool {
    let norm = norm_ty(ty);
    let mut cur = String::new();
    for ch in norm.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else {
            if cur == ident {
                return true;
            }
            cur.clear();
        }
    }
    cur == ident
}

/// Split a normalized tuple type `(A, B, ...)` into its elements;
/// `()` splits to an empty vec. Returns None for a non-tuple type.
fn split_tuple_ty(norm: &str) -> Option<Vec<String>> {
    if !norm.starts_with('(') || !norm.ends_with(')') {
        return None;
    }
    let inner = &norm[1..norm.len() - 1];
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut args = Vec::new();
    let mut depth = 0usize;
    let mut cur = String::new();
    for ch in inner.chars() {
        match ch {
            '<' | '(' | '[' => {
                depth += 1;
                cur.push(ch);
            }
            '>' | ')' | ']' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => args.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        args.push(cur);
    }
    Some(args)
}

/// Split a normalized array type `[T; N]` into (element type, N).
fn split_array_ty(norm: &str) -> Option<(String, String)> {
    if !norm.starts_with('[') || !norm.ends_with(']') {
        return None;
    }
    let inner = &norm[1..norm.len() - 1];
    let mut depth = 0usize;
    let mut semi = None;
    for (i, ch) in inner.char_indices() {
        match ch {
            '<' | '(' | '[' => depth += 1,
            '>' | ')' | ']' => depth -= 1,
            ';' if depth == 0 => {
                semi = Some(i);
                break;
            }
            _ => {}
        }
    }
    let i = semi?;
    Some((inner[..i].to_string(), inner[i + 1..].to_string()))
}

/// Strip one borrow from a normalized type: `&T` -> (false, `T`),
/// `&mut T` -> (true, `T`). `norm_ty` already removed the space, so
/// `&mut` has no space after it here.
fn strip_borrow(norm: &str) -> Option<(bool, &str)> {
    if let Some(inner) = norm.strip_prefix("&mut") {
        Some((true, inner))
    } else if let Some(inner) = norm.strip_prefix('&') {
        Some((false, inner))
    } else {
        None
    }
}

/// Expand a whole-type same-module alias (D11 Step 2) for matching:
/// if the normalized type is exactly an alias name, replace it with
/// the target, depth-guarded. Non-alias types come back unchanged.
pub(crate) fn expand_alias_ty(ty: &str, module: &[String], cx: &Cx) -> String {
    alias_type_chain(ty, module, cx)
        .last()
        .expect("alias chain contains the original type")
}

fn alias_type_chain<'a>(
    ty: &str,
    module: &'a [String],
    cx: &'a Cx,
) -> impl Iterator<Item = String> + 'a {
    std::iter::successors(Some(norm_ty(ty)), move |cur| {
        if cur.contains("::") {
            None
        } else {
            cx.type_alias(module, cur).map(|target| norm_ty(target))
        }
    })
    .take(33) // The original type plus at most 32 alias hops.
}

/// Outcome of matching one type pattern against a concrete type.
enum MatchOut {
    /// The pattern matched (bindings, if any, were recorded).
    Matched,
    /// Shapes differ; this pair yields no binding.
    NoMatch,
    /// Two bindings for one parameter disagree, or a binding would
    /// name the callee's own type parameter.
    Conflict(String),
}

/// Match a parameter pattern `pat` (which may mention the callee's
/// type parameters) against a concrete type, recording bindings for
/// the parameters in `subst`. Whole-identifier matching only:
/// `Vec<T>` against `Vec<i32>` binds `T = i32`; `TT` never matches `T`.
fn match_ty_pat(
    pat: &str,
    concrete: &str,
    params: &[String],
    subst: &mut Vec<(String, String)>,
    module: &[String],
    cx: &Cx,
) -> MatchOut {
    let p = expand_alias_ty(pat, module, cx);
    let c = expand_alias_ty(concrete, module, cx);
    // A bare type parameter binds the whole concrete type.
    if params.iter().any(|g| *g == p) {
        for g in params {
            if ty_mentions_ident(&c, g) {
                return MatchOut::Conflict(format!(
                    "type argument '{c}' names a type parameter of the callee itself"
                ));
            }
        }
        match subst.iter().find(|(n, _)| *n == p) {
            Some((_, prev)) if *prev != c => {
                return MatchOut::Conflict(format!(
                    "type parameter '{p}' was inferred as both '{prev}' and '{c}'"
                ));
            }
            Some(_) => return MatchOut::Matched,
            None => {
                subst.push((p, c));
                return MatchOut::Matched;
            }
        }
    }
    if p == c {
        return MatchOut::Matched;
    }
    // A parenthesized single type is just the type itself.
    if let Some(parts) = split_tuple_ty(&p) {
        if parts.len() == 1 {
            return match_ty_pat(&parts[0], &c, params, subst, module, cx);
        }
    }
    // Borrow: `&P` against `&C` (same mutability).
    if let (Some((pm, pi)), Some((cm, ci))) = (strip_borrow(&p), strip_borrow(&c)) {
        if pm == cm {
            return match_ty_pat(pi, ci, params, subst, module, cx);
        }
        return MatchOut::NoMatch;
    }
    // Generic container: same base, same arity, pairwise.
    if let (Some((pb, pa)), Some((cb, ca))) = (split_generic(&p), split_generic(&c)) {
        if pb == cb && pa.len() == ca.len() {
            for (a, b) in pa.iter().zip(ca.iter()) {
                match match_ty_pat(a, b, params, subst, module, cx) {
                    MatchOut::Matched => {}
                    other => return other,
                }
            }
            return MatchOut::Matched;
        }
        return MatchOut::NoMatch;
    }
    // Tuple: same arity, pairwise.
    if let (Some(pa), Some(ca)) = (split_tuple_ty(&p), split_tuple_ty(&c)) {
        if pa.len() == ca.len() {
            for (a, b) in pa.iter().zip(ca.iter()) {
                match match_ty_pat(a, b, params, subst, module, cx) {
                    MatchOut::Matched => {}
                    other => return other,
                }
            }
            return MatchOut::Matched;
        }
        return MatchOut::NoMatch;
    }
    // Array: same length, element-wise.
    if let (Some((pe, pn)), Some((ce, cn))) = (split_array_ty(&p), split_array_ty(&c)) {
        if pn == cn {
            return match_ty_pat(&pe, &ce, params, subst, module, cx);
        }
        return MatchOut::NoMatch;
    }
    MatchOut::NoMatch
}

/// Substitute type parameters in every type position of statements:
/// `let` annotations, casts, and turbofish argument lists.
fn subst_ty_stmts(stmts: &mut [Stmt], subst: &[(String, String)]) {
    for s in stmts {
        subst_ty_stmt(s, subst);
    }
}

fn subst_ty_stmt(s: &mut Stmt, subst: &[(String, String)]) {
    match s {
        Stmt::Let { ty, init, .. } => {
            if let Some(t) = ty {
                *t = subst_ty(t, subst);
            }
            if let Some(e) = init {
                subst_ty_expr(e, subst);
            }
        }
        Stmt::Return(e) => {
            if let Some(e) = e {
                subst_ty_expr(e, subst);
            }
        }
        Stmt::Expr(e) => subst_ty_expr(e, subst),
        Stmt::Assign { target, value } => {
            subst_ty_expr(value, subst);
            match target {
                AssignTarget::Field { recv, .. } => subst_ty_expr(recv, subst),
                AssignTarget::Index { recv, idx } => {
                    subst_ty_expr(recv, subst);
                    subst_ty_expr(idx, subst);
                }
                AssignTarget::Deref(x) => subst_ty_expr(x, subst),
                AssignTarget::Path(_) => {}
            }
        }
        Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
    }
}

fn subst_ty_expr(e: &mut Expr, subst: &[(String, String)]) {
    match e {
        Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => {}
        Expr::Call {
            func,
            ty_args,
            args,
        } => {
            subst_ty_expr(func, subst);
            for t in ty_args {
                *t = subst_ty(t, subst);
            }
            for a in args {
                subst_ty_expr(a, subst);
            }
        }
        Expr::MethodCall { recv, args, .. } => {
            subst_ty_expr(recv, subst);
            for a in args {
                subst_ty_expr(a, subst);
            }
        }
        Expr::Field { recv, .. } => subst_ty_expr(recv, subst),
        Expr::Index { recv, idx } => {
            subst_ty_expr(recv, subst);
            subst_ty_expr(idx, subst);
        }
        Expr::Ref { inner, .. }
        | Expr::Deref(inner)
        | Expr::Unary(_, inner)
        | Expr::Try(inner) => subst_ty_expr(inner, subst),
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            subst_ty_expr(l, subst);
            subst_ty_expr(r, subst);
        }
        Expr::Cast(inner, ty) => {
            subst_ty_expr(inner, subst);
            *ty = subst_ty(ty, subst);
        }
        Expr::Block(stmts) => subst_ty_stmts(stmts, subst),
        Expr::If { cond, then, els } => {
            subst_ty_expr(cond, subst);
            subst_ty_stmts(then, subst);
            if let Some(els) = els {
                subst_ty_expr(els, subst);
            }
        }
        Expr::Loop(stmts) => subst_ty_stmts(stmts, subst),
        Expr::While { cond, body } => {
            subst_ty_expr(cond, subst);
            subst_ty_stmts(body, subst);
        }
        Expr::For { iter, body, .. } => {
            subst_ty_expr(iter, subst);
            subst_ty_stmts(body, subst);
        }
        Expr::Match { scrutinee, arms } => {
            subst_ty_expr(scrutinee, subst);
            for arm in arms {
                subst_ty_stmts(&mut arm.stmts, subst);
                if let Some(t) = &mut arm.tail {
                    subst_ty_expr(t, subst);
                }
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                subst_ty_expr(v, subst);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                subst_ty_expr(a, subst);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for x in es {
                subst_ty_expr(x, subst);
            }
        }
    }
}

/// Monomorphization state: the generic templates of the original
/// crate, the instantiation cache, the in-progress stack (cycle
/// detection) and the produced monomorphized fns.
struct MonoState<'a> {
    cx: &'a Cx,
    templates: HashMap<(Vec<String>, String), FnItem>,
    by_mangled: HashMap<String, (Vec<String>, String)>,
    done: HashMap<(Vec<String>, String, Vec<String>), String>,
    in_progress: Vec<(Vec<String>, String, Vec<String>)>,
    monos: Vec<(Vec<String>, FnItem)>,
}

impl<'a> MonoState<'a> {
    fn new(krate: &Crate, cx: &'a Cx) -> Self {
        let mut templates = HashMap::new();
        let mut by_mangled = HashMap::new();
        for m in &krate.modules {
            for item in &m.items {
                if let Item::Fn(f) = item {
                    by_mangled.insert(mangle(&m.path, &f.name), (m.path.clone(), f.name.clone()));
                    if !f.generics.is_empty() {
                        templates.insert((m.path.clone(), f.name.clone()), f.clone());
                    }
                }
            }
        }
        MonoState {
            cx,
            templates,
            by_mangled,
            done: HashMap::new(),
            in_progress: Vec::new(),
            monos: Vec::new(),
        }
    }

    /// Templates that gained at least one instantiation.
    fn instantiated_templates(&self) -> Vec<(Vec<String>, String)> {
        let mut out: Vec<(Vec<String>, String)> = self
            .done
            .keys()
            .map(|(m, n, _)| (m.clone(), n.clone()))
            .collect();
        out.sort();
        out.dedup();
        out
    }

    /// Instantiate (module, name) at normalized concrete `args`;
    /// returns the monomorphized fn name. Cached: the second call
    /// with the same key reuses the first instance.
    fn instantiate(&mut self, module: &[String], name: &str, args: &[String]) -> RsaResult<String> {
        let args: Vec<String> = args.iter().map(|a| norm_ty(a)).collect();
        let key = (module.to_vec(), name.to_string(), args.clone());
        if let Some(mono) = self.done.get(&key) {
            return Ok(mono.clone());
        }
        if self.in_progress.contains(&key) {
            let mut chain: Vec<String> = self
                .in_progress
                .iter()
                .map(|(m, n, a)| describe_inst(m, n, a))
                .collect();
            chain.push(describe_inst(module, name, &args));
            return Err(RsaError::lower(format!(
                "recursive generic fn '{}': monomorphization cycle {}",
                describe_inst(module, name, &args),
                chain.join(" -> ")
            )));
        }
        if self.in_progress.len() >= MONO_MAX_DEPTH {
            return Err(RsaError::lower(format!(
                "monomorphization depth exceeded ({}): instantiation chain too deep (recursive generic fn?)",
                MONO_MAX_DEPTH
            )));
        }
        let template = self
            .templates
            .get(&(module.to_vec(), name.to_string()))
            .cloned()
            .ok_or_else(|| {
                RsaError::lower(format!(
                    "generic fn '{name}' in module '{}' is not a template (internal error)",
                    module.join("::")
                ))
            })?;
        let subst: Vec<(String, String)> = template
            .generics
            .iter()
            .zip(args.iter())
            .map(|(g, a)| (g.name.clone(), a.clone()))
            .collect();
        self.in_progress.push(key.clone());
        let mut f = template.clone();
        f.name = mono_name(name, &args);
        f.generics = Vec::new();
        for p in &mut f.params {
            p.ty = subst_ty(&p.ty, &subst);
        }
        if let Some(r) = &mut f.ret {
            *r = subst_ty(r, &subst);
        }
        subst_ty_stmts(&mut f.body, &subst);
        let cur = module.to_vec();
        // D11 Step 4: the rewrite walk seeds its scope with the
        // substituted parameter types and the fn's return type.
        let mut scope: HashMap<String, String> = HashMap::new();
        for p in &f.params {
            scope.insert(p.name.clone(), norm_ty(&p.ty));
        }
        let fn_ret = f.ret.clone();
        let r = self.rewrite_calls_in_stmts(&mut f.body, &cur, fn_ret.as_deref(), None, &mut scope);
        self.in_progress.pop();
        r?;
        let mono = f.name.clone();
        self.done.insert(key, mono.clone());
        self.monos.push((module.to_vec(), f));
        Ok(mono)
    }

    /// Look up the declared return type of a monomorphized fn by its
    /// monomorphized name in its module (created earlier in this pass).
    fn mono_ret(&self, module: &[String], mono: &str) -> Option<String> {
        self.monos
            .iter()
            .find(|(m, f)| *m == module && f.name == mono)
            .and_then(|(_, f)| f.ret.clone())
    }

    /// Infer the type arguments of a plain call to a generic fn in the
    /// caller's own module (D11 Step 4, muse 41115, A2) and instantiate
    /// it; returns the monomorphized fn name. Argument types come from
    /// the rewritten call arguments (`arg_tys`, parallel to `args`);
    /// `expected` is the call's expected return type, when the call
    /// sits in an annotated `let`, a `return`, or a known-parameter
    /// argument position. A parameter that stays unbound, or is bound
    /// to two different types, is a loud rejection: the caller must
    /// rewrite the call with turbofish.
    fn infer_call(
        &mut self,
        cur: &[String],
        call_path: &str,
        template: &FnItem,
        tmodule: Vec<String>,
        tname: String,
        args: &[Expr],
        arg_tys: &[Option<String>],
        expected: Option<&str>,
    ) -> RsaResult<String> {
        let qual = if tmodule.is_empty() {
            tname.clone()
        } else {
            format!("{}::{tname}", tmodule.join("::"))
        };
        if tmodule != cur {
            return Err(RsaError::lower(format!(
                "plain call '{call_path}' targets generic fn '{tname}' in module '{}' from module '{}': cross-module generic calls land after D11 Step 3 (same-module only)",
                tmodule.join("::"),
                cur.join("::")
            )));
        }
        if args.len() != template.params.len() {
            return Err(RsaError::lower(format!(
                "plain call '{call_path}' has {} argument(s) but generic fn '{tname}' takes {} parameter(s) (arity mismatch)",
                args.len(),
                template.params.len()
            )));
        }
        let param_names: Vec<String> =
            template.generics.iter().map(|g| g.name.clone()).collect();
        let mut subst: Vec<(String, String)> = Vec::new();
        // (1) argument inference: match each argument's static type
        // against the corresponding parameter type pattern.
        for (param, arg_ty) in template.params.iter().zip(arg_tys.iter()) {
            if let Some(at) = arg_ty {
                match match_ty_pat(&param.ty, at, &param_names, &mut subst, cur, self.cx) {
                    MatchOut::Matched | MatchOut::NoMatch => {}
                    MatchOut::Conflict(msg) => {
                        return Err(RsaError::lower(format!(
                            "cannot infer type arguments for generic fn '{qual}': {msg}; rewrite the call with turbofish ({qual}::<...>(...))"
                        )));
                    }
                }
            }
        }
        // (2) expected-type inference: match the expected return type
        // against the declared return type.
        if let (Some(exp), Some(ret)) = (expected, &template.ret) {
            match match_ty_pat(ret, exp, &param_names, &mut subst, cur, self.cx) {
                MatchOut::Matched | MatchOut::NoMatch => {}
                MatchOut::Conflict(msg) => {
                    return Err(RsaError::lower(format!(
                        "cannot infer type arguments for generic fn '{qual}': {msg}; rewrite the call with turbofish ({qual}::<...>(...))"
                    )));
                }
            }
        }
        // (3) completeness: every type parameter must be bound.
        let mut ordered: Vec<String> = Vec::new();
        for g in &template.generics {
            match subst.iter().find(|(n, _)| *n == g.name) {
                Some((_, c)) => ordered.push(c.clone()),
                None => {
                    return Err(RsaError::lower(format!(
                        "cannot infer type arguments for generic fn '{qual}': type parameter '{}' could not be determined from the call arguments or the expected type; rewrite the call with turbofish ({qual}::<...>(...)) or add a type annotation",
                        g.name
                    )));
                }
            }
        }
        self.instantiate(&tmodule, &tname, &ordered)
    }

    /// Resolve one turbofish call site to its instantiation: the
    /// callee must be a generic fn in the caller's own module, the
    /// arity must match, and no argument may name the callee's own
    /// type parameter (instantiation needs a concrete type).
    fn instantiate_call(
        &mut self,
        cur: &[String],
        func: &Expr,
        ty_args: &[String],
    ) -> RsaResult<String> {
        let p = match func {
            Expr::Path(p) => p.clone(),
            _ => {
                return Err(RsaError::lower(
                    "turbofish call target must be a plain function path".to_string(),
                ));
            }
        };
        let mangled = match self.cx.resolve_name(cur, &p) {
            Ok(Resolved::Local(m)) => m,
            Ok(Resolved::External(bare)) => {
                return Err(RsaError::lower(format!(
                    "turbofish call '{p}' names package fn '{bare}': turbofish on imported fns lands after D11 Step 3"
                )));
            }
            Err(e) => {
                return Err(RsaError::lower(format!("turbofish call '{p}': {e}")));
            }
        };
        let (tmodule, tname) = match self.by_mangled.get(&mangled) {
            Some((m, n)) => (m.clone(), n.clone()),
            None => {
                return Err(RsaError::lower(format!(
                    "turbofish call '{p}' does not name a function (found '{mangled}')"
                )));
            }
        };
        let template = match self.templates.get(&(tmodule.clone(), tname.clone())) {
            Some(t) => t.clone(),
            None => {
                return Err(RsaError::lower(format!(
                    "turbofish call '{p}' targets non-generic fn '{tname}': only generic fns take turbofish arguments"
                )));
            }
        };
        if tmodule != cur {
            return Err(RsaError::lower(format!(
                "turbofish call '{p}' targets generic fn '{tname}' in module '{}' from module '{}': cross-module generic calls land after D11 Step 3 (same-module only)",
                tmodule.join("::"),
                cur.join("::")
            )));
        }
        if ty_args.len() != template.generics.len() {
            return Err(RsaError::lower(format!(
                "turbofish call '{p}' has {} type argument(s) but generic fn '{tname}' takes {} type parameter(s) (arity mismatch)",
                ty_args.len(),
                template.generics.len()
            )));
        }
        let args: Vec<String> = ty_args.iter().map(|a| norm_ty(a)).collect();
        for a in &args {
            for g in &template.generics {
                if ty_mentions_ident(a, &g.name) {
                    return Err(RsaError::lower(format!(
                        "turbofish argument '{a}' names a type parameter of the callee '{tname}' itself (instantiation needs a concrete type)"
                    )));
                }
            }
        }
        self.instantiate(&tmodule, &tname, &args)
    }

    /// Rewrite every call in statements: turbofish calls become plain
    /// calls of their monomorphized instance (instantiating on
    /// demand), and plain calls to generic fns in the same module are
    /// instantiated by call-site inference (D11 Step 4, muse 41115,
    /// A2). `fn_ret` is the enclosing fn's declared return type (the
    /// expected type of a `return` position); `tail_expected` is the
    /// type the last expression statement must produce, when the
    /// statement list is itself a value (a block / branch tail);
    /// `scope` maps local names to their static types in statement
    /// order (fn parameters seed it, `let` bindings extend it).
    /// Returns the type of the last expression statement, if any.
    fn rewrite_calls_in_stmts(
        &mut self,
        stmts: &mut [Stmt],
        cur: &[String],
        fn_ret: Option<&str>,
        tail_expected: Option<&str>,
        scope: &mut HashMap<String, String>,
    ) -> RsaResult<Option<String>> {
        let mut last_ty = None;
        let n = stmts.len();
        for (i, s) in stmts.iter_mut().enumerate() {
            let exp = if i + 1 == n { tail_expected } else { None };
            last_ty = self.rewrite_calls_in_stmt(s, cur, fn_ret, exp, scope)?;
        }
        Ok(last_ty)
    }

    /// Rewrite one statement. Returns the statement's value type when
    /// the statement is an expression or a `return` (used for block
    /// tails); `let` bindings record their type in `scope` instead.
    fn rewrite_calls_in_stmt(
        &mut self,
        s: &mut Stmt,
        cur: &[String],
        fn_ret: Option<&str>,
        expr_expected: Option<&str>,
        scope: &mut HashMap<String, String>,
    ) -> RsaResult<Option<String>> {
        match s {
            Stmt::Let { name, ty, init, .. } => {
                let mut init_ty = None;
                if let Some(e) = init {
                    init_ty =
                        self.rewrite_calls_in_expr(e, cur, ty.as_deref(), fn_ret, scope)?;
                }
                if let Some(t) = ty {
                    scope.insert(name.clone(), norm_ty(t));
                } else if let Some(t) = init_ty {
                    scope.insert(name.clone(), t);
                }
                Ok(None)
            }
            Stmt::Return(e) => {
                let mut ty = None;
                if let Some(e) = e {
                    ty = self.rewrite_calls_in_expr(e, cur, fn_ret, fn_ret, scope)?;
                }
                Ok(ty)
            }
            Stmt::Expr(e) => self.rewrite_calls_in_expr(e, cur, expr_expected, fn_ret, scope),
            Stmt::Assign { target, value } => {
                self.rewrite_calls_in_expr(value, cur, None, fn_ret, scope)?;
                match target {
                    AssignTarget::Field { recv, .. } => {
                        self.rewrite_calls_in_expr(recv, cur, None, fn_ret, scope)?;
                    }
                    AssignTarget::Index { recv, idx } => {
                        self.rewrite_calls_in_expr(recv, cur, None, fn_ret, scope)?;
                        self.rewrite_calls_in_expr(idx, cur, None, fn_ret, scope)?;
                    }
                    AssignTarget::Deref(x) => {
                        self.rewrite_calls_in_expr(x, cur, None, fn_ret, scope)?;
                    }
                    AssignTarget::Path(_) => {}
                }
                Ok(None)
            }
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => Ok(None),
        }
    }

    /// Rewrite calls inside one expression, returning the expression's
    /// static type when it is directly determinable (literals, locals
    /// from `scope`, refs, casts, calls to known fns, tuples, arrays,
    /// indexing into a known `Vec` / array, struct literals).
    /// `expected` is the type the position demands, when known
    /// (annotated `let`, `return`, or a known-parameter argument
    /// position): a plain call to a generic fn may use it to infer its
    /// type arguments. No general local type environment is built:
    /// the only type facts are the ones visible while walking one fn
    /// body in statement order (see `rewrite_calls_in_stmts`).
    fn rewrite_calls_in_expr(
        &mut self,
        e: &mut Expr,
        cur: &[String],
        expected: Option<&str>,
        fn_ret: Option<&str>,
        scope: &mut HashMap<String, String>,
    ) -> RsaResult<Option<String>> {
        match e {
            Expr::Int(_) => Ok(Some("i32".to_string())),
            Expr::Bool(_) => Ok(Some("bool".to_string())),
            Expr::Char(_) => Ok(Some("char".to_string())),
            // A string literal is `&str` (Rust `&'static str`).
            Expr::Str(_) => Ok(Some("&str".to_string())),
            Expr::Path(p) => Ok(scope.get(p).cloned()),
            Expr::Call {
                func,
                ty_args,
                args,
            } => {
                if !ty_args.is_empty() {
                    let mono = self.instantiate_call(cur, func, ty_args)?;
                    *func = Box::new(Expr::Path(mono.clone()));
                    ty_args.clear();
                    self.rewrite_calls_in_expr(func, cur, None, fn_ret, scope)?;
                    for a in args.iter_mut() {
                        self.rewrite_calls_in_expr(a, cur, None, fn_ret, scope)?;
                    }
                    return Ok(self.mono_ret(cur, &mono));
                }
                // Plain call: resolve the callee to decide whether
                // inference applies and what the arguments expect.
                let path = match func.as_ref() {
                    Expr::Path(p) => Some(p.clone()),
                    _ => None,
                };
                if let Some(p) = path {
                    match self.cx.resolve_name(cur, &p) {
                        Ok(Resolved::Local(mangled)) => {
                            if let Some((tm, tn)) = self.by_mangled.get(&mangled).cloned() {
                                if let Some(template) =
                                    self.templates.get(&(tm.clone(), tn.clone())).cloned()
                                {
                                    // Generic callee in the crate:
                                    // infer from the rewritten
                                    // arguments plus this call's
                                    // expected type. (No expected types
                                    // flow into the arguments: the
                                    // callee's parameter types are not
                                    // known until the call itself is
                                    // inferred.)
                                    let mut arg_tys = Vec::with_capacity(args.len());
                                    for a in args.iter_mut() {
                                        arg_tys.push(self.rewrite_calls_in_expr(
                                            a, cur, None, fn_ret, scope,
                                        )?);
                                    }
                                    let mono = self.infer_call(
                                        cur,
                                        &p,
                                        &template,
                                        tm,
                                        tn,
                                        args.as_slice(),
                                        &arg_tys,
                                        expected,
                                    )?;
                                    *func = Box::new(Expr::Path(mono.clone()));
                                    return Ok(self.mono_ret(cur, &mono));
                                }
                                // Concrete in-crate fn: the arguments
                                // expect the declared parameter types.
                                let params = self.cx.fn_params(&mangled).unwrap_or_default();
                                let ret = self.cx.fn_ret(&mangled).and_then(|r| r);
                                for (i, a) in args.iter_mut().enumerate() {
                                    let exp = params.get(i).map(|s| s.as_str());
                                    self.rewrite_calls_in_expr(a, cur, exp, fn_ret, scope)?;
                                }
                                self.rewrite_calls_in_expr(func, cur, None, fn_ret, scope)?;
                                return Ok(ret);
                            }
                            // Resolves to a non-fn item (a struct/enum
                            // constructor): rewrite the arguments
                            // plainly; the type is not tracked here.
                            for a in args.iter_mut() {
                                self.rewrite_calls_in_expr(a, cur, None, fn_ret, scope)?;
                            }
                            self.rewrite_calls_in_expr(func, cur, None, fn_ret, scope)?;
                            Ok(None)
                        }
                        Ok(Resolved::External(bare)) => {
                            // Package fn: argument positions expect the
                            // declared parameter types, when scanned.
                            let params = self.cx.external_fn_params(&bare).unwrap_or_default();
                            for (i, a) in args.iter_mut().enumerate() {
                                let exp = params.get(i).map(|s| s.as_str());
                                self.rewrite_calls_in_expr(a, cur, exp, fn_ret, scope)?;
                            }
                            self.rewrite_calls_in_expr(func, cur, None, fn_ret, scope)?;
                            Ok(None)
                        }
                        Err(_) => {
                            // Only an exact local struct's derived
                            // constructor can use this fallback. Ordinary
                            // module functions above keep their resolution.
                            if let Some((name, fields)) = self.cx.local_derived_default(cur, &p) {
                                if !self.in_progress.is_empty() {
                                    return Err(RsaError::lower(format!(
                                        "derived `Default` call '{p}' in a generic function is outside this subset"
                                    )));
                                }
                                if !args.is_empty() {
                                    return Err(RsaError::lower(format!(
                                        "derived `Default` call '{p}' takes 0 arguments, found {} (rustc E0061)",
                                        args.len()
                                    )));
                                }
                                *e = Expr::StructLit { name: name.clone(), fields: fields.to_vec() };
                                return Ok(Some(name));
                            }
                            // Unresolved callee: rewrite the arguments
                            // plainly and leave the call for lowering
                            // to reject.
                            for a in args.iter_mut() {
                                self.rewrite_calls_in_expr(a, cur, None, fn_ret, scope)?;
                            }
                            self.rewrite_calls_in_expr(func, cur, None, fn_ret, scope)?;
                            Ok(None)
                        }
                    }
                } else {
                    // Non-path callee (e.g. a call through a value):
                    // rewrite everything plainly.
                    self.rewrite_calls_in_expr(func, cur, None, fn_ret, scope)?;
                    for a in args.iter_mut() {
                        self.rewrite_calls_in_expr(a, cur, None, fn_ret, scope)?;
                    }
                    Ok(None)
                }
            }
            Expr::MethodCall { recv, args, .. } => {
                self.rewrite_calls_in_expr(recv, cur, None, fn_ret, scope)?;
                for a in args.iter_mut() {
                    self.rewrite_calls_in_expr(a, cur, None, fn_ret, scope)?;
                }
                // No method return-type table in this step; a method
                // call yields no inference fact (D11-L17).
                Ok(None)
            }
            Expr::Field { recv, .. } => {
                self.rewrite_calls_in_expr(recv, cur, None, fn_ret, scope)?;
                Ok(None)
            }
            Expr::Index { recv, idx } => {
                let recv_ty = self.rewrite_calls_in_expr(recv, cur, None, fn_ret, scope)?;
                self.rewrite_calls_in_expr(idx, cur, None, fn_ret, scope)?;
                // `v[i]` is the element type of a `Vec<T>` / `[T; N]`
                // (through one borrow, for `(&v)[i]`).
                Ok(recv_ty.and_then(|t| {
                    let n = norm_ty(&t);
                    let n = strip_borrow(&n).map(|(_, i)| i.to_string()).unwrap_or(n);
                    if let Some((base, args)) = split_generic(&n) {
                        if base == "Vec" && args.len() == 1 {
                            return Some(args[0].clone());
                        }
                    }
                    split_array_ty(&n).map(|(elem, _)| elem)
                }))
            }
            Expr::Ref { mutable, inner } => {
                // `&e` with expected `&U` expects `U` from `e`.
                let inner_exp = expected
                    .map(norm_ty)
                    .and_then(|e| strip_borrow(&e).map(|(_, i)| i.to_string()));
                let it =
                    self.rewrite_calls_in_expr(inner, cur, inner_exp.as_deref(), fn_ret, scope)?;
                Ok(it.map(|t| {
                    if *mutable {
                        norm_ty(&format!("&mut {t}"))
                    } else {
                        norm_ty(&format!("&{t}"))
                    }
                }))
            }
            Expr::Deref(inner) => {
                // `*e` with expected `T` expects `&T` from `e`.
                let inner_exp = expected.map(|e| format!("&{e}"));
                let it =
                    self.rewrite_calls_in_expr(inner, cur, inner_exp.as_deref(), fn_ret, scope)?;
                Ok(it.and_then(|t| {
                    let n = norm_ty(&t);
                    strip_borrow(&n).map(|(_, i)| i.to_string())
                }))
            }
            Expr::Unary(_, inner) | Expr::Try(inner) => {
                self.rewrite_calls_in_expr(inner, cur, None, fn_ret, scope)?;
                Ok(None)
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.rewrite_calls_in_expr(l, cur, None, fn_ret, scope)?;
                self.rewrite_calls_in_expr(r, cur, None, fn_ret, scope)?;
                Ok(None)
            }
            Expr::Cast(inner, ty) => {
                self.rewrite_calls_in_expr(inner, cur, None, fn_ret, scope)?;
                Ok(Some(norm_ty(ty)))
            }
            Expr::Block(stmts) => {
                let mut inner_scope = scope.clone();
                let ty = self.rewrite_calls_in_stmts(stmts, cur, fn_ret, expected, &mut inner_scope)?;
                Ok(ty)
            }
            Expr::If { cond, then, els } => {
                self.rewrite_calls_in_expr(cond, cur, None, fn_ret, scope)?;
                let mut then_scope = scope.clone();
                let then_ty = self.rewrite_calls_in_stmts(then, cur, fn_ret, expected, &mut then_scope)?;
                let mut else_ty = None;
                if let Some(els) = els {
                    let mut else_scope = scope.clone();
                    else_ty = self.rewrite_calls_in_expr(els, cur, expected, fn_ret, &mut else_scope)?;
                }
                Ok(match (then_ty, else_ty) {
                    (Some(a), Some(b)) if a == b => Some(a),
                    _ => None,
                })
            }
            Expr::Loop(stmts) => {
                let mut inner_scope = scope.clone();
                self.rewrite_calls_in_stmts(stmts, cur, fn_ret, None, &mut inner_scope)?;
                Ok(None)
            }
            Expr::While { cond, body } => {
                self.rewrite_calls_in_expr(cond, cur, None, fn_ret, scope)?;
                let mut inner_scope = scope.clone();
                self.rewrite_calls_in_stmts(body, cur, fn_ret, None, &mut inner_scope)?;
                Ok(None)
            }
            Expr::For { var, iter, body, .. } => {
                let iter_ty = self.rewrite_calls_in_expr(iter, cur, None, fn_ret, scope)?;
                let mut inner_scope = scope.clone();
                if let Some(t) = iter_ty {
                    let n = norm_ty(&t);
                    let n = strip_borrow(&n).map(|(_, i)| i.to_string()).unwrap_or(n);
                    if let Some((base, args)) = split_generic(&n) {
                        if base == "Vec" && args.len() == 1 {
                            inner_scope.insert(var.clone(), args[0].clone());
                        }
                    } else if let Some((elem, _)) = split_array_ty(&n) {
                        inner_scope.insert(var.clone(), elem);
                    }
                }
                self.rewrite_calls_in_stmts(body, cur, fn_ret, None, &mut inner_scope)?;
                Ok(None)
            }
            Expr::Match { scrutinee, arms } => {
                self.rewrite_calls_in_expr(scrutinee, cur, None, fn_ret, scope)?;
                let mut arm_tys: Vec<Option<String>> = Vec::new();
                for arm in arms {
                    let mut arm_scope = scope.clone();
                    let stmts_ty = self.rewrite_calls_in_stmts(
                        &mut arm.stmts,
                        cur,
                        fn_ret,
                        expected,
                        &mut arm_scope,
                    )?;
                    let tail_ty = match &mut arm.tail {
                        Some(t) => {
                            self.rewrite_calls_in_expr(t, cur, expected, fn_ret, &mut arm_scope)?
                        }
                        None => None,
                    };
                    arm_tys.push(tail_ty.or(stmts_ty));
                }
                let mut it = arm_tys.into_iter();
                let first = it.next().unwrap_or(None);
                Ok(match first {
                    Some(t) if it.all(|x| x.as_deref() == Some(t.as_str())) => Some(t),
                    _ => None,
                })
            }
            Expr::StructLit { name, fields } => {
                for (_, v) in fields {
                    self.rewrite_calls_in_expr(v, cur, None, fn_ret, scope)?;
                }
                Ok(Some(name.clone()))
            }
            Expr::BuiltinPrint { name, args } => {
                for a in args.iter_mut() {
                    self.rewrite_calls_in_expr(a, cur, None, fn_ret, scope)?;
                }
                Ok(if name.as_str() == "format" {
                    Some("String".to_string())
                } else {
                    None
                })
            }
            Expr::Tuple(es) => {
                let mut tys = Vec::with_capacity(es.len());
                for x in es.iter_mut() {
                    tys.push(self.rewrite_calls_in_expr(x, cur, None, fn_ret, scope)?);
                }
                if tys.iter().all(|t| t.is_some()) {
                    let inner: Vec<String> = tys.into_iter().map(|t| t.unwrap()).collect();
                    Ok(Some(format!("({})", inner.join(", "))))
                } else {
                    Ok(None)
                }
            }
            Expr::Array(es) => {
                let mut tys = Vec::with_capacity(es.len());
                for x in es.iter_mut() {
                    tys.push(self.rewrite_calls_in_expr(x, cur, None, fn_ret, scope)?);
                }
                let first = tys.first().cloned().flatten();
                match first {
                    Some(t)
                        if !tys.is_empty()
                            && tys.iter().all(|x| x.as_deref() == Some(t.as_str())) =>
                    {
                        Ok(Some(format!("[{}; {}]", t, tys.len())))
                    }
                    _ => Ok(None),
                }
            }
        }
    }
}

/// Monomorphize a crate: instantiate every generic fn named by a
/// turbofish call site, or by an inferable plain call (D11 Step 4,
/// muse 41115, A2), in the same module; rewrite the call sites, drop
/// instantiated templates and append the monomorphized fns.
/// A crate with no generic calls comes back unchanged.
fn monomorphize(krate: &Crate, cx: &Cx) -> RsaResult<Crate> {
    let mut st = MonoState::new(krate, cx);
    let mut out = krate.clone();
    // Seed: every non-generic fn body may hold turbofish calls.
    // Generic templates are not seeded; their bodies are walked when
    // (and only when) they are instantiated, after substitution.
    for mi in 0..out.modules.len() {
        let cur = out.modules[mi].path.clone();
        for fi in 0..out.modules[mi].items.len() {
            let is_plain =
                matches!(&out.modules[mi].items[fi], Item::Fn(f) if f.generics.is_empty());
            if !is_plain {
                continue;
            }
            let mut f = match &out.modules[mi].items[fi] {
                Item::Fn(f) => f.clone(),
                _ => unreachable!(),
            };
            // D11 Step 4: seed the walk scope with the fn's parameter
            // types and pass its return type for `return` positions.
            let mut scope: HashMap<String, String> = HashMap::new();
            for p in &f.params {
                scope.insert(p.name.clone(), norm_ty(&p.ty));
            }
            let fn_ret = f.ret.clone();
            st.rewrite_calls_in_stmts(&mut f.body, &cur, fn_ret.as_deref(), None, &mut scope)?;
            out.modules[mi].items[fi] = Item::Fn(f);
        }
    }
    for (module, name) in st.instantiated_templates() {
        if let Some(m) = out.modules.iter_mut().find(|m| m.path == module) {
            m.items.retain(|it| !matches!(it, Item::Fn(f) if f.name == name));
        }
    }
    for (module, f) in st.monos {
        if let Some(m) = out.modules.iter_mut().find(|m| m.path == module) {
            m.items.push(Item::Fn(f));
        }
    }
    Ok(out)
}

/// Flat SLA name for an item: root items keep their name, module
/// items get `mod__sub__name`. SLA has one flat namespace, so this
/// mangling is what keeps modules from colliding.
fn mangle(module: &[String], name: &str) -> String {
    if module.is_empty() {
        name.to_string()
    } else {
        format!("{}__{name}", module.join("__"))
    }
}

/// What a resolved name refers to.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Resolved {
    /// An in-crate item, by mangled flat name.
    Local(String),
    /// A symbol from an SLA package: used bare (SLA imports are flat).
    External(String),
}

/// What a `use` alias points at.
#[derive(Debug, Clone, PartialEq, Eq)]
enum AliasTarget {
    /// An in-crate item: (module path, item name).
    Item(Vec<String>, String),
    /// An in-crate module path.
    Module(Vec<String>),
    /// A bare SLA symbol from a package.
    External(String),
    /// A package module: (package, module segments). Its items are
    /// resolved through `Crate::pkg_symbols`.
    PkgModule(String, Vec<String>),
}

/// Segment-resolution result, before it is flattened to `Resolved`.
#[derive(Debug, Clone)]
enum SegTarget {
    Module(Vec<String>),
    Item(Vec<String>, String),
    External(String),
    PkgModule(String, Vec<String>),
}

impl AliasTarget {
    fn into_seg(self) -> SegTarget {
        match self {
            AliasTarget::Item(m, n) => SegTarget::Item(m, n),
            AliasTarget::Module(m) => SegTarget::Module(m),
            AliasTarget::External(b) => SegTarget::External(b),
            AliasTarget::PkgModule(p, s) => SegTarget::PkgModule(p, s),
        }
    }
}

/// One registered in-crate item.
#[derive(Debug, Clone)]
struct ItemInfo {
    kind: Kind,
    mangled: String,
    vis: Vis,
    /// Declared return type (fns only; None means unit).
    ret: Option<String>,
    /// Declared parameter types, in order (fns only; S05 fix, muse
    /// 34483: call-site String->Str view coercion needs the callee's
    /// parameter types at lowering time).
    params: Vec<String>,
    /// Field names (structs only).
    fields: Vec<String>,
    /// Field types, parallel to `fields` (structs only; S06 fix,
    /// muse 35183: struct-literal String->Str view coercion needs
    /// the field types at lowering time).
    field_tys: Vec<String>,
    /// Desugar batch (muse 35798): true for a tuple struct; its
    /// `fields` are then the synthetic `__tuple_N` names.
    tuple: bool,
    /// Enum variants: (variant name, payload types) (enums only;
    /// S06 fix: variant-payload coercion needs the payload types).
    variants: Vec<(String, Vec<String>)>,
    source_unit_enum: bool,
}

pub(crate) struct SourceUnitEnum<'a> {
    pub(crate) identity: (Vec<String>, String),
    variants: &'a [(String, Vec<String>)],
}

impl SourceUnitEnum<'_> {
    pub(crate) fn variants(&self) -> impl Iterator<Item = &str> {
        self.variants.iter().map(|(name, _)| name.as_str())
    }
}

/// The one precise terminal call and its already resolved source
/// function item. Keep the original statements through every check;
/// this metadata is not a runtime callable value or a local type.
pub(crate) struct LocalItemCall {
    binding: String,
    item: String,
    target: String,
    params: Vec<String>,
}

struct LocalItemCallSyntax<'a> {
    prefix: &'a [Stmt],
    binding: &'a str,
    item: &'a str,
    args: &'a [Expr],
}

fn local_item_call_syntax(stmts: &[Stmt]) -> Option<LocalItemCallSyntax<'_>> {
    let [
        prefix @ ..,
        Stmt::Let { name, ty: None, mutable: false, init: Some(Expr::Path(item)) },
        Stmt::Expr(Expr::Call { func, ty_args, args }),
    ] = stmts else {
        return None;
    };
    (ty_args.is_empty() && matches!(func.as_ref(), Expr::Path(path) if path == name))
        .then_some(LocalItemCallSyntax { prefix, binding: name, item, args })
}

impl LocalItemCall {
    /// Ensure visitors have not changed the witness or introduced a
    /// reference to the unmaterialized source value. No other
    /// statements may be elided by this optimization.
    pub(crate) fn checked_args<'a>(&self, stmts: &'a [Stmt]) -> RsaResult<&'a [Expr]> {
        let Some(call) = local_item_call_syntax(stmts) else {
            return Err(RsaError::lower("checked local function item call lost its terminal statement pair"));
        };
        if call.binding != self.binding || call.item != self.item
            || call.prefix.iter().any(|s| stmt_uses_name(s, call.binding))
            || call.args.iter().any(|e| expr_uses_name(e, call.binding))
        {
            return Err(RsaError::lower("checked local function item call changed its source binding or uses"));
        }
        Ok(call.args)
    }

    pub(crate) fn arity(&self) -> usize {
        self.params.len()
    }

    pub(crate) fn forbids_write(&self, name: &str) -> bool {
        name == self.binding || name == self.item
    }
}

/// A closed aggregate use, not a target representation. Only
/// the separately stored i32 elements survive the source declaration.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FixedScalarKind {
    Array,
    Tuple,
}

impl FixedScalarKind {
    fn description(self) -> &'static str {
        match self {
            Self::Array => "fixed local array",
            Self::Tuple => "fixed local tuple",
        }
    }

    fn slot_prefix(self) -> &'static str {
        match self {
            Self::Array => "__rsa_fixed_array_slot",
            Self::Tuple => "__rsa_fixed_tuple_slot",
        }
    }
}

pub(crate) struct FixedScalarLocal {
    pub(crate) name: String,
    kind: FixedScalarKind,
    slots: Vec<String>,
}

fn fixed_scalar_initializer<'a>(
    mutable: bool, ty: Option<&str>, init: Option<&'a Expr>,
) -> Option<(FixedScalarKind, &'a [Expr])> {
    if mutable {
        return None;
    }
    let ty = ty?;
    if let Some(Expr::Tuple(elements)) = init {
        return (elements.len() == 2
            && (ty.split_whitespace().eq(["(", "i32", ",", "i32", ")"])
                || ty.split_whitespace().eq(["(", "i32", ",", "i32", ",", ")"])))
            .then_some((FixedScalarKind::Tuple, elements));
    }
    let Some(Expr::Array(elements)) = init else { return None };
    let extent = if ty.split_whitespace().eq(["[", "i32", ";", "2", "]"]) {
        2
    } else if ty.split_whitespace().eq(["[", "i32", ";", "3", "]"]) {
        3
    } else {
        return None;
    };
    (elements.len() == extent).then_some((FixedScalarKind::Array, elements))
}

impl FixedScalarLocal {
    pub(crate) fn kind_description(&self) -> &'static str {
        self.kind.description()
    }

    pub(crate) fn initialized_elements<'a>(
        &self, mutable: bool, ty: Option<&str>, init: Option<&'a Expr>,
    ) -> RsaResult<&'a [Expr]> {
        fixed_scalar_initializer(mutable, ty, init)
            .filter(|(kind, elements)| *kind == self.kind && elements.len() == self.slots.len())
            .map(|(_, elements)| elements)
            .ok_or_else(|| RsaError::lower(format!(
                "checked {} lost its proved scalar extent", self.kind_description()
            )))
    }

    pub(crate) fn forbids_write(&self, name: &str) -> bool {
        name == self.name || self.slots.iter().any(|slot| slot == name)
    }

    fn has_direct_receiver(&self, recv: &Expr) -> bool {
        matches!(recv, Expr::Path(name) if name == &self.name)
    }

    fn projection(&self, expr: &Expr) -> Option<usize> {
        match expr {
            Expr::Index { recv, idx } if self.has_direct_receiver(recv) => self.index_literal(idx),
            Expr::Field { recv, name } => self.tuple_field(recv, name),
            _ => None,
        }
    }

    pub(crate) fn tuple_field(&self, recv: &Expr, name: &str) -> Option<usize> {
        if self.kind != FixedScalarKind::Tuple || !self.has_direct_receiver(recv) {
            return None;
        }
        // The pre-check excludes alternate source spellings that
        // can produce these same legacy field names.
        match name {
            "__tuple_0" => Some(0),
            "__tuple_1" => Some(1),
            _ => None,
        }
    }

    fn index_literal(&self, idx: &Expr) -> Option<usize> {
        if self.kind != FixedScalarKind::Array {
            return None;
        }
        let index = match idx {
            Expr::Int(s) if matches!(s.as_str(), "0" | "0usize") => 0,
            Expr::Int(s) if matches!(s.as_str(), "1" | "1usize") => 1,
            Expr::Int(s) if matches!(s.as_str(), "2" | "2usize") => 2,
            _ => return None,
        };
        (index < self.slots.len()).then_some(index)
    }

    fn verify_use_closure(&self, f: &FnItem, formatted: bool) -> RsaResult<()> {
        let err = |reason: &str| RsaError::lower(format!("{} `{}` {reason}",
            self.kind_description(), self.name));
        if self.kind == FixedScalarKind::Tuple && f.has_tuple_projection_lookalike {
            return Err(err("requires the exact numeric field tokens .0 or .1, not a named or alternate spelling"));
        }
        let mut declarations = f.body.iter().enumerate().filter(|(_, st)| {
            matches!(st, Stmt::Let { name, .. } if name == &self.name)
        });
        let Some((start, Stmt::Let { mutable, ty, init, .. })) = declarations.next() else {
            return Err(err("lost its original declaration"));
        };
        let elements = self.initialized_elements(*mutable, ty.as_deref(), init.as_ref())?;
        if !formatted && elements.iter().any(|element| match element {
            Expr::Call { func, args, ty_args } => !args.is_empty() || !ty_args.is_empty()
                || !matches!(func.as_ref(), Expr::Path(path) if ordinary_unit_tail_call_path(path)),
            _ => false,
        }) {
            return Err(err("needs ordinary zero-argument scalar element calls"));
        }
        if declarations.next().is_some() {
            return Err(err("needs a fresh nonconflicting binding"));
        }
        if f.body[..start].iter().any(|s| stmt_uses_name(s, &self.name))
            || elements.iter().any(|e| expr_uses_name(e, &self.name))
        {
            return Err(err("cannot be read before its declaration"));
        }
        let selectors = match (self.kind, self.slots.len()) {
            (FixedScalarKind::Tuple, _) => "field .0 or .1",
            (FixedScalarKind::Array, 2) => "index 0 or 1",
            (FixedScalarKind::Array, _) => "index 0, 1 or 2",
        };
        let invalid = || err(&format!(
            "needs direct reads at {selectors} in a println! argument or an explicitly typed i32 initializer"
        ));
        let mut reads = 0;
        let suffix = &f.body[start + 1..];
        for (position, stmt) in suffix.iter().enumerate() {
            if !stmt_uses_name(stmt, &self.name) {
                continue;
            }
            match stmt {
                Stmt::Let { name, mutable: false, ty: Some(ty), init: Some(init) }
                    if ty == "i32" && self.projection(init).is_some() =>
                {
                    if self.kind == FixedScalarKind::Tuple {
                        // This source binding is emitted normally,
                        // unlike the aggregate's private slots. The
                        // existing scalar checker rejects earlier
                        // collisions; also exclude later redeclarations.
                        let mut later = HashSet::new();
                        collect_locals_stmts(&suffix[position + 1..], &mut later);
                        if later.contains(name) {
                            return Err(err(&format!("read result `{name}` needs a fresh local")));
                        }
                    }
                    reads += 1;
                }
                Stmt::Expr(Expr::BuiltinPrint { name, args }) if name == "println" => {
                    // The existing formatter nests actual operands in
                    // format after it resolves holes. Re-check the
                    // resulting source references to catch bare names,
                    // including named captures invisible in raw text.
                    let args = if formatted {
                        let [Expr::Str(_), Expr::BuiltinPrint { name, args }] = args.as_slice() else {
                            return Err(invalid());
                        };
                        if name != "format" {
                            return Err(invalid());
                        }
                        args
                    } else {
                        args
                    };
                    let [Expr::Str(_), operands @ ..] = args.as_slice() else { return Err(invalid()) };
                    for arg in operands.iter().filter(|arg| expr_uses_name(arg, &self.name)) {
                        if self.projection(arg).is_none() {
                            return Err(invalid());
                        }
                        reads += 1;
                    }
                }
                _ => return Err(invalid()),
            }
        }
        if reads == 0 {
            return Err(err("needs at least one direct read"));
        }
        Ok(())
    }
}

/// Definition-site view of a struct, resolved by the same namespace walk
/// that lowering uses. Keep the declaring module alongside the field types:
/// an alias in that module must not be rebound at an initializer's call site.
pub(crate) struct SourceStruct<'a> {
    pub(crate) module: Vec<String>,
    pub(crate) name: String,
    pub(crate) tuple: bool,
    info: &'a ItemInfo,
}

impl SourceStruct<'_> {
    pub(crate) fn fields(&self) -> impl Iterator<Item = (&str, &str)> {
        self.info
            .fields
            .iter()
            .zip(&self.info.field_tys)
            .map(|(name, ty)| (name.as_str(), ty.as_str()))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    Fn,
    Struct,
    Enum,
}

/// Lowering context: the crate's symbol tables plus the feature
/// scan flags. Built once by `Cx::build`, then read-only.
pub(crate) struct Cx {
    uses_print: bool,
    uses_format: bool,
    uses_args: bool,
    uses_option: bool,
    uses_result: bool,
    uses_vec: bool,
    /// Set when a Str == Str / != comparison lowers to `str_equal`
    /// (S07 fix, muse 34135): `sla_std/str.sla` must be imported.
    uses_str: bool,
    /// Set when a String->Str view is emitted (S05 fix, muse 34483):
    /// `sa_std/string.sa` must be imported for the STR_PTR/STR_LEN
    /// macros (and `sla_std/str.sla` for the `Str` struct itself).
    uses_str_view: bool,
    /// Set when a wrap-string extern is called (D-IMPL-3 N03, muse
    /// 42420): `sla_std/wrap/string.sla` must be imported
    /// (`sla_string_index_of` for `.contains()`).
    uses_str_wrap: bool,
    /// Set when `.trim()` is used (D-IMPL-3 N04a, muse 42420): the
    /// guarded helper `rsa_str_trim_guarded` must be emitted (see
    /// `TRIM_HELPER`).
    uses_trim: bool,
    /// Set when a `.split()` with a single-rune separator is used
    /// (D-IMPL-4, muse 42833): the desugar helper
    /// `rsa_str_split_collect` must be emitted (see `SPLIT_HELPER`).
    /// D-IMPL-4-G1 (muse 43115): the single-rune arm only — a
    /// multi-rune separator sets `uses_split_multi` instead, so a
    /// multi-only file does not carry the unused single helper.
    uses_split: bool,
    /// Set when a `.split()` with a multi-rune literal separator is
    /// used (D-IMPL-4-G1, muse 43115): the `index_of` helper
    /// `rsa_str_split_collect_multi` must be emitted (see
    /// `SPLIT_HELPER_MULTI`).
    uses_split_multi: bool,
    /// Set when a `.split()` with an empty literal separator is used
    /// (D-IMPL-4-G2, muse 43115): the per-rune helper
    /// `rsa_str_split_collect_empty` must be emitted (see
    /// `SPLIT_HELPER_EMPTY`).
    uses_split_empty: bool,
    /// Cluster 6 (muse 44477/44585): a radix (`{:x}`/`{:X}`/`{:b}`/
    /// `{:o}`) or a width on an integer lowers to `rsa_fmt_int_base`
    /// (see `FMT_INT_BASE_HELPER`).
    uses_fmt_int: bool,
    /// Cluster 6: a width on a string/bool lowers to
    /// `rsa_fmt_pad_string` (see `FMT_PAD_STRING_HELPER`).
    uses_fmt_pad_string: bool,
    /// Cluster 6: `{:?}` on a string lowers to `rsa_debug_string`
    /// (see `FMT_DEBUG_STRING_HELPER`).
    uses_fmt_debug_string: bool,
    /// Cluster 7 (muse 44732, extended muse 44811): an integer
    /// `/` lowers to the per-width `rsa_div_raw_i{bits}` /
    /// `rsa_div_raw_u` panic helpers (see `arith_div_helper`).
    uses_arith_div: bool,
    /// Cluster 7: an integer `%` lowers to the per-width
    /// `rsa_rem_raw_i{bits}` / `rsa_rem_raw_u` panic helpers (see
    /// `arith_rem_helper`).
    uses_arith_rem: bool,
    /// Cluster 8 (muse 44846): the local-type map and module path
    /// of the fn currently being scanned — a char argument to
    /// println!/format! lowers to `str_from_rune` (str.sla), so the
    /// scan sets `uses_str` for it. Scratch for one `scan_fn` call
    /// only.
    scan_tys: HashMap<String, String>,
    scan_cur: Vec<String>,
    /// (module path, item name) -> info. Fns, structs and enums share
    /// one table: SLA has a single flat namespace, so a fn and a
    /// struct with the same mangled name would collide there.
    items: HashMap<(Vec<String>, String), ItemInfo>,
    /// External (package-imported) fn parameter types, by bare fn
    /// name (S06 fix, muse 35183): scanned from the package `.sla`
    /// declarations by the driver, translated to .rsa spellings.
    /// SLA has a flat namespace, so a bare name identifies the fn;
    /// two packages exporting the same name with different
    /// signatures are a loud error at build time.
    external_fn_params: HashMap<String, Vec<String>>,
    /// D8 (muse 37928): per-function summaries, keyed by mangled flat
    /// name. Computed once in `emit_sla_crate` after the scan pass
    /// (see `compute_fn_summaries`); consumed by the call-result-borrow
    /// precheck in `desugar_borrows` and by the summary unit tests.
    /// Only the precheck consumes a summary in D8; the other fields
    /// are computed for D9-D11.
    fn_summaries: HashMap<String, FnSummary>,
    /// Module path -> visibility of the `mod` declaration (`[]` is
    /// the crate root and is always visible).
    mod_vis: HashMap<Vec<String>, Vis>,
    /// Module path -> alias -> target (built by fixpoint over uses).
    aliases: HashMap<Vec<String>, HashMap<String, AliasTarget>>,
    /// D11 Step 2 (muse 41011/41012): (module path, alias name) ->
    /// target type string for `type Name = Target;`. Same-module
    /// aliases only in v1; `map_ty` expands them (depth-guarded)
    /// before name resolution.
    type_aliases: HashMap<(Vec<String>, String), String>,
    /// Primitive spellings that are not ambiguous in the source type namespace.
    source_scalars: HashMap<Vec<String>, HashSet<&'static str>>,
    /// Source primitive f64 is proved separately so integer/bool
    /// scalar parameter and control proofs do not gain float cases.
    source_f64: HashSet<Vec<String>>,
    /// Modules where the three written Option prelude names do not
    /// resolve to an in-crate item, alias, or external binding.
    source_option_prelude: HashSet<Vec<String>>,
    /// Subset where Vec, String and the literal format macro also
    /// have no competing source items, imports or package names.
    pop_string_prelude: HashSet<Vec<String>>,
    /// Exact authored non-generic unit functions with checked scalar
    /// parameter spellings, carried across concrete function rewriting.
    source_scalar_unit_tail_fns: HashSet<String>,
    /// Terminal local-item alias calls certified in the authored AST,
    /// indexed by their own concrete caller, never by a bare alias.
    local_item_calls: HashMap<String, LocalItemCall>,
    /// Closed aggregate declarations certified in the authored function.
    /// Their staged scalar slots never enter source name resolution.
    fixed_scalar_locals: HashMap<String, FixedScalarLocal>,
    /// Only the certified local declarations can emit f64; ordinary
    /// parameter/type/ABI mapping remains unchanged.
    f64_locals: HashMap<String, crate::finite_f64::Locals>,
    f64_printer: Option<String>,
    /// Authored local declarations needing scalar initializer staging.
    /// The record itself uses the existing nominal declaration and layout.
    ordered_named_locals: HashMap<String, HashSet<String>>,
    /// Checked scalar defaults, keyed by the exact structure declaration.
    derived_defaults: HashMap<(Vec<String>, String), Vec<(String, Expr)>>,
    /// (module path, re-exported name) -> target. `pub use` in a
    /// module makes the alias visible as `module::name` elsewhere.
    reexports: HashMap<(Vec<String>, String), AliasTarget>,
    /// Workspace-internal @imports to emit (`<pkg>/<mod>.sla`).
    pkg_imports: Vec<String>,
    /// Package name -> package (from the driver).
    packages: HashMap<String, crate::driver::Package>,
    /// (package, module segments) -> scanned fn declarations
    /// (from driver).
    pkg_symbols: HashMap<(String, Vec<String>), Vec<crate::driver::SlaFnSig>>,
}

/// Segment-resolution failure: `Retry` means an alias that may appear
/// in a later fixpoint round was missing; `Hard` is a loud error.
enum SegFail {
    Retry,
    Hard(RsaError),
}

impl SegFail {
    fn hard(msg: String) -> SegFail {
        SegFail::Hard(RsaError::lower(msg))
    }
}

/// Alias resolution outcome while building `Cx`.
enum UseResolve {
    Done(AliasTarget),
    /// `use rsa_std::...` — validated, no alias needed.
    Ignored,
    Retry,
}

impl Cx {
    fn build(krate: &Crate) -> RsaResult<Cx> {
        let mut cx = Cx {
            uses_print: false,
            uses_format: false,
            uses_args: false,
            uses_option: false,
            uses_result: false,
            uses_vec: false,
            uses_str: false,
            uses_str_view: false,
            uses_str_wrap: false,
            uses_trim: false,
            uses_split: false,
            uses_split_multi: false,
            uses_split_empty: false,
            uses_fmt_int: false,
            uses_fmt_pad_string: false,
            uses_fmt_debug_string: false,
            uses_arith_div: false,
            uses_arith_rem: false,
            scan_tys: HashMap::new(),
            scan_cur: Vec::new(),
            items: HashMap::new(),
            mod_vis: HashMap::new(),
            aliases: HashMap::new(),
            type_aliases: HashMap::new(),
            source_scalars: HashMap::new(),
            source_f64: HashSet::new(),
            source_option_prelude: HashSet::new(),
            pop_string_prelude: HashSet::new(),
            source_scalar_unit_tail_fns: HashSet::new(),
            local_item_calls: HashMap::new(),
            fixed_scalar_locals: HashMap::new(),
            f64_locals: HashMap::new(),
            f64_printer: None,
            ordered_named_locals: HashMap::new(),
            derived_defaults: HashMap::new(),
            reexports: HashMap::new(),
            pkg_imports: Vec::new(),
            packages: krate
                .packages
                .iter()
                .map(|p| (p.name.clone(), p.clone()))
                .collect(),
            pkg_symbols: krate.pkg_symbols.clone(),
            external_fn_params: HashMap::new(),
            fn_summaries: HashMap::new(),
        };
        // S06 fix (muse 35183): index external fn parameter types
        // by bare name, so call sites can coerce String->Str for
        // imported fns the same way they do for in-crate fns.
        for ((pkg, msegs), fns) in &krate.pkg_symbols {
            for sig in fns {
                if let Some(params) = &sig.params {
                    match cx.external_fn_params.get(&sig.name) {
                        Some(prev) if prev != params => {
                            return Err(RsaError::lower(format!(
                                "external fn '{}' is declared with conflicting parameter types in package '{pkg}' module '{}' ({} vs {})",
                                sig.name,
                                msegs.join("::"),
                                prev.join(", "),
                                params.join(", ")
                            )));
                        }
                        _ => {
                            cx.external_fn_params
                                .insert(sig.name.clone(), params.clone());
                        }
                    }
                }
            }
        }
        cx.mod_vis.insert(Vec::new(), Vis::Pub);
        // Pass 1: register modules and items.
        for m in &krate.modules {
            for item in &m.items {
                match item {
                    Item::Mod { name, vis, .. } => {
                        let mut p = m.path.clone();
                        p.push(name.clone());
                        if cx.mod_vis.insert(p.clone(), *vis).is_some() {
                            return Err(RsaError::lower(format!(
                                "duplicate module '{}'",
                                p.join("::")
                            )));
                        }
                    }
                    Item::Fn(f) => {
                        cx.register_item(
                            &m.path,
                            &f.name,
                            f.vis,
                            Kind::Fn,
                            f.ret.clone(),
                            f.params.iter().map(|p| p.ty.clone()).collect(),
                            Vec::new(),
                            Vec::new(),
                            false,
                            Vec::new(),
                            false,
                        )?;
                    }
                    Item::Struct {
                        name,
                        fields,
                        tuple,
                        vis,
                        ..
                    } => {
                        cx.register_item(
                            &m.path,
                            name,
                            *vis,
                            Kind::Struct,
                            None,
                            Vec::new(),
                            fields.iter().map(|(f, _)| f.clone()).collect(),
                            fields.iter().map(|(_, t)| t.clone()).collect(),
                            *tuple,
                            Vec::new(),
                            false,
                        )?;
                    }
                    Item::Enum {
                        name,
                        variants,
                        vis,
                        ..
                    } => {
                        let mut seen_variants = HashSet::new();
                        let source_unit_enum = variants.iter()
                            .all(|v| !v.tuple && seen_variants.insert(&v.name));
                        cx.register_item(
                            &m.path,
                            name,
                            *vis,
                            Kind::Enum,
                            None,
                            Vec::new(),
                            Vec::new(),
                            Vec::new(),
                            false,
                            variants
                                .iter()
                                .map(|v| (v.name.clone(), v.payload.clone()))
                                .collect(),
                            source_unit_enum,
                        )?;
                    }
                    Item::TypeAlias { name, target, .. } => {
                        cx.register_type_alias(&m.path, name, target)?;
                    }
                    _ => {}
                }
            }
        }
        // `main` must live in the crate root: the exit-code contract
        // is `main() -> i32`.
        for ((module, name), info) in &cx.items {
            if info.kind == Kind::Fn && name == "main" && !module.is_empty() {
                return Err(RsaError::lower(format!(
                    "fn 'main' must be in the crate root, not in module '{}'",
                    module.join("::")
                )));
            }
        }
        // Pass 2: fixpoint over `use` items. Each round registers the
        // aliases whose targets resolve; aliases may chain through
        // other aliases (`use a::b; use b::c;`), so repeat until no
        // round registers anything.
        let mut pending: Vec<(Vec<String>, String, Option<String>, Vis)> = Vec::new();
        for m in &krate.modules {
            for item in &m.items {
                if let Item::Use {
                    path,
                    alias,
                    vis,
                    ..
                } = item {
                    pending.push((m.path.clone(), path.clone(), alias.clone(), *vis));
                }
            }
        }
        loop {
            let mut progress = false;
            let mut rest: Vec<(Vec<String>, String, Option<String>, Vis)> = Vec::new();
            for (module, path, alias, vis) in pending {
                match cx.resolve_use(&module, &path)? {
                    UseResolve::Done(target) => {
                        progress = true;
                        cx.register_alias(&module, &path, alias.as_deref(), target, vis)?;
                    }
                    UseResolve::Ignored => {
                        progress = true; // consumed, no alias
                    }
                    UseResolve::Retry => rest.push((module, path, alias, vis)),
                }
            }
            pending = rest;
            if pending.is_empty() {
                break;
            }
            if !progress {
                let (module, path, _, _) = &pending[0];
                return Err(RsaError::lower(format!(
                    "unresolved import '{path}' in module '{}': no such module, item, or package (imports must start with 'rsa_std', 'crate', 'self', 'super', an in-crate module, or a Cargo.toml path dependency)",
                    module.join("::")
                )));
            }
        }
        cx.check_direct_alias_targets(krate)?;
        for m in &krate.modules {
            let unshadowed_primitive = |name: &str| {
                if cx.type_alias(&m.path, name).is_some() || ignored_rsa_std_binding(m, name) {
                    return false;
                }
                match cx.resolve_segments(&m.path, &[name]) {
                    Err(SegFail::Retry) => true,
                    Ok(SegTarget::Item(module, item)) => cx.items
                        .get(&(module, item))
                        .is_some_and(|info| info.kind == Kind::Fn),
                    _ => false,
                }
            };
            let names = ["bool", "i32", "i64", "u32"].into_iter()
                .filter(|name| unshadowed_primitive(name)).collect();
            let f64 = unshadowed_primitive("f64");
            cx.source_scalars.insert(m.path.clone(), names);
            if f64 {
                cx.source_f64.insert(m.path.clone());
            }
            let prelude = |name: &str| {
                cx.type_alias(&m.path, name).is_none()
                    && !ignored_rsa_std_binding(m, name)
                    && !cx.packages.contains_key(name)
                    && matches!(cx.resolve_segments(&m.path, &[name]), Err(SegFail::Retry))
            };
            if ["Option", "Some", "None"].into_iter().all(prelude) {
                let pop_string = ["Vec", "String", "format"].into_iter().all(prelude);
                cx.source_option_prelude.insert(m.path.clone());
                if pop_string {
                    cx.pop_string_prelude.insert(m.path.clone());
                }
            }
        }
        cx.register_derived_defaults(krate)?;
        Ok(cx)
    }

    fn register_item(
        &mut self,
        module: &[String],
        name: &str,
        vis: Vis,
        kind: Kind,
        ret: Option<String>,
        params: Vec<String>,
        fields: Vec<String>,
        field_tys: Vec<String>,
        tuple: bool,
        variants: Vec<(String, Vec<String>)>,
        source_unit_enum: bool,
    ) -> RsaResult<()> {
        if matches!(name, "Some" | "None" | "Ok" | "Err") {
            return Err(RsaError::lower(format!(
                "name '{name}' is reserved in rust2asm v1 (Option/Result constructor)"
            )));
        }
        // D11 Step 2: an item colliding with a type alias of the
        // same name is loud (the alias may be declared before the item).
        if self
            .type_aliases
            .contains_key(&(module.to_vec(), name.to_string()))
        {
            return Err(RsaError::lower(format!(
                "item '{name}' in module '{}' conflicts with a type alias of the same name",
                module.join("::")
            )));
        }
        let mangled = mangle(module, name);
        if self.items.values().any(|info| info.mangled == mangled) {
            return Err(RsaError::lower(format!(
                "duplicate definition of '{mangled}' (module '{}' item '{name}' collides in the flat SLA namespace)",
                module.join("::")
            )));
        }
        self.items.insert(
            (module.to_vec(), name.to_string()),
            ItemInfo {
                kind,
                mangled,
                vis,
                ret,
                params,
                fields,
                field_tys,
                tuple,
                variants,
                source_unit_enum,
            },
        );
        Ok(())
    }

    /// D11 Step 2: register a `type Name = Target;` alias. Built-in
    /// type names cannot be shadowed; collisions with items (either
    /// order) and duplicate aliases are loud.
    fn register_type_alias(
        &mut self,
        module: &[String],
        name: &str,
        target: &str,
    ) -> RsaResult<()> {
        if matches!(
            name,
            "i32" | "i64" | "u32" | "u64" | "bool" | "char" | "String" | "str" | "Vec" | "Option" | "Result"
        ) {
            return Err(RsaError::lower(format!(
                "type alias '{name}' shadows a built-in type name in module '{}'",
                module.join("::")
            )));
        }
        if self.items.contains_key(&(module.to_vec(), name.to_string())) {
            return Err(RsaError::lower(format!(
                "type alias '{name}' in module '{}' conflicts with an item of the same name",
                module.join("::")
            )));
        }
        if self
            .type_aliases
            .insert((module.to_vec(), name.to_string()), target.to_string())
            .is_some()
        {
            return Err(RsaError::lower(format!(
                "duplicate type alias '{name}' in module '{}'",
                module.join("::")
            )));
        }
        Ok(())
    }

    /// D11 Step 2: target type string of a same-module type alias, if any.
    pub(crate) fn type_alias(&self, module: &[String], name: &str) -> Option<&String> {
        self.type_aliases.get(&(module.to_vec(), name.to_string()))
    }

    /// Alias declarations are erased by the emitter. An unknown target
    /// must not disappear merely because nothing refers to the alias.
    /// Only resolve whole direct names here, after imports have settled;
    /// this is not a general type-shape or SLA representability check.
    fn check_direct_alias_targets(&self, krate: &Crate) -> RsaResult<()> {
        let root = krate.modules.iter().find(|m| m.path.is_empty());
        for module in &krate.modules {
            for item in &module.items {
                let Item::TypeAlias { name, target, .. } = item else {
                    continue;
                };
                // parse_type records a token-separated spelling. Do not
                // strip spaces and accidentally turn separate tokens into
                // a single name, or inspect inside compound types.
                let mut toks = target.split_whitespace();
                let Some(first) = toks.next() else { continue };
                let (scope, leaf) = match (toks.next(), toks.next(), toks.next()) {
                    (None, None, None) => (None, first),
                    (Some("::"), Some(leaf), None) if matches!(first, "self" | "crate") => {
                        (Some(first), leaf)
                    }
                    _ => continue,
                };
                if !is_plain_type_name(leaf) {
                    continue;
                }
                let definition = if scope == Some("crate") {
                    let Some(root) = root else { continue };
                    root
                } else {
                    module
                };
                if (scope.is_none()
                    && (is_ambient_rust_2021_name(leaf) || self.packages.contains_key(leaf)))
                    || self.type_alias(&definition.path, leaf).is_some()
                    || ignored_rsa_std_binding(definition, leaf)
                {
                    continue;
                }
                let resolution = match scope {
                    Some(scope) => self.resolve_segments(&module.path, &[scope, leaf]),
                    None => self.resolve_segments(&module.path, &[leaf]),
                };
                // `Retry` here refers to a miss in a now-complete
                // namespace. Found items, privacy/shape diagnostics,
                // and external type semantics are other checks' concern.
                if matches!(resolution, Err(SegFail::Retry)) {
                    let alias = module.path.iter().map(String::as_str).chain([name.as_str()]);
                    let alias = std::iter::once("crate").chain(alias).collect::<Vec<_>>().join("::");
                    return Err(RsaError::lower(format!(
                        "in type alias `{alias}`: cannot find type `{}` (rustc E0425)",
                        norm_ty(target)
                    )));
                }
            }
        }
        Ok(())
    }

    /// Prove that a syntactic tail can use the existing scalar return
    /// path. Resolve at the declaration site before monomorphization;
    /// mapping a nominal type or `char` to a scalar in SLA is not proof
    /// of a Rust primitive. Only exact `self::Alias` and `crate::Alias`
    /// forms naming supported scalar type aliases need normalization.
    fn check_implicit_tail(
        &self,
        f: &FnItem,
        module: &LoadedModule,
        crate_root: Option<&LoadedModule>,
    ) -> RsaResult<Option<String>> {
        if !f.has_implicit_tail {
            return Ok(None);
        }
        let ret = norm_ty(f.ret.as_deref().unwrap_or("()"));
        let reject = |reason: &str| {
            RsaError::lower(format!(
                "unsupported tail expression in fn '{}' with return type '{ret}': {reason}",
                f.name
            ))
        };
        let qualified = ret
            .split_once("::")
            .filter(|(scope, _)| matches!(*scope, "self" | "crate"));
        let (start, definition) = if let Some((scope, name)) = qualified {
            let no_alias = || {
                if scope == "self" {
                    reject("`self::` must name a type alias declared in this module")
                } else {
                    reject("`crate::` must name a type alias declared at the crate root")
                }
            };
            if name.contains("::") {
                return Err(no_alias());
            }
            // The loaded root is an ancestor of every module of this
            // crate, so even a private root alias is visible here. No
            // visibility is granted to aliases in sibling modules or
            // imported/re-exported names.
            let definition = if scope == "self" {
                module
            } else {
                crate_root.ok_or_else(&no_alias)?
            };
            let parts = [scope, name];
            let (defined_in, next) = self
                .resolve_base(&module.path, &parts)
                .map_err(|_| no_alias())?;
            if next != 1
                || defined_in != definition.path
                || self.type_alias(&defined_in, name).is_none()
            {
                return Err(no_alias());
            }
            if !f.generics.is_empty() {
                return Err(reject(&format!(
                    "a `{scope}::` alias tail requires a non-generic function"
                )));
            }
            (name, definition)
        } else {
            (ret.as_str(), module)
        };
        if f.generics.iter().any(|p| p.name == ret) {
            return Err(reject("the return name denotes a generic parameter"));
        }
        let mut terminal = String::new();
        for name in alias_type_chain(start, &definition.path, self) {
            if self.has_other_source_type_binding(definition, &name) {
                return Err(reject(&format!(
                    "'{name}' has a non-primitive or ambiguous type binding in this module"
                )));
            }
            terminal = name;
        }
        if self.type_alias(&definition.path, &terminal).is_some() {
            return Err(reject("type expansion is too deep (cyclic type alias?)"));
        }
        if matches!(terminal.as_str(), "bool" | "i32" | "i64" | "u32") {
            return Ok(qualified.is_some().then_some(terminal));
        }
        Err(reject(
            "expected `bool`, `i32`, `i64`, `u32`, or a same-module alias to one of them",
        ))
    }

    fn has_other_source_type_binding(&self, module: &LoadedModule, name: &str) -> bool {
        // `rsa_std` imports are omitted by the source namespace walk;
        // a colliding spelling cannot prove a prelude or primitive type.
        ignored_rsa_std_binding(module, name) || match self.resolve_segments(&module.path, &[name]) {
            Ok(SegTarget::Item(m, n)) => self.items[&(m, n)].kind != Kind::Fn,
            Ok(SegTarget::External(_)) | Err(SegFail::Retry) => false,
            Ok(SegTarget::Module(_) | SegTarget::PkgModule(..)) | Err(SegFail::Hard(_)) => true,
        }
    }

    fn register_derived_defaults(&mut self, krate: &Crate) -> RsaResult<()> {
        // The frontend has no inherent-method table. An impl (possibly
        // through a type alias) may override `Type::default()` in Rust;
        // retain the original resolution and existing impl rejection.
        if krate.modules.iter().any(|m| m.items.iter().any(|it| matches!(it, Item::Impl { .. }))) {
            return Ok(());
        }
        for m in &krate.modules {
            for item in &m.items {
                let Item::Struct { name, fields, tuple, derive_default: true, .. } = item else {
                    continue;
                };
                let error = |why: &str| {
                    RsaError::lower(format!("cannot derive `Default` for struct '{name}': {why}"))
                };
                if *tuple || fields.is_empty() {
                    return Err(error("expected a nonempty named struct"));
                }
                // Imports without Rust trait information cannot establish
                // the ordinary prelude trait method unambiguously.
                let opaque_import = m.items.iter().any(|it| match it {
                    Item::Use { path, .. } => path.split("::").next().is_some_and(|root| {
                        root == "rsa_std" || self.packages.contains_key(root)
                    }),
                    _ => false,
                });
                if opaque_import
                    || self.type_alias(&m.path, "Default").is_some()
                    || self.has_other_source_type_binding(m, "Default")
                {
                    return Err(error("the prelude `Default` binding is not proven in this module"));
                }
                let mut seen_fields = HashSet::new();
                let mut values = Vec::with_capacity(fields.len());
                for (field, ty) in fields {
                    if !seen_fields.insert(field) {
                        return Err(error(&format!("field '{field}' is declared twice (rustc E0124)")));
                    }
                    let Some(value) = crate::attr::scalar_default_expr(ty) else {
                        return Err(error(&format!("field '{field}' has unsupported type '{ty}'")));
                    };
                    if self.has_other_source_type_binding(m, ty) {
                        return Err(error(&format!(
                            "field '{field}' type '{ty}' is not an unshadowed primitive"
                        )));
                    }
                    values.push((field.clone(), value));
                }
                self.derived_defaults.insert((m.path.clone(), name.clone()), values);
            }
        }
        Ok(())
    }

    fn local_derived_default(&self, cur: &[String], callee: &str) -> Option<(String, &[(String, Expr)])> {
        let name = callee.strip_suffix("::default")?;
        if name.contains("::") || self.derived_defaults.is_empty() {
            return None;
        }
        let source = self.source_struct(cur, name)?;
        if source.module != cur || source.name != name {
            return None;
        }
        let values = self.derived_defaults.get(&(source.module, source.name))?;
        Some((name.to_string(), values.as_slice()))
    }

    /// Register one resolved alias in its module. A `pub` / `pub(crate)`
    /// re-export also lands in `reexports` so other modules can name
    /// it as `module::alias`; re-exporting a private item is loud.
    /// An alias colliding with an item of the same module is loud
    /// (Rust rejects that too).
    fn register_alias(
        &mut self,
        module: &[String],
        path: &str,
        alias: Option<&str>,
        target: AliasTarget,
        vis: Vis,
    ) -> RsaResult<()> {
        if vis != Vis::Private {
            if let AliasTarget::Item(tmodule, tname) = &target {
                if let Some(info) = self.items.get(&(tmodule.clone(), tname.clone())) {
                    if info.vis == Vis::Private {
                        return Err(RsaError::lower(format!(
                            "cannot re-export private item '{path}' as 'pub use' in module '{}'",
                            module.join("::")
                        )));
                    }
                }
            }
        }
        let alias_name = alias
            .map(|a| a.to_string())
            .unwrap_or_else(|| path.rsplit("::").next().unwrap_or(path).to_string());
        if self.items.contains_key(&(module.to_vec(), alias_name.clone())) {
            return Err(RsaError::lower(format!(
                "import '{alias_name}' in module '{}' conflicts with an item of the same name",
                module.join("::")
            )));
        }
        // D11 Step 2: an import colliding with a type alias of the
        // same name is loud too.
        if self
            .type_aliases
            .contains_key(&(module.to_vec(), alias_name.clone()))
        {
            return Err(RsaError::lower(format!(
                "import '{alias_name}' in module '{}' conflicts with a type alias of the same name",
                module.join("::")
            )));
        }
        if self
            .aliases
            .entry(module.to_vec())
            .or_default()
            .insert(alias_name.clone(), target.clone())
            .is_some()
        {
            return Err(RsaError::lower(format!(
                "duplicate import '{alias_name}' in module '{}'",
                module.join("::")
            )));
        }
        if vis != Vis::Private {
            self.reexports
                .insert((module.to_vec(), alias_name), target);
        }
        Ok(())
    }

    /// Resolve a `use` path to its target (or Ignored for rsa_std, or
    /// Retry when only a not-yet-registered alias is missing).
    fn resolve_use(&mut self, module: &[String], path: &str) -> RsaResult<UseResolve> {
        let segs: Vec<&str> = path.split("::").collect();
        if segs.is_empty() || segs.iter().any(|s| s.is_empty()) {
            return Err(RsaError::lower(format!(
                "malformed import path '{path}'"
            )));
        }
        match segs[0] {
            "rsa_std" => return Ok(UseResolve::Ignored),
            "std" => {
                return Err(RsaError::lower(format!(
                    "use of '{path}' is rejected: only 'rsa_std' may be imported from outside the crate in rust2asm v1 (in-crate modules and Cargo.toml path dependencies are the other roots)"
                )));
            }
            _ => {}
        }
        if self.packages.contains_key(segs[0]) {
            return self.resolve_package_use(segs);
        }
        // Otherwise: a plain in-crate path, resolved from this module.
        match self.resolve_segments(module, &segs) {
            Ok(SegTarget::Module(m)) => Ok(UseResolve::Done(AliasTarget::Module(m))),
            Ok(SegTarget::Item(m, n)) => Ok(UseResolve::Done(AliasTarget::Item(m, n))),
            Ok(SegTarget::External(bare)) => Ok(UseResolve::Done(AliasTarget::External(bare))),
            Ok(SegTarget::PkgModule(pkg, msegs)) => {
                Ok(UseResolve::Done(AliasTarget::PkgModule(pkg, msegs)))
            }
            Err(SegFail::Retry) => Ok(UseResolve::Retry),
            Err(SegFail::Hard(e)) => Err(e),
        }
    }

    /// `use <pkg>::<mod>` / `use <pkg>::<mod>::<item>`: record the
    /// workspace-internal @import and resolve to the module or item.
    fn resolve_package_use(&mut self, segs: Vec<&str>) -> RsaResult<UseResolve> {
        let pkg = segs[0].to_string();
        if segs.len() < 2 {
            return Err(RsaError::lower(format!(
                "use of package '{pkg}' needs a module: 'use {pkg}::<module>'"
            )));
        }
        let rest: Vec<String> = segs[1..].iter().map(|s| s.to_string()).collect();
        // Longest module reading first.
        if self.pkg_symbols.contains_key(&(pkg.clone(), rest.clone())) {
            self.pkg_imports
                .push(format!("{pkg}/{}.sla", rest.join("/")));
            return Ok(UseResolve::Done(AliasTarget::PkgModule(pkg, rest)));
        }
        if rest.len() >= 2 {
            let (mod_segs, item) = rest.split_at(rest.len() - 1);
            if let Some(fns) = self.pkg_symbols.get(&(pkg.clone(), mod_segs.to_vec())) {
                if fns.iter().any(|f| f.name == item[0]) {
                    self.pkg_imports
                        .push(format!("{pkg}/{}.sla", mod_segs.join("/")));
                    return Ok(UseResolve::Done(AliasTarget::External(item[0].clone())));
                }
                return Err(RsaError::lower(format!(
                    "package '{pkg}' module '{}' has no item '{}' (its .sla declares: {})",
                    mod_segs.join("::"),
                    item[0],
                    if fns.is_empty() {
                        "(no top-level fns)".to_string()
                    } else {
                        fns.iter()
                            .map(|f| f.name.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                )));
            }
        }
        Err(RsaError::lower(format!(
            "package '{pkg}' has no module '{}' (no such .sla under the package root)",
            rest.join("::")
        )))
    }

    /// Resolve a plain in-crate path from `module`. The first segment
    /// may be `crate` / `self` / `super`, an alias, a child module, or
    /// (single segment only) an item of the current module. Later
    /// segments walk down modules; the last one may be an item (or a
    /// re-exported name). A missing alias is `Retry` (it may appear
    /// in a later fixpoint round); anything else is `Hard`.
    fn resolve_segments(
        &self,
        module: &[String],
        segs: &[&str],
    ) -> Result<SegTarget, SegFail> {
        let (mut cur, mut i) = self.resolve_base(module, segs)?;
        while i < segs.len() {
            let last = i == segs.len() - 1;
            let seg = segs[i];
            // 1. An alias in `cur` (module alias, item alias, or a
            // re-export recorded as an alias of `cur`).
            if let Some(t) = self.lookup_alias(&cur, seg) {
                match t {
                    AliasTarget::Module(m) => {
                        if last {
                            return Ok(SegTarget::Module(m));
                        }
                        cur = m;
                        i += 1;
                        continue;
                    }
                    AliasTarget::PkgModule(pkg, msegs) => {
                        if last {
                            return Ok(SegTarget::PkgModule(pkg, msegs));
                        }
                        return self
                            .resolve_pkg_tail(&pkg, &msegs, &segs[i + 1..])
                            .map_err(SegFail::Hard);
                    }
                    AliasTarget::Item(..) | AliasTarget::External(..) => {
                        if last {
                            return Ok(t.into_seg());
                        }
                        return Err(SegFail::hard(format!(
                            "'{seg}' names an item, not a module, in path '{}'",
                            segs.join("::")
                        )));
                    }
                }
            }
            // 2. A child module of `cur`.
            let mut child = cur.clone();
            child.push(seg.to_string());
            if self.mod_vis.contains_key(&child) {
                self.check_module_visible(&child, module)?;
                if last {
                    return Ok(SegTarget::Module(child));
                }
                cur = child;
                i += 1;
                continue;
            }
            // 3. An item (or re-exported name) of `cur` — last
            // segment only.
            if last {
                if let Some(info) = self.items.get(&(cur.clone(), seg.to_string())) {
                    self.check_item_visible(&cur, module, &info.mangled)?;
                    return Ok(SegTarget::Item(cur, seg.to_string()));
                }
                if let Some(t) = self.reexports.get(&(cur.clone(), seg.to_string())) {
                    return Ok(t.clone().into_seg());
                }
                // No alias, module or item by this name. During the
                // fixpoint an alias may still appear; after it, the
                // caller turns Retry into a hard unresolved-name error.
                return Err(SegFail::Retry);
            }
            // Non-last segment that is neither alias nor child module.
            // Same Retry reasoning as the last segment: a chained
            // `use` may still register the missing alias.
            return Err(SegFail::Retry);
        }
        Err(SegFail::hard("empty import path".to_string()))
    }

    /// Resolve a `pkg::mod::...` tail after a `PkgModule` alias: the
    /// remaining segments must be a single scanned fn name.
    fn resolve_pkg_tail(
        &self,
        pkg: &str,
        msegs: &[String],
        tail: &[&str],
    ) -> Result<SegTarget, RsaError> {
        if tail.len() != 1 {
            return Err(RsaError::lower(format!(
                "package '{pkg}' module '{}' has no nested modules in v1 (found '{}')",
                msegs.join("::"),
                tail.join("::")
            )));
        }
        let fns = self
            .pkg_symbols
            .get(&(pkg.to_string(), msegs.to_vec()))
            .cloned()
            .unwrap_or_default();
        if fns.iter().any(|f| f.name == tail[0]) {
            Ok(SegTarget::External(tail[0].to_string()))
        } else {
            Err(RsaError::lower(format!(
                "package '{pkg}' module '{}' has no item '{}'",
                msegs.join("::"),
                tail[0]
            )))
        }
    }

    /// Handle a leading `crate` / `self` / `super` chain; returns the
    /// base module and the index of the first remaining segment.
    fn resolve_base(
        &self,
        module: &[String],
        segs: &[&str],
    ) -> Result<(Vec<String>, usize), SegFail> {
        let mut cur = module.to_vec();
        let mut i = 0usize;
        match segs.first().copied() {
            Some("crate") => {
                cur = Vec::new();
                i = 1;
            }
            Some("self") => {
                i = 1;
            }
            _ => {}
        }
        while segs.get(i).copied() == Some("super") {
            if cur.pop().is_none() {
                return Err(SegFail::hard(
                    "'super' above the crate root is rejected".to_string(),
                ));
            }
            i += 1;
        }
        if i >= segs.len() {
            return Err(SegFail::hard(
                "a path of only 'crate' / 'self' / 'super' names a module, not an item"
                    .to_string(),
            ));
        }
        Ok((cur, i))
    }

    fn lookup_alias(&self, module: &[String], name: &str) -> Option<AliasTarget> {
        self.aliases
            .get(module)
            .and_then(|m| m.get(name))
            .cloned()
    }

    /// Visibility: an item in another module must not be private.
    fn check_item_visible(
        &self,
        item_module: &[String],
        from_module: &[String],
        mangled: &str,
    ) -> Result<(), SegFail> {
        if item_module == from_module {
            return Ok(());
        }
        let info = self
            .items
            .values()
            .find(|info| info.mangled == mangled)
            .expect("item looked up just before this check");
        if info.vis == Vis::Private {
            return Err(SegFail::hard(format!(
                "item '{mangled}' is private to module '{}'",
                item_module.join("::")
            )));
        }
        Ok(())
    }

    /// Visibility: naming a submodule from outside its parent module
    /// requires the `mod` declaration to be `pub` / `pub(crate)`.
    fn check_module_visible(
        &self,
        module: &[String],
        from_module: &[String],
    ) -> Result<(), SegFail> {
        let parent: Vec<String> = module[..module.len() - 1].to_vec();
        if parent == *from_module {
            return Ok(());
        }
        let vis = self.mod_vis.get(module).copied().unwrap_or(Vis::Private);
        if vis == Vis::Private {
            let parent_name = if parent.is_empty() {
                "the crate root".to_string()
            } else {
                format!("module '{}'", parent.join("::"))
            };
            return Err(SegFail::hard(format!(
                "module '{}' is private to {parent_name}",
                module.join("::")
            )));
        }
        Ok(())
    }

    /// `Type::Variant` lowering for enum variant constructors:
    /// if the path minus its last segment resolves to an enum type,
    /// return the mangled `Type::Variant` spelling plus the variant's
    /// payload types (S06 fix, muse 35183: payload coercion needs
    /// them). None means the path is not a variant construction (a
    /// module path, a plain call, ...); callers fall through to item
    /// resolution. An unknown variant name yields empty payload
    /// types: no coercion, and the SLA checker rejects it loudly.
    fn resolve_variant(
        &self,
        module: &[String],
        path: &str,
    ) -> Option<(String, Vec<String>)> {
        let mut parts: Vec<&str> = path.split("::").collect();
        if parts.len() < 2 {
            return None;
        }
        let variant = parts.pop().unwrap();
        let ty_path = parts.join("::");
        match self.resolve_name(module, &ty_path) {
            Ok(Resolved::Local(mangled)) => {
                let is_enum = self
                    .items
                    .values()
                    .any(|info| info.mangled == mangled && info.kind == Kind::Enum);
                if is_enum {
                    let payloads = self
                        .items
                        .values()
                        .find(|info| info.mangled == mangled && info.kind == Kind::Enum)
                        .and_then(|info| {
                            info.variants
                                .iter()
                                .find(|(n, _)| n == variant)
                                .map(|(_, p)| p.clone())
                        })
                        .unwrap_or_default();
                    Some((format!("{mangled}::{variant}"), payloads))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Resolve a name used in code (call, path, type, struct literal,
    /// pattern type) from `module`. Builtins (`Some`/`None`/`Ok`/
    /// `Err`, `std::...`) are handled by the callers before this.
    fn resolve_name(&self, module: &[String], path: &str) -> RsaResult<Resolved> {
        let segs: Vec<&str> = path.split("::").collect();
        match self.resolve_segments(module, &segs) {
            Ok(SegTarget::Item(m, n)) => Ok(Resolved::Local(
                self.items
                    .get(&(m, n))
                    .expect("item resolved just before")
                    .mangled
                    .clone(),
            )),
            Ok(SegTarget::External(bare)) => Ok(Resolved::External(bare)),
            Ok(SegTarget::Module(m)) => Err(RsaError::lower(format!(
                "module '{}' used as a value",
                m.join("::")
            ))),
            Ok(SegTarget::PkgModule(pkg, msegs)) => Err(RsaError::lower(format!(
                "package '{pkg}' module '{}' used as a value (name one of its items)",
                msegs.join("::")
            ))),
            Err(SegFail::Retry) => Err(RsaError::lower(format!(
                "unresolved name '{path}' in module '{}'",
                module.join("::")
            ))),
            Err(SegFail::Hard(e)) => Err(e),
        }
    }

    /// Declared return type of a mangled fn name, if it is a known fn.
    fn fn_ret(&self, mangled: &str) -> Option<Option<String>> {
        self.items
            .values()
            .find(|info| info.mangled == mangled && info.kind == Kind::Fn)
            .map(|info| info.ret.clone())
    }

    /// Only a real in-crate, zero-argument unit function can use the
    /// unit-call tail path. An external declaration's unknown return is
    /// not a source unit signature, even if the target lowers it to i32.
    pub(crate) fn is_unit_tail_callee(&self, cur: &[String], path: &str) -> bool {
        let Ok(Resolved::Local(mangled)) = self.resolve_name(cur, path) else {
            return false;
        };
        // The entry point has additional process-exit lowering and is
        // not an ordinary callable unit ABI for this check.
        mangled != "main"
            && self.fn_params(&mangled).is_some_and(|params| params.is_empty())
            && self.uses_unit_return_abi(&mangled)
    }

    fn prove_scalar_unit_tail_fns(&self, krate: &Crate) -> HashSet<String> {
        let mut proved = HashSet::new();
        for module in &krate.modules {
            for item in &module.items {
                let Item::Fn(f) = item else { continue };
                if f.name != "main"
                    && f.generics.is_empty()
                    && source_unit_return(f.ret.as_deref())
                    && f.params.len() <= 2
                    && f.params.iter().all(|p| self.is_source_scalar(&module.path, &p.ty))
                {
                    proved.insert(mangle(&module.path, &f.name));
                }
            }
        }
        proved
    }

    pub(crate) fn scalar_unit_tail_parameters(&self, cur: &[String], path: &str) -> Option<Vec<String>> {
        self.scalar_unit_tail_target(cur, path).map(|(_, params)| params)
    }

    fn scalar_unit_tail_target(&self, cur: &[String], path: &str) -> Option<(String, Vec<String>)> {
        if !ordinary_unit_tail_call_path(path) {
            return None;
        }
        let Ok(Resolved::Local(mangled)) = self.resolve_name(cur, path) else {
            return None;
        };
        if !self.source_scalar_unit_tail_fns.contains(&mangled) || !self.uses_unit_return_abi(&mangled) {
            return None;
        }
        let params = self.fn_params(&mangled)?;
        Some((mangled, params))
    }

    fn prove_local_item_calls(&self, krate: &Crate) -> RsaResult<HashMap<String, LocalItemCall>> {
        let mut proved = HashMap::new();
        for module in &krate.modules {
            for item in &module.items {
                let Item::Fn(f) = item else { continue };
                if !f.generics.is_empty() || !source_unit_return(f.ret.as_deref()) {
                    continue;
                }
                let Some(call) = local_item_call_syntax(&f.body) else { continue };
                let caller = mangle(&module.path, &f.name);
                let err = |message: &str| RsaError::lower(format!("in fn '{caller}': {message}"));
                if crate::ast::stmt_list_exits_fn(call.prefix) {
                    return Err(err("local function item call after a definite exit is outside this slice"));
                }
                let mut earlier: HashSet<_> = f.params.iter().map(|p| p.name.clone()).collect();
                collect_locals_stmts(call.prefix, &mut earlier);
                if !crate::parser::ordinary_scalar_binding(call.binding)
                    || call.binding.starts_with("__")
                    || !self.is_scalar_pair_binding(&module.path, call.binding)
                    || earlier.contains(call.binding)
                    || module.items.iter().any(|item| matches!(item,
                        Item::Const { name, .. } | Item::Static { name, .. } if name == call.binding))
                {
                    return Err(err(&format!("local function item call needs a fresh nonconflicting alias, not `{}`", call.binding)));
                }
                if !call.item.contains("::") && earlier.contains(call.item) {
                    return Err(err(&format!("local function item source `{}` is shadowed", call.item)));
                }
                if call.prefix.iter().any(|s| stmt_uses_name(s, call.binding))
                    || call.args.iter().any(|e| expr_uses_name(e, call.binding))
                {
                    return Err(err("the local function item alias must occur only in its declaration and immediate call target"));
                }
                let Some((target, params)) = self.scalar_unit_tail_target(&module.path, call.item) else {
                    return Err(err("local function item alias needs a known non-generic in-crate unit function"));
                };
                if target == caller {
                    return Err(err("a local function item alias cannot call its own enclosing function"));
                }
                if params.iter().any(|p| p != "i32") {
                    return Err(err("local function item alias needs at most two i32 parameters"));
                }
                // Only value operands already checked by the scalar
                // rules. Reject generic or computed call sites now,
                // before other passes could erase their source shape.
                if call.args.iter().any(|e| match e {
                    Expr::Int(_) | Expr::Bool(_) | Expr::Path(_) => false,
                    Expr::Unary(op, inner) if op == "-" && matches!(inner.as_ref(), Expr::Int(_)) => false,
                    Expr::Call { func, args, ty_args }
                        if args.is_empty() && ty_args.is_empty()
                            && matches!(func.as_ref(), Expr::Path(p) if ordinary_unit_tail_call_path(p)) => false,
                    _ => true,
                }) {
                    return Err(err("local function item call needs checked scalar arguments"));
                }
                proved.insert(caller, LocalItemCall {
                    binding: call.binding.into(),
                    item: call.item.into(),
                    target,
                    params,
                });
            }
        }
        Ok(proved)
    }

    pub(crate) fn local_item_call(&self, cur: &[String], name: &str) -> Option<&LocalItemCall> {
        self.local_item_calls.get(&mangle(cur, name))
    }

    fn prove_fixed_scalar_locals(&self, krate: &Crate) -> RsaResult<HashMap<String, FixedScalarLocal>> {
        let mut proved = HashMap::new();
        for module in &krate.modules {
            for item in &module.items {
                let Item::Fn(f) = item else { continue };
                if !f.generics.is_empty() || !source_unit_return(f.ret.as_deref()) {
                    continue;
                }
                let mut candidates = f.body.iter().enumerate().filter_map(|(i, stmt)| {
                    let Stmt::Let { name, mutable, ty, init } = stmt else { return None };
                    let (kind, elements) = fixed_scalar_initializer(*mutable, ty.as_deref(), init.as_ref())?;
                    Some((i, name, kind, elements.len()))
                });
                let Some((decl, name, kind, extent)) = candidates.next() else { continue };
                let caller = mangle(&module.path, &f.name);
                let description = kind.description();
                let err = |msg: &str| RsaError::lower(format!("in fn '{caller}': {description} {msg}"));
                if let Some((_, _, next_kind, _)) = candidates.next() {
                    let kind = if kind == next_kind { description } else { "fixed local aggregate" };
                    return Err(RsaError::lower(format!(
                        "in fn '{caller}': only one checked {kind} is supported per function"
                    )));
                }
                if f.has_qualified_println {
                    return Err(err("needs unqualified println!"));
                }
                if !self.is_source_scalar(&module.path, "i32") {
                    return Err(err("needs the unshadowed source primitive i32"));
                }
                if crate::ast::stmt_list_exits_fn(&f.body[..decl]) {
                    return Err(err("after a definite exit is outside this slice"));
                }
                let mut other: HashSet<_> = f.params.iter().map(|p| p.name.clone()).collect();
                collect_locals_stmts(&f.body[..decl], &mut other);
                collect_locals_stmts(&f.body[decl + 1..], &mut other);
                if !crate::parser::ordinary_scalar_binding(name)
                    || !self.is_scalar_pair_binding(&module.path, name)
                    || other.contains(name)
                    || module.items.iter().any(|item| matches!(item,
                        Item::Const { name: item_name, .. } | Item::Static { name: item_name, .. } if item_name == name))
                {
                    return Err(err("needs a fresh nonconflicting binding"));
                }
                // The compiler-only slots are not source locals. They
                // are never added to the ordinary local census.
                other.extend(self.items.values().map(|item| item.mangled.clone()));
                other.extend(self.external_fn_params.keys().cloned());
                let slots = (0..).map(|id| {
                    (0..extent).map(|index| format!("{}_{id}_{index}", kind.slot_prefix()))
                        .collect::<Vec<_>>()
                }).find(|slots| slots.iter().all(|slot| !other.contains(slot)))
                    .expect("finite source names cannot exhaust the slot namespace");
                let plan = FixedScalarLocal { name: name.clone(), kind, slots };
                plan.verify_use_closure(f, false)?;
                proved.insert(caller, plan);
            }
        }
        Ok(proved)
    }

    pub(crate) fn fixed_scalar_local(&self, cur: &[String], name: &str) -> Option<&FixedScalarLocal> {
        self.fixed_scalar_locals.get(&mangle(cur, name))
    }

    fn prove_f64_locals(&self, krate: &Crate) -> RsaResult<HashMap<String, crate::finite_f64::Locals>> {
        let mut proved = HashMap::new();
        for module in &krate.modules {
            for item in &module.items {
                let Item::Fn(f) = item else { continue };
                let fname = mangle(&module.path, &f.name);
                let Some(locals) = crate::finite_f64::Locals::source(
                    f, &fname, self.is_source_f64(&module.path),
                )? else { continue };
                for name in locals.names() {
                    if !self.is_scalar_pair_binding(&module.path, name)
                        || module.items.iter().any(|item| matches!(item,
                            Item::Const { name: item_name, .. } | Item::Static { name: item_name, .. }
                                if item_name == name))
                    {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': checked f64 local '{name}' needs a fresh nonconflicting binding"
                        )));
                    }
                }
                proved.insert(fname, locals);
            }
        }
        Ok(proved)
    }

    pub(crate) fn f64_locals(&self, cur: &[String], name: &str) -> Option<&crate::finite_f64::Locals> {
        self.f64_locals.get(&mangle(cur, name))
    }

    pub(crate) fn is_source_f64(&self, cur: &[String]) -> bool {
        self.source_f64.contains(cur)
    }

    fn fresh_f64_printer(&self, krate: &Crate) -> RsaResult<String> {
        let mut taken: HashSet<_> = self.items.values().map(|item| item.mangled.clone()).collect();
        taken.extend(self.external_fn_params.keys().cloned());
        for name in ["sa_fmt_f64", "sa_io_stdout", "sa_fmt_buffer_write_to", "sa_fmt_buffer_free",
            "println", "panic"]
        {
            if taken.contains(name) {
                return Err(RsaError::lower(format!(
                    "checked f64 printing conflicts with existing native interface name '{name}'"
                )));
            }
        }
        for module in &krate.modules {
            for item in &module.items {
                if let Item::Fn(f) = item {
                    taken.extend(collect_locals(f));
                }
            }
        }
        Ok((0..).map(|i| format!("__rsa_print_f64_{i}")).find(|name| !taken.contains(name))
            .expect("finite source names cannot exhaust the helper namespace"))
    }

    /// Only a direct, same-module named struct with two written i32
    /// members. An inferred local has the exact constructor identity,
    /// not an alias spelling or a guessed target record shape.
    pub(crate) fn reversed_i32_named_fields<'e>(
        &self, cur: &[String], annotation: Option<&str>, init: &'e Expr,
    ) -> Option<&'e [(String, Expr)]> {
        let Expr::StructLit { name, fields } = init else { return None };
        if annotation.is_some_and(|ty| ty != name) || name.contains("::") {
            return None;
        }
        let source = self.source_struct(cur, name)?;
        if source.module != cur || source.name != *name || source.tuple
            || !self.is_source_scalar(&source.module, "i32")
        {
            return None;
        }
        let mut declared = source.fields();
        let (first, "i32") = declared.next()? else { return None };
        let (second, "i32") = declared.next()? else { return None };
        if declared.next().is_some() {
            return None;
        }
        let [(written_first, _), (written_second, _)] = fields.as_slice() else { return None };
        (written_first == second && written_second == first).then_some(fields.as_slice())
    }

    fn prove_ordered_named_locals(&self, krate: &Crate) -> RsaResult<HashMap<String, HashSet<String>>> {
        let mut proved = HashMap::<String, HashSet<String>>::new();
        for module in &krate.modules {
            for item in &module.items {
                let Item::Fn(f) = item else { continue };
                if !f.generics.is_empty() {
                    continue;
                }
                let fname = mangle(&module.path, &f.name);
                for (index, stmt) in f.body.iter().enumerate() {
                    let Stmt::Let { name, mutable: false, ty, init: Some(init) } = stmt else { continue };
                    let Some(fields) = self.reversed_i32_named_fields(&module.path, ty.as_deref(), init)
                        else { continue };
                    // Keep normal declaration-order, no-effect and
                    // other initializer forms unchanged. Select only
                    // written zero-argument calls and simple scalar
                    // atoms; later arithmetic helpers cannot select
                    // a new staging site.
                    let mut has_call = false;
                    let supported = fields.iter().all(|(_, value)| match value {
                        Expr::Call { func, args, ty_args } if args.is_empty() && ty_args.is_empty()
                            && matches!(func.as_ref(), Expr::Path(path) if ordinary_unit_tail_call_path(path)) =>
                        {
                            has_call = true;
                            true
                        }
                        Expr::Int(_) => true,
                        Expr::Unary(op, x) if op == "-" => matches!(x.as_ref(), Expr::Int(_)),
                        Expr::Path(n) => !n.contains("::"),
                        _ => false,
                    });
                    if !supported || !has_call {
                        continue;
                    }
                    let mut others: HashSet<_> = f.params.iter().map(|p| p.name.clone()).collect();
                    collect_locals_stmts(&f.body[..index], &mut others);
                    collect_locals_stmts(&f.body[index+1..], &mut others);
                    if !crate::parser::ordinary_scalar_binding(name)
                        || !self.is_scalar_pair_binding(&module.path, name)
                        || others.contains(name)
                        || module.items.iter().any(|item| matches!(item,
                            Item::Const { name: item_name, .. } | Item::Static { name: item_name, .. }
                                if item_name == name))
                    {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': ordered struct initializer needs a fresh local '{name}'"
                        )));
                    }
                    proved.entry(fname.clone()).or_default().insert(name.clone());
                }
            }
        }
        Ok(proved)
    }

    pub(crate) fn ordered_named_locals(&self, cur: &[String], name: &str) -> Option<&HashSet<String>> {
        self.ordered_named_locals.get(&mangle(cur, name))
    }

    fn uses_unit_return_abi(&self, mangled: &str) -> bool {
        self.fn_ret(mangled)
            .is_some_and(|ret| source_unit_return(ret.as_deref()))
    }

    pub(crate) fn is_scalar_block_binding(&self, module: &[String], name: &str) -> bool {
        // A bare let name must be a binding, not a same-spelled
        // constructor pattern. Functions can be shadowed; their
        // declaration still resolves in the RHS of the first let.
        match self.resolve_segments(module, &[name]) {
            Ok(SegTarget::Item(owner, item)) => self.items.get(&(owner, item))
                .is_some_and(|info| info.kind != Kind::Struct),
            Ok(SegTarget::External(_)) | Err(SegFail::Hard(_)) => false,
            _ => true,
        }
    }

    pub(crate) fn is_scalar_pair_binding(&self, module: &[String], name: &str) -> bool {
        // This deliberately narrower pattern does not shadow items,
        // compiler helpers or the target functions imported for std.
        !matches!(name, "format" | "println" | "print" | "eprintln" | "len" | "args" | "panic")
            && !name.starts_with("rsa_")
            && !name.starts_with("__rsa_")
            && !name.starts_with("str_")
            && !self.external_fn_params.contains_key(name)
            && !self.items.values().any(|item| item.mangled == name)
            && self.type_alias(module, name).is_none()
            && matches!(self.resolve_segments(module, &[name]), Err(SegFail::Retry))
    }

    pub(crate) fn is_source_scalar(&self, module: &[String], name: &str) -> bool {
        self.source_scalars.get(module).is_some_and(|types| types.contains(name))
    }

    pub(crate) fn is_source_scalar_option(&self, module: &[String]) -> bool {
        self.source_option_prelude.contains(module) && self.is_source_scalar(module, "i32")
    }

    pub(crate) fn resolve_scalar_callee(
        &self,
        cur: &[String],
        path: &str,
    ) -> Option<(String, String)> {
        let Ok(Resolved::Local(mangled)) = self.resolve_name(cur, path) else {
            return None;
        };
        if mangled == "main" {
            return None; // the target entry has a separate exit ABI
        }
        let ((owner, _), info) = self.items.iter().find(|(_, item)| {
            item.mangled == mangled && item.kind == Kind::Fn && item.params.is_empty()
        })?;
        let name = norm_ty(info.ret.as_deref()?);
        self.is_source_scalar(owner, &name).then_some((mangled, name))
    }

    /// Declared parameter types of a mangled fn name, if it is a known
    /// in-crate fn (S05 fix, muse 34483).
    fn fn_params(&self, mangled: &str) -> Option<Vec<String>> {
        self.items
            .values()
            .find(|info| info.mangled == mangled && info.kind == Kind::Fn)
            .map(|info| info.params.clone())
    }

    /// Declared parameter types of an external (package-imported) fn
    /// by bare name, if the driver scanned its `.sla` declaration
    /// (S06 fix, muse 35183). None means unknown (e.g. a multi-line
    /// signature): the call site is not coerced and the SLA checker
    /// rejects a Raw/Str mismatch loudly, as before.
    fn external_fn_params(&self, bare: &str) -> Option<Vec<String>> {
        self.external_fn_params.get(bare).cloned()
    }

    /// Field (name, type) pairs of a struct by mangled name (S06
    /// fix, muse 35183).
    fn struct_field_tys(&self, mangled: &str) -> Option<Vec<(String, String)>> {
        self.items
            .values()
            .find(|info| info.mangled == mangled && info.kind == Kind::Struct)
            .map(|info| {
                info.fields
                    .iter()
                    .cloned()
                    .zip(info.field_tys.iter().cloned())
                    .collect()
            })
    }

    /// Kind of an item by mangled name, if it is a registered item.
    fn item_kind(&self, mangled: &str) -> Option<Kind> {
        self.items
            .values()
            .find(|info| info.mangled == mangled)
            .map(|info| info.kind)
    }

    /// Desugar batch (muse 35798): true when `mangled` names a
    /// tuple struct (its fields are the synthetic `__tuple_N` names).
    fn is_tuple_struct(&self, mangled: &str) -> bool {
        self.items
            .values()
            .find(|info| info.mangled == mangled && info.kind == Kind::Struct)
            .map(|info| info.tuple)
            .unwrap_or(false)
    }
}

fn lower_struct(
    mangled: &str,
    fields: &[(String, String)],
    cur: &[String],
    cx: &Cx,
) -> RsaResult<String> {
    if fields.is_empty() {
        return Err(RsaError::lower(format!(
            "struct '{mangled}' has no named fields in the M2 first slice (tuple/unit structs land later)"
        )));
    }
    let ctx = format!("struct '{mangled}'");
    let mut s = format!("struct {mangled} {{\n");
    for (fname, fty) in fields {
        if norm_ty(fty).starts_with('&') {
            return Err(RsaError::lower(format!(
                "in struct '{mangled}': borrow-typed field '{fname}: {fty}' lands after M4 in rust2asm v1: structs cannot hold borrows in the M4 slice (no lifetime story)"
            )));
        }
        s.push_str(&format!("    {fname}: {},\n", map_ty(fty, &ctx, cur, cx)?));
    }
    s.push_str("}\n");
    Ok(s)
}

fn lower_enum(
    mangled: &str,
    variants: &[EnumVariant],
    cur: &[String],
    cx: &Cx,
) -> RsaResult<String> {
    let ctx = format!("enum '{mangled}'");
    let mut s = format!("enum {mangled} {{\n");
    for v in variants {
        if v.payload.is_empty() {
            s.push_str(&format!("    {},\n", v.name));
        } else {
            let mut parts = Vec::new();
            for pty in &v.payload {
                if norm_ty(pty).starts_with('&') {
                    return Err(RsaError::lower(format!(
                        "in enum '{mangled}': borrow-typed variant payload '{pty}' lands after M4 in rust2asm v1: enum variants cannot hold borrows in the M4 slice (no lifetime story)"
                    )));
                }
                parts.push(map_ty(pty, &ctx, cur, cx)?);
            }
            s.push_str(&format!("    {}({}),\n", v.name, parts.join(", ")));
        }
    }
    s.push_str("}\n");
    Ok(s)
}


/// Cluster-1 borrow/move check queries (muse 43632, clxvii): the
/// `moveck` module reads callee signatures and item tables through
/// these, so it can tell a by-value call argument from a borrowed
/// one and a move type from a Copy type.
impl Cx {
    /// Resolve an item path (bare or `mod::Name`, `crate::...`
    /// allowed) to its `ItemInfo`, searching the current module then
    /// the crate root (mirrors `resolve_borrow_callee`). A bare name
    /// imported via `use` resolves through the alias table.
    fn resolve_item(&self, cur: &[String], path: &str) -> Option<&ItemInfo> {
        let segs: Vec<&str> = path.split("::").collect();
        let (name, mods): (&str, Vec<String>) = match segs.len() {
            1 => (segs[0], Vec::new()),
            _ => {
                let mut mods: Vec<String> =
                    segs[..segs.len() - 1].iter().map(|s| s.to_string()).collect();
                if mods.first().map(|s| s.as_str()) == Some("crate") {
                    mods.remove(0);
                }
                (segs[segs.len() - 1], mods)
            }
        };
        if mods.is_empty() {
            for m in [cur, &[][..]] {
                if let Some(info) = self.items.get(&(m.to_vec(), name.to_string())) {
                    return Some(info);
                }
            }
            // A `use`-imported name: the alias table points at the
            // defining module.
            if let Some(t) = self
                .aliases
                .get(cur)
                .and_then(|a| a.get(name))
                .cloned()
            {
                if let AliasTarget::Item(m, n) = t {
                    return self.items.get(&(m, n));
                }
            }
            None
        } else {
            let mut cur_mod = cur.to_vec();
            cur_mod.extend(mods.iter().cloned());
            for m in [cur_mod, mods] {
                if let Some(info) = self.items.get(&(m, name.to_string())) {
                    return Some(info);
                }
            }
            None
        }
    }

    /// Callee signature for a call path: (parameter types, return
    /// type). In-crate fns resolve by module search; external
    /// (package) fns are in `external_fn_params` by bare name (no
    /// return type is recorded there). `None` when the callee is not
    /// a known fn.
    pub(crate) fn fn_sig(
        &self,
        cur: &[String],
        path: &str,
    ) -> Option<(Vec<String>, Option<String>)> {
        if let Some(params) = self.external_fn_params.get(path) {
            return Some((params.clone(), None));
        }
        let last = path.rsplit("::").next().unwrap_or(path);
        if let Some(params) = self.external_fn_params.get(last) {
            return Some((params.clone(), None));
        }
        let info = self.resolve_item(cur, path)?;
        if info.kind != Kind::Fn {
            return None;
        }
        Some((info.params.clone(), info.ret.clone()))
    }

    pub(crate) fn source_struct(&self, cur: &[String], path: &str) -> Option<SourceStruct<'_>> {
        let parts: Vec<_> = path.split("::").collect();
        let Ok(SegTarget::Item(module, name)) = self.resolve_segments(cur, &parts) else {
            return None;
        };
        let info = self.items.get(&(module.clone(), name.clone()))?;
        if info.kind != Kind::Struct {
            return None;
        }
        Some(SourceStruct {
            module,
            name,
            tuple: info.tuple,
            info,
        })
    }

    /// Canonical identity for a resolved struct or enum. A field whose
    /// type is an enum still has a nominal type, not an untyped slot.
    pub(crate) fn source_type_identity(
        &self,
        cur: &[String],
        path: &str,
    ) -> Option<(Vec<String>, String)> {
        let parts: Vec<_> = path.split("::").collect();
        let Ok(SegTarget::Item(module, name)) = self.resolve_segments(cur, &parts) else {
            return None;
        };
        let info = self.items.get(&(module.clone(), name.clone()))?;
        matches!(info.kind, Kind::Struct | Kind::Enum).then_some((module, name))
    }

    /// Exact nominal proof for the source if-let subset. Do not use
    /// the older type lookup's fallback to an unqualified crate item.
    pub(crate) fn source_unit_enum(
        &self,
        cur: &[String],
        path: &str,
    ) -> RsaResult<SourceUnitEnum<'_>> {
        let parts: Vec<_> = path.split("::").collect();
        let identity = match self.resolve_segments(cur, &parts) {
            Ok(SegTarget::Item(module, name)) => (module, name),
            Err(SegFail::Hard(error)) => return Err(error),
            _ => return Err(RsaError::lower(format!(
                "if let cannot resolve enum type `{path}`"
            ))),
        };
        let item = self.items.get(&identity)
            .filter(|info| info.kind == Kind::Enum && info.source_unit_enum)
            .ok_or_else(|| RsaError::lower(format!(
                "if let needs an enum with only declared unit variants; `{path}` is outside this subset"
            )))?;
        Ok(SourceUnitEnum { identity, variants: &item.variants })
    }

    /// (field name, field type) pairs of a struct type, if the type
    /// is a known in-crate struct.
    pub(crate) fn struct_fields(
        &self,
        cur: &[String],
        ty: &str,
    ) -> Option<Vec<(String, String)>> {
        let t = norm_ty(ty);
        let base = split_generic(&t).map(|(b, _)| b).unwrap_or(t);
        let info = self.resolve_item(cur, &base)?;
        if info.kind != Kind::Struct {
            return None;
        }
        Some(
            info.fields
                .iter()
                .cloned()
                .zip(info.field_tys.iter().cloned())
                .collect(),
        )
    }

    /// (variant name, payload types) of an enum type, if the type is
    /// a known in-crate enum.
    pub(crate) fn enum_variants(
        &self,
        cur: &[String],
        ty: &str,
    ) -> Option<Vec<(String, Vec<String>)>> {
        let t = norm_ty(ty);
        let base = split_generic(&t).map(|(b, _)| b).unwrap_or(t);
        let info = self.resolve_item(cur, &base)?;
        if info.kind != Kind::Enum {
            return None;
        }
        Some(info.variants.clone())
    }

    /// Is this (normalized) type a known in-crate struct or enum?
    pub(crate) fn is_struct_or_enum(&self, cur: &[String], ty: &str) -> bool {
        let t = norm_ty(ty);
        let base = split_generic(&t).map(|(b, _)| b).unwrap_or(t);
        match self.resolve_item(cur, &base) {
            Some(info) => info.kind == Kind::Struct || info.kind == Kind::Enum,
            None => false,
        }
    }

    /// Defining module of an item, mirroring `resolve_item`'s search
    /// order (cluster 3, E0616): None when unresolvable. Returned
    /// for the E0616 visibility check in `typeck`.
    pub(crate) fn item_module(&self, cur: &[String], path: &str) -> Option<Vec<String>> {
        let segs: Vec<&str> = path.split("::").collect();
        let (name, mods): (&str, Vec<String>) = match segs.len() {
            1 => (segs[0], Vec::new()),
            _ => {
                let mut mods: Vec<String> =
                    segs[..segs.len() - 1].iter().map(|s| s.to_string()).collect();
                if mods.first().map(|s| s.as_str()) == Some("crate") {
                    mods.remove(0);
                }
                (segs[segs.len() - 1], mods)
            }
        };
        if mods.is_empty() {
            for m in [cur.to_vec(), Vec::new()] {
                if self.items.contains_key(&(m.clone(), name.to_string())) {
                    return Some(m);
                }
            }
            if let Some(t) = self
                .aliases
                .get(cur)
                .and_then(|a| a.get(name))
                .cloned()
            {
                if let AliasTarget::Item(m, n) = t {
                    if self.items.contains_key(&(m.clone(), n)) {
                        return Some(m);
                    }
                }
            }
            None
        } else {
            let mut cur_mod = cur.to_vec();
            cur_mod.extend(mods.iter().cloned());
            for m in [cur_mod, mods] {
                if self.items.contains_key(&(m.clone(), name.to_string())) {
                    return Some(m);
                }
            }
            None
        }
    }

    /// Defining module of a struct type, if the type resolves to a
    /// known in-crate struct (cluster 3, E0616). `ty` may carry a
    /// borrow or generic arguments; they are stripped first.
    pub(crate) fn struct_def_module(&self, cur: &[String], ty: &str) -> Option<Vec<String>> {
        let mut t = norm_ty(ty);
        if let Some(rest) = t.strip_prefix("&mut ") {
            t = rest.to_string();
        } else if let Some(rest) = t.strip_prefix('&') {
            t = rest.to_string();
        }
        let base = split_generic(&t).map(|(b, _)| b).unwrap_or(t);
        let m = self.item_module(cur, &base)?;
        match self.items.get(&(m.clone(), base)) {
            Some(info) if info.kind == Kind::Struct => Some(m),
            _ => None,
        }
    }
}

impl Cx {
    /// Scan a type string for Option/Result/Vec import flags. Never
    /// errors; lowering reports unknown types loudly.
    fn scan_ty(&mut self, ty: &str) {
        let norm = norm_ty(ty);
        if let Some((base, args)) = split_generic(&norm) {
            match base.as_str() {
                "Option" => self.uses_option = true,
                "Result" => self.uses_result = true,
                "Vec" => self.uses_vec = true,
                _ => {}
            }
            for a in &args {
                self.scan_ty(a);
            }
        }
    }

    fn scan_fn(&mut self, f: &FnItem, cur: &[String]) {
        // Cluster 8 (muse 44846): local types + module path for
        // the fmt scan below (char-arg detection needs type inference).
        self.scan_tys = collect_local_tys(f, cur, self);
        self.scan_cur = cur.to_vec();
        for p in &f.params {
            self.scan_ty(&p.ty);
        }
        if let Some(r) = &f.ret {
            self.scan_ty(r);
        }
        for s in &f.body {
            self.scan_stmt(s);
        }
        // S07 fix: a Str == Str / != comparison lowers to
        // `str_equal`, which lives in sla_std/str.sla - import it
        // when one is present.
        let kinds = collect_local_strs(f, cur, self);
        for s in &f.body {
            self.scan_str_eq_stmt(s, &kinds, cur);
        }
        // S05 fix: a String->Str view is emitted wherever a raw String
        // flows into a Str expectation (call arg / annotated let /
        // return); its STR_PTR/STR_LEN macros need sa_std/string.sa.
        let ret_is_str = f.ret.as_deref().map(ty_is_str).unwrap_or(false);
        for s in &f.body {
            self.scan_str_view_stmt(s, &kinds, cur, ret_is_str);
        }
    }

    fn scan_str_eq_stmt(
        &mut self,
        s: &Stmt,
        kinds: &HashMap<String, StrKind>,
        cur: &[String],
    ) {
        match s {
            Stmt::Let { init, .. } => {
                if let Some(e) = init {
                    self.scan_str_eq_expr(e, kinds, cur);
                }
            }
            Stmt::Return(e) => {
                if let Some(e) = e {
                    self.scan_str_eq_expr(e, kinds, cur);
                }
            }
            Stmt::Expr(e) => self.scan_str_eq_expr(e, kinds, cur),
            // M4: assignments compare through their value; break /
            // continue / release carry no expressions.
            Stmt::Assign { target, value } => {
                self.scan_str_eq_expr(value, kinds, cur);
                match target {
                    AssignTarget::Field { recv, .. } => {
                        self.scan_str_eq_expr(recv, kinds, cur)
                    }
                    AssignTarget::Index { recv, idx } => {
                        self.scan_str_eq_expr(recv, kinds, cur);
                        self.scan_str_eq_expr(idx, kinds, cur);
                    }
                    AssignTarget::Deref(x) => self.scan_str_eq_expr(x, kinds, cur),
                    _ => {}
                }
            }
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
    }

    fn scan_str_eq_expr(
        &mut self,
        e: &Expr,
        kinds: &HashMap<String, StrKind>,
        cur: &[String],
    ) {
        match e {
            Expr::Binary(op, l, r) => {
                if (op == "==" || op == "!=")
                    && expr_str_kind(l, kinds, cur, self) == Some(StrKind::Str)
                    && expr_str_kind(r, kinds, cur, self) == Some(StrKind::Str)
                {
                    self.uses_str = true;
                }
                self.scan_str_eq_expr(l, kinds, cur);
                self.scan_str_eq_expr(r, kinds, cur);
            }
            Expr::Call { func, args, .. } | Expr::MethodCall { recv: func, args, .. } => {
                self.scan_str_eq_expr(func, kinds, cur);
                for a in args {
                    self.scan_str_eq_expr(a, kinds, cur);
                }
            }
            Expr::Unary(_, x)
            | Expr::Deref(x)
            | Expr::Ref { inner: x, .. }
            | Expr::Field { recv: x, .. }
            | Expr::Cast(x, _)
            | Expr::Try(x) => self.scan_str_eq_expr(x, kinds, cur),
            Expr::Index { recv, idx } => {
                self.scan_str_eq_expr(recv, kinds, cur);
                self.scan_str_eq_expr(idx, kinds, cur);
            }
            Expr::Range(l, r) => {
                self.scan_str_eq_expr(l, kinds, cur);
                self.scan_str_eq_expr(r, kinds, cur);
            }
            Expr::Block(stmts) => {
                for s in stmts {
                    self.scan_str_eq_stmt(s, kinds, cur);
                }
            }
            Expr::If { cond, then, els } => {
                self.scan_str_eq_expr(cond, kinds, cur);
                for s in then {
                    self.scan_str_eq_stmt(s, kinds, cur);
                }
                if let Some(e) = els {
                    self.scan_str_eq_expr(e, kinds, cur);
                }
            }
            Expr::While { cond, body } => {
                self.scan_str_eq_expr(cond, kinds, cur);
                for s in body {
                    self.scan_str_eq_stmt(s, kinds, cur);
                }
            }
            Expr::For { iter, body, .. } => {
                self.scan_str_eq_expr(iter, kinds, cur);
                for s in body {
                    self.scan_str_eq_stmt(s, kinds, cur);
                }
            }
            Expr::Loop(stmts) => {
                for s in stmts {
                    self.scan_str_eq_stmt(s, kinds, cur);
                }
            }
            Expr::Match { scrutinee, arms } => {
                self.scan_str_eq_expr(scrutinee, kinds, cur);
                for arm in arms {
                    for s in &arm.stmts {
                        self.scan_str_eq_stmt(s, kinds, cur);
                    }
                    if let Some(t) = &arm.tail {
                        self.scan_str_eq_expr(t, kinds, cur);
                    }
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_, fexpr) in fields {
                    self.scan_str_eq_expr(fexpr, kinds, cur);
                }
            }
            Expr::BuiltinPrint { args, .. } => {
                for a in args {
                    self.scan_str_eq_expr(a, kinds, cur);
                }
            }
            Expr::Tuple(es) | Expr::Array(es) => {
                for x in es {
                    self.scan_str_eq_expr(x, kinds, cur);
                }
            }
            _ => {}
        }
    }

    fn scan_str_view_stmt(
        &mut self,
        s: &Stmt,
        kinds: &HashMap<String, StrKind>,
        cur: &[String],
        ret_is_str: bool,
    ) {
        match s {
            Stmt::Let { ty, init, .. } => {
                if let Some(t) = ty {
                    if ty_is_str(t) {
                        if let Some(e) = init {
                            if expr_str_kind(e, kinds, cur, self).is_some_and(StrKind::is_raw) {
                                self.uses_str_view = true;
                            }
                        }
                    }
                }
                if let Some(e) = init {
                    self.scan_str_view_expr(e, kinds, cur, ret_is_str);
                }
            }
            Stmt::Return(e) => {
                if ret_is_str {
                    if let Some(e) = e {
                        if expr_str_kind(e, kinds, cur, self).is_some_and(StrKind::is_raw) {
                            self.uses_str_view = true;
                        }
                    }
                }
                if let Some(e) = e {
                    self.scan_str_view_expr(e, kinds, cur, ret_is_str);
                }
            }
            Stmt::Expr(e) => self.scan_str_view_expr(e, kinds, cur, ret_is_str),
            // M4: an assignment value flowing into a Str local takes
            // the view the same way a let-init does.
            Stmt::Assign { target, value } => {
                if let AssignTarget::Path(name) = target {
                    if kinds.get(name) == Some(&StrKind::Str)
                        && expr_str_kind(value, kinds, cur, self).is_some_and(StrKind::is_raw)
                    {
                        self.uses_str_view = true;
                    }
                }
                self.scan_str_view_expr(value, kinds, cur, ret_is_str);
            }
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
    }

    /// Mirror of `scan_str_eq_expr` for the S05 view scan: a call arg
    /// flowing into a Str parameter emits a view, so the scan sets
    /// `uses_str_view` when one is present anywhere in the fn.
    /// `ret_is_str` is the enclosing fn's return kind, threaded through
    /// all nesting: a `return` inside a branch still returns from the
    /// fn, so its Str expectation counts there too.
    fn scan_str_view_expr(
        &mut self,
        e: &Expr,
        kinds: &HashMap<String, StrKind>,
        cur: &[String],
        ret_is_str: bool,
    ) {
        match e {
            Expr::Call { func, args, .. } => {
                if let Expr::Path(p) = func.as_ref() {
                    // S06 fix (muse 35183): a Some/Ok/Err payload
                    // that is a proven string may take a view or a
                    // copy at an enclosing site (let / call arg /
                    // return / struct field / variant payload) — the
                    // enclosing site cannot be seen from here, so
                    // flag conservatively; an unused import is inert.
                    if matches!(p.as_str(), "Some" | "Ok" | "Err") && args.len() == 1 {
                        if expr_str_kind(&args[0], kinds, cur, self).is_some() {
                            self.uses_str_view = true;
                        }
                    } else if let Some((_, payloads)) = self.resolve_variant(cur, p) {
                        // S06 (b): variant payloads.
                        for (i, a) in args.iter().enumerate() {
                            if payloads.get(i).map(|t| ty_is_str(t)).unwrap_or(false)
                                && expr_str_kind(a, kinds, cur, self).is_some()
                            {
                                self.uses_str_view = true;
                            }
                        }
                    } else if let Ok(Resolved::Local(mangled)) = self.resolve_name(cur, p) {
                        if let Some(params) = self.fn_params(&mangled) {
                            for (i, a) in args.iter().enumerate() {
                                if params.get(i).map(|t| ty_is_str(t)).unwrap_or(false)
                                    && expr_str_kind(a, kinds, cur, self).is_some_and(StrKind::is_raw)
                                {
                                    self.uses_str_view = true;
                                }
                            }
                        }
                    } else if let Ok(Resolved::External(bare)) = self.resolve_name(cur, p) {
                        // S06 (c): imported fns, from their scanned
                        // parameter types.
                        if let Some(params) = self.external_fn_params(&bare) {
                            for (i, a) in args.iter().enumerate() {
                                if params.get(i).map(|t| ty_is_str(t)).unwrap_or(false)
                                    && expr_str_kind(a, kinds, cur, self).is_some()
                                {
                                    self.uses_str_view = true;
                                }
                            }
                        }
                    }
                }
                self.scan_str_view_expr(func, kinds, cur, ret_is_str);
                for a in args {
                    self.scan_str_view_expr(a, kinds, cur, ret_is_str);
                }
            }
            Expr::MethodCall { recv, args, .. } => {
                self.scan_str_view_expr(recv, kinds, cur, ret_is_str);
                for a in args {
                    self.scan_str_view_expr(a, kinds, cur, ret_is_str);
                }
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.scan_str_view_expr(l, kinds, cur, ret_is_str);
                self.scan_str_view_expr(r, kinds, cur, ret_is_str);
            }
            Expr::Ref { inner, .. } => {
                // M4 (s05f): `&m` of a raw String lowers to the Str
                // view, which needs the STR_PTR/STR_LEN macros.
                if expr_str_kind(inner, kinds, cur, self).is_some_and(StrKind::is_raw) {
                    self.uses_str_view = true;
                }
                self.scan_str_view_expr(inner, kinds, cur, ret_is_str);
            }
            Expr::Unary(_, x)
            | Expr::Deref(x)
            | Expr::Field { recv: x, .. }
            | Expr::Cast(x, _)
            | Expr::Try(x) => self.scan_str_view_expr(x, kinds, cur, ret_is_str),
            Expr::Index { recv, idx } => {
                self.scan_str_view_expr(recv, kinds, cur, ret_is_str);
                self.scan_str_view_expr(idx, kinds, cur, ret_is_str);
            }
            Expr::Block(stmts) => {
                for s in stmts {
                    self.scan_str_view_stmt(s, kinds, cur, ret_is_str);
                }
            }
            Expr::If { cond, then, els } => {
                self.scan_str_view_expr(cond, kinds, cur, ret_is_str);
                for s in then {
                    self.scan_str_view_stmt(s, kinds, cur, ret_is_str);
                }
                if let Some(e) = els {
                    self.scan_str_view_expr(e, kinds, cur, ret_is_str);
                }
            }
            Expr::While { cond, body } => {
                self.scan_str_view_expr(cond, kinds, cur, ret_is_str);
                for s in body {
                    self.scan_str_view_stmt(s, kinds, cur, ret_is_str);
                }
            }
            Expr::For { iter, body, .. } => {
                self.scan_str_view_expr(iter, kinds, cur, ret_is_str);
                for s in body {
                    self.scan_str_view_stmt(s, kinds, cur, ret_is_str);
                }
            }
            Expr::Loop(stmts) => {
                for s in stmts {
                    self.scan_str_view_stmt(s, kinds, cur, ret_is_str);
                }
            }
            Expr::Match { scrutinee, arms } => {
                self.scan_str_view_expr(scrutinee, kinds, cur, ret_is_str);
                for arm in arms {
                    for s in &arm.stmts {
                        self.scan_str_view_stmt(s, kinds, cur, ret_is_str);
                    }
                    if let Some(t) = &arm.tail {
                        self.scan_str_view_expr(t, kinds, cur, ret_is_str);
                    }
                }
            }
            Expr::StructLit { name, fields } => {
                // S06 (a): a proven-string value in a string-typed
                // field takes a view (or a copy in return position).
                if let Ok(Resolved::Local(mangled)) = self.resolve_name(cur, name) {
                    if let Some(tys) = self.struct_field_tys(&mangled) {
                        for (fname2, fexpr) in fields {
                            if let Some((_, fty)) = tys.iter().find(|(n, _)| n == fname2) {
                                if ty_is_str(fty)
                                    && expr_str_kind(fexpr, kinds, cur, self).is_some()
                                {
                                    self.uses_str_view = true;
                                }
                            }
                        }
                    }
                }
                for (_, fexpr) in fields {
                    self.scan_str_view_expr(fexpr, kinds, cur, ret_is_str);
                }
            }
            Expr::BuiltinPrint { args, .. } => {
                for a in args {
                    self.scan_str_view_expr(a, kinds, cur, ret_is_str);
                }
            }
            Expr::Tuple(es) | Expr::Array(es) => {
                for x in es {
                    self.scan_str_view_expr(x, kinds, cur, ret_is_str);
                }
            }
            _ => {}
        }
    }

    fn scan_stmt(&mut self, s: &Stmt) {
        match s {
            Stmt::Let { ty, init, .. } => {
                if let Some(t) = ty {
                    self.scan_ty(t);
                }
                if let Some(e) = init {
                    self.scan_expr(e);
                }
            }
            Stmt::Return(e) => {
                if let Some(e) = e {
                    self.scan_expr(e);
                }
            }
            Stmt::Expr(e) => self.scan_expr(e),
            Stmt::Assign { target, value } => {
                self.scan_expr(value);
                match target {
                    AssignTarget::Field { recv, .. } => self.scan_expr(recv),
                    AssignTarget::Index { recv, idx } => {
                        self.scan_expr(recv);
                        self.scan_expr(idx);
                    }
                    AssignTarget::Deref(x) => self.scan_expr(x),
                    _ => {}
                }
            }
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
    }

    fn scan_expr(&mut self, e: &Expr) {
        match e {
            Expr::BuiltinPrint { name, args } => {
                if name == "println" || name == "format" {
                    self.uses_print = true;
                }
                if name == "format" {
                    self.uses_format = true;
                }
                // Cluster 6 (muse 44477/44585): the fmt helpers a
                // spec needs, conservatively per arg shape (the
                // desugar rejects unprovable specs later; the scan
                // only has to be a superset of what lowering uses).
                // `print!` is included: hoist turns it into a
                // format! whose fmt the scan would otherwise miss.
                if matches!(name.as_str(), "println" | "format" | "print") {
                    if let Some(Expr::Str(fmt)) = args.first() {
                        if let Ok(segs) = parse_fmt(fmt, "<scan>") {
                            let mut any = false;
                            let mut implicit: usize = 0;
                            for seg in &segs {
                                if let FmtSeg::Hole { arg, spec, .. } = seg {
                                    // Cluster 8 (muse 44846): a char
                                    // argument is rendered via
                                    // `str_from_rune` (str.sla), so the
                                    // str import is needed. Resolve the
                                    // hole the way `rewrite_print` does
                                    // and infer its type the way
                                    // `rewrite_hole` does (a fn call
                                    // returning char counts too).
                                    let resolved: Option<&Expr> = match arg {
                                        FmtArgRef::Implicit => {
                                            let a = args.get(1 + implicit);
                                            implicit += 1;
                                            a
                                        }
                                        FmtArgRef::Positional(n) => {
                                            args.get(1 + *n)
                                        }
                                        FmtArgRef::Named(nm) => {
                                            if self
                                                .scan_tys
                                                .get(nm)
                                                .is_some_and(|t| t == "char")
                                            {
                                                self.uses_str = true;
                                            }
                                            None
                                        }
                                    };
                                    if let Some(a) = resolved {
                                        if infer_expr_ty(
                                            a,
                                            &self.scan_tys,
                                            &self.scan_cur,
                                            self,
                                        )
                                        .is_some_and(|t| norm_ty(&t) == "char")
                                        {
                                            self.uses_str = true;
                                        }
                                    }
                                    if spec.debug {
                                        self.uses_fmt_debug_string = true;
                                        any = true;
                                    }
                                    if spec.radix.is_some() {
                                        self.uses_fmt_int = true;
                                        any = true;
                                    }
                                    if spec.width.is_some()
                                        && spec.radix.is_none()
                                        && !spec.debug
                                    {
                                        self.uses_fmt_int = true;
                                        self.uses_fmt_pad_string = true;
                                        any = true;
                                    }
                                }
                            }
                            if any {
                                // The helpers use Str views and the
                                // STRING_BUF_AS_STR macros.
                                self.uses_str = true;
                                self.uses_str_view = true;
                            }
                        }
                    }
                }
                // Desugar batch (muse 35798): print! lowers to
                // format! + str_print, so it needs the print/fmt
                // imports, str.sla (str_print) and string.sa
                // (STR_PTR/STR_LEN macros for the Str view).
                if name == "print" {
                    self.uses_print = true;
                    self.uses_str = true;
                    self.uses_str_view = true;
                }
                for a in args {
                    self.scan_expr(a);
                }
            }
            Expr::MethodCall { recv, name, args } => {
                if name == "count" && args.is_empty() {
                    if let Expr::Call { func, args: cargs, .. } = recv.as_ref() {
                        if let Expr::Path(p) = func.as_ref() {
                            if p == "std::env::args" && cargs.is_empty() {
                                self.uses_args = true;
                            }
                        }
                    }
                }
                // M3 Vec whitelist (see m3-vec-probe/REPORT.md): the
                // SLA Vec surface is push/pop/remove/len + index.
                // `pop()` returns Option<T>, so its match arms need
                // the option import too.
                if matches!(name.as_str(), "push" | "pop" | "remove" | "len") {
                    self.uses_vec = true;
                }
                // Cluster 8 (muse 44846): `.len()` on a string
                // lowers to `str_len` (str.sla) of a Str view
                // (STR_PTR/STR_LEN macros). The scan cannot tell a
                // string receiver from a Vec receiver, so the str
                // imports are set for any `.len()` (superset; an
                // unused import is harmless).
                if name == "len" {
                    self.uses_str = true;
                    self.uses_str_view = true;
                }
                // D-IMPL-3 (muse 42420): `push_str` lowers to
                // `format!` (raw String receiver) or `str_concat`
                // (Str receiver), so it needs the print/fmt imports
                // plus the str imports for the concat route.
                if name == "push_str" {
                    self.uses_print = true;
                    self.uses_format = true;
                    self.uses_str = true;
                    self.uses_str_view = true;
                }
                // D-IMPL-3 (muse 42420): `.to_string()` on an integer
                // lowers to `format!`, so it needs the fmt import;
                // the str import arrives with it (STRING_BUF_AS_STR
                // for printing the result, string-probe S04).
                if name == "to_string" {
                    self.uses_format = true;
                    self.uses_str = true;
                }
                // D-IMPL-3 (muse 42420): `.chars()` lowers to a
                // `str_rune_step` traversal, so it needs the str
                // import (str_len / str_rune_step / str_from_rune)
                // plus the string.sa macros (STR_PTR/STR_LEN for the
                // receiver view).
                if name == "chars" {
                    self.uses_str = true;
                    self.uses_str_view = true;
                }
                // D-IMPL-3 (muse 42420): `.contains()` lowers to
                // the wrap-string extern `sla_string_index_of`
                // (>= 0), so it needs the string.sa macros
                // (STR_PTR/STR_LEN for the receiver/needle views)
                // plus the wrap/string.sla import.
                if name == "contains" {
                    self.uses_str_view = true;
                    self.uses_str_wrap = true;
                }
                // D-IMPL-4 (muse 42833): `.split()` lowers to the
                // desugar helper `rsa_str_split_collect`, which needs
                // the str import (`str_len` / `str_rune_step` /
                // `str_from_rune` / `str_equal` / `str_concat`), the
                // string.sa macros (STR_PTR/STR_LEN for the
                // accumulator views), the fmt import (`format("")`
                // for the empty accumulator — fmt.sai arrives only
                // under `uses_print`, so split sets it even when the
                // file has no `println!`) and the Vec import
                // (`Vec::new` / `push` for the collected parts).
                // D-IMPL-4-G1 (muse 43115): a multi-rune literal
                // separator takes the `index_of` helper instead, which
                // needs the wrap/string.sla import
                // (`sla_string_index_of`) on top.
                if name == "split" {
                    self.uses_str = true;
                    self.uses_str_view = true;
                    self.uses_format = true;
                    self.uses_print = true;
                    self.uses_vec = true;
                    if args.iter().any(|a| split_sep_is_empty(a)) {
                        self.uses_split_empty = true;
                    } else if args.iter().any(|a| split_sep_is_multi(a)) {
                        self.uses_split_multi = true;
                        self.uses_str_wrap = true;
                    } else {
                        self.uses_split = true;
                    }
                }
                // D-IMPL-3 (muse 42420): `.trim()` lowers to the
                // guarded helper `rsa_str_trim_guarded`, so it needs
                // the str import (`str_slice`) plus the wrap/string.sla
                // import (the trim externs) and the string.sa macros
                // (STR_PTR/STR_LEN for the receiver view).
                if name == "trim" {
                    self.uses_str = true;
                    self.uses_str_view = true;
                    self.uses_str_wrap = true;
                    self.uses_trim = true;
                }
                if name == "pop" {
                    self.uses_option = true;
                }
                // D-IMPL-4-G3 (muse 43317): `it.next()` emits
                // `Some(...)` / `None`, and `it.next().unwrap_or(..)`
                // emits a `Some` / `None` match — both need the
                // option import, which the scan must set from the
                // method name (the emitted constructors are SLA text,
                // not `.rsa` calls, so no `Some` call is ever scanned
                // for them).
                if matches!(name.as_str(), "next" | "unwrap_or") {
                    self.uses_option = true;
                }
                self.scan_expr(recv);
                for a in args {
                    self.scan_expr(a);
                }
            }
            Expr::Call { func, args, .. } => {
                if let Expr::Path(p) = func.as_ref() {
                    match p.as_str() {
                        "Some" | "None" => self.uses_option = true,
                        "Ok" | "Err" => self.uses_result = true,
                        "Vec::new" => self.uses_vec = true,
                        "String::new" => {
                            self.uses_format = true;
                            self.uses_str = true;
                        }
                        "String::from" => {
                            self.uses_format = true;
                            self.uses_str = true;
                        }
                        _ => {}
                    }
                }
                self.scan_expr(func);
                for a in args {
                    self.scan_expr(a);
                }
            }
            Expr::Binary(op, l, r) => {
                // Cluster 7 (muse 44732): any `/` / `%` needs the
                // div/rem zero-check helpers (the desugar picks the
                // signed/unsigned variant by inferred type; the scan
                // only has to be a superset of what lowering uses).
                if op == "/" {
                    self.uses_arith_div = true;
                } else if op == "%" {
                    self.uses_arith_rem = true;
                }
                self.scan_expr(l);
                self.scan_expr(r);
            }
            Expr::Range(l, r) => {
                self.scan_expr(l);
                self.scan_expr(r);
            }
            Expr::Unary(_, x) | Expr::Deref(x) => self.scan_expr(x),
            Expr::Try(x) => self.scan_expr(x),
            Expr::Cast(x, ty) => {
                self.scan_expr(x);
                self.scan_ty(ty);
            }
            Expr::Ref { inner, .. } => self.scan_expr(inner),
            Expr::Field { recv, .. } => self.scan_expr(recv),
            Expr::Index { recv, idx } => {
                self.uses_vec = true;
                self.scan_expr(recv);
                self.scan_expr(idx);
            }
            Expr::Block(stmts) => {
                for s in stmts {
                    self.scan_stmt(s);
                }
            }
            Expr::If { cond, then, els } => {
                self.scan_expr(cond);
                for s in then {
                    self.scan_stmt(s);
                }
                if let Some(e) = els {
                    self.scan_expr(e);
                }
            }
            Expr::While { cond, body } => {
                self.scan_expr(cond);
                for s in body {
                    self.scan_stmt(s);
                }
            }
            Expr::For { iter, body, .. } => {
                self.scan_expr(iter);
                for s in body {
                    self.scan_stmt(s);
                }
            }
            Expr::Loop(stmts) => {
                for s in stmts {
                    self.scan_stmt(s);
                }
            }
            Expr::Tuple(es) | Expr::Array(es) => {
                for x in es {
                    self.scan_expr(x);
                }
            }
            Expr::Match { scrutinee, arms } => {
                self.scan_expr(scrutinee);
                for arm in arms {
                    for s in &arm.stmts {
                        self.scan_stmt(s);
                    }
                    if let Some(t) = &arm.tail {
                        self.scan_expr(t);
                    }
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_, fexpr) in fields {
                    self.scan_expr(fexpr);
                }
            }
            Expr::Path(p) if p == "None" => {
                self.uses_option = true;
            }
            _ => {}
        }
    }
}

/// Strip all whitespace from a type string: parse_type joins tokens
/// with spaces (`Option < i32 >`), lowering works on the compact form.
pub(crate) fn norm_ty(ty: &str) -> String {
    ty.chars().filter(|c| !c.is_whitespace()).collect()
}

/// A path whose normal return-call lowering cannot select special
/// constructors, runtime stubs or compiler helper overloads.
pub(crate) fn ordinary_unit_tail_call_path(path: &str) -> bool {
    !matches!(path, "Some" | "None" | "Ok" | "Err")
        && !["Vec::", "String::", "std::", "rsa_", "__rsa_", "str_"]
            .iter().any(|prefix| path.starts_with(prefix))
}

fn is_plain_type_name(s: &str) -> bool {
    let mut bytes = s.bytes();
    bytes.next().is_some_and(|b| b.is_ascii_alphabetic() || b == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !matches!(s, "_" | "Self" | "self" | "super" | "crate")
}

/// Names supplied outside the in-crate resolver by primitives or the
/// Rust 2021 prelude. Their validity as concrete aliases is deliberately
/// not decided here (e.g. a bare trait or incomplete generic).
/// See https://doc.rust-lang.org/std/prelude/v1/index.html and
/// https://doc.rust-lang.org/core/prelude/rust_2021/index.html.
fn is_ambient_rust_2021_name(name: &str) -> bool {
    matches!(
        name,
        "bool" | "char" | "str" | "f16" | "f32" | "f64" | "f128"
            | "i8" | "i16" | "i32" | "i64" | "i128" | "isize"
            | "u8" | "u16" | "u32" | "u64" | "u128" | "usize"
            | "Box" | "String" | "Vec" | "Option" | "Result"
            | "Clone" | "Copy" | "Debug" | "Default" | "Hash"
            | "Eq" | "Ord" | "PartialEq" | "PartialOrd"
            | "Send" | "Sized" | "Sync" | "Unpin" | "Drop"
            | "Fn" | "FnMut" | "FnOnce" | "AsyncFn" | "AsyncFnMut" | "AsyncFnOnce"
            | "AsMut" | "AsRef" | "From" | "Into" | "TryFrom" | "TryInto"
            | "ToOwned" | "ToString" | "DoubleEndedIterator" | "ExactSizeIterator"
            | "Extend" | "Iterator" | "IntoIterator" | "FromIterator"
            | "std" | "core" | "alloc"
    )
}

fn ignored_rsa_std_binding(module: &LoadedModule, name: &str) -> bool {
    module.items.iter().any(|item| {
        let Item::Use { path, alias, .. } = item else {
            return false;
        };
        path.split("::").next() == Some("rsa_std")
            && alias.as_deref().or_else(|| path.rsplit("::").next()) == Some(name)
    })
}

/// Split `Base<Arg, ...>` into (base, args) on top-level commas;
/// returns None for a non-generic type.
pub(crate) fn split_generic(norm: &str) -> Option<(String, Vec<String>)> {
    let lt = norm.find('<')?;
    if !norm.ends_with('>') {
        return None;
    }
    let base = norm[..lt].to_string();
    let inner = &norm[lt + 1..norm.len() - 1];
    let mut args = Vec::new();
    let mut depth = 0usize;
    let mut cur = String::new();
    for ch in inner.chars() {
        match ch {
            '<' => {
                depth += 1;
                cur.push(ch);
            }
            '>' => {
                depth -= 1;
                cur.push(ch);
            }
            ',' if depth == 0 => {
                args.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() || args.is_empty() {
        args.push(cur);
    }
    Some((base, args))
}

fn map_ty(ty: &str, ctx: &str, cur: &[String], cx: &Cx) -> RsaResult<String> {
    map_ty_d(ty, ctx, cur, cx, 0)
}

/// Depth-guarded worker for `map_ty`: `depth` counts type-nesting
/// levels (borrow / generic / alias hops). A cycle can only pass
/// through alias hops, so the cap also bounds alias expansion.
fn map_ty_d(ty: &str, ctx: &str, cur: &[String], cx: &Cx, depth: usize) -> RsaResult<String> {
    if depth > 32 {
        return Err(RsaError::lower(format!(
            "in {ctx}: type expansion is too deep (cyclic type alias?)"
        )));
    }
    let norm = norm_ty(ty);
    // Exact scalar / Str mappings first. `&str` / `&String` map to
    // `Str` here (PLAN.md §2; M4 s05f: a &String value is the Str view)
    // -- ahead of the borrow arm below, which would otherwise recurse
    // into bare `str` and fail.
    match norm.as_str() {
        "i32" | "i64" | "u32" | "u64" | "bool" => return Ok(norm),
        // PLAN.md §2: String -> Str. &str / &String params map to
        // Str the same way (M4 s05f: a &String value is the Str view).
        "String" | "&str" | "&String" => return Ok("Str".to_string()),
        "char" => return Ok("i32".to_string()),
        // D10 Step 4 (muse 38375, Q5): the slice type `[u8]` maps to SLA
        // `[u8]` -- the only slice type with a mapping, because the Zig
        // v1 borrow-annotation contract accepts only `&[u8]` / `&ptr`
        // returns. Other `[T]` still have no mapping (they fail at
        // `resolve_name` below, as before).
        "[u8]" => return Ok("[u8]".to_string()),
        _ => {}
    }
    // D11 Step 1 (muse 41011/41012): borrow of a concrete generic
    // (`&Vec<T>`, `&Option<T>`, `&Result<T, E>`) -- strip the borrow
    // before `split_generic` below, which would otherwise see base
    // `&Vec` and reject. M4: borrow types lower to SLA `&T` (SLA `&`
    // covers read and write; there is no `&mut` in SLA -- the P07/P08
    // checks that tell them apart live in the frontend borrow pass).
    // `&mut String` / `&mut str` have no story (a Str view cannot
    // be written through) and are rejected; nested `&&T` lands later.
    if norm.starts_with('&') {
        let inner = norm
            .strip_prefix("&mut")
            .or_else(|| norm.strip_prefix('&'))
            .unwrap_or(&norm);
        if inner.starts_with('&') {
            return Err(RsaError::lower(format!(
                "in {ctx}: nested borrow type '{ty}' lands after M4 in rust2asm v1"
            )));
        }
        if norm.starts_with("&mut") && (inner == "String" || inner == "str") {
            return Err(RsaError::lower(format!(
                "in {ctx}: `&mut {inner}` has no lowering in the M4 slice: a Str view cannot be written through (see s05-view-coercion/REPORT.md)"
            )));
        }
        return Ok(format!("&{}", map_ty_d(inner, ctx, cur, cx, depth + 1)?));
    }
    if let Some((base, args)) = split_generic(&norm) {
        return match base.as_str() {
            "Option" => {
                if args.len() != 1 {
                    return Err(RsaError::lower(format!(
                        "in {ctx}: type '{ty}' is not a valid Option<T>"
                    )));
                }
                Ok(format!("Option<{}>", map_ty_d(&args[0], ctx, cur, cx, depth + 1)?))
            }
            "Result" => {
                if args.len() != 2 {
                    return Err(RsaError::lower(format!(
                        "in {ctx}: type '{ty}' is not a valid Result<T, E>"
                    )));
                }
                Ok(format!(
                    "Result<{}, {}>",
                    map_ty_d(&args[0], ctx, cur, cx, depth + 1)?,
                    map_ty_d(&args[1], ctx, cur, cx, depth + 1)?
                ))
            }
            "Vec" => {
                if args.len() != 1 {
                    return Err(RsaError::lower(format!(
                        "in {ctx}: type '{ty}' is not a valid Vec<T>"
                    )));
                }
                Ok(format!("Vec<{}>", map_ty_d(&args[0], ctx, cur, cx, depth + 1)?))
            }
            other => Err(RsaError::lower(format!(
                "in {ctx}: generic type '{other}<...>' has no SLA mapping in the M2 first slice"
            ))),
        };
    }
    // D11 Step 2 (muse 41011/41012): same-module type alias — expand
    // (depth-guarded) before name resolution. `::` paths are not
    // aliases in v1 (cross-module alias paths land later).
    if !norm.contains("::") {
        if let Some(target) = cx.type_alias(cur, &norm).map(|s| s.to_string()) {
            return map_ty_d(&target, ctx, cur, cx, depth + 1);
        }
    }
    match cx.resolve_name(cur, &norm) {
        Ok(Resolved::Local(mangled)) => {
            let is_type = cx
                .items
                .values()
                .any(|info| info.mangled == mangled && info.kind != Kind::Fn);
            if is_type {
                Ok(mangled)
            } else {
                Err(RsaError::lower(format!(
                    "in {ctx}: '{ty}' names a function, not a type"
                )))
            }
        }
        Ok(Resolved::External(bare)) => Err(RsaError::lower(format!(
            "in {ctx}: package item '{bare}' is not a type (packages export fns only in v1)"
        ))),
        Err(_) => Err(RsaError::lower(format!(
            "in {ctx}: type '{ty}' has no SLA mapping in the M2 second step"
        ))),
    }
}

fn is_int_ty(ty: &str) -> bool {
    matches!(ty, "i32" | "i64" | "u32" | "u64")
}

/// All names bound inside a fn body (`let`, params, `for` vars,
/// match-pattern bindings). Value-position bare paths in this set are
/// locals and lower verbatim; other bare paths resolve as items.
fn collect_locals(f: &FnItem) -> HashSet<String> {
    let mut out: HashSet<String> = HashSet::new();
    for p in &f.params {
        out.insert(p.name.clone());
    }
    collect_locals_stmts(&f.body, &mut out);
    out
}

pub(crate) fn collect_locals_stmts(stmts: &[Stmt], out: &mut HashSet<String>) {
    for s in stmts {
        match s {
            Stmt::Let { name, init, .. } => {
                out.insert(name.clone());
                if let Some(e) = init {
                    collect_locals_expr(e, out);
                    // D-IMPL-4-G3 (muse 43317): a split iterator
                    // binding `let <name> = <recv>.split(...)` also
                    // declares its two synthetic bindings (see the
                    // Stmt::Let arm in `lower_stmt`), so the
                    // `it.next()` / bare-use guards in `lower_expr`
                    // can tell an iterator name from any other local
                    // by the synthetic `parts` name alone.
                    if let Expr::MethodCall { name: mname, .. } = e {
                        if mname == "split" {
                            out.insert(split_iter_parts_name(name));
                            out.insert(split_iter_idx_name(name));
                        }
                    }
                }
            }
            Stmt::Return(e) => {
                if let Some(e) = e {
                    collect_locals_expr(e, out);
                }
            }
            Stmt::Expr(e) => collect_locals_expr(e, out),
            // M4: assignment targets can nest locals in their
            // receiver / index / deref subexpressions.
            Stmt::Assign { target, value } => {
                collect_locals_expr(value, out);
                match target {
                    AssignTarget::Field { recv, .. } => collect_locals_expr(recv, out),
                    AssignTarget::Index { recv, idx } => {
                        collect_locals_expr(recv, out);
                        collect_locals_expr(idx, out);
                    }
                    AssignTarget::Deref(x) => collect_locals_expr(x, out),
                    _ => {}
                }
            }
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
    }
}

fn collect_locals_expr(e: &Expr, out: &mut HashSet<String>) {
    match e {
        Expr::Call { func, args, .. } | Expr::MethodCall { recv: func, args, .. } => {
            collect_locals_expr(func, out);
            for a in args {
                collect_locals_expr(a, out);
            }
        }
        Expr::Binary(_, l, r) | Expr::Index { recv: l, idx: r } | Expr::Range(l, r) => {
            collect_locals_expr(l, out);
            collect_locals_expr(r, out);
        }
        Expr::Unary(_, x)
        | Expr::Deref(x)
        | Expr::Ref { inner: x, .. }
        | Expr::Field { recv: x, .. }
        | Expr::Cast(x, _)
        | Expr::Try(x) => collect_locals_expr(x, out),
        Expr::Block(stmts) => collect_locals_stmts(stmts, out),
        Expr::If { cond, then, els } => {
            collect_locals_expr(cond, out);
            collect_locals_stmts(then, out);
            if let Some(e) = els {
                collect_locals_expr(e, out);
            }
        }
        Expr::While { cond, body } => {
            collect_locals_expr(cond, out);
            collect_locals_stmts(body, out);
        }
        Expr::For { var, iter, body, .. } => {
            out.insert(var.clone());
            collect_locals_expr(iter, out);
            collect_locals_stmts(body, out);
        }
        Expr::Loop(stmts) => collect_locals_stmts(stmts, out),
        Expr::Match { scrutinee, arms } => {
            collect_locals_expr(scrutinee, out);
            for arm in arms {
                if let Pattern::Variant { bindings, .. } = &arm.pattern {
                    for b in bindings {
                        if b != "_" {
                            out.insert(b.clone());
                        }
                    }
                }
                collect_locals_stmts(&arm.stmts, out);
                if let Some(t) = &arm.tail {
                    collect_locals_expr(t, out);
                }
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, fexpr) in fields {
                collect_locals_expr(fexpr, out);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                collect_locals_expr(a, out);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for x in es {
                collect_locals_expr(x, out);
            }
        }
        _ => {}
    }
}

/// What the frontend can prove about a value's string representation
/// (S07 fix, muse 34135). `.rsa` `String`/`&str` map to SLA `Str`,
/// but a string literal or a `format!` result is a raw SLA String,
/// and the two do not interoperate (S05). The raw form splits in two
/// (D-IMPL-4-F1): a literal is a slice (`Raw`), a `format!` result is
/// a String buffer (`RawBuf`), and a direct `STR_LEN` view reads the
/// buffer capacity instead of the content length. `==`/`!=` on strings
/// must lower to a content comparison (`str_eq` for raw, `str_equal` for
/// Str); anything unprovable is loudly rejected, never silently
/// compared by handle.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrKind {
    /// Raw SLA String that is a slice: a string literal, or a local
    /// bound from one. A direct `STR_PTR`/`STR_LEN` view reads its
    /// true length.
    Raw,
    /// Raw SLA String that is a String buffer (Vec): a `format!`
    /// result, `String::new` / `String::from` / `.to_string()`, or a
    /// local bound from one. A direct `STR_PTR`/`STR_LEN` view reads
    /// the buffer capacity, not the content length (D-IMPL-4-F1: the
    /// SLA codegen sizes a `format` buffer at the literal length plus
    /// 24 per interpolated argument, and `STR_LEN` is `SLICE_GET_LEN`,
    /// which reads the second word = capacity); views of a buffer must
    /// go through `STRING_BUF_AS_STR` (`VEC_AS_SLICE`, which reads
    /// `Vec_len`). A literal must NOT take that form (`VEC_AS_SLICE`
    /// reads past a 16-byte slice: probed `BorrowConflict`,
    /// p_f1_literal).
    RawBuf,
    /// SLA `Str`: an annotated `String` / `&str` binding, param, or
    /// fn return.
    Str,
}

impl StrKind {
    /// Whether this kind is a raw String in either representation
    /// (slice or buffer). Most sites only need "raw vs Str"; the view
    /// builders split Raw from RawBuf themselves.
    fn is_raw(self) -> bool {
        matches!(self, StrKind::Raw | StrKind::RawBuf)
    }
}

/// A `.rsa` type string names a Str value iff it normalizes to
/// `String` or `&str` (map_ty maps both to SLA `Str`).
fn ty_is_str(ty: &str) -> bool {
    // M4 (s05f): `&String` is a Str expectation too — a `&String`
    // parameter takes the Str view, same as `&str`.
    matches!(norm_ty(ty).as_str(), "String" | "&str" | "&String")
}

/// Whether `ty` is an integer type (S04, D-IMPL-3): the signed/unsigned
/// Rust integer types. Used by `expr_is_int` to prove a `.to_string()`
/// receiver (cast target / fn return type) is an integer.
fn ty_is_int(ty: &str) -> bool {
    matches!(
        norm_ty(ty).as_str(),
        "i8" | "i16" | "i32" | "i64" | "i128" | "isize" | "u8" | "u16" | "u32" | "u64" | "u128"
            | "usize"
    )
}

/// A type string names a Str value, in either spelling (S06 fix,
/// muse 35183): `.rsa` spellings (`String` / `&str` / `&String`)
/// and the already-mapped SLA spellings (`Str` / `&Str`). Return
/// types and external signatures arrive mapped, so payload-slot
/// detection must accept both.
fn ty_is_str_like(ty: &str) -> bool {
    ty_is_str(ty) || matches!(norm_ty(ty).as_str(), "Str" | "&Str")
}

/// Whether `ctor`'s payload sits in a string slot of `ty` (S06
/// fix): `Some` for `Option<String>`, `Ok` for `Result<String, E>`,
/// `Err` for `Result<T, String>`. Accepts both spellings.
fn ctor_payload_is_str(ctor: &str, ty: &str) -> bool {
    let Some((base, args)) = split_generic(&norm_ty(ty)) else {
        return false;
    };
    match (base.as_str(), ctor) {
        ("Option", "Some") => args.len() == 1 && ty_is_str_like(&args[0]),
        ("Result", "Ok") => args.len() == 2 && ty_is_str_like(&args[0]),
        ("Result", "Err") => args.len() == 2 && ty_is_str_like(&args[1]),
        _ => false,
    }
}

/// The payload type of `ctor` under the expected type `ty` (S06
/// fix): `Option<T>` -> `T` for `Some`, `Result<T, E>` -> `T` for
/// `Ok` and `E` for `Err`. None when `ty` is not that shape.
fn result_payload_ty(ctor: &str, ty: &str) -> Option<String> {
    let (base, args) = split_generic(&norm_ty(ty))?;
    match (base.as_str(), ctor) {
        ("Option", "Some") if args.len() == 1 => Some(args[0].clone()),
        ("Result", "Ok") if args.len() == 2 => Some(args[0].clone()),
        ("Result", "Err") if args.len() == 2 => Some(args[1].clone()),
        _ => None,
    }
}

/// View or copy site for a string value (S06 fix, muse 35183): a
/// view is zero-copy and only valid while the source String lives
/// in the current frame; a copy owns its bytes and is required for
/// values that escape the frame (return position, S05 section 4.1).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StrSite {
    View,
    Copy,
}

/// Prove the string kind of an expression, if the frontend can:
/// string literals and `format!` results are raw Strings; a bare
/// local takes its recorded kind; a call to a fn declared to return
/// `String`/`&str` is Str; a cast to `String`/`&str` is Str. Anything
/// else (fields, indexing, method results, `?`, match bindings, ...)
/// is unprovable here and yields None - the `==`/`!=` arm rejects
/// loudly rather than guessing. `for` vars and match bindings get no
/// entry either (their element/payload type is not tracked).
fn expr_str_kind(
    e: &Expr,
    local_strs: &HashMap<String, StrKind>,
    cur: &[String],
    cx: &Cx,
) -> Option<StrKind> {
    match e {
        Expr::Str(_) => Some(StrKind::Raw),
        Expr::BuiltinPrint { name, .. } if is_format_builtin(name) => Some(StrKind::RawBuf),
        Expr::Path(p) if !p.contains("::") => local_strs.get(p).copied(),
        Expr::Call { func, args, .. } => {
            if let Expr::Path(p) = func.as_ref() {
                // D-IMPL-3 (muse 42420): `String::new()` lowers to
                // `format("")`, a raw String buffer — so a let-init from it
                // proves the local RawBuf.
                if p == "String::new" && args.is_empty() {
                    return Some(StrKind::RawBuf);
                }
                // D-IMPL-3 (muse 42420): `String::from(x)` lowers to
                // `format(...)`, a raw String buffer — so a let-init from it
                // proves the local RawBuf. Gated on arity only: an
                // invalid argument is rejected by the lowering
                // itself, so no kind escapes (same as `String::new`).
                if p == "String::from" && args.len() == 1 {
                    return Some(StrKind::RawBuf);
                }
                if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                    if let Some(Some(ret)) = cx.fn_ret(&mangled) {
                        if ty_is_str(&ret) {
                            return Some(StrKind::Str);
                        }
                    }
                }
            }
            None
        }
        // D-IMPL-3 (muse 42420): `.to_string()` on an integer lowers
        // to `format!`, which yields a raw String buffer — so a let-init (or
        // assignment) from it proves the local RawBuf. Only when the
        // receiver is provably an integer; otherwise the lowering
        // rejects the call itself and no kind is recorded.
        Expr::MethodCall { recv, name, .. } if name == "to_string" => {
            if expr_is_int(recv, cur, cx) {
                Some(StrKind::RawBuf)
            } else {
                None
            }
        }
        // D-IMPL-3 (muse 42420): `.trim()` on a proven string lowers
        // to the guarded helper, which yields a Str — so a let-init (or
        // assignment) from it proves the local Str. Only when the
        // receiver is provably a string; otherwise the lowering
        // rejects the call itself and no kind is recorded.
        Expr::MethodCall { recv, name, .. } if name == "trim" => {
            if expr_str_kind(recv, local_strs, cur, cx).is_some() {
                Some(StrKind::Str)
            } else {
                None
            }
        }
        // D-IMPL-4-G3 (muse 43317): `it.next().unwrap_or(d)`
        // yields a `&str` when the default is a proven string (the
        // receiver is always a split iterator's `.next()`, i.e.
        // `Option<&str>`, so the result is `&str` iff the default is
        // string-like) — so a let-init from it proves the local Str,
        // like `.trim()`. Anything else lowers (or is rejected) at
        // the call site, so no kind escapes here either.
        Expr::MethodCall { recv, name, args } if name == "unwrap_or" => {
            let is_next =
                matches!(recv.as_ref(), Expr::MethodCall { name: n, .. } if n == "next");
            if is_next
                && args.len() == 1
                && expr_str_kind(&args[0], local_strs, cur, cx).is_some()
            {
                Some(StrKind::Str)
            } else {
                None
            }
        }
        Expr::Cast(_, ty) => {
            if ty_is_str(ty) {
                Some(StrKind::Str)
            } else {
                None
            }
        }
        // M4 (s05f): `&m` of a raw String IS the Str view, so the
        // borrow expression has Str kind. `&mut` of a String has no
        // lowering, and `&s` of a Str local (`&&str`) is not a Str
        // value, so neither yields a kind here.
        Expr::Ref { mutable, inner } => {
            if !mutable && expr_str_kind(inner, local_strs, cur, cx).is_some_and(StrKind::is_raw) {
                Some(StrKind::Str)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Whether `e` can be proven an integer (S04, D-IMPL-3): an integer
/// literal, an arithmetic expression of integers, a unary minus of an
/// integer, a cast to an integer type, or a call to a fn returning an
/// integer. Bare locals are NOT provable here: the lowering carries no
/// local-int map (threading one through `lower_expr` would touch every
/// call site — see D-IMPL-3-L3), so a variable receiver is loudly
/// rejected at the `.to_string()` site instead of silently assumed.
fn expr_is_int(e: &Expr, cur: &[String], cx: &Cx) -> bool {
    match e {
        Expr::Int(_) => true,
        Expr::Binary(op, l, r) => {
            // Cluster 7 (muse 44811): desugar_arith wraps narrow
            // `+`/`-`/`*` results as `((v << k) >> k)` and unsigned
            // results as `(v & mask)`, so a wrapped integer must
            // still prove through the shift/mask ops. Both sides
            // must prove int, so `&`/`|`/`^` on bools still do not
            // prove (bool literals are not int).
            matches!(
                op.as_str(),
                "+" | "-" | "*" | "/" | "%" | "<<" | ">>" | "&" | "|" | "^"
            ) && expr_is_int(l, cur, cx)
                && expr_is_int(r, cur, cx)
        }
        Expr::Unary(op, inner) => op == "-" && expr_is_int(inner, cur, cx),
        Expr::Cast(_, ty) => ty_is_int(ty),
        Expr::Call { func, .. } => {
            if let Expr::Path(p) = func.as_ref() {
                // Cluster 7: the div/rem helpers take and return
                // integers by construction.
                if p.starts_with("rsa_div_raw") || p.starts_with("rsa_rem_raw") {
                    return true;
                }
                if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                    if let Some(Some(ret)) = cx.fn_ret(&mangled) {
                        return ty_is_int(&ret);
                    }
                }
            }
            false
        }
        _ => false,
    }
}

/// Build a zero-copy `Str` view of a raw SLA String that is a slice
/// (S05 fix, muse 34483, ruling A): `Str { ptr: STR_PTR(<arg>) as u64,
/// len: STR_LEN(<arg>) }`.
/// Only the slice record's (ptr, len) is read; no bytes are copied.
/// `arg` must be a cheap, single-evaluation expression (a string
/// literal or a bare local path): the macros materialize their operand
/// at each expansion site, so a call expression here would evaluate
/// twice (probed: v6_view_fmt_sideeffect.sla prints `tick` twice).
/// Non-trivial raw values are hoisted to a temp local by
/// `hoist_str_views` before lowering; if one still reaches here, the
/// caller rejects loudly instead of duplicating it.
/// A String buffer must NOT take this form (its second word is the
/// capacity, not the length — D-IMPL-4-F1); use `str_view_of_buf`.
fn str_view_of(arg: &str) -> String {
    format!("Str {{ ptr: STR_PTR({arg}) as u64, len: STR_LEN({arg}) }}")
}

/// Build a zero-copy `Str` view of a raw SLA String that is a String
/// buffer (D-IMPL-4-F1): the buffer is a Vec, so the view must go
/// through `STRING_BUF_AS_STR` (`VEC_AS_SLICE`, which reads `Vec_len`),
/// the form the SLA codegen itself uses for String values
/// (`println.rs` `emit_print_string_value`, `call.rs`
/// `gen_str_eq_slice`). The macro expands twice (once per field), so
/// the same single-evaluation gate as `str_view_of` applies: `arg`
/// must be a bare local path. A string literal must NOT take this form
/// (`VEC_AS_SLICE` reads `Vec_len` at offset 16, past a 16-byte slice:
/// probed `BorrowConflict`, p_f1_literal).
fn str_view_of_buf(arg: &str) -> String {
    format!("Str {{ ptr: STR_PTR(STRING_BUF_AS_STR({arg})) as u64, len: STR_LEN(STRING_BUF_AS_STR({arg})) }}")
}

/// Whether `e` is a String buffer (Vec) rather than a slice: a literal
/// is a slice; a `format!` result is a buffer; a bare local propagates
/// its stored kind; `&raw` recurses into the inner. Only literals,
/// bare locals and `&`-borrows reach the view builders, so anything
/// else answers false (the caller rejects it loudly).
fn expr_is_str_buf(e: &Expr, local_strs: &HashMap<String, StrKind>) -> bool {
    match e {
        Expr::Str(_) => false,
        Expr::Path(p) if !p.contains("::") => {
            local_strs.get(p) == Some(&StrKind::RawBuf)
        }
        Expr::Ref { inner, .. } => expr_is_str_buf(inner, local_strs),
        _ => false,
    }
}

/// A raw-String expression that may be wrapped in a view in place: a
/// string literal or a bare local path. Anything else (notably a direct
/// `format!` call) must be hoisted first; wrapping it here would
/// evaluate it twice (see `str_view_of`).
fn is_view_coercible(e: &Expr) -> bool {
    matches!(e, Expr::Str(_) | Expr::Path(_))
}

/// Lower `e` as a raw String coerced to a `Str` view (S05 fix): wrap a
/// literal / local path in `str_view_of` (a slice) or `str_view_of_buf`
/// (a String buffer, D-IMPL-4-F1); a non-trivial raw value
/// reaching here was missed by the hoist pass and is loudly rejected
/// (duplicating it would evaluate it twice) instead of silently
/// miscompiled.
#[allow(clippy::too_many_arguments)]
fn lower_str_view_arg(
    e: &Expr,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    if !is_view_coercible(e) {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': cannot pass a computed String value to a Str parameter here: bind it to a `let` first (S05 view coercion needs a local to take the view of; see s05-view-coercion/REPORT.md section 3)"
        )));
    }
    let lowered = lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
    // D-IMPL-4-F1: a buffer takes the STRING_BUF_AS_STR form (a direct
    // STR_LEN would read its capacity); a slice takes the direct form.
    Ok(if expr_is_str_buf(e, local_strs) {
        str_view_of_buf(&lowered)
    } else {
        str_view_of(&lowered)
    })
}

/// (ptr, len) parts of a proven-string expression for the wrap-string
/// externs (D-IMPL-3 N03 `contains`, muse 42420): a raw slice
/// contributes `STR_PTR(x)` / `STR_LEN(x)`; a raw buffer contributes
/// the `STRING_BUF_AS_STR` form (D-IMPL-4-F1: a direct `STR_LEN` would
/// read its capacity); a Str contributes `x.ptr as ptr` / `x.len`
/// (a bare local only, or `&raw` recursing into the inner). A bare
/// local or literal only — a computed value would evaluate twice, S05.
/// Anything else is a loud rejection, not a guessed view.
#[allow(clippy::too_many_arguments)]
fn str_ptr_len_parts(
    e: &Expr,
    kind: StrKind,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<(String, String)> {
    match kind {
        StrKind::Raw | StrKind::RawBuf => {
            if !is_view_coercible(e) {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `.contains()` receiver/pattern must be a local String binding or a string literal (a computed String value has no proven view here - bind it to a `let` first)"
                )));
            }
            let lowered = lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
            if kind == StrKind::RawBuf {
                Ok((
                    format!("STR_PTR(STRING_BUF_AS_STR({lowered}))"),
                    format!("STR_LEN(STRING_BUF_AS_STR({lowered}))"),
                ))
            } else {
                Ok((format!("STR_PTR({lowered})"), format!("STR_LEN({lowered})")))
            }
        }
        StrKind::Str => {
            // `&raw` recurses into the inner: the view is of the inner.
            if let Expr::Ref { mutable, inner } = e {
                if !mutable {
                    if let Some(inner_kind) = expr_str_kind(inner, local_strs, cur, cx) {
                        if inner_kind.is_raw() {
                            return str_ptr_len_parts(
                                inner, inner_kind, in_main, fname, ret_ty, cur, locals,
                                local_strs, cx,
                            );
                        }
                    }
                }
            }
            if !matches!(e, Expr::Path(_)) {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `.contains()` receiver/pattern must be a local `&str` binding (a computed Str value has no proven view here - bind it to a `let` first)"
                )));
            }
            let lowered = lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
            Ok((format!("{lowered}.ptr as ptr"), format!("{lowered}.len")))
        }
    }
}

/// Str view expression of a proven-string expression (D-IMPL-3 N04a
/// `trim`, muse 42420): a raw slice contributes
/// `Str { ptr: STR_PTR(x) as u64, len: STR_LEN(x) }`; a raw buffer
/// contributes the `STRING_BUF_AS_STR` form (D-IMPL-4-F1); a Str
/// contributes the local itself (a bare local only, or `&raw`
/// recursing into the inner). A bare local or literal only — a computed
/// value would evaluate twice, S05. Anything else is a loud rejection,
/// not a guessed view. (Sibling of `str_ptr_len_parts`, which returns the
/// (ptr, len) parts for the wrap externs; trim needs the whole view
/// for the guarded helper.)
#[allow(clippy::too_many_arguments)]
fn str_view_expr(
    e: &Expr,
    kind: StrKind,
    method: &str,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    match kind {
        StrKind::Raw | StrKind::RawBuf => {
            if !is_view_coercible(e) {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `{method}` receiver must be a local String binding or a string literal (a computed String value has no proven view here - bind it to a `let` first)"
                )));
            }
            let lowered = lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
            Ok(if kind == StrKind::RawBuf {
                str_view_of_buf(&lowered)
            } else {
                str_view_of(&lowered)
            })
        }
        StrKind::Str => {
            // `&raw` recurses into the inner: the view is of the inner.
            if let Expr::Ref { mutable, inner } = e {
                if !mutable {
                    if let Some(inner_kind) = expr_str_kind(inner, local_strs, cur, cx) {
                        if inner_kind.is_raw() {
                            return str_view_expr(
                                inner, inner_kind, method, in_main, fname, ret_ty, cur, locals,
                                local_strs, cx,
                            );
                        }
                    }
                }
            }
            if !matches!(e, Expr::Path(_)) {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `{method}` receiver must be a local `&str` binding (a computed Str value has no proven view here - bind it to a `let` first)"
                )));
            }
            lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)
        }
    }
}

/// Which desugar arm a `.split()` separator takes (D-IMPL-4-G1,
/// muse 43115; D-IMPL-4-G2 adds the empty arm): single-rune separators
/// keep the owned-element helper (`rsa_str_split_collect`); multi-rune
/// separators take the `index_of` helper
/// (`rsa_str_split_collect_multi`); an empty separator takes the
/// per-rune helper (`rsa_str_split_collect_empty`). The arm is
/// decided once, in `split_sep_view`, from the literal;
/// `split_call_views` carries it to both call sites (`for` and
/// `.collect()`).
#[derive(Clone, Copy, PartialEq, Eq)]
enum SplitArm {
    Single,
    Multi,
    Empty,
}

/// Decode a string literal body (escapes stored verbatim by the lexer)
/// into its runes, plus whether every escape in it is one the SLA
/// layer is probed to decode. The accepted escapes mirror `char_code`
/// plus `\"` (only meaningful inside a string literal). SLA decoding
/// is probed (dimpl4g1 p_g1_escape / p_g1_escape2: `\n` `\t` `\r`
/// `\\` `\"` all decode — a 3-rune literal measures 3); `\'` and
/// `\0` decode here to a rune code but SLA rejects such a literal
/// outright (`InvalidLiteral`, p_g1_escape3), so a literal containing
/// them is NOT SLA-safe; `\u{...}` (D-IMPL-4-F2) and any unknown
/// escape decode to `None`. A `None` means the caller must reject
/// loudly, never guess.
fn decode_str_lit_runes(s: &str) -> Option<(Vec<char>, bool)> {
    let mut out = Vec::new();
    let mut sla_safe = true;
    let mut it = s.chars();
    while let Some(c) = it.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let e = it.next()?;
        let v = match e {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            '\\' => '\\',
            '"' => '"',
            '\'' => {
                sla_safe = false;
                '\''
            }
            '0' => {
                sla_safe = false;
                '\0'
            }
            _ => return None,
        };
        out.push(v);
    }
    Some((out, sla_safe))
}

/// Whether a `.split()` separator expression is an empty string
/// literal (D-IMPL-4-G2, muse 43115): the scan pass uses this to set
/// `uses_split_empty` without duplicating the lowering-time
/// classification in `split_sep_view` — both call
/// `decode_str_lit_runes`, so they cannot disagree.
fn split_sep_is_empty(arg: &Expr) -> bool {
    match arg {
        Expr::Str(s) => decode_str_lit_runes(s)
            .map(|(runes, _)| runes.is_empty())
            .unwrap_or(false),
        _ => false,
    }
}

/// Whether a `.split()` separator expression is a multi-rune string
/// literal (D-IMPL-4-G1, muse 43115): the scan pass uses this to set
/// `uses_split_multi` (and `uses_str_wrap`) without duplicating the
/// lowering-time classification in `split_sep_view` — both call
/// `decode_str_lit_runes`, so they cannot disagree. An undecodable or
/// SLA-unsafe literal answers false: lowering rejects it loudly, so
/// no multi helper is ever needed for it.
fn split_sep_is_multi(arg: &Expr) -> bool {
    match arg {
        Expr::Str(s) => decode_str_lit_runes(s)
            .map(|(runes, sla_safe)| sla_safe && runes.len() > 1)
            .unwrap_or(false),
        _ => false,
    }
}

/// Validate a `.split()` separator and lower it to a Str view, plus
/// the desugar arm it takes (D-IMPL-4-G1, muse 43115). The split
/// point is three-way, so a later G2 only fills the empty branch
/// (D-IMPL-4-GAPS-PREP §2.4 risk 3: do not write it as two-way now):
/// a char literal or a one-rune string literal keeps the single-rune
/// arm; a multi-rune string literal takes the `index_of` arm; an
/// empty literal takes the per-rune arm (D-IMPL-4-G2, muse 43115).
/// Only literals are accepted this segment (muse 43115): a `&str`
/// local or computed separator is a loud rejection, deferred. An
/// escape that decodes to a single rune (`"\n"`) routes to the char
/// arm as `str_from_rune` of the decoded code (muse 43115) — never
/// as a verbatim view, whose text the SLA layer would have to decode.
/// A multi-rune literal is emitted as a verbatim view, which is
/// correct only because SLA decodes its escapes (probed: dimpl4g1
/// p_g1_escape / p_g1_escape2); a multi-rune literal containing an
/// escape SLA does not decode (`\'`, `\0` — SLA rejects the literal,
/// p_g1_escape3) is a loud rejection.
fn split_sep_view(arg: &Expr, fname: &str) -> RsaResult<(String, SplitArm)> {
    match arg {
        Expr::Char(c) => Ok((
            format!("str_from_rune({})", char_code(c, fname)?),
            SplitArm::Single,
        )),
        Expr::Str(s) => {
            let Some((runes, sla_safe)) = decode_str_lit_runes(s) else {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `.split()` separator has an escape this frontend cannot decode (see D-IMPL-4-F2): write it as a char literal or a plain string literal"
                )));
            };
            if runes.is_empty() {
                // Empty separator (D-IMPL-4-G2, muse 43115): split
                // per rune — the `""` view is never used by the
                // helper (it takes only the receiver), but the
                // separator literal is still validated here, so a
                // `&str` local or computed empty separator is a
                // loud rejection like any other non-literal.
                Ok((str_view_of("\"\""), SplitArm::Empty))
            } else if runes.len() == 1 {
                if s.contains('\\') {
                    // Escape-decoded single rune (muse 43115): the
                    // char arm, as the decoded code — not the
                    // verbatim two-character text.
                    Ok((
                        format!("str_from_rune({})", runes[0] as u32),
                        SplitArm::Single,
                    ))
                } else {
                    Ok((str_view_of(&format!("\"{s}\"")), SplitArm::Single))
                }
            } else if !sla_safe {
                Err(RsaError::lower(format!(
                    "in fn '{fname}': `.split()` multi-rune separator contains an escape the SLA layer does not decode (see D-IMPL-4-G1): write it without the escape"
                )))
            } else {
                Ok((str_view_of(&format!("\"{s}\"")), SplitArm::Multi))
            }
        }
        _ => Err(RsaError::lower(format!(
            "in fn '{fname}': `.split()` takes a literal separator (a char literal like ',' or a string literal like \",\" or \"::\"): a `&str` local or computed separator is not in the D-IMPL-4-G1 slice"
        ))),
    }
}

/// Validate one `.split(recv, sep)` call site (shared by the `for`
/// arm in `lower_for` and the `.collect()` arm in `lower_expr`) and
/// lower both sides to `Str` views for the desugar helper, plus the
/// arm the separator takes. The receiver follows the proven-string
/// rule of `.trim()` / `.contains()` (a raw String literal/local, a
/// Str local, or `&raw`); the separator follows `split_sep_view`.
#[allow(clippy::too_many_arguments)]
fn split_call_views(
    recv: &Expr,
    args: &[Expr],
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<(String, String, SplitArm)> {
    if args.len() != 1 {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': `.split()` takes exactly one argument"
        )));
    }
    let recv_kind = match expr_str_kind(recv, local_strs, cur, cx) {
        Some(k) => k,
        None => {
            return Err(RsaError::lower(format!(
                "in fn '{fname}': `.split()` receiver has no proven string type (bind it from a string literal, `format!`, or an annotated `String` first)"
            )));
        }
    };
    let recv_view = str_view_expr(
        recv, recv_kind, ".split()", in_main, fname, ret_ty, cur, locals, local_strs, cx,
    )?;
    let (sep_view, arm) = split_sep_view(&args[0], fname)?;
    Ok((recv_view, sep_view, arm))
}

/// Synthetic binding names for a split iterator (D-IMPL-4-G3,
/// muse 43317): `let it = <recv>.split(<sep>);` desugars to
/// `__g3_<it>_parts: Vec<Str>` (the eager collect) plus
/// `__g3_<it>_idx: u64` (the cursor). The names are a deterministic
/// function of the iterator name alone, so the `it.next()` arm in
/// `lower_expr` can derive them without a threaded table (the
/// lowering carries no iterator map — see `is_split_iter`).
/// `__g3_<it>_v` is the per-call temp inside the `next()` if-branch.
fn split_iter_parts_name(it: &str) -> String {
    format!("__g3_{it}_parts")
}

fn split_iter_idx_name(it: &str) -> String {
    format!("__g3_{it}_idx")
}

fn split_iter_value_name(it: &str) -> String {
    format!("__g3_{it}_v")
}

/// Whether `name` is a split-iterator binding in this fn:
/// `collect_locals` records the synthetic `parts` binding for every
/// `let <name> = <recv>.split(...)`, so an iterator name is
/// recognizable from the `locals` set alone (no new parameter
/// threaded through the lowering functions).
fn is_split_iter(name: &str, locals: &HashSet<String>) -> bool {
    locals.contains(&split_iter_parts_name(name))
}

/// The `it.next()` if-else expression (D-IMPL-4-G3, muse 43317):
/// `if __g3_it_idx < __g3_it_parts.len() { let __g3_it_v =
/// __g3_it_parts[__g3_it_idx]; __g3_it_idx = __g3_it_idx + 1;
/// Some(__g3_it_v) } else { None }` — the prep's g3g shape, probed
/// as `.sla` P1 (SLA accepts if-else as a value, with statements in
/// the branches). Exhaustion returns None and the cursor stays put.
fn split_iter_next_expr(it: &str) -> String {
    let parts = split_iter_parts_name(it);
    let idx = split_iter_idx_name(it);
    let v = split_iter_value_name(it);
    format!("if {idx} < {parts}.len() {{ let {v} = {parts}[{idx}]; {idx} = {idx} + 1; Some({v}) }} else {{ None }}")
}

/// Lower `e` at a Str return site as an OWNED copy (S05 fix): a view
/// of a frame-local String would dangle once the frame is gone
/// (probed: r1_view_return prints garbage, r2_copy_return prints
/// `hi`), so the return site copies the bytes into a fresh owned
/// buffer with `str_from_bytes` instead of taking a view. Raw slices
/// copy from `STR_PTR`/`STR_LEN`; raw buffers copy from the
/// `STRING_BUF_AS_STR` form (D-IMPL-4-F1: a direct `STR_LEN` would
/// read the buffer capacity); Str values copy from their `.ptr` /
/// `.len` fields. The same single-evaluation gate as
/// `lower_str_view_arg` applies: only literals and bare locals are
/// copied in place; anything else must be hoisted first (H3).
#[allow(clippy::too_many_arguments)]
fn lower_str_copy_arg(
    e: &Expr,
    kind: StrKind,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    if !is_view_coercible(e) {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': cannot return a computed String value from a Str-returning fn here: bind it to a `let` first (S05 return-site copy needs a local to copy from; see s05-view-coercion/REPORT.md section 3)"
        )));
    }
    let lowered = lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
    Ok(match kind {
        StrKind::Raw => format!("str_from_bytes(STR_PTR({lowered}) as u64, STR_LEN({lowered}))"),
        StrKind::RawBuf => format!(
            "str_from_bytes(STR_PTR(STRING_BUF_AS_STR({lowered})) as u64, STR_LEN(STRING_BUF_AS_STR({lowered})))"
        ),
        StrKind::Str => format!("str_from_bytes({lowered}.ptr, {lowered}.len)"),
    })
}

/// Lower `Ctor(payload)` where the constructor's payload sits in a
/// string slot of the expected type `expected_ty` (S06 fix, muse
/// 35183): the payload takes the view (`View`) or the owned copy
/// (`Copy`, return position), exactly like the call-arg / return
/// sites of S05. Anything that is not a proven string in a string
/// slot lowers through `lower_expected` against the payload type,
/// so nested constructors (`Ok(Msg { s: ... })`) take the same
/// treatment recursively.
#[allow(clippy::too_many_arguments)]
fn lower_result_ctor(
    ctor: &str,
    payload: &Expr,
    expected_ty: &str,
    site: StrSite,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let lowered = match result_payload_ty(ctor, expected_ty) {
        Some(pty) => lower_expected(
            payload, &pty, site, in_main, fname, ret_ty, cur, locals, local_strs, cx,
        )?,
        None => lower_expr(payload, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
    };
    Ok(format!("{ctor}({lowered})"))
}

/// Lower `e` against a known expected type (S06 fix, muse 35183):
/// the sites that know one — an annotated `let`, a call argument, a
/// `return` — route through here. A `Some`/`Ok`/`Err` construction
/// whose payload sits in a string slot of the expected type takes
/// the view/copy at the payload; a proven-string value flowing into
/// a string slot takes the view (`View`) or the owned copy (`Copy`,
/// return position). Anything else lowers normally, except in
/// `Copy` mode, where a `match` tail is the escaping value and is
/// lowered by `lower_expr_ret` with the same expected type.
#[allow(clippy::too_many_arguments)]
fn lower_expected(
    e: &Expr,
    expected_ty: &str,
    site: StrSite,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    if let Some(value) = scalar_pair_read(e) {
        return lower_expr(value, in_main, fname, ret_ty, cur, locals, local_strs, cx);
    }
    if let Some((setup, tail)) = scalar_block_parts(e) {
        let ty = norm_ty(expected_ty);
        if !cx.is_source_scalar(cur, &ty) {
            return Err(RsaError::lower("typed scalar block lost its source result type"));
        }
        // As for other sequenced expressions, the target's constant
        // if provides a scope at this evaluation point. The untouched
        // parent decides whether this entire expression is reached.
        let mut out = String::from("(if true {\n");
        for stmt in setup {
            if !matches!(stmt, Stmt::Let { mutable: false, ty: Some(_), init: Some(_), .. }) {
                return Err(RsaError::lower("unexpected statement in checked scalar block"));
            }
            out.push_str(&lower_stmt(
                stmt, 1, in_main, ret_ty, fname, cur, locals, local_strs, cx,
            )?);
        }
        let tail = lower_expr(tail, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
        if ty == "bool" {
            out.push_str(&format!("{tail} }} else {{ false }})"));
        } else {
            out.push_str(&format!("({tail} as {ty}) }} else {{ (0 as {ty}) }})"));
        }
        return Ok(out);
    }
    if let Some(parts) = scalar_if_init_parts(e) {
        let ty = norm_ty(expected_ty);
        if !cx.is_source_scalar(cur, &ty) {
            return Err(RsaError::lower("typed scalar if lost its source result type"));
        }
        let render = |expr| lower_expr(expr, in_main, fname, ret_ty, cur, locals, local_strs, cx);
        let branch_value = |expr| -> RsaResult<String> {
            if scalar_block_parts(expr).is_some() {
                // Keep the checked block where this branch computes
                // its result, rather than hoisting any of its bindings.
                return lower_expected(
                    expr, expected_ty, site, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                );
            }
            let value = render(expr)?;
            // The target can't always infer the source width from
            // the binding annotation. Emit the proved type in every arm.
            Ok(if ty == "bool" { value } else { format!("({value} as {ty})") })
        };
        let mut text = String::from("(");
        for (cond, value) in parts.branches {
            let condition = render(cond)?;
            let value = branch_value(value)?;
            text.push_str(&format!("if {condition} {{ {value} }} else "));
        }
        let fallback = branch_value(parts.fallback)?;
        text.push_str(&format!("{{ {fallback} }})"));
        return Ok(text);
    }
    if let Some((scrutinee, arms)) = scalar_match_init_parts(e) {
        let ty = norm_ty(expected_ty);
        if !cx.is_source_scalar(cur, &ty) {
            return Err(RsaError::lower("typed scalar match lost its source result type"));
        }
        let render = |expr: &Expr| {
            if scalar_block_parts(expr).is_some() {
                // This block is evaluated in the matching arm,
                // never along the path deciding which arm to run.
                lower_expected(
                    expr, expected_ty, site, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                )
            } else {
                lower_expr(expr, in_main, fname, ret_ty, cur, locals, local_strs, cx)
            }
        };
        return lower_i32_match_value(scrutinee, arms, &ty, cur, cx, render);
    }
    if let Expr::Call { func, args, .. } = e {
        if let Expr::Path(p) = func.as_ref() {
            if matches!(p.as_str(), "Some" | "Ok" | "Err")
                && args.len() == 1
                && ctor_payload_is_str(p, expected_ty)
            {
                return lower_result_ctor(
                    p, &args[0], expected_ty, site, in_main, fname, ret_ty, cur, locals,
                    local_strs, cx,
                );
            }
        }
    }
    if ty_is_str_like(expected_ty) {
        if let Some(kind) = expr_str_kind(e, local_strs, cur, cx) {
            return match (site, kind) {
                (StrSite::View, StrKind::Raw | StrKind::RawBuf) => lower_str_view_arg(
                    e, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                ),
                (StrSite::Copy, _) => lower_str_copy_arg(
                    e, kind, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                ),
                _ => lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx),
            };
        }
    }
    match site {
        StrSite::Copy => lower_expr_ret(
            e, expected_ty, in_main, fname, ret_ty, cur, locals, local_strs, cx,
        ),
        StrSite::View => lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx),
    }
}

// A value match must stay an expression so its selected arm computes
// precisely one result. The scrutinee was proved a pure i32 read or
// literal, and comparison predicates run before any selected arm.
fn lower_i32_match_value(
    scrutinee: &Expr,
    arms: &[MatchArm],
    ty: &str,
    cur: &[String],
    cx: &Cx,
    render: impl Fn(&Expr) -> RsaResult<String>,
) -> RsaResult<String> {
    let value = if let Some(n) = crate::typeck::scalar_int_literal_value(scrutinee) {
        format!("({n} as i32)")
    } else {
        render(scrutinee)?
    };
    let mut result = String::from("(");
    for (index, arm) in arms.iter().enumerate() {
        if !arm.stmts.is_empty() {
            return Err(RsaError::lower("unexpected statements in checked scalar match arm"));
        }
        if index > 0 {
            result.push_str(" else ");
        }
        match arm.pattern {
            Pattern::I32Literal(n) => result.push_str(&format!("if ({value} == ({n} as i32)) {{ ")),
            Pattern::Wildcard if index + 1 == arms.len() => result.push_str("{ "),
            _ => return Err(RsaError::lower("unexpected pattern in checked integer match")),
        }
        let tail = arm.tail.as_ref()
            .ok_or_else(|| RsaError::lower("missing checked match arm value"))?;
        let arm_value = if let Some(n) = crate::typeck::scalar_int_literal_value(tail) {
            if n == i64::MIN as i128 {
                // Neither target lexer can represent the positive
                // magnitude of i64::MIN. Both operands and the result
                // of this constant subtraction fit i64.
                "((-9223372036854775807 as i64) - (1 as i64))".to_string()
            } else {
                n.to_string()
            }
        } else if let Expr::Call { func, args, ty_args } = tail {
            // Use the declaration proven in the source checker,
            // not a same-spelled target builtin or constructor.
            let Expr::Path(path) = func.as_ref() else {
                return Err(RsaError::lower("invalid checked scalar match call"));
            };
            if !args.is_empty() || !ty_args.is_empty() {
                return Err(RsaError::lower("unexpected arguments in checked scalar match call"));
            }
            let (name, call_ty) = cx.resolve_scalar_callee(cur, path)
                .ok_or_else(|| RsaError::lower("unresolved checked scalar match call"))?;
            if call_ty != ty {
                return Err(RsaError::lower("unexpected type for checked scalar match call"));
            }
            format!("{name}()")
        } else {
            render(tail)?
        };
        if ty == "bool" || scalar_block_parts(tail).is_some() {
            result.push_str(&arm_value);
        } else {
            result.push_str(&format!("({arm_value} as {ty})"));
        }
        result.push_str(" }");
    }
    result.push(')');
    Ok(result)
}

/// Lower `e` in return position (S06 fix, muse 35183): constructor
/// values that escape the frame take the owned copy for their string
/// slots. A proven-string value in a string slot is copied outright;
/// a struct literal / variant construction / `Some`/`Ok`/`Err`
/// takes the copy at its slots; a `match` tail is the return value,
/// so tails inherit the expected type; anything else lowers
/// normally (a call argument, a plain value, ...).
#[allow(clippy::too_many_arguments)]
fn lower_expr_ret(
    e: &Expr,
    expected_ty: &str,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    if ty_is_str_like(expected_ty) {
        if let Some(kind) = expr_str_kind(e, local_strs, cur, cx) {
            return lower_str_copy_arg(
                e, kind, in_main, fname, ret_ty, cur, locals, local_strs, cx,
            );
        }
    }
    match e {
        Expr::StructLit { name, fields } => {
            lower_struct_lit(name, fields, StrSite::Copy, in_main, fname, ret_ty, cur, locals, local_strs, cx)
        }
        Expr::Call { func, args, .. } => match func.as_ref() {
            Expr::Path(p) if p == "Some" || p == "Ok" || p == "Err" => {
                if args.len() == 1 && ctor_payload_is_str(p, expected_ty) {
                    lower_result_ctor(
                        p, &args[0], expected_ty, StrSite::Copy, in_main, fname, ret_ty, cur,
                        locals, local_strs, cx,
                    )
                } else {
                    lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)
                }
            }
            Expr::Path(p) if p.contains("::") => {
                if let Some((v, payloads)) = cx.resolve_variant(cur, p) {
                    Ok(format!(
                        "{}({})",
                        v,
                        lower_args(args, Some(&payloads), StrSite::Copy, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                    ))
                } else if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                    // Desugar batch (muse 35798): a tuple struct
                    // returned from the fn takes the owned copy for
                    // its string slots (a view of a frame-local temp
                    // would dangle, S05/S06).
                    if cx.is_tuple_struct(&mangled) {
                        lower_tuple_struct_call(
                            p, &mangled, args, StrSite::Copy, in_main, fname, ret_ty, cur,
                            locals, local_strs, cx,
                        )
                    } else {
                        lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)
                    }
                } else {
                    lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)
                }
            }
            Expr::Path(p) => {
                // Desugar batch (muse 35798): same Copy-site routing
                // as the `::` branch above.
                if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                    if cx.is_tuple_struct(&mangled) {
                        return lower_tuple_struct_call(
                            p, &mangled, args, StrSite::Copy, in_main, fname, ret_ty, cur,
                            locals, local_strs, cx,
                        );
                    }
                }
                lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)
            }
            _ => lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx),
        },
        Expr::Match { scrutinee, arms } => {
            let mut s = format!(
                "match {} {{\n",
                lower_expr(scrutinee, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
            );
            let arms = expand_wildcard_arms(arms, cur, cx, fname)?;
            for arm in &arms {
                s.push_str("    ");
                s.push_str(&lower_pattern(&arm.pattern, cur, cx, fname)?);
                s.push_str(" => { ");
                for st in &arm.stmts {
                    s.push_str(&lower_stmt(st, 0, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
                }
                if let Some(tail) = &arm.tail {
                    s.push_str(&lower_expr_ret(
                        tail, expected_ty, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                    )?);
                    s.push(' ');
                }
                s.push_str("},\n");
            }
            s.push('}');
            Ok(s)
        }
        _ => lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx),
    }
}

/// Per-fn map of locals the frontend can prove are strings (S07 fix):
/// params and `let`s annotated `String`/`&str` are Str; unannotated
/// `let`s inherit the kind of their initializer (`let b = a`
/// propagates). Nested `let`s inside if/while/for/match bodies are
/// walked the same way as `collect_locals`. Shadowing is rejected by
/// the SLA checker anyway (own-mut-probe P5), so a flat map is enough.
fn collect_local_strs(f: &FnItem, cur: &[String], cx: &Cx) -> HashMap<String, StrKind> {
    let mut out: HashMap<String, StrKind> = HashMap::new();
    for p in &f.params {
        if ty_is_str(&p.ty) {
            out.insert(p.name.clone(), StrKind::Str);
        }
    }
    collect_local_strs_stmts(&f.body, &mut out, cur, cx);
    out
}

fn collect_local_strs_stmts(
    stmts: &[Stmt],
    out: &mut HashMap<String, StrKind>,
    cur: &[String],
    cx: &Cx,
) {
    for s in stmts {
        match s {
            Stmt::Let { name, ty, init, .. } => {
                if let Some(t) = ty {
                    if ty_is_str(t) {
                        out.insert(name.clone(), StrKind::Str);
                    } else {
                        out.remove(name);
                    }
                } else if let Some(e) = init {
                    match expr_str_kind(e, out, cur, cx) {
                        Some(k) => {
                            out.insert(name.clone(), k);
                        }
                        None => {
                            out.remove(name);
                        }
                    }
                }
                if let Some(e) = init {
                    collect_local_strs_expr(e, out, cur, cx);
                }
            }
            Stmt::Return(e) => {
                if let Some(e) = e {
                    collect_local_strs_expr(e, out, cur, cx);
                }
            }
            Stmt::Expr(e) => collect_local_strs_expr(e, out, cur, cx),
            // M4: assigning a string value to a local updates its
            // proven kind the same way a let-init does, except a Raw
            // value flowing into a known-Str local stays Str (the
            // lowering coerces it to a view at the assignment site).
            Stmt::Assign { target, value } => {
                if let AssignTarget::Path(name) = target {
                    match expr_str_kind(value, out, cur, cx) {
                        Some(k) if k.is_raw() && out.get(name) == Some(&StrKind::Str) => {}
                        Some(k) => {
                            out.insert(name.clone(), k);
                        }
                        None => {
                            out.remove(name);
                        }
                    }
                }
                collect_local_strs_expr(value, out, cur, cx);
                match target {
                    AssignTarget::Field { recv, .. } => {
                        collect_local_strs_expr(recv, out, cur, cx)
                    }
                    AssignTarget::Index { recv, idx } => {
                        collect_local_strs_expr(recv, out, cur, cx);
                        collect_local_strs_expr(idx, out, cur, cx);
                    }
                    AssignTarget::Deref(x) => collect_local_strs_expr(x, out, cur, cx),
                    _ => {}
                }
            }
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
    }
}

fn collect_local_strs_expr(
    e: &Expr,
    out: &mut HashMap<String, StrKind>,
    cur: &[String],
    cx: &Cx,
) {
    match e {
        Expr::Call { func, args, .. } | Expr::MethodCall { recv: func, args, .. } => {
            collect_local_strs_expr(func, out, cur, cx);
            for a in args {
                collect_local_strs_expr(a, out, cur, cx);
            }
        }
        Expr::Binary(_, l, r) | Expr::Index { recv: l, idx: r } | Expr::Range(l, r) => {
            collect_local_strs_expr(l, out, cur, cx);
            collect_local_strs_expr(r, out, cur, cx);
        }
        Expr::Unary(_, x)
        | Expr::Deref(x)
        | Expr::Ref { inner: x, .. }
        | Expr::Field { recv: x, .. }
        | Expr::Cast(x, _)
        | Expr::Try(x) => collect_local_strs_expr(x, out, cur, cx),
        Expr::Block(stmts) => collect_local_strs_stmts(stmts, out, cur, cx),
        Expr::If { cond, then, els } => {
            collect_local_strs_expr(cond, out, cur, cx);
            collect_local_strs_stmts(then, out, cur, cx);
            if let Some(e) = els {
                collect_local_strs_expr(e, out, cur, cx);
            }
        }
        Expr::While { cond, body } => {
            collect_local_strs_expr(cond, out, cur, cx);
            collect_local_strs_stmts(body, out, cur, cx);
        }
        Expr::For { var, iter, body, .. } => {
            // D-IMPL-3 (muse 42420): a `for c in s.chars()` loop
            // variable is a Str (a single char via str_from_rune),
            // so the body sees it as a string.
            if let Expr::MethodCall { recv, name, args } = iter.as_ref() {
                if name == "chars"
                    && args.is_empty()
                    && expr_str_kind(recv, out, cur, cx).is_some()
                {
                    out.insert(var.clone(), StrKind::Str);
                }
            }
            collect_local_strs_expr(iter, out, cur, cx);
            collect_local_strs_stmts(body, out, cur, cx);
        }
        Expr::Loop(stmts) => collect_local_strs_stmts(stmts, out, cur, cx),
        Expr::Match { scrutinee, arms } => {
            collect_local_strs_expr(scrutinee, out, cur, cx);
            for arm in arms {
                collect_local_strs_stmts(&arm.stmts, out, cur, cx);
                if let Some(t) = &arm.tail {
                    collect_local_strs_expr(t, out, cur, cx);
                }
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, fexpr) in fields {
                collect_local_strs_expr(fexpr, out, cur, cx);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                collect_local_strs_expr(a, out, cur, cx);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for x in es {
                collect_local_strs_expr(x, out, cur, cx);
            }
        }
        _ => {}
    }
}

/// S05 fix (muse 34483): hoist non-trivial raw-String values out of
/// Str-expectation positions before lowering.
///
/// A `Str` view (`STR_PTR`/`STR_LEN`) materializes its operand at each
/// macro expansion site, so a direct `format!` call wrapped in a view
/// would evaluate twice (v6 probe: `tick` prints twice). The lowering
/// therefore wraps only literals and bare locals in place; a `format!`
/// result flowing into a Str expectation is first bound to a fresh temp
/// local (`let __s05_view_N = <expr>;`) inserted immediately before the
/// enclosing statement, and the view is taken of the temp. The transform
/// runs on a clone of the fn before `collect_locals` /
/// `collect_local_strs`, so the temps are ordinary locals downstream.
///
/// Positions: (H1) an arg of a plain call whose callee parameter is
/// `String`/`&str`; (H2) the init of an annotated `String`/`&str` let;
/// (H3) the return expression of a fn returning `String`/`&str`.
/// (H2) hoists any value `needs_str_temp` proves (L5, muse 42972):
/// a computed String init (`String::new()` / `String::from(...)` /
/// `.to_string()` / a `String`-returning call / ...) is bound to a
/// temp first, so the annotated let takes the view of a bare local;
/// anything `needs_str_temp` cannot prove still reaches a coercion
/// site and is rejected loudly by `lower_str_view_arg`.
///
/// Sink discipline: temps are collected into the enclosing statement's
/// pre-list, so only subexpressions evaluated exactly once before the
/// statement may hoist into it. `while` conditions (per-iteration) and
/// `else if` conditions (conditional) hoist into no sink: a coercion
/// needed there is rejected loudly instead of evaluated eagerly or
/// repeatedly. Match arm tails hoist into the arm's own statement list.
fn is_format_call(e: &Expr) -> bool {
    matches!(e, Expr::BuiltinPrint { name, .. } if is_format_builtin(name))
}

/// A string value that must be bound to a temp before a view/copy is
/// taken of it (S06 fix, muse 35183): anything but a literal or a
/// bare local whose string kind is proven (a direct `format!` call, a
/// call to a String-returning fn, a cast, a borrow of a raw String,
/// ...). The view/copy helpers reject such values loudly (duplicating
/// them would evaluate them twice), so the hoist binds them first.
fn needs_str_temp(e: &Expr, kinds: &HashMap<String, StrKind>, cur: &[String], cx: &Cx) -> bool {
    !matches!(e, Expr::Str(_) | Expr::Path(_)) && expr_str_kind(e, kinds, cur, cx).is_some()
}

fn hoist_str_views(f: &mut FnItem, cur: &[String], cx: &Cx) {
    let ret_is_str = f.ret.as_deref().map(ty_is_str).unwrap_or(false);
    let kinds = collect_local_strs(f, cur, cx);
    let mut taken: HashSet<String> = collect_locals(f);
    let mut next = 0usize;
    hoist_stmts(&mut f.body, cur, cx, &kinds, ret_is_str, &mut taken, &mut next);
}

fn fresh_view_temp(taken: &mut HashSet<String>, next: &mut usize) -> String {
    loop {
        let name = format!("__s05_view_{next}");
        *next += 1;
        if taken.insert(name.clone()) {
            return name;
        }
    }
}

fn hoist_stmts(
    stmts: &mut Vec<Stmt>,
    cur: &[String],
    cx: &Cx,
    kinds: &HashMap<String, StrKind>,
    ret_is_str: bool,
    taken: &mut HashSet<String>,
    next: &mut usize,
) {
    let mut out: Vec<Stmt> = Vec::with_capacity(stmts.len());
    for mut s in std::mem::take(stmts) {
        let mut sink: Vec<Stmt> = Vec::new();
        match &mut s {
            Stmt::Let { ty, init, .. } => {
                if let Some(init_expr) = init.as_mut() {
                    if ty.as_deref().map(ty_is_str).unwrap_or(false)
                        && needs_str_temp(init_expr, kinds, cur, cx)
                    {
                        let name = fresh_view_temp(taken, next);
                        let mut orig = std::mem::replace(init_expr, Expr::Path(name.clone()));
                        hoist_expr(&mut orig, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                        sink.push(Stmt::Let {
                            name,
                            mutable: false,
                            ty: None,
                            init: Some(orig),
                        });
                    } else {
                        hoist_expr(init_expr, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                    }
                }
            }
            Stmt::Return(e) => {
                if let Some(e) = e.as_mut() {
                    // H3: a non-trivial string value returned from a
                    // Str fn is hoisted so the return site can copy it
                    // exactly once (a view would dangle; a direct copy
                    // would evaluate it twice). Literals and bare
                    // locals copy in place and need no temp.
                    let kind = expr_str_kind(e, kinds, cur, cx);
                    if ret_is_str
                        && kind.is_some()
                        && !matches!(e, Expr::Str(_) | Expr::Path(_))
                    {
                        let name = fresh_view_temp(taken, next);
                        let mut orig = std::mem::replace(e, Expr::Path(name.clone()));
                        hoist_expr(&mut orig, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                        sink.push(Stmt::Let {
                            name,
                            mutable: false,
                            ty: None,
                            init: Some(orig),
                        });
                    } else {
                        hoist_expr(e, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                    }
                }
            }
            Stmt::Expr(e) => {
                // Desugar batch (muse 35798): `print!("fmt", args)`
                // desugars to a temp-bound format! plus an internal
                // `print_str!` that lowers to str_print of the view.
                // The format! result must be bound exactly once (a
                // direct view would evaluate it twice, S05).
                if let Expr::BuiltinPrint { name, args } = e {
                    if name == PRINT_FORMATTED {
                        let mut formatted = args.pop().expect("print format value");
                        hoist_expr(&mut formatted, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                        let tname = fresh_view_temp(taken, next);
                        sink.push(Stmt::Let {
                            name: tname.clone(),
                            mutable: false,
                            ty: None,
                            init: Some(formatted),
                        });
                        *e = Expr::BuiltinPrint {
                            name: "print_str".to_string(),
                            args: vec![Expr::Path(tname)],
                        };
                    } else {
                        hoist_expr(e, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                    }
                } else {
                    hoist_expr(e, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                }
            }
            Stmt::Assign { target, value } => {
                // H-let analogue: a format! value flowing into a Str
                // local is hoisted so the assignment site can take the
                // view exactly once (a direct view would evaluate the
                // format! call twice).
                let mut hoisted = false;
                if let AssignTarget::Path(name) = target {
                    if kinds.get(name) == Some(&StrKind::Str) && is_format_call(value) {
                        let tname = fresh_view_temp(taken, next);
                        let mut orig = std::mem::replace(value, Expr::Path(tname.clone()));
                        hoist_expr(&mut orig, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                        sink.push(Stmt::Let {
                            name: tname,
                            mutable: false,
                            ty: None,
                            init: Some(orig),
                        });
                        hoisted = true;
                    }
                }
                if !hoisted {
                    hoist_expr(value, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                }
                match target {
                    AssignTarget::Field { recv, .. } => {
                        hoist_expr(recv, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next)
                    }
                    AssignTarget::Index { recv, idx } => {
                        hoist_expr(recv, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                        hoist_expr(idx, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next);
                    }
                    AssignTarget::Deref(x) => {
                        hoist_expr(x, Some(&mut sink), ret_is_str, cur, cx, kinds, taken, next)
                    }
                    _ => {}
                }
            }
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
        out.append(&mut sink);
        out.push(s);
    }
    *stmts = out;
}

#[allow(clippy::too_many_arguments)]
fn hoist_expr(
    e: &mut Expr,
    mut sink: Option<&mut Vec<Stmt>>,
    ret_is_str: bool,
    cur: &[String],
    cx: &Cx,
    kinds: &HashMap<String, StrKind>,
    taken: &mut HashSet<String>,
    next: &mut usize,
) {
    match e {
        Expr::Call { func, args, .. } => {
            hoist_expr(func, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            for a in args.iter_mut() {
                hoist_expr(a, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            }
            if let Some(sink) = sink {
                if let Expr::Path(p) = func.as_ref() {
                    if matches!(p.as_str(), "Some" | "Ok" | "Err") && args.len() == 1 {
                        // S06 fix (muse 35183): a Result/Option
                        // payload is hoisted conservatively — the
                        // payload's expected type is unknown here, so
                        // any non-trivial proven-string payload is
                        // bound first; lowering coerces it only when
                        // the enclosing site says the slot is a
                        // string slot.
                        let a = &mut args[0];
                        if needs_str_temp(a, kinds, cur, cx) {
                            let name = fresh_view_temp(taken, next);
                            let orig = std::mem::replace(a, Expr::Path(name.clone()));
                            sink.push(Stmt::Let {
                                name,
                                mutable: false,
                                ty: None,
                                init: Some(orig),
                            });
                        }
                    } else if let Some((_, payloads)) = cx.resolve_variant(cur, p) {
                        // S06 fix (muse 35183): variant payloads —
                        // hoist non-trivial proven-string values at
                        // string payloads (a Copy site needs a temp
                        // for the owned copy, too).
                        for (i, a) in args.iter_mut().enumerate() {
                            let wants_str =
                                payloads.get(i).map(|t| ty_is_str(t)).unwrap_or(false);
                            if wants_str && needs_str_temp(a, kinds, cur, cx) {
                                let name = fresh_view_temp(taken, next);
                                let orig = std::mem::replace(a, Expr::Path(name.clone()));
                                sink.push(Stmt::Let {
                                    name,
                                    mutable: false,
                                    ty: None,
                                    init: Some(orig),
                                });
                            }
                        }
                    } else if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                        if cx.is_tuple_struct(&mangled) {
                            // Desugar batch (muse 35798): a tuple-struct
                            // call hoists non-trivial proven-string
                            // values at string-typed field positions,
                            // the same way a struct literal does (S06).
                            if let Some(field_tys) = cx.struct_field_tys(&mangled) {
                                for (i, a) in args.iter_mut().enumerate() {
                                    let wants_str = field_tys
                                        .get(i)
                                        .map(|(_, t)| ty_is_str(t))
                                        .unwrap_or(false);
                                    if wants_str && needs_str_temp(a, kinds, cur, cx) {
                                        let name = fresh_view_temp(taken, next);
                                        let orig =
                                            std::mem::replace(a, Expr::Path(name.clone()));
                                        sink.push(Stmt::Let {
                                            name,
                                            mutable: false,
                                            ty: None,
                                            init: Some(orig),
                                        });
                                    }
                                }
                            }
                        } else if let Some(params) = cx.fn_params(&mangled) {
                            for (i, a) in args.iter_mut().enumerate() {
                                let wants_str =
                                    params.get(i).map(|t| ty_is_str(t)).unwrap_or(false);
                                if wants_str && is_format_call(a) {
                                    let name = fresh_view_temp(taken, next);
                                    let orig = std::mem::replace(a, Expr::Path(name.clone()));
                                    sink.push(Stmt::Let {
                                        name,
                                        mutable: false,
                                        ty: None,
                                        init: Some(orig),
                                    });
                                }
                            }
                        }
                    } else if let Ok(Resolved::External(bare)) = cx.resolve_name(cur, p) {
                        // S06 fix (muse 35183): same format!-only
                        // hoist for imported fns, from their scanned
                        // parameter types.
                        if let Some(params) = cx.external_fn_params(&bare) {
                            for (i, a) in args.iter_mut().enumerate() {
                                let wants_str =
                                    params.get(i).map(|t| ty_is_str(t)).unwrap_or(false);
                                if wants_str && is_format_call(a) {
                                    let name = fresh_view_temp(taken, next);
                                    let orig = std::mem::replace(a, Expr::Path(name.clone()));
                                    sink.push(Stmt::Let {
                                        name,
                                        mutable: false,
                                        ty: None,
                                        init: Some(orig),
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
        Expr::MethodCall { recv, args, .. } => {
            hoist_expr(recv, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            for a in args.iter_mut() {
                hoist_expr(a, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            }
        }
        Expr::Binary(op, l, r) if op == "&&" || op == "||" => {
            hoist_expr(l, sink, ret_is_str, cur, cx, kinds, taken, next);
            let mut setup = Vec::new();
            hoist_expr(r, Some(&mut setup), ret_is_str, cur, cx, kinds, taken, next);
            if !setup.is_empty() {
                let rhs = std::mem::replace(r.as_mut(), Expr::Bool(false));
                *r.as_mut() = scoped_value(SCOPED_BOOL, setup, rhs);
            }
        }
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            hoist_expr(l, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            hoist_expr(r, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
        }
        Expr::Unary(_, x)
        | Expr::Deref(x)
        | Expr::Ref { inner: x, .. }
        | Expr::Field { recv: x, .. }
        | Expr::Cast(x, _)
        | Expr::Try(x) => hoist_expr(x, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next),
        Expr::Index { recv, idx } => {
            hoist_expr(recv, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            hoist_expr(idx, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
        }
        Expr::Block(stmts) => {
            // The sink of the enclosing statement does not reach into a
            // block value (rejected at lowering anyway); the block's own
            // statements hoist locally.
            let _ = sink;
            hoist_stmts(stmts, cur, cx, kinds, ret_is_str, taken, next);
        }
        Expr::If { cond, then, els } => {
            hoist_expr(cond, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            hoist_stmts(then, cur, cx, kinds, ret_is_str, taken, next);
            if let Some(e) = els.as_mut() {
                if let Expr::Block(stmts) = e.as_mut() {
                    hoist_stmts(stmts, cur, cx, kinds, ret_is_str, taken, next);
                } else {
                    // `else if`: its condition is conditional, so it
                    // hoists into no sink (a coercion needed there is
                    // rejected loudly at lowering); its branches still
                    // hoist locally via the recursion.
                    hoist_expr(e, None, ret_is_str, cur, cx, kinds, taken, next);
                }
            }
        }
        Expr::While { cond, body } => {
            // Per-iteration condition: hoists into no sink.
            hoist_expr(cond, None, ret_is_str, cur, cx, kinds, taken, next);
            hoist_stmts(body, cur, cx, kinds, ret_is_str, taken, next);
        }
        Expr::For { iter, body, .. } => {
            hoist_expr(iter, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            hoist_stmts(body, cur, cx, kinds, ret_is_str, taken, next);
        }
        Expr::Loop(stmts) => {
            hoist_stmts(stmts, cur, cx, kinds, ret_is_str, taken, next);
        }
        Expr::Match { scrutinee, arms } => {
            hoist_expr(scrutinee, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            for arm in arms.iter_mut() {
                hoist_stmts(&mut arm.stmts, cur, cx, kinds, ret_is_str, taken, next);
                if let Some(t) = arm.tail.as_mut() {
                    let mut tail_sink: Vec<Stmt> = Vec::new();
                    hoist_expr(t, Some(&mut tail_sink), ret_is_str, cur, cx, kinds, taken, next);
                    arm.stmts.append(&mut tail_sink);
                }
            }
        }
        Expr::StructLit { name, fields } => {
            // S06 fix (muse 35183): a non-trivial proven-string
            // value in a string-typed field is bound first (a Copy
            // site needs a temp for the owned copy, too). Recurse
            // first so nested calls hoist their own arguments before
            // the field value itself is bound.
            let field_tys = cx
                .resolve_name(cur, name)
                .ok()
                .and_then(|r| match r {
                    Resolved::Local(m) => cx.struct_field_tys(&m),
                    _ => None,
                });
            for (fname2, fexpr) in fields.iter_mut() {
                hoist_expr(&mut *fexpr, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
                let is_str_slot = field_tys
                    .as_ref()
                    .and_then(|tys| tys.iter().find(|(n, _)| n.as_str() == fname2.as_str()))
                    .map(|(_, t)| ty_is_str(t))
                    .unwrap_or(false);
                if is_str_slot && needs_str_temp(fexpr, kinds, cur, cx) {
                    if let Some(s) = sink.as_deref_mut() {
                        let tname = fresh_view_temp(taken, next);
                        let orig = std::mem::replace(fexpr, Expr::Path(tname.clone()));
                        s.push(Stmt::Let {
                            name: tname,
                            mutable: false,
                            ty: None,
                            init: Some(orig),
                        });
                    }
                    // No sink (while cond / else-if cond): leave it;
                    // lowering rejects loudly (established discipline).
                }
            }
        }
        Expr::BuiltinPrint { name, args } if name == "format" => {
            // A string-view prelude in a later argument must not run
            // before preceding arguments in the same formatting call.
            // Localize it to this expression and process each argument in
            // turn. All holes have already been reduced to plain `{}`;
            // when a prelude exists, save the nonliteral rendered parts so
            // SLA can concatenate their values without evaluating them again.
            let mut preludes = Vec::new();
            for arg in args.iter_mut().skip(1) {
                let mut prelude = Vec::new();
                hoist_expr(arg, Some(&mut prelude), ret_is_str, cur, cx, kinds, taken, next);
                preludes.push(prelude);
            }
            if preludes.iter().any(|prelude| !prelude.is_empty()) {
                let mut setup = Vec::new();
                for (arg, mut prelude) in args.iter_mut().skip(1).zip(preludes) {
                    setup.append(&mut prelude);
                    if !fmt_literal(arg) {
                        let name = fresh_view_temp(taken, next);
                        let orig = std::mem::replace(arg, Expr::Path(name.clone()));
                        setup.push(Stmt::Let {
                            name,
                            mutable: false,
                            ty: None,
                            init: Some(fmt_copy(orig)),
                        });
                    }
                }
                let format = std::mem::replace(e, Expr::Bool(false));
                *e = scoped_value(ORDERED_FORMAT, setup, format);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args.iter_mut() {
                hoist_expr(a, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for x in es.iter_mut() {
                hoist_expr(x, sink.as_deref_mut(), ret_is_str, cur, cx, kinds, taken, next);
            }
        }
        _ => {}
    }
}

// ---------- M4 borrow pass (desugar_borrows) ----------
// B desugar + P07/P08 mutability checks (muse 34590, 34632).
//
// Shape of the pass (probe tables in
// /media/vdb/rust2asm-work/m4-assign-borrow/PROBES.log,
// PROBES2.log, and the minim samples in samples/ + neg/):
// * A shared `&` borrow is released explicitly (`!r;`) right after
//   its last use (B desugar, muse 34147). The release goes in the
//   statement list where the borrow was created; nested lists never
//   release a borrow created outside them. A borrow whose last use
//   is the last statement of its list (or a `return`) needs no
//   release: it dies at the end of the list.
// * A `&mut` field / index borrow goes through a cell: copy the field /
//   element into a `__m4_cell_N` temp, borrow the temp, copy back after
//   the last use (the rsa line's `ref_field_cell_ty` gate; the (lxxxii)
//   minim set shows direct `&mut p.a` used to zero the next field, so
//   the cell never depends on that fix being complete for every shape).
// * A shared `&v[i]` borrow lowers direct as `&v[i]` in SLA, but with
//   a bounds-guard read `let __ib_guard_N = v[i];` before it: SLA's
//   `&v[i]` alone silently reads 0 on OOB (PROBES.log s3), while a
//   plain `v[i]` read traps 32 (M3). The guard keeps the M3
//   invariant (out-of-bounds is always loud) for index borrows.
// * P07: assigning to a `let` (not `let mut`) local, or to a field /
//   index of one, is a loud rejection. P08: writing through a shared
//   `&` borrow (`*r = v`, `r.push(..)`, `r.a = v`, `r[i] = v`) is a
//   loud rejection. Escapes (returning a borrow, re-borrowing through
//   `*r`, storing a borrow in a struct) are loud rejections. When in
//   doubt the pass rejects, never guesses narrow (muse 34147).
// * Loop-carried borrows, branch joins, re-borrows and captures
//   (muse 34632) have negative probes in the M4 probe set, verified
//   fail-first; the pass rejects the negative shapes here. Known
//   limitation (loud rejection, registered): a borrow created outside
//   a branch, used inside the branch, with a write to its target
//   later in the SAME branch, is rejected -- the release cannot be
//   placed inside the branch from the enclosing list, and the pass
//   never guesses a narrower placement. Restructure by moving the
//   use after the branch or the write before it.

/// A field / index segment of a borrow place.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum PlaceSeg {
    Field(String),
    Index,
}

/// A borrow place: root local + field/index segments.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Place {
    root: String,
    segs: Vec<PlaceSeg>,
}

impl Place {
    /// Two places overlap iff one path is a prefix of the other.
    /// Index segments always overlap (the pass never proves two
    /// indices disjoint, so two index borrows of one Vec always conflict).
    fn overlaps(&self, other: &Place) -> bool {
        if self.root != other.root {
            return false;
        }
        let n = self.segs.len().min(other.segs.len());
        self.segs[..n] == other.segs[..n]
    }

    /// Render the place for an error message (`p.a`, `v[0]`, `x`).
    fn display(&self) -> String {
        let mut s = self.root.clone();
        for seg in &self.segs {
            match seg {
                PlaceSeg::Field(f) => {
                    s.push('.');
                    s.push_str(f);
                }
                PlaceSeg::Index => s.push_str("[..]"),
            }
        }
        s
    }
}

/// Cell rewrite for a `&mut <field>` / `&mut <index>` borrow: the
/// field / element value is copied into a temp, the temp is
/// borrowed, and the place is copied back after the borrow's last use.
#[derive(Debug, Clone)]
struct CellInfo {
    name: String,
    place_expr: Expr,
    /// `<place-expr> = <cell>;`, built at creation time (the inner
    /// is known to be a Field or Index there). The place itself lives
    /// in the owning `BorrowBind::target` (creation cells) or in the
    /// temp list (call-arg cells), so it is not stored here.
    copyback_target: AssignTarget,
}

/// Bounds guard for a shared `&v[i]` borrow: `let __ib_guard_N =
/// <index-expr>;` before the borrow creation. The read traps 32 on
/// OOB; SLA's `&v[i]` alone silently reads 0 (PROBES.log s3). No
/// copy-back: the guard value is never used.
#[derive(Debug, Clone)]
struct GuardInfo {
    name: String,
    index_expr: Expr,
}

/// One live borrow binding.
#[derive(Debug, Clone)]
struct BorrowBind {
    name: String,
    mutable: bool,
    target: Place,
    cell: Option<CellInfo>,
    /// Statement index (in the creation list) where this generation
    /// started; 0 for borrows live at entry from an enclosing list.
    created: usize,
    /// Created in the statement list currently being processed (so
    /// this list owns its release); false for borrows live at entry.
    created_here: bool,
    /// Reborrow source, if this binding was created as `&*w` /
    /// `&mut *w` (or through a field / index of a reborrow): the live
    /// borrow it suspends while it lives. D-core (r_a2): a write
    /// through this reborrow may exempt its source from the
    /// write-vs-live check in `check_assign`.
    reborrow_of: Option<String>,
    /// D10 Step 7 (L27, muse 40952): true when this binding was
    /// created from a call result (`let m2 = f(...)` / `m2 = f(...)`)
    /// whose callee returns a borrow with a known single origin.
    /// Only such a binding can be inlined at an escaping return;
    /// `check_return` (3a) rejects the other call-result returns
    /// loudly instead of emitting a cell-backed borrow SLA rejects.
    from_call: bool,
}

/// Root local name of a Path / Field / Index / Deref chain, if any.
fn expr_root_name(e: &Expr) -> Option<String> {
    match e {
        Expr::Path(name) => Some(name.clone()),
        Expr::Field { recv, .. } | Expr::Index { recv, .. } => expr_root_name(recv),
        Expr::Deref(inner) => expr_root_name(inner),
        _ => None,
    }
}

/// Resolve an expression to the place it denotes, substituting
/// borrow bindings (so `r.a` where `r` borrows `p` resolves to
/// `p.a`, and `*r` resolves to `r`'s target). Returns None when
/// the expression is not a place, or a deref of a non-borrow.
/// Desugar batch (muse 35798): the live borrow a reborrow
/// expression draws its place through (`&*r` -> `r`, `&(*r).a` ->
/// `r`), if any. Only the source borrow itself is exempt from the
/// borrow-creation conflict check.
fn reborrow_source(inner: &Expr, live: &HashMap<String, BorrowBind>) -> Option<String> {
    match inner {
        Expr::Deref(x) => match x.as_ref() {
            Expr::Path(n) if live.contains_key(n) => Some(n.clone()),
            _ => None,
        },
        Expr::Field { recv, .. } | Expr::Index { recv, .. } => reborrow_source(recv, live),
        _ => None,
    }
}

fn effective_place(e: &Expr, live: &HashMap<String, BorrowBind>) -> Option<Place> {
    match e {
        Expr::Path(name) => {
            if let Some(b) = live.get(name) {
                Some(b.target.clone())
            } else {
                Some(Place {
                    root: name.clone(),
                    segs: Vec::new(),
                })
            }
        }
        Expr::Field { recv, name } => {
            let mut p = effective_place(recv, live)?;
            p.segs.push(PlaceSeg::Field(name.clone()));
            Some(p)
        }
        Expr::Index { recv, .. } => {
            let mut p = effective_place(recv, live)?;
            p.segs.push(PlaceSeg::Index);
            Some(p)
        }
        Expr::Deref(inner) => {
            // `*r` denotes `r`'s target only when `r` is a borrow
            // binding; a deref of anything else is not a place here.
            match inner.as_ref() {
                Expr::Path(n) if live.contains_key(n) => effective_place(inner, live),
                _ => {
                    let root = expr_root_name(inner)?;
                    if live.contains_key(&root) {
                        effective_place(inner, live)
                    } else {
                        None
                    }
                }
            }
        }
        _ => None,
    }
}

/// Does expression `e` mention local `name` in a value position
/// (a use, not a declaration or an assignment target)?
pub(crate) fn expr_uses_name(e: &Expr, name: &str) -> bool {
    match e {
        Expr::Path(n) => n == name,
        Expr::Call { func, args, .. } => {
            expr_uses_name(func, name) || args.iter().any(|a| expr_uses_name(a, name))
        }
        Expr::MethodCall { recv, args, .. } => {
            expr_uses_name(recv, name) || args.iter().any(|a| expr_uses_name(a, name))
        }
        Expr::Field { recv, .. } | Expr::Deref(recv) => expr_uses_name(recv, name),
        Expr::Index { recv, idx } => {
            expr_uses_name(recv, name) || expr_uses_name(idx, name)
        }
        Expr::Ref { inner, .. } => expr_uses_name(inner, name),
        Expr::Unary(_, x) | Expr::Try(x) => expr_uses_name(x, name),
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            expr_uses_name(l, name) || expr_uses_name(r, name)
        }
        Expr::Cast(x, _) => expr_uses_name(x, name),
        Expr::Block(stmts) => stmts.iter().any(|s| stmt_uses_name(s, name)),
        Expr::If { cond, then, els } => {
            expr_uses_name(cond, name)
                || then.iter().any(|s| stmt_uses_name(s, name))
                || els.as_ref().map(|e| expr_uses_name(e, name)).unwrap_or(false)
        }
        Expr::Loop(body) => body.iter().any(|s| stmt_uses_name(s, name)),
        Expr::While { cond, body } => {
            expr_uses_name(cond, name) || body.iter().any(|s| stmt_uses_name(s, name))
        }
        Expr::For { iter, body, .. } => {
            expr_uses_name(iter, name) || body.iter().any(|s| stmt_uses_name(s, name))
        }
        Expr::Match { scrutinee, arms } => {
            expr_uses_name(scrutinee, name)
                || arms.iter().any(|a| {
                    a.stmts.iter().any(|s| stmt_uses_name(s, name))
                        || a.tail.as_ref().map(|t| expr_uses_name(t, name)).unwrap_or(false)
                })
        }
        Expr::StructLit { fields, .. } => {
            fields.iter().any(|(_, v)| expr_uses_name(v, name))
        }
        Expr::BuiltinPrint { args, .. } => args.iter().any(|a| expr_uses_name(a, name)),
        Expr::Tuple(xs) | Expr::Array(xs) => xs.iter().any(|x| expr_uses_name(x, name)),
        Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) => false,
    }
}

/// Does an assignment target mention local `name` in a value
/// position? A `Path` target itself does not (it is the name being
/// written); a Field / Index / Deref target mentions the names in
/// its receiver / index / inner expression.
fn assign_target_uses_name(t: &AssignTarget, name: &str) -> bool {
    match t {
        AssignTarget::Path(_) => false,
        AssignTarget::Field { recv, .. } => expr_uses_name(recv, name),
        AssignTarget::Index { recv, idx } => {
            expr_uses_name(recv, name) || expr_uses_name(idx, name)
        }
        AssignTarget::Deref(inner) => expr_uses_name(inner, name),
    }
}

/// Does statement `s` use local `name` in a value position?
pub(crate) fn stmt_uses_name(s: &Stmt, name: &str) -> bool {
    match s {
        Stmt::Let { init, .. } => init
            .as_ref()
            .map(|e| expr_uses_name(e, name))
            .unwrap_or(false),
        Stmt::Return(e) => e
            .as_ref()
            .map(|e| expr_uses_name(e, name))
            .unwrap_or(false),
        Stmt::Expr(e) => expr_uses_name(e, name),
        Stmt::Assign { target, value } => {
            assign_target_uses_name(target, name) || expr_uses_name(value, name)
        }
        Stmt::Break | Stmt::Continue => false,
        Stmt::Release(n) => n == name,
    }
}

/// Is statement `s` a rebind of borrow binding `name`
/// (`name = <expr>;` where the target is the bare name)?
fn stmt_rebinds_name(s: &Stmt, name: &str) -> bool {
    matches!(s, Stmt::Assign { target: AssignTarget::Path(n), .. } if n == name)
}

/// Last statement index in `stmts[from..to]` that uses `name`,
/// stopping at the first rebind of `name` (uses past a rebind belong
/// to the next generation, not this one).
fn last_use_in_range(stmts: &[Stmt], name: &str, from: usize, to: usize) -> Option<usize> {
    let mut last = None;
    for (i, s) in stmts.iter().enumerate().take(to).skip(from) {
        // A rebind at `from` is this generation's own creation (a
        // rebind creates a new generation), not a boundary -- only
        // a LATER rebind ends the generation (last_use_of already
        // caps `to` at the next rebind).
        if i != from && stmt_rebinds_name(s, name) {
            break;
        }
        if stmt_uses_name(s, name) {
            last = Some(i);
        }
    }
    last
}

/// First statement index in `stmts[from..to]` that uses `name` at or
/// after `at_or_after`, stopping at the first rebind of `name` (uses
/// past a rebind belong to the next generation, not this one).
/// D-core mirror of `last_use_in_range`, for the reborrow write
/// exemption (`check_assign`).
fn first_use_in_range(
    stmts: &[Stmt],
    name: &str,
    from: usize,
    to: usize,
    at_or_after: usize,
) -> Option<usize> {
    for (i, s) in stmts.iter().enumerate().take(to).skip(from) {
        // As in `last_use_in_range`: a rebind at `from` is this
        // generation's own creation, not a boundary — only a LATER
        // rebind ends the generation.
        if i != from && stmt_rebinds_name(s, name) {
            break;
        }
        if i >= at_or_after && stmt_uses_name(s, name) {
            return Some(i);
        }
    }
    None
}

/// Statement indices where `name` is rebound, in order.
fn rebind_indices(stmts: &[Stmt], name: &str) -> Vec<usize> {
    stmts
        .iter()
        .enumerate()
        .filter(|(_, s)| stmt_rebinds_name(s, name))
        .map(|(i, _)| i)
        .collect()
}

/// Mutating method names (M3 whitelist): calling one through a
/// shared borrow is a P08 write.
/// D-IMPL-4-G3 (muse 43317): `push_str` joins the list. It was the
/// one mutating String method the borrow pass could not see (a
/// `Stmt::Expr`, not an `Assign`, so `check_assign` never fires for
/// it — probed pb2: `s.push_str(..)` while `&mut s` was live slipped
/// past the frontend and only failed at the SLA layer with
/// `BorrowConflict`). With it here, `check_mutating_method` rejects
/// `s.push_str(..)` while a shared borrow of `s` is live — which is
/// what the G3 hard condition needs (`let it = s.split(..);` registers
/// `it` as a shared borrow of `s`, so a `push_str` while `it` lives is
/// a loud DEF-RSA-PUSH-WHILE-SHARED-LIVE rejection, NLL-relaxed once
/// `it` is dead, exactly like `push` / `pop` / `remove`).
const MUTATING_METHODS: [&str; 4] = ["push", "pop", "remove", "push_str"];

struct BorrowPass<'a> {
    fname: &'a str,
    cur: &'a [String],
    cx: &'a Cx,
    str_kinds: &'a HashMap<String, StrKind>,
    /// name -> declared `mut` (params + every `let`, flat; SLA
    /// rejects shadowing, so a name has one declaration).
    muts: HashMap<String, bool>,
    /// Borrow-typed params: name -> `&mut` (true) or `&` (false).
    /// Their targets live in the caller, so they need no release
    /// and never conflict with writes in this body; they DO take
    /// part in the P08 checks (a write through a shared param).
    param_borrows: HashMap<String, bool>,
    cell_n: usize,
    guard_n: usize,
    taken: HashSet<String>,
    /// Split-iterator bindings registered by this pass
    /// (D-IMPL-4-G3, muse 43317): names whose `let it =
    /// <recv>.split(..)` registered `it` as a shared borrow of the
    /// receiver. `push_relaxed` consults this set for the
    /// generation-less scan fallback (an iterator has no dseg
    /// generation, so the table cannot prove it dead).
    iter_borrows: HashSet<String>,
    /// Names that have ever been borrow bindings in this function
    /// (from a `let` creation or a rebind). A released borrow is
    /// removed from `live`, but its name still counts as a borrow
    /// binding, so a later `name = &...;` is recognised as a rebind
    /// (and registered as a new generation) rather than a plain
    /// assign of a borrow to a non-borrow local.
    borrow_names: HashSet<String>,
    /// Shared borrows created earlier in the current statement
    /// list (DEF-RSA-PUSH-WHILE-SHARED-LIVE, muse 36344):
    /// (name, target). Unlike `live`, entries are NOT removed
    /// on release -- the conservative push / pop / remove check
    /// rejects on scope, not last use. Scoped per statement
    /// list (process_list truncates on exit).
    seen_shared: Vec<(String, Place)>,
    /// Mutable borrows created earlier in the current statement
    /// list (DEF-RSA-PUSH-WHILE-MUT-LIVE, muse 36408, gap A
    /// under (cxiv)): (name, target). Same conservative scope
    /// rule as `seen_shared`; the check exempts calls made
    /// through a borrow itself (`m.push(..)` stays legal).
    seen_mut: Vec<(String, Place)>,
    /// D6 (G5 gate, muse 37225): places of `&` / `&mut` references
    /// that may escape the function as a borrow (see
    /// `DsegTable::escaping_ref_places`). A push on a place
    /// overlapped by one of these must NOT be relaxed — the callee
    /// may return an alias the pass never tracks (call-result
    /// borrows are not in `live` / `seen_*`; P-M2 lowers today, D8
    /// input). Computed once per function in `desugar_borrows`.
    escape_ref_places: Vec<Place>,
    /// D4 per-function liveness table (`dseg::analyze` once per fn
    /// in `desugar_borrows`); `None` when the pass runs without it.
    /// `last_use_of` / `is_live_at` consult it instead of
    /// rescanning lists; `check_stmt` stays the only conflict
    /// judgement centre (R1).
    dseg: Option<crate::dseg::DsegTable>,
    /// D4 list id of the statement list currently being processed
    /// (`None` for value-position lists the CFG does not split);
    /// set and restored by `process_list`.
    cur_list: Option<crate::dseg::ListId>,
    /// D5: names live at entry of each enclosing loop body (stack).
    /// A release of such a name inside the loop body is forbidden
    /// (`LoopConditionalConsume`); a rebind of such a name inside
    /// the body is a loud reject. Pushed in `process_expr` for
    /// Loop/While/For arms, popped after; set and restored by
    /// `process_list` only in the sense that nested calls see the
    /// enclosing loops' entries.
    loop_entry: Vec<HashSet<String>>,
    /// D5: per-arm-list approval for in-arm releases, recorded by
    /// `check_nested` when it relaxes a nested conflict: borrow
    /// names whose release inside that arm list is sound (last use
    /// inside the branch, no conflicting write after it on any
    /// bypass path).
    arm_approval: HashMap<crate::dseg::ListId, HashSet<String>>,
    /// D5: approval set for the list currently being processed
    /// (`None` = top list, unrestricted). Set by `process_list`
    /// from `arm_approval`; a list with no entry gets `Some(empty)`
    /// — approval never inherits across a branch boundary — and
    /// unmapped lists also get `Some(empty)` (D5-L3). Restored on
    /// exit.
    cur_approval: Option<HashSet<String>>,
    /// D5: borrow names released inside the statement currently
    /// being transformed (its subtree) or just after it in this
    /// list. The enclosing list's `emit_releases` skips these (no
    /// double release: an in-arm release suppresses the join release
    /// after the branch). Saved/restored per statement in
    /// `process_list`, merged upward.
    released_below: HashSet<String>,
}

impl<'a> BorrowPass<'a> {
    fn lower_err(&self, msg: String) -> RsaError {
        RsaError::lower(msg)
    }

    /// Classify a `&` / `&mut` expression, mirroring the lowering's
    /// `Expr::Ref` arm exactly: a `&` of a raw String is the Str
    /// view (not a borrow); a `&` of a Str value is rejected by the
    /// lowering; anything else must be a borrow of a local, a
    /// field, or an index. Returns Ok(None) for a Str view,
    /// Ok(Some((place, mutable))) for a real borrow.
    fn classify_ref(
        &self,
        mutable: bool,
        inner: &Expr,
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<Option<(Place, bool)>> {
        if !mutable {
            match expr_str_kind(inner, self.str_kinds, self.cur, self.cx) {
                Some(StrKind::Raw | StrKind::RawBuf) => return Ok(None),
                Some(StrKind::Str) => {
                    return Err(self.lower_err(format!(
                        "in fn '{}': borrowing a Str value (`&s` where `s` is already a String/`&str`) lands after M4 in rust2asm v1: pass the Str value directly",
                        self.fname
                    )))
                }
                None => {}
            }
        }
        match inner {
            Expr::Deref(inner) => {
                // Desugar batch (muse 35798): `&*r` / `&mut *r`
                // reborrows the place `r` points at. The source must
                // be a live let-bound borrow; a borrow parameter's
                // target lives in the caller, a double deref has no
                // single place, and a non-borrow deref has no borrow
                // to reborrow -- all three stay loud. A `&mut` field
                // borrow is cell-backed, and the cell copy-back cannot
                // see through a reborrow, so that shape stays loud too.
                // (Field and index borrows share the cell path.)
                match inner.as_ref() {
                    Expr::Path(n) if self.param_borrows.contains_key(n) => {
                        Err(self.lower_err(format!(
                            "in fn '{}': reborrowing a borrow parameter `{n}` (`&*r` where `r` is a parameter) lands in a later segment: the target lives in the caller",
                            self.fname
                        )))
                    }
                    Expr::Path(n) => {
                        let Some(src) = live.get(n) else {
                            return Err(self.lower_err(format!(
                                "in fn '{}': `&*r` reborrows through `{n}`, which is not a live borrow binding in the M4 slice: bind the place to a `let` first",
                                self.fname
                            )));
                        };
                        if mutable && !src.mutable {
                            return Err(self.lower_err(format!(
                                "in fn '{}': cannot reborrow a shared borrow `{n}` as `&mut` (P08: a shared borrow cannot become mutable)",
                                self.fname
                            )));
                        }
                        if src.cell.is_some() {
                            return Err(self.lower_err(format!(
                                "in fn '{}': reborrowing a `&mut` borrow `{n}` (`&*r` where `r` borrows through a cell) lands in a later segment: the cell copy-back cannot see through the reborrow",
                                self.fname
                            )));
                        }
                        Ok(Some((src.target.clone(), mutable)))
                    }
                    _ => Err(self.lower_err(format!(
                        "in fn '{}': reborrowing through a double deref (`&**r`) lands in a later segment: bind the place to a `let` first",
                        self.fname
                    ))),
                }
            }
            Expr::Index { idx, .. } => {
                // Index borrow (muse 36151): the place resolves
                // through effective_place (root + Index segment).
                // The index is evaluated twice (bounds guard +
                // creation for `&`, cell creation + copy-back for
                // `&mut`), so a call in it is loudly rejected.
                if Self::index_has_call(idx) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': impure index in `&v[i]` / `&mut v[i]` (index borrow) lands after M4 in rust2asm v1: the index is evaluated twice (bounds guard + borrow creation), so bind a call result to a `let` first",
                        self.fname
                    )));
                }
                let place = effective_place(inner, live).ok_or_else(|| {
                    self.lower_err(format!(
                        "in fn '{}': borrow of this shape only lowers in `let` / call-argument position in the M4 slice",
                        self.fname
                    ))
                })?;
                Ok(Some((place, mutable)))
            }
            Expr::Path(name)
                if live.contains_key(name) || self.param_borrows.contains_key(name) =>
            {
                Err(self.lower_err(format!(
                    "in fn '{}': nested borrow (`&{name}` where `{name}` is already a borrow) lands after M4 in rust2asm v1",
                    self.fname
                )))
            }
            Expr::Path(name) => Ok(Some((
                Place {
                    root: name.clone(),
                    segs: Vec::new(),
                },
                mutable,
            ))),
            Expr::Field { .. } => {
                let place = effective_place(inner, live).ok_or_else(|| {
                    self.lower_err(format!(
                        "in fn '{}': borrow of this shape only lowers in `let` / call-argument position in the M4 slice",
                        self.fname
                    ))
                })?;
                Ok(Some((place, mutable)))
            }
            _ => Err(self.lower_err(format!(
                "in fn '{}': borrow of this shape only lowers in `let` / call-argument position in the M4 slice",
                self.fname
            ))),
        }
    }

    /// Collect the real borrows (`&` / `&mut`) appearing in `e` in
    /// head positions (call args, method receivers, operands, ...).
    /// Does NOT descend into nested statement lists (If branches,
    /// Match arms, Block / Loop / While / For bodies) -- those are
    /// processed by the recursion. A Str view is not a borrow and is
    /// skipped. Invalid shapes are loud rejections.
    fn collect_temps_in_expr(
        &self,
        e: &Expr,
        live: &HashMap<String, BorrowBind>,
        out: &mut Vec<(Place, bool)>,
    ) -> RsaResult<()> {
        match e {
            Expr::Ref { mutable, inner } => {
                if let Some((place, m)) = self.classify_ref(*mutable, inner, live)? {
                    out.push((place, m));
                }
            }
            Expr::Call { func, args, .. } => {
                self.collect_temps_in_expr(func, live, out)?;
                for a in args {
                    self.collect_temps_in_expr(a, live, out)?;
                }
            }
            Expr::MethodCall { recv, args, .. } => {
                self.collect_temps_in_expr(recv, live, out)?;
                for a in args {
                    self.collect_temps_in_expr(a, live, out)?;
                }
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => {
                self.collect_temps_in_expr(recv, live, out)?;
            }
            Expr::Index { recv, idx } => {
                self.collect_temps_in_expr(recv, live, out)?;
                self.collect_temps_in_expr(idx, live, out)?;
            }
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => {
                self.collect_temps_in_expr(x, live, out)?;
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.collect_temps_in_expr(l, live, out)?;
                self.collect_temps_in_expr(r, live, out)?;
            }
            Expr::Tuple(xs) | Expr::Array(xs) => {
                for x in xs {
                    self.collect_temps_in_expr(x, live, out)?;
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_, v) in fields {
                    self.collect_temps_in_expr(v, live, out)?;
                }
            }
            Expr::BuiltinPrint { args, .. } => {
                for a in args {
                    self.collect_temps_in_expr(a, live, out)?;
                }
            }
            // Head expressions only; the bodies are statement lists
            // and are processed by the recursion, not here.
            Expr::If { cond, .. } => {
                self.collect_temps_in_expr(cond, live, out)?;
            }
            Expr::Match { scrutinee, .. } => {
                self.collect_temps_in_expr(scrutinee, live, out)?;
            }
            Expr::While { cond, .. } => {
                self.collect_temps_in_expr(cond, live, out)?;
            }
            Expr::For { iter, .. } => {
                self.collect_temps_in_expr(iter, live, out)?;
            }
            Expr::Block(_) | Expr::Loop(_) => {}
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => {}
        }
        Ok(())
    }

    /// Does `e` contain a `&mut <field>` borrow in a head position
    /// (not inside a nested statement list)? Used to reject
    /// `&mut <field>` in loop conditions / for iterables, where a
    /// cell cannot be hoisted (the condition is evaluated per
    /// iteration).
    fn expr_has_field_mut(e: &Expr) -> bool {
        match e {
            Expr::Ref {
                mutable: true,
                inner,
            } => matches!(inner.as_ref(), Expr::Field { .. }),
            Expr::Ref { inner, .. } => Self::expr_has_field_mut(inner),
            Expr::Call { func, args, .. } => {
                Self::expr_has_field_mut(func)
                    || args.iter().any(Self::expr_has_field_mut)
            }
            Expr::MethodCall { recv, args, .. } => {
                Self::expr_has_field_mut(recv)
                    || args.iter().any(Self::expr_has_field_mut)
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => Self::expr_has_field_mut(recv),
            Expr::Index { recv, idx } => {
                Self::expr_has_field_mut(recv) || Self::expr_has_field_mut(idx)
            }
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => {
                Self::expr_has_field_mut(x)
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                Self::expr_has_field_mut(l) || Self::expr_has_field_mut(r)
            }
            Expr::Tuple(xs) | Expr::Array(xs) => xs.iter().any(Self::expr_has_field_mut),
            Expr::StructLit { fields, .. } => {
                fields.iter().any(|(_, v)| Self::expr_has_field_mut(v))
            }
            Expr::BuiltinPrint { args, .. } => args.iter().any(Self::expr_has_field_mut),
            Expr::If { cond, .. } => Self::expr_has_field_mut(cond),
            Expr::Match { scrutinee, .. } => Self::expr_has_field_mut(scrutinee),
            Expr::While { cond, .. } => Self::expr_has_field_mut(cond),
            Expr::For { iter, .. } => Self::expr_has_field_mut(iter),
            Expr::Block(_) | Expr::Loop(_) => false,
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => false,
        }
    }

    /// Does `e` contain a call (`Call` / `MethodCall` /
    /// `BuiltinPrint`, anywhere including nested statement lists)?
    /// An index borrow evaluates its index twice (bounds guard +
    /// creation for `&`, cell creation + copy-back for `&mut`), so
    /// an index holding a call is loudly rejected instead of
    /// evaluated twice (same rule as compound-assign impure indices).
    fn index_has_call(e: &Expr) -> bool {
        match e {
            Expr::Call { .. } | Expr::MethodCall { .. } | Expr::BuiltinPrint { .. } => true,
            Expr::Field { recv, .. } | Expr::Deref(recv) => Self::index_has_call(recv),
            Expr::Index { recv, idx } => {
                Self::index_has_call(recv) || Self::index_has_call(idx)
            }
            Expr::Ref { inner, .. } => Self::index_has_call(inner),
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => Self::index_has_call(x),
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                Self::index_has_call(l) || Self::index_has_call(r)
            }
            Expr::Tuple(xs) | Expr::Array(xs) => xs.iter().any(Self::index_has_call),
            Expr::StructLit { fields, .. } => {
                fields.iter().any(|(_, v)| Self::index_has_call(v))
            }
            Expr::Block(stmts) => stmts.iter().any(Self::stmt_has_call),
            Expr::If { cond, then, els } => {
                Self::index_has_call(cond)
                    || then.iter().any(Self::stmt_has_call)
                    || els.as_ref().map(|e| Self::index_has_call(e)).unwrap_or(false)
            }
            Expr::Loop(body) => body.iter().any(Self::stmt_has_call),
            Expr::While { cond, body } => {
                Self::index_has_call(cond) || body.iter().any(Self::stmt_has_call)
            }
            Expr::For { iter, body, .. } => {
                Self::index_has_call(iter) || body.iter().any(Self::stmt_has_call)
            }
            Expr::Match { scrutinee, arms } => {
                Self::index_has_call(scrutinee)
                    || arms.iter().any(|a| {
                        a.stmts.iter().any(Self::stmt_has_call)
                            || a.tail
                                .as_ref()
                                .map(|t| Self::index_has_call(t))
                                .unwrap_or(false)
                    })
            }
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => false,
        }
    }

    /// Does statement `s` contain a call (for `index_has_call`)?
    fn stmt_has_call(s: &Stmt) -> bool {
        match s {
            Stmt::Let { init: Some(e), .. } => Self::index_has_call(e),
            Stmt::Let { init: None, .. } => false,
            Stmt::Assign { target, value } => {
                Self::index_has_call(value)
                    || match target {
                        AssignTarget::Path(_) => false,
                        AssignTarget::Field { recv, .. } => Self::index_has_call(recv),
                        AssignTarget::Index { recv, idx } => {
                            Self::index_has_call(recv) || Self::index_has_call(idx)
                        }
                        AssignTarget::Deref(inner) => Self::index_has_call(inner),
                    }
            }
            Stmt::Expr(e) => Self::index_has_call(e),
            Stmt::Return(Some(e)) => Self::index_has_call(e),
            Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Release(_) => false,
        }
    }

    /// Does `e` contain an index borrow (`&v[i]` / `&mut v[i]`)?
    /// With `mutable_only`, only `&mut v[i]` counts. Guards and cells
    /// cannot be hoisted into a per-iteration loop condition / for
    /// iterable, and a cell copy-back cannot run after a `return`,
    /// so those positions reject index borrows (same shape as the
    /// `&mut <field>` gate).
    fn expr_has_index_borrow(e: &Expr, mutable_only: bool) -> bool {
        match e {
            Expr::Ref { mutable, inner } => {
                ((!mutable_only || *mutable) && matches!(inner.as_ref(), Expr::Index { .. }))
                    || Self::expr_has_index_borrow(inner, mutable_only)
            }
            Expr::Call { func, args, .. } => {
                Self::expr_has_index_borrow(func, mutable_only)
                    || args
                        .iter()
                        .any(|a| Self::expr_has_index_borrow(a, mutable_only))
            }
            Expr::MethodCall { recv, args, .. } => {
                Self::expr_has_index_borrow(recv, mutable_only)
                    || args
                        .iter()
                        .any(|a| Self::expr_has_index_borrow(a, mutable_only))
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => {
                Self::expr_has_index_borrow(recv, mutable_only)
            }
            Expr::Index { recv, idx } => {
                Self::expr_has_index_borrow(recv, mutable_only)
                    || Self::expr_has_index_borrow(idx, mutable_only)
            }
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => {
                Self::expr_has_index_borrow(x, mutable_only)
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                Self::expr_has_index_borrow(l, mutable_only)
                    || Self::expr_has_index_borrow(r, mutable_only)
            }
            Expr::Tuple(xs) | Expr::Array(xs) => {
                xs.iter().any(|x| Self::expr_has_index_borrow(x, mutable_only))
            }
            Expr::StructLit { fields, .. } => fields
                .iter()
                .any(|(_, v)| Self::expr_has_index_borrow(v, mutable_only)),
            Expr::BuiltinPrint { args, .. } => args
                .iter()
                .any(|a| Self::expr_has_index_borrow(a, mutable_only)),
            Expr::If { cond, .. } => Self::expr_has_index_borrow(cond, mutable_only),
            Expr::Match { scrutinee, .. } => {
                Self::expr_has_index_borrow(scrutinee, mutable_only)
            }
            Expr::While { cond, .. } => Self::expr_has_index_borrow(cond, mutable_only),
            Expr::For { iter, .. } => Self::expr_has_index_borrow(iter, mutable_only),
            Expr::Block(_) | Expr::Loop(_) => false,
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => false,
        }
    }

    /// Rewrite every `&mut <field>` / `&mut <index>` in `e` (head
    /// positions only) to a borrow of a fresh `__m4_cell_N` temp,
    /// returning the cells created (the caller inserts the cell
    /// `let`s before the enclosing statement and the copy-backs
    /// after it). Shared `&v[i]` temps are NOT rewritten -- they
    /// lower direct -- but each gets a bounds-guard read, returned
    /// alongside (the caller inserts the guard `let`s before the
    /// enclosing statement; cells first, then guards, so a guard
    /// whose index holds a cell sees the cell already bound).
    /// Does NOT descend into nested statement lists; a `&mut`
    /// place borrow (or any index borrow) in a loop condition or
    /// a for iterable is a loud rejection (it cannot be hoisted
    /// out of a per-iteration evaluation).
    fn rewrite_field_mut_cells(
        &mut self,
        e: &mut Expr,
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<(Vec<CellInfo>, Vec<GuardInfo>)> {
        let mut cells: Vec<CellInfo> = Vec::new();
        let mut guards: Vec<GuardInfo> = Vec::new();
        self.rewrite_field_mut_cells_inner(e, live, &mut cells, &mut guards)?;
        Ok((cells, guards))
    }

    fn rewrite_field_mut_cells_inner(
        &mut self,
        e: &mut Expr,
        live: &HashMap<String, BorrowBind>,
        cells: &mut Vec<CellInfo>,
        guards: &mut Vec<GuardInfo>,
    ) -> RsaResult<()> {
        match e {
            Expr::Ref { mutable, inner } => {
                // Recurse into the inner first (a `&mut <field>` /
                // `&mut <index>` nested in an index / call arg gets
                // its own cell, created before the outer one).
                self.rewrite_field_mut_cells_inner(inner, live, cells, guards)?;
                // A shared `&v[i]` temp needs a bounds guard: SLA
                // `&v[i]` alone reads 0 on OOB (PROBES.log s3), so
                // read the element once first (traps 32). The Ref
                // itself stays direct `&v[i]`. Built (cloned) here,
                // before any assignment to `*e` below, from the
                // post-rewrite inner, so a cell nested in the index
                // is shared, not remade.
                let guard_opt = if !*mutable && matches!(inner.as_ref(), Expr::Index { .. }) {
                    Some(self.fresh_guard(inner))
                } else {
                    None
                };
                if *mutable && matches!(inner.as_ref(), Expr::Field { .. } | Expr::Index { .. }) {
                    // Extract the cell data as owned values first:
                    // assigning to `*e` below is only legal once the
                    // borrow of `inner` has ended.
                    let cell = self.cell_for_place_mut(inner, live)?;
                    let cell_name = cell.name.clone();
                    *e = Expr::Ref {
                        mutable: false,
                        inner: Box::new(Expr::Path(cell_name)),
                    };
                    cells.push(cell);
                }
                if let Some(guard) = guard_opt {
                    guards.push(guard);
                }
            }
            Expr::Call { func, args, .. } => {
                self.rewrite_field_mut_cells_inner(func, live, cells, guards)?;
                for a in args {
                    self.rewrite_field_mut_cells_inner(a, live, cells, guards)?;
                }
            }
            Expr::MethodCall { recv, args, .. } => {
                self.rewrite_field_mut_cells_inner(recv, live, cells, guards)?;
                for a in args {
                    self.rewrite_field_mut_cells_inner(a, live, cells, guards)?;
                }
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => {
                self.rewrite_field_mut_cells_inner(recv, live, cells, guards)?;
            }
            Expr::Index { recv, idx } => {
                self.rewrite_field_mut_cells_inner(recv, live, cells, guards)?;
                self.rewrite_field_mut_cells_inner(idx, live, cells, guards)?;
            }
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => {
                self.rewrite_field_mut_cells_inner(x, live, cells, guards)?;
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.rewrite_field_mut_cells_inner(l, live, cells, guards)?;
                self.rewrite_field_mut_cells_inner(r, live, cells, guards)?;
            }
            Expr::Tuple(xs) | Expr::Array(xs) => {
                for x in xs {
                    self.rewrite_field_mut_cells_inner(x, live, cells, guards)?;
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_, v) in fields {
                    self.rewrite_field_mut_cells_inner(v, live, cells, guards)?;
                }
            }
            Expr::BuiltinPrint { args, .. } => {
                for a in args {
                    self.rewrite_field_mut_cells_inner(a, live, cells, guards)?;
                }
            }
            Expr::If { cond, els, .. } => {
                self.rewrite_field_mut_cells_inner(cond, live, cells, guards)?;
                if let Some(els) = els {
                    // An else-if chain: rewrite its condition. An
                    // else block is a statement list, handled by
                    // the recursion, not here.
                    if matches!(els.as_ref(), Expr::If { .. }) {
                        self.rewrite_field_mut_cells_inner(els, live, cells, guards)?;
                    }
                }
            }
            Expr::Match { scrutinee, arms, .. } => {
                self.rewrite_field_mut_cells_inner(scrutinee, live, cells, guards)?;
                // A `&mut <field>` in an arm tail is evaluated once
                // when the arm matches; hoist it like the scrutinee.
                for arm in arms {
                    if let Some(tail) = &mut arm.tail {
                        self.rewrite_field_mut_cells_inner(tail, live, cells, guards)?;
                    }
                }
            }
            Expr::While { cond, .. } => {
                if Self::expr_has_field_mut(cond) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': `&mut <field>` in a loop condition lands after M4 in rust2asm v1: bind it to a `let` before the loop",
                        self.fname
                    )));
                }
                if Self::expr_has_index_borrow(cond, false) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': `&v[i]` / `&mut v[i]` in a loop condition lands after M4 in rust2asm v1: bind it to a `let` before the loop",
                        self.fname
                    )));
                }
            }
            Expr::For { iter, .. } => {
                if Self::expr_has_field_mut(iter) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': `&mut <field>` in a `for` iterable lands after M4 in rust2asm v1: bind it to a `let` before the loop",
                        self.fname
                    )));
                }
                if Self::expr_has_index_borrow(iter, false) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': `&v[i]` / `&mut v[i]` in a `for` iterable lands after M4 in rust2asm v1: bind it to a `let` before the loop",
                        self.fname
                    )));
                }
            }
            Expr::Block(_) | Expr::Loop(_) => {}
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => {}
        }
        Ok(())
    }

    fn fresh_cell_name(&mut self) -> String {
        loop {
            let name = format!("__m4_cell_{}", self.cell_n);
            self.cell_n += 1;
            if !self.taken.contains(&name) {
                self.taken.insert(name.clone());
                return name;
            }
        }
    }

    /// Fresh `__ib_guard_N` name for a bounds guard (same `taken`
    /// set as cells, so the two namespaces never collide).
    fn fresh_guard_name(&mut self) -> String {
        loop {
            let name = format!("__ib_guard_{}", self.guard_n);
            self.guard_n += 1;
            if !self.taken.contains(&name) {
                self.taken.insert(name.clone());
                return name;
            }
        }
    }

    /// Build the bounds guard for a shared `&v[i]` borrow from
    /// the post-rewrite place expression, so a cell nested in the
    /// index is shared, not remade.
    fn fresh_guard(&mut self, index_expr: &Expr) -> GuardInfo {
        GuardInfo {
            name: self.fresh_guard_name(),
            index_expr: index_expr.clone(),
        }
    }

    /// Build the cell for a `&mut <field>` / `&mut <index>` whose
    /// inner is known to be a Field or Index expression. Shared by
    /// the cell rewriter and the borrow-creation path. A `&mut` of
    /// a place through a shared borrow cannot copy back, so it is
    /// rejected here; so is a `&mut` of a place whose root is an
    /// immutable local (the copy-back assigns to it -- P07; before
    /// this segment the copy-back silently bypassed P07, PROBES.log p3).
    fn cell_for_place_mut(
        &mut self,
        inner: &Expr,
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<CellInfo> {
        // The place must resolve (the caller already validated the
        // shape); the place itself is recorded by the caller in the
        // `BorrowBind::target` (creation) or the temp list.
        let place = effective_place(inner, live).ok_or_else(|| {
            self.lower_err(format!(
                "in fn '{}': borrow of this shape only lowers in `let` / call-argument position in the M4 slice",
                self.fname
            ))
        })?;
        if let Some(root) = expr_root_name(inner) {
            let shared = self
                .param_borrows
                .get(&root)
                .map(|m| !m)
                .or_else(|| live.get(&root).map(|b| !b.mutable));
            if shared == Some(true) {
                return Err(self.lower_err(format!(
                    "in fn '{}': cannot take `&mut` of a field through a shared borrow `{root}` (M4 P08)",
                    self.fname
                )));
            }
            // P07: the copy-back assigns to the place, so the root
            // must be mutable: a `&mut` parameter, a live `&mut`
            // binding, or a plain local declared `let mut`.
            let root_mut = self
                .param_borrows
                .get(&root)
                .copied()
                .or_else(|| live.get(&root).map(|b| b.mutable))
                .or_else(|| self.muts.get(&root).copied());
            if root_mut == Some(false) {
                return Err(self.lower_err(format!(
                    "in fn '{}': cannot take `&mut` of `{}` through immutable local `{root}` (M4 P07): declare it `let mut`",
                    self.fname,
                    place.display(),
                )));
            }
        }
        let copyback_target = match inner {
            Expr::Field { recv, name } => AssignTarget::Field {
                recv: recv.clone(),
                name: name.clone(),
            },
            Expr::Index { recv, idx } => AssignTarget::Index {
                recv: recv.clone(),
                idx: idx.clone(),
            },
            _ => {
                return Err(self.lower_err(format!(
                    "in fn '{}': borrow of this shape only lowers in `let` / call-argument position in the M4 slice",
                    self.fname
                )))
            }
        };
        let cell_name = self.fresh_cell_name();
        Ok(CellInfo {
            name: cell_name,
            place_expr: inner.clone(),
            copyback_target,
        })
    }

    /// `let <cell> = <place-expr>;` for a cell rewrite.
    fn cell_let_stmt(cell: &CellInfo) -> Stmt {
        Stmt::Let {
            name: cell.name.clone(),
            mutable: false,
            ty: None,
            init: Some(cell.place_expr.clone()),
        }
    }

    /// `<place-expr> = <cell>;` (copy back after the last use).
    fn cell_copyback_stmt(cell: &CellInfo) -> Stmt {
        Stmt::Assign {
            target: cell.copyback_target.clone(),
            value: Expr::Path(cell.name.clone()),
        }
    }

    /// `let <guard> = <index-expr>;` (bounds guard, no copy-back).
    fn guard_let_stmt(guard: &GuardInfo) -> Stmt {
        Stmt::Let {
            name: guard.name.clone(),
            mutable: false,
            ty: None,
            init: Some(guard.index_expr.clone()),
        }
    }

    /// Does the return expression `e` contain a borrow that would
    /// escape the function (a Ref that is part of the returned value,
    /// not consumed by a call argument)? Str views are not borrows.
    /// Descends into If / Match / Block tails (the value positions).
    fn expr_contains_escaping_borrow(&self, e: &Expr, in_call_arg: bool) -> bool {
        match e {
            Expr::Ref { mutable, inner } => {
                let is_view = !mutable
                    && expr_str_kind(inner, self.str_kinds, self.cur, self.cx)
                        .is_some_and(StrKind::is_raw);
                if !is_view && !in_call_arg {
                    return true;
                }
                self.expr_contains_escaping_borrow(inner, in_call_arg)
            }
            Expr::Call { func, args, .. } => {
                self.expr_contains_escaping_borrow(func, false)
                    || args
                        .iter()
                        .any(|a| self.expr_contains_escaping_borrow(a, true))
            }
            Expr::MethodCall { recv, args, .. } => {
                self.expr_contains_escaping_borrow(recv, false)
                    || args
                        .iter()
                        .any(|a| self.expr_contains_escaping_borrow(a, true))
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => {
                self.expr_contains_escaping_borrow(recv, in_call_arg)
            }
            Expr::Index { recv, idx } => {
                self.expr_contains_escaping_borrow(recv, in_call_arg)
                    || self.expr_contains_escaping_borrow(idx, in_call_arg)
            }
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => {
                self.expr_contains_escaping_borrow(x, in_call_arg)
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.expr_contains_escaping_borrow(l, in_call_arg)
                    || self.expr_contains_escaping_borrow(r, in_call_arg)
            }
            Expr::Tuple(xs) | Expr::Array(xs) => xs
                .iter()
                .any(|x| self.expr_contains_escaping_borrow(x, in_call_arg)),
            Expr::StructLit { fields, .. } => fields
                .iter()
                .any(|(_, v)| self.expr_contains_escaping_borrow(v, in_call_arg)),
            Expr::BuiltinPrint { args, .. } => args
                .iter()
                .any(|a| self.expr_contains_escaping_borrow(a, in_call_arg)),
            Expr::If { then, els, .. } => {
                let then_tail = then.iter().rev().find_map(|s| match s {
                    Stmt::Expr(t) => Some(t),
                    _ => None,
                });
                let then_esc = then_tail
                    .map(|t| self.expr_contains_escaping_borrow(t, in_call_arg))
                    .unwrap_or(false);
                let els_esc = els
                    .as_ref()
                    .map(|e| self.expr_contains_escaping_borrow(e, in_call_arg))
                    .unwrap_or(false);
                then_esc || els_esc
            }
            Expr::Match { arms, .. } => arms.iter().any(|a| {
                let tail_esc = a
                    .tail
                    .as_ref()
                    .map(|t| self.expr_contains_escaping_borrow(t, in_call_arg))
                    .unwrap_or(false);
                let stmts_tail = a.stmts.iter().rev().find_map(|s| match s {
                    Stmt::Expr(t) => Some(t),
                    _ => None,
                });
                let stmts_esc = stmts_tail
                    .map(|t| self.expr_contains_escaping_borrow(t, in_call_arg))
                    .unwrap_or(false);
                tail_esc || stmts_esc
            }),
            Expr::Block(stmts) => stmts
                .iter()
                .rev()
                .find_map(|s| match s {
                    Stmt::Expr(t) => Some(t),
                    _ => None,
                })
                .map(|t| self.expr_contains_escaping_borrow(t, in_call_arg))
                .unwrap_or(false),
            Expr::Loop(_) | Expr::While { .. } | Expr::For { .. } => false,
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => false,
        }
    }
}

impl<'a> BorrowPass<'a> {
    /// Last statement index in `stmts` that uses borrow `b`, over
    /// this generation only (from its creation to its next rebind).
    /// D4: consults the per-function dseg table when the current
    /// list is mapped (statement-position lists); otherwise falls
    /// back to the list scan (value-position lists the CFG does
    /// not split). The table query keeps the old scan's semantics
    /// exactly (see `DsegTable::last_use_in_list`), so no
    /// already-accepted code changes output.
    fn last_use_of(&self, stmts: &[Stmt], b: &BorrowBind) -> Option<usize> {
        if let (Some(dseg), Some(list)) = (self.dseg.as_ref(), self.cur_list) {
            // D10 Step 2 (2c): a call-result borrow has no generation
            // in the dseg table (the D2 walker only creates
            // generations for Ref inits) — the table's
            // `last_use_in_list` is None even when the borrow IS
            // used, which would silently skip the write-vs-live
            // conflict in `check_assign` (its overlap loop only
            // rejects on `Some(j)`). Fall back to the per-list scan
            // for such names (the pre-D4 rule).
            if dseg.uk.gens_of(&b.name).is_empty() {
                return self.last_use_of_scan(stmts, b);
            }
            let to = rebind_indices(stmts, &b.name)
                .iter()
                .find(|&&j| j > b.created)
                .copied()
                .unwrap_or(stmts.len());
            return dseg.last_use_in_list(list, &b.name, b.created, to);
        }
        self.last_use_of_scan(stmts, b)
    }

    /// Pre-D4 list scan (kept as the fallback for unmapped lists).
    fn last_use_of_scan(&self, stmts: &[Stmt], b: &BorrowBind) -> Option<usize> {
        let rebinds = rebind_indices(stmts, &b.name);
        let to = rebinds
            .iter()
            .find(|&&j| j > b.created)
            .copied()
            .unwrap_or(stmts.len());
        last_use_in_range(stmts, &b.name, b.created, to)
    }

    /// First statement index in `stmts` that uses borrow `b` at or
    /// after `at_or_after`, over this generation only (from its
    /// creation to its next rebind). D-core mirror of `last_use_of`:
    /// consults the per-function dseg table when the current list
    /// is mapped, otherwise falls back to the list scan.
    fn first_use_at_or_after(
        &self,
        stmts: &[Stmt],
        b: &BorrowBind,
        at_or_after: usize,
    ) -> Option<usize> {
        let to = rebind_indices(stmts, &b.name)
            .iter()
            .find(|&&j| j > b.created)
            .copied()
            .unwrap_or(stmts.len());
        if let (Some(dseg), Some(list)) = (self.dseg.as_ref(), self.cur_list) {
            // D10 Step 2 (2c): same scan fallback as `last_use_of`
            // (a call-result borrow has no dseg generation).
            if dseg.uk.gens_of(&b.name).is_empty() {
                return first_use_in_range(stmts, &b.name, b.created, to, at_or_after);
            }
            return dseg.first_use_in_list(list, &b.name, b.created, to, at_or_after);
        }
        first_use_in_range(stmts, &b.name, b.created, to, at_or_after)
    }

    /// D-core (r_a2): does a write through reborrow `w` at statement
    /// `i` exempt the borrow `b` on `w`'s reborrow chain from the
    /// write-vs-live conflict? Yes iff (a) `w` is used at or after
    /// this statement — the write itself counts as a use of `w`, so
    /// a write-through that IS `w`'s last use still exempts — and
    /// (b) `b`'s next use at or after this statement comes strictly
    /// after the last use of every chain member from `w` down to
    /// `b`'s child, so `b` is only used again once the whole
    /// reborrow chain is dead (its region was suspended while the
    /// chain lived). D-IMPL-2 (muse 41268): (a) was `lw > i` under
    /// D-core-L1 (a write-through does not end the reborrow); the
    /// L1 lock is superseded by the rustc 1.75 oracle — muse
    /// measured rc=0 for both the D0 r_a shape and the probes rb_b
    /// shape — so the write-through now counts as the reborrow's
    /// last use (`lw >= i`). (b) is unchanged and still guards the
    /// exemption: a source used again before the chain is dead
    /// still rejects.
    fn reborrow_write_exempts(
        &self,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
        w: &BorrowBind,
        b: &BorrowBind,
        i: usize,
    ) -> bool {
        // Chain members from `w` down to `b`'s child; `b` itself is
        // the end of the chain. A cycle (invalid code) or a member
        // missing from `live` / with no use at all stops the walk
        // conservatively (no exemption).
        let mut max_last: Option<usize> = None;
        let mut cur: Option<String> = Some(w.name.clone());
        let mut seen = std::collections::HashSet::new();
        let mut found = false;
        while let Some(name) = cur {
            if name == b.name {
                found = true;
                break;
            }
            if !seen.insert(name.clone()) {
                return false;
            }
            let Some(m) = live.get(&name) else {
                return false;
            };
            let Some(l) = self.last_use_of(stmts, m) else {
                return false;
            };
            max_last = Some(max_last.map_or(l, |p: usize| p.max(l)));
            cur = m.reborrow_of.clone();
        }
        if !found {
            return false;
        }
        let Some(lw) = self.last_use_of(stmts, w) else {
            return false;
        };
        // D-IMPL-2 (muse 41268): `lw >= i` — the write-through at
        // `i` is itself a use of `w`, so it may be `w`'s last use.
        if lw < i {
            return false;
        }
        let Some(max_last) = max_last else {
            return false;
        };
        // (b): `b`'s next use at or after this statement must come
        // strictly after the chain's last use. No later use at all
        // means no conflict anyway (the plain check already passes).
        match self.first_use_at_or_after(stmts, b, i) {
            None => true,
            Some(f) => f > max_last,
        }
    }

    /// Is borrow `b` used at or after statement `i` (so it is live
    /// across statement `i`)?
    fn is_live_at(&self, stmts: &[Stmt], b: &BorrowBind, i: usize) -> bool {
        matches!(self.last_use_of(stmts, b), Some(j) if j >= i)
    }

    /// D5: is borrow name `name` live at entry of an enclosing loop
    /// body (so it must never be released — or rebound — inside the
    /// loop body)?
    fn in_loop_entry(&self, name: &str) -> bool {
        self.loop_entry.iter().any(|s| s.contains(name))
    }

    /// D5: is borrow name `name` approved for release inside the
    /// list currently being processed? The top list (`None`) is
    /// unrestricted; any other list needs a recorded approval.
    fn in_cur_approval(&self, name: &str) -> bool {
        match &self.cur_approval {
            None => true,
            Some(set) => set.contains(name),
        }
    }

    /// D5: the generation window of borrow `b` within `stmts`: uses
    /// in [`from`, `to`) belong to this generation. `from` is the
    /// creation index for borrows created in this list, 0 for entry
    /// borrows (their top-level `created` is NOT an index into this
    /// list — the D4 quirk); `to` is the first rebind STRICTLY after
    /// `from` (a rebind ends the generation; uses after it belong to
    /// the next one). A rebind CAN sit at the creation index itself:
    /// a rebind-created generation has `created == rebind index`,
    /// and that rebind is the generation's own creation, not its
    /// boundary (cf. `last_use_in_range`'s comment) — `>=` here
    /// would make the window empty and misfire the unused case.
    fn release_window(stmts: &[Stmt], b: &BorrowBind) -> (usize, usize) {
        let from = if b.created_here { b.created } else { 0 };
        let to = rebind_indices(stmts, &b.name)
            .into_iter()
            .find(|&j| j > from)
            .unwrap_or(stmts.len());
        (from, to)
    }

    /// D5: is statement `(list, idx)` a sound release point for
    /// borrow `b` (see `DsegTable::is_release_point`)? Entry
    /// borrows additionally need the enclosing branch's approval
    /// (`cur_approval`); borrows created in this list are scoped
    /// here and need none.
    fn is_release_point_for(&self, stmts: &[Stmt], b: &BorrowBind, i: usize) -> bool {
        let (Some(dseg), Some(list)) = (self.dseg.as_ref(), self.cur_list) else {
            return false;
        };
        if !b.created_here && !self.in_cur_approval(&b.name) {
            return false;
        }
        let (from, to) = Self::release_window(stmts, b);
        dseg.is_release_point(list, i, &b.name, from, to)
    }

    /// The place an assignment target denotes, if it is a place.
    fn assign_target_place(
        &self,
        target: &AssignTarget,
        live: &HashMap<String, BorrowBind>,
    ) -> Option<Place> {
        match target {
            AssignTarget::Path(name) => Some(Place {
                root: name.clone(),
                segs: Vec::new(),
            }),
            AssignTarget::Field { recv, name } => {
                let e = Expr::Field {
                    recv: recv.clone(),
                    name: name.clone(),
                };
                effective_place(&e, live)
            }
            AssignTarget::Index { recv, idx } => {
                let e = Expr::Index {
                    recv: recv.clone(),
                    idx: idx.clone(),
                };
                effective_place(&e, live)
            }
            AssignTarget::Deref(inner) => {
                let e = Expr::Deref(inner.clone());
                effective_place(&e, live)
            }
        }
    }

    /// Collect the write places and borrow places inside a statement
    /// list (read-only), for the nested-conflict checks. `live` is
    /// the borrow set at entry; borrows created inside this list are
    /// tracked in a local scope so `*s = v` through a borrow `s`
    /// created here resolves to `s`'s target.
    fn collect_conflict_places_in_list(
        &self,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
        writes: &mut Vec<Place>,
        borrows: &mut Vec<(Place, bool)>,
    ) -> RsaResult<()> {
        let mut scope = live.clone();
        for stmt in stmts {
            match stmt {
                Stmt::Let {
                    name, init, ..
                } => {
                    if let Some(init_e) = init {
                        if let Expr::Ref { mutable, inner } = init_e {
                            if let Some((place, m)) =
                                self.classify_ref(*mutable, inner, &scope)?
                            {
                                borrows.push((place.clone(), m));
                                scope.insert(
                                    name.clone(),
                                    BorrowBind {
                                        name: name.clone(),
                                        mutable: m,
                                        target: place,
                                        cell: None,
                                        created: 0,
                                        created_here: true,
                                        reborrow_of: reborrow_source(inner, &scope),
                                        from_call: false,
                                    },
                                );
                            }
                            // Nested lists inside the borrowed place
                            // expression (an index / call arg holding
                            // an If) still count.
                            self.collect_nested_lists_places_in_expr(
                                inner, &scope, writes, borrows,
                            )?;
                        } else {
                            self.collect_conflict_places_in_expr(
                                init_e, &scope, writes, borrows,
                            )?;
                        }
                    }
                }
                Stmt::Assign { target, value } => {
                    if let Some(p) = self.assign_target_place(target, &scope) {
                        writes.push(p);
                    }
                    self.collect_temps_in_assign_target(target, &scope, borrows)?;
                    self.collect_conflict_places_in_expr(value, &scope, writes, borrows)?;
                }
                Stmt::Expr(e) => {
                    self.collect_conflict_places_in_expr(e, &scope, writes, borrows)?;
                }
                Stmt::Return(Some(e)) => {
                    self.collect_conflict_places_in_expr(e, &scope, writes, borrows)?;
                }
                Stmt::Return(None)
                | Stmt::Break
                | Stmt::Continue
                | Stmt::Release(_) => {}
            }
        }
        Ok(())
    }

    /// Temps (`&` / `&mut`) in an assignment target's sub-expressions
    /// (the receiver / index / deref inner).
    fn collect_temps_in_assign_target(
        &self,
        target: &AssignTarget,
        live: &HashMap<String, BorrowBind>,
        out: &mut Vec<(Place, bool)>,
    ) -> RsaResult<()> {
        match target {
            AssignTarget::Path(_) => Ok(()),
            AssignTarget::Field { recv, .. } => self.collect_temps_in_expr(recv, live, out),
            AssignTarget::Index { recv, idx } => {
                self.collect_temps_in_expr(recv, live, out)?;
                self.collect_temps_in_expr(idx, live, out)
            }
            AssignTarget::Deref(inner) => self.collect_temps_in_expr(inner, live, out),
        }
    }

    /// Collect the write / borrow places inside an expression: the
    /// temps in its head positions plus the writes / borrows inside
    /// any nested statement lists it contains.
    fn collect_conflict_places_in_expr(
        &self,
        e: &Expr,
        live: &HashMap<String, BorrowBind>,
        writes: &mut Vec<Place>,
        borrows: &mut Vec<(Place, bool)>,
    ) -> RsaResult<()> {
        self.collect_temps_in_expr(e, live, borrows)?;
        self.collect_nested_lists_places_in_expr(e, live, writes, borrows)
    }

    /// Collect the write / borrow places inside the nested statement
    /// lists contained in `e` (not the head-position temps -- those
    /// belong to the enclosing statement and are checked there).
    fn collect_nested_lists_places_in_expr(
        &self,
        e: &Expr,
        live: &HashMap<String, BorrowBind>,
        writes: &mut Vec<Place>,
        borrows: &mut Vec<(Place, bool)>,
    ) -> RsaResult<()> {
        match e {
            Expr::If { cond, then, els } => {
                self.collect_conflict_places_in_list(then, live, writes, borrows)?;
                self.collect_nested_lists_places_in_expr(cond, live, writes, borrows)?;
                if let Some(els) = els {
                    self.collect_nested_lists_places_in_expr(els, live, writes, borrows)?;
                }
            }
            Expr::Match { arms, .. } => {
                for arm in arms {
                    self.collect_conflict_places_in_list(&arm.stmts, live, writes, borrows)?;
                    if let Some(tail) = &arm.tail {
                        self.collect_conflict_places_in_expr(tail, live, writes, borrows)?;
                    }
                }
            }
            Expr::Block(stmts) => {
                self.collect_conflict_places_in_list(stmts, live, writes, borrows)?;
            }
            Expr::Loop(body) => {
                self.collect_conflict_places_in_list(body, live, writes, borrows)?;
            }
            Expr::While { cond, body } => {
                self.collect_conflict_places_in_list(body, live, writes, borrows)?;
                self.collect_nested_lists_places_in_expr(cond, live, writes, borrows)?;
            }
            Expr::For { iter, body, .. } => {
                self.collect_conflict_places_in_list(body, live, writes, borrows)?;
                self.collect_nested_lists_places_in_expr(iter, live, writes, borrows)?;
            }
            Expr::Call { func, args, .. } => {
                self.collect_nested_lists_places_in_expr(func, live, writes, borrows)?;
                for a in args {
                    self.collect_nested_lists_places_in_expr(a, live, writes, borrows)?;
                }
            }
            Expr::MethodCall { recv, args, .. } => {
                self.collect_nested_lists_places_in_expr(recv, live, writes, borrows)?;
                for a in args {
                    self.collect_nested_lists_places_in_expr(a, live, writes, borrows)?;
                }
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => {
                self.collect_nested_lists_places_in_expr(recv, live, writes, borrows)?;
            }
            Expr::Index { recv, idx } => {
                self.collect_nested_lists_places_in_expr(recv, live, writes, borrows)?;
                self.collect_nested_lists_places_in_expr(idx, live, writes, borrows)?;
            }
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => {
                self.collect_nested_lists_places_in_expr(x, live, writes, borrows)?;
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.collect_nested_lists_places_in_expr(l, live, writes, borrows)?;
                self.collect_nested_lists_places_in_expr(r, live, writes, borrows)?;
            }
            Expr::Tuple(xs) | Expr::Array(xs) => {
                for x in xs {
                    self.collect_nested_lists_places_in_expr(x, live, writes, borrows)?;
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_, v) in fields {
                    self.collect_nested_lists_places_in_expr(v, live, writes, borrows)?;
                }
            }
            Expr::BuiltinPrint { args, .. } => {
                for a in args {
                    self.collect_nested_lists_places_in_expr(a, live, writes, borrows)?;
                }
            }
            Expr::Ref { inner, .. } => {
                self.collect_nested_lists_places_in_expr(inner, live, writes, borrows)?;
            }
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => {}
        }
        Ok(())
    }

    /// Temps in a statement's head positions, excluding the creation
    /// Ref of a `let` and the value Ref of a rebind (those are new
    /// borrow bindings, not temps).
    fn collect_temps_in_stmt(
        &self,
        stmt: &Stmt,
        live: &HashMap<String, BorrowBind>,
        out: &mut Vec<(Place, bool)>,
    ) -> RsaResult<()> {
        match stmt {
            Stmt::Let { init: Some(init), .. } => {
                if let Expr::Ref { inner, .. } = init {
                    self.collect_temps_in_expr(inner, live, out)
                } else {
                    self.collect_temps_in_expr(init, live, out)
                }
            }
            Stmt::Let { init: None, .. } => Ok(()),
            Stmt::Assign { target, value } => {
                self.collect_temps_in_assign_target(target, live, out)?;
                if let Expr::Ref { inner, .. } = value {
                    let is_rebind = matches!(target, AssignTarget::Path(n) if live.contains_key(n));
                    if is_rebind {
                        self.collect_temps_in_expr(inner, live, out)
                    } else {
                        self.collect_temps_in_expr(value, live, out)
                    }
                } else {
                    self.collect_temps_in_expr(value, live, out)
                }
            }
            Stmt::Return(Some(e)) => self.collect_temps_in_expr(e, live, out),
            Stmt::Return(None) => Ok(()),
            Stmt::Expr(e) => self.collect_temps_in_expr(e, live, out),
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => Ok(()),
        }
    }

    /// D-IMPL (P4, muse 41201): the reborrow chain from `from` down
    /// to `to` (inclusive), if `to` is on `from`'s `reborrow_of`
    /// chain. Used to attribute a write-through conflict to the
    /// reborrow the write goes through, not just to the source
    /// borrow used after (rb_b: the write goes through `t`, whose
    /// source `s` is used after — the conflict sits on the chain
    /// `t -> s`, not on `s` alone).
    fn reborrow_chain(
        &self,
        live: &HashMap<String, BorrowBind>,
        from: &str,
        to: &str,
    ) -> Option<Vec<String>> {
        if from == to {
            return Some(vec![from.to_string()]);
        }
        let mut chain: Vec<String> = vec![from.to_string()];
        let mut cur = from.to_string();
        for _ in 0..live.len().max(1) {
            let w = live.get(&cur)?;
            match &w.reborrow_of {
                Some(src) => {
                    chain.push(src.clone());
                    if src == to {
                        return Some(chain);
                    }
                    cur = src.clone();
                }
                None => return None,
            }
        }
        None
    }

    /// P07 / P08 / overlap checks for one assignment statement.
    fn check_assign(
        &self,
        target: &AssignTarget,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<()> {
        match target {
            AssignTarget::Path(name) => {
                // P07: the local must be declared `mut`.
                if self.muts.get(name) == Some(&false) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': cannot assign to immutable local `{name}`: declare it `let mut` (M4 P07)",
                        self.fname
                    )));
                }
            }
            AssignTarget::Field { recv, .. } | AssignTarget::Index { recv, .. } => {
                let root = expr_root_name(recv).ok_or_else(|| {
                    self.lower_err(format!(
                        "in fn '{}': cannot assign through a non-place receiver in the M4 slice",
                        self.fname
                    ))
                })?;
                if let Some(b) = live.get(&root) {
                    // Writing to a field / index through a borrow.
                    if !b.mutable {
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot write to a field of `{root}` through a shared borrow (M4 P08): the borrow is `&`, not `&mut`",
                            self.fname
                        )));
                    }
                } else if let Some(&m) = self.param_borrows.get(&root) {
                    if !m {
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot write to a field of `{root}` through a shared borrow (M4 P08): the borrow is `&`, not `&mut`",
                            self.fname
                        )));
                    }
                } else if self.muts.get(&root) == Some(&false) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': cannot assign to a field of immutable local `{root}`: declare it `let mut` (M4 P07)",
                        self.fname
                    )));
                }
            }
            AssignTarget::Deref(inner) => {
                let name = match inner.as_ref() {
                    Expr::Path(n) => n.clone(),
                    _ => {
                        return Err(self.lower_err(format!(
                            "in fn '{}': deref-assign through a non-name (`*...`) lands after M4 in rust2asm v1",
                            self.fname
                        )))
                    }
                };
                if let Some(b) = live.get(&name) {
                    if !b.mutable {
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot write through shared borrow `{name}`: `*{name}` needs a `&mut` binding (M4 P08)",
                            self.fname
                        )));
                    }
                } else if let Some(&m) = self.param_borrows.get(&name) {
                    if !m {
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot write through shared borrow `{name}`: `*{name}` needs a `&mut` binding (M4 P08)",
                            self.fname
                        )));
                    }
                } else {
                    return Err(self.lower_err(format!(
                        "in fn '{}': deref-assign through `{name}`, which is not a borrow binding, in the M4 slice",
                        self.fname
                    )));
                }
            }
        }
        // Overlap: a live borrow of an overlapping place must be
        // dead by this statement (its last use strictly before it).
        // The borrow being written through is excluded (the write
        // through a `&mut` borrow is that borrow's own use).
        if let Some(tp) = self.assign_target_place(target, live) {
            let written_through: Option<String> = match target {
                AssignTarget::Deref(inner) => expr_root_name(inner),
                AssignTarget::Field { recv, .. } | AssignTarget::Index { recv, .. } => {
                    expr_root_name(recv).filter(|r| {
                        live.contains_key(r) || self.param_borrows.contains_key(r)
                    })
                }
                AssignTarget::Path(_) => None,
            };
            for b in live.values() {
                if Some(&b.name) == written_through.as_ref() {
                    continue;
                }
                if !b.target.overlaps(&tp) {
                    continue;
                }
                // D-core (r_a2): a write through a reborrow does not
                // conflict with a borrow on its reborrow chain while
                // that borrow is suspended — see
                // `reborrow_write_exempts` for the exact conditions.
                if let Some(wname) = written_through.as_ref() {
                    if let Some(w) = live.get(wname) {
                        if self.reborrow_write_exempts(stmts, live, w, b, i) {
                            continue;
                        }
                    }
                }
                match self.last_use_of(stmts, b) {
                    Some(j) if j > i => {
                        // D-IMPL (P4): when the write goes through a
                        // reborrow `w` and the conflicting borrow is
                        // on `w`'s chain, name the chain — the write
                        // goes through the reborrow, and the source
                        // is the borrow used after.
                        let chain_note = written_through.as_ref().and_then(|w| {
                            self.reborrow_chain(live, w, &b.name).map(|c| {
                                format!(
                                    "; the write goes through reborrow chain `{}`",
                                    c.join(" -> ")
                                )
                            })
                        });
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot assign to `{}` while borrow `{}` is still live (M4: `{}` is used after this statement{}; move the assign after its last use)",
                            self.fname,
                            tp.display(),
                            b.name,
                            b.name,
                            chain_note.as_deref().unwrap_or("")
                        )));
                    }
                    // Same-statement use + write (q47: `x = *r + 1;`).
                    // The probe decides whether SLA allows it; until
                    // then the pass rejects, never guesses narrow.
                    Some(j) if j == i => {
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot assign to `{}` in the same statement that uses borrow `{}` (M4: a borrow and a write to its target in one statement land after M4)",
                            self.fname,
                            tp.display(),
                            b.name
                        )));
                    }
                    _ => {}
                }
            }
        }
        Ok(())
    }

    /// Conflict checks for a new borrow binding (`let r = &...;`).
    fn check_borrow_creation(
        &self,
        mutable: bool,
        inner: &Expr,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<()> {
        let Some((place, _m)) = self.classify_ref(mutable, inner, live)? else {
            return Ok(()); // Str view, not a borrow.
        };
        // Desugar batch (muse 35798): a reborrow does not conflict
        // with its own source borrow -- the source's mention inside
        // the reborrow expression is not a later use. Any other
        // overlapping live borrow still conflicts.
        let source = reborrow_source(inner, live);
        for b in live.values() {
            if Some(&b.name) == source.as_ref() {
                continue;
            }
            if !b.target.overlaps(&place) {
                continue;
            }
            if let Some(j) = self.last_use_of(stmts, b) {
                if j >= i {
                    return Err(self.lower_err(format!(
                        "in fn '{}': cannot borrow `{}` while borrow `{}` is still live (M4: `{}` is used after this point; the earlier borrow must end first)",
                        self.fname,
                        place.display(),
                        b.name,
                        b.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// Conflict checks for the temp borrows in one statement: temps
    /// against each other, temps against live borrows, and temps
    /// against this statement's own assignment target.
    fn check_temps(
        &self,
        stmt: &Stmt,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<()> {
        let mut temps: Vec<(Place, bool)> = Vec::new();
        self.collect_temps_in_stmt(stmt, live, &mut temps)?;
        // Temp vs temp in one call: two shared temps of the same
        // place are fine (q31b); any `&mut` among overlapping temps
        // is a conflict (q32b).
        for (a, (pa, ma)) in temps.iter().enumerate() {
            for (pb, mb) in temps.iter().skip(a + 1) {
                if pa.overlaps(pb) && (*ma || *mb) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': cannot borrow `{}` twice as `&mut` in one call (M4: two live `&mut` aliases)",
                        self.fname,
                        pa.display()
                    )));
                }
            }
        }
        // Temp vs live borrow: a live borrow used after this
        // statement conflicts; a live borrow used in this same
        // statement is fine iff both are shared (q31b shape).
        for (place, m) in &temps {
            for b in live.values() {
                if !b.target.overlaps(place) {
                    continue;
                }
                match self.last_use_of(stmts, b) {
                    Some(j) if j > i => {
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot borrow `{}` while borrow `{}` is still live (M4: `{}` is used after this statement)",
                            self.fname,
                            place.display(),
                            b.name,
                            b.name
                        )));
                    }
                    Some(j) if j == i && (b.mutable || *m) => {
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot borrow `{}` as `&mut` in the same statement that uses borrow `{}` (M4: a `&mut` borrow conflicts with a live borrow in the same statement)",
                            self.fname,
                            place.display(),
                            b.name
                        )));
                    }
                    _ => {}
                }
            }
        }
        // Temp vs this statement's own assignment target (q48:
        // `x = f(&x);`). Probe q48 (2026-12-05, sla 084709d) PASSED:
        // SLA allows a SHARED temp borrow of the assign target when
        // it is consumed computing the assigned VALUE (the borrow
        // ends before the assign happens). An `&mut` temp of the
        // target, or a temp in the target itself, has no probe
        // evidence and stays loudly rejected (when in doubt, reject).
        if let Stmt::Assign { target, value, .. } = stmt {
            if let Some(tp) = self.assign_target_place(target, live) {
                let mut value_temps: Vec<(Place, bool)> = Vec::new();
                self.collect_temps_in_expr(value, live, &mut value_temps)?;
                for (place, m) in &temps {
                    if !place.overlaps(&tp) {
                        continue;
                    }
                    // q48: shared temp from the assigned value.
                    if !*m && value_temps.contains(&(place.clone(), *m)) {
                        continue;
                    }
                    return Err(self.lower_err(format!(
                        "in fn '{}': cannot borrow `{}` in the same statement that assigns to it (M4: a borrow and an assign to its target in one statement land after M4)",
                        self.fname,
                        place.display()
                    )));
                }
            }
        }
        // Mutating method calls through a shared borrow (P08).
        if let Stmt::Expr(Expr::MethodCall { recv, name, .. }) = stmt {
            if MUTATING_METHODS.contains(&name.as_str()) {
                if let Some(root) = expr_root_name(recv) {
                    if let Some(b) = live.get(&root) {
                        if !b.mutable {
                            return Err(self.lower_err(format!(
                                "in fn '{}': cannot call mutating method `{name}` through shared borrow `{root}` (M4 P08)",
                                self.fname
                            )));
                        }
                    } else if let Some(&m) = self.param_borrows.get(&root) {
                        if !m {
                            return Err(self.lower_err(format!(
                                "in fn '{}': cannot call mutating method `{name}` through shared borrow `{root}` (M4 P08)",
                                self.fname
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// DEF-RSA-PUSH-WHILE-SHARED-LIVE (muse 36344): a `&mut`
    /// method call (push / pop / remove) on a container while a
    /// shared borrow of it is in scope is loudly rejected. The
    /// check consults every shared borrow created earlier in
    /// this statement list (`seen_shared`) — but D6 relaxes it to
    /// precise NLL scope (muse 37225): a borrow whose last use
    /// precedes the call is let through when the dseg liveness
    /// proves it dead at the call on every path (`push_relaxed`)
    /// and the G5 gate holds (no possibly-escaping `&` of the
    /// place). The two registered over-rejections
    /// (`push_after_dead_shared_borrow`, `push_after_dead_mut_borrow`)
    /// are closed by this relaxation. The
    /// through-a-borrow shape (`r.push(..)` where `r: &Vec`) is
    /// already rejected by the P08 check in check_temps; this one
    /// covers the call on the borrowed container itself
    /// (`v.push(..)` while `r = &v` is in scope). `len` is
    /// read-only and is not in MUTATING_METHODS.
    /// DEF-RSA-PUSH-WHILE-MUT-LIVE (muse 36408, gap A under
    /// (cxiv)): the same shape for a live `&mut` borrow
    /// (`v.push(..)` while `m = &mut v` is in scope), tracked
    /// in `seen_mut`. Calls made through a borrow itself
    /// (`m.push(..)`, `(*m).push(..)`) are exempt: the receiver's
    /// root is a live (or param) borrow, so the call mutates
    /// through that borrow, which is the legitimate path.
    fn check_mutating_method(
        &self,
        stmt: &Stmt,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<()> {
        let Stmt::Expr(Expr::MethodCall { recv, name, .. }) = stmt else {
            return Ok(());
        };
        if !MUTATING_METHODS.contains(&name.as_str()) {
            return Ok(());
        }
        let Some(place) = effective_place(recv, live) else {
            return Ok(());
        };
        for (bname, target) in &self.seen_shared {
            if !target.overlaps(&place) {
                continue;
            }
            // D6: precise NLL — a borrow dead at the push is let
            // through (same calibre for `seen_mut` below).
            if self.push_relaxed(i, stmts, bname, target) {
                continue;
            }
            return Err(self.lower_err(format!(
                "in fn '{}': cannot call mutating method `{name}` on `{}` while shared borrow `{bname}` is still in scope (DEF-RSA-PUSH-WHILE-SHARED-LIVE: a shared borrow of the container is live across a push / pop / remove)",
                self.fname,
                place.display()
            )));
        }
        // DEF-RSA-PUSH-WHILE-MUT-LIVE (muse 36408, gap A under
        // (cxiv)): same shape, live `&mut` borrow. Exempt calls
        // through a borrow itself (see doc comment above); P08
        // (check_temps, runs first) already rejects a mutating
        // call through a shared borrow.
        let through_borrow = expr_root_name(recv)
            .map(|root| live.contains_key(&root) || self.param_borrows.contains_key(&root))
            .unwrap_or(false);
        if !through_borrow {
            for (bname, target) in &self.seen_mut {
                if !target.overlaps(&place) {
                    continue;
                }
                // D6: same calibre as `seen_shared` above.
                if self.push_relaxed(i, stmts, bname, target) {
                    continue;
                }
                return Err(self.lower_err(format!(
                    "in fn '{}': cannot call mutating method `{name}` on `{}` while mutable borrow `{bname}` is still in scope (DEF-RSA-PUSH-WHILE-MUT-LIVE: a mutable borrow of the container is live across a push / pop / remove)",
                    self.fname,
                    place.display()
                )));
            }
        }
        Ok(())
    }

    /// D6: may the mutating call at statement `i` of `stmts` be let
    /// through for borrow `bname` (target place `target`)? True iff
    /// the borrow is dead at the call on every path — the dseg
    /// point-liveness query says no generation is live just before
    /// the statement, AND the list-level last use (which counts tail
    /// uses at their head statement) is before `i` or absent — and
    /// the G5 gate holds (no possibly-escaping `&` of the place).
    /// Without the dseg table (unmapped list, D1 v1 gap) there is no
    /// relaxation: cross-list deadness cannot be proven there.
    /// Uses after a rebind of the same name belong to the next
    /// generation, so the list query is capped at the first rebind
    /// after `i` (uses of the old generation after the rebind are
    /// impossible — the rebind kills it).
    fn push_relaxed(&self, i: usize, stmts: &[Stmt], bname: &str, target: &Place) -> bool {
        let (Some(dseg), Some(list)) = (self.dseg.as_ref(), self.cur_list) else {
            return false;
        };
        // D-IMPL-4-G3 (muse 43317): a split iterator has no
        // generation in the dseg table (it is not a Ref init), so
        // `is_live_at_point` conservatively calls it live and the
        // relaxation below can never fire for it — a push after the
        // iterator's last use would be over-rejected (the D6
        // over-rejections this relaxation exists to close). Fall back
        // to the per-list scan (the same fallback `last_use_of` uses
        // for generation-less names, D10 Step 2 (2c)) — but ONLY for
        // the top list, where the scan sees every use in the function
        // (nested uses count at their head statement). In a nested
        // list the scan cannot see uses after the enclosing
        // statement, so there the conservative answer stands (a push
        // inside a branch after the iterator's death stays rejected —
        // registered limitation, same class as D11's call-result
        // borrow branch limitation).
        if self.iter_borrows.contains(bname) && dseg.uk.gens_of(bname).is_empty() {
            let is_top = !dseg.cfg.list_owner.contains_key(&list);
            if !is_top {
                return false;
            }
            if let Some(j) = last_use_in_range(stmts, bname, 0, stmts.len()) {
                if j >= i {
                    return false;
                }
            }
            if self.escape_ref_places.iter().any(|p| p.overlaps(target)) {
                return false;
            }
            return true;
        }
        if dseg.is_live_at_point(list, i, bname) {
            return false;
        }
        let to = rebind_indices(stmts, bname)
            .iter()
            .find(|&&j| j > i)
            .copied()
            .unwrap_or(stmts.len());
        if let Some(j) = dseg.last_use_in_list(list, bname, 0, to) {
            if j >= i {
                return false;
            }
        }
        if self.escape_ref_places.iter().any(|p| p.overlaps(target)) {
            return false;
        }
        true
    }

    /// Loop / branch conflict checks: a borrow live across a nested
    /// statement (used inside it or after it) conflicts with any
    /// write to its target or any new borrow of an overlapping place
    /// inside that statement (muse 34632: loop-carried borrows and
    /// branch joins are negative probes, fail-first).
    /// D5: the statement lists that are the arms of the branch in
    /// `stmt` (if-then / else-if chain / else block / match arms /
    /// block expression), each with its value tail if any. Loops
    /// yield no arms (never relaxed); a value-position tail or a
    /// condition is not an arm. `Let` / `Assign` / `Return` /
    /// `Expr` statements contribute the branch in their head
    /// expression, if any.
    fn branch_arms(stmt: &Stmt) -> Vec<(&[Stmt], Option<&Expr>)> {
        fn arms_of_expr<'s>(e: &'s Expr, out: &mut Vec<(&'s [Stmt], Option<&'s Expr>)>) {
            match e {
                Expr::If { then, els, .. } => {
                    out.push((then.as_slice(), None));
                    if let Some(els) = els {
                        match els.as_ref() {
                            Expr::Block(stmts) => out.push((stmts.as_slice(), None)),
                            Expr::If { .. } => arms_of_expr(els, out),
                            // Non-block `else` value: no statement
                            // list (its uses are tail uses).
                            _ => {}
                        }
                    }
                }
                Expr::Match { arms, .. } => {
                    for arm in arms {
                        out.push((arm.stmts.as_slice(), arm.tail.as_ref()));
                    }
                }
                Expr::Block(stmts) => {
                    out.push((stmts.as_slice(), None));
                }
                _ => {}
            }
        }
        let mut out = Vec::new();
        match stmt {
            Stmt::Let { init: Some(init), .. } => arms_of_expr(init, &mut out),
            Stmt::Assign { value, .. } => arms_of_expr(value, &mut out),
            Stmt::Expr(e) => arms_of_expr(e, &mut out),
            Stmt::Return(Some(e)) => arms_of_expr(e, &mut out),
            _ => {}
        }
        out
    }

    /// D-IMPL (P1): does branch statement `stmt` have a path that
    /// bypasses every arm — an `if` / `else if` chain without a
    /// final `else` (or with a non-block `else` value, which is a
    /// path with no statement list and hence no arm release)? Such
    /// a path never releases an entry borrow inside an arm, so a
    /// conflicting write after the branch cannot be covered by arm
    /// releases on that path. `match` arms and blocks cover all
    /// paths (as D5 assumes).
    fn branch_has_fallthrough(stmt: &Stmt) -> bool {
        fn if_chain_covered(e: &Expr) -> bool {
            match e {
                Expr::If { els, .. } => match els.as_ref() {
                    None => false,
                    Some(els) => match els.as_ref() {
                        Expr::Block(_) => true,
                        Expr::If { .. } => if_chain_covered(els),
                        // Non-block `else` value: a path with no
                        // arm (no release).
                        _ => false,
                    },
                },
                _ => true,
            }
        }
        let e = match stmt {
            Stmt::Let { init: Some(init), .. } => Some(init),
            Stmt::Assign { value, .. } => Some(value),
            Stmt::Expr(e) => Some(e),
            Stmt::Return(Some(e)) => Some(e),
            _ => None,
        };
        match e {
            Some(e @ Expr::If { .. }) => !if_chain_covered(e),
            Some(Expr::Match { .. }) | Some(Expr::Block(_)) => false,
            _ => false,
        }
    }

    /// D5: can the nested conflict of borrow `b` inside statement
    /// `S` (index `i`) be relaxed — i.e. is an in-arm release of `b`
    /// sound, so the inner per-statement checks may decide each
    /// inner statement? On success, records `(arm, b)` approvals for
    /// every arm of `S` and returns true. The conditions (see
    /// DESIGN.md §D5.5): (R1) `b`'s current-generation last use is
    /// inside `S` (not used after it); (R2) no conflicting
    /// write/borrow after `S` in this list (bypass path); (R3) the
    /// enclosing context approved `b`; (per-arm) every arm holding a
    /// conflicting write/borrow also holds a use of `b`, and the
    /// flat conflicting count equals the summed per-arm count
    /// (writes in conditions / heads / loops / value tails are in
    /// no arm and block the relaxation). `flat_writes` /
    /// `flat_borrows` are the nested places `check_nested` already
    /// collected for `S`.
    fn try_relax_nested(
        &mut self,
        stmt: &Stmt,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
        b: &BorrowBind,
        flat_writes: &[Place],
        flat_borrows: &[(Place, bool)],
    ) -> bool {
        let (Some(dseg), Some(list)) = (self.dseg.as_ref(), self.cur_list) else {
            return false;
        };
        // (R1) Last use of this generation is inside S.
        let (from, to) = Self::release_window(stmts, b);
        if dseg.last_use_in_list(list, &b.name, from, to) != Some(i) {
            return false;
        }
        // (R3) Enclosing context approved `b` (top list is free).
        if !self.in_cur_approval(&b.name) {
            return false;
        }
        // (R2) Bypass: no conflicting write/borrow after S in this
        // list. A collected place whose root is a borrow-typed param
        // also counts (params' targets are unproven — D5-L5).
        {
            let mut tw: Vec<Place> = Vec::new();
            let mut tb: Vec<(Place, bool)> = Vec::new();
            if self
                .collect_conflict_places_in_list(&stmts[i + 1..], live, &mut tw, &mut tb)
                .is_err()
            {
                return false;
            }
            let param_root = |p: &Place| self.param_borrows.contains_key(&p.root);
            if tw.iter().any(|w| b.target.overlaps(w) || param_root(w)) {
                return false;
            }
            if tb.iter().any(|(p, _)| b.target.overlaps(p) || param_root(p)) {
                return false;
            }
        }
        // (per-arm) Arms of S; loops / non-branch statements have
        // none and are never relaxed.
        let arms = Self::branch_arms(stmt);
        if arms.is_empty() {
            return false;
        }
        // Flat conflicting count (the caller's collection).
        let mut flat_conflict = 0usize;
        for w in flat_writes {
            if b.target.overlaps(w) {
                flat_conflict += 1;
            }
        }
        for (p, _) in flat_borrows {
            if b.target.overlaps(p) {
                flat_conflict += 1;
            }
        }
        if flat_conflict == 0 {
            return false;
        }
        let mut arm_conflict = 0usize;
        let mut arm_ids: Vec<crate::dseg::ListId> = Vec::new();
        for (arm_stmts, tail) in &arms {
            let Some(arm_id) = dseg.list_id_of(arm_stmts.as_ptr()) else {
                return false;
            };
            arm_ids.push(arm_id);
            let mut aw: Vec<Place> = Vec::new();
            let mut ab: Vec<(Place, bool)> = Vec::new();
            if self
                .collect_conflict_places_in_list(arm_stmts, live, &mut aw, &mut ab)
                .is_err()
            {
                return false;
            }
            if let Some(t) = tail {
                if self
                    .collect_conflict_places_in_expr(t, live, &mut aw, &mut ab)
                    .is_err()
                {
                    return false;
                }
            }
            let mut this_arm = 0usize;
            for w in &aw {
                if b.target.overlaps(w) {
                    this_arm += 1;
                }
            }
            for (p, _) in &ab {
                if b.target.overlaps(p) {
                    this_arm += 1;
                }
            }
            arm_conflict += this_arm;
            if this_arm > 0 {
                // The arm must hold a (pre-rebind) use of `b`
                // covering the write; otherwise the write executes
                // on a path where `b` is unreleased.
                let to_a = rebind_indices(arm_stmts, &b.name)
                    .into_iter()
                    .next()
                    .unwrap_or(arm_stmts.len());
                if dseg.last_use_in_list(arm_id, &b.name, 0, to_a).is_none() {
                    return false;
                }
            }
        }
        if arm_conflict != flat_conflict {
            return false;
        }
        for arm_id in arm_ids {
            self.arm_approval
                .entry(arm_id)
                .or_default()
                .insert(b.name.clone());
        }
        true
    }

    /// D-IMPL (P1, muse 41201): branch-merge liveness relaxation for
    /// `check_nested`. A write / borrow inside an arm of branch
    /// statement `S` (index `i`) conflicts with borrow `b` only when
    /// a use of `b` is REACHABLE from it: a use in the same arm at or
    /// after the write's statement, or a use after `S` in this list
    /// (the post-join use). A use confined to a mutually exclusive
    /// arm — or in the branch condition, which runs before the arms
    /// — is not reachable and does not conflict (NLL last-use; D
    /// probes br_a / br_c accept, br_b rejects via the post-join
    /// use). A conflicting write / borrow after `S` is covered only
    /// when every path through `S` releases `b` (no fall-through,
    /// every arm holds a use or a conflicting write — D5 R2). On
    /// success, records `(arm, b)` approvals for every arm of `S`
    /// (as D5 does), so the emitter can release `b` inside the arms;
    /// returns false (reject as before) when any conflicting write /
    /// borrow has a reachable use, when a place sits outside every
    /// arm (condition / head / loop body / value tail), or when the
    /// arm lists are unmapped (the emitter needs the table to place
    /// the arm releases).
    fn try_relax_branch_dead(
        &mut self,
        stmt: &Stmt,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
        b: &BorrowBind,
        flat_writes: &[Place],
        flat_borrows: &[(Place, bool)],
    ) -> bool {
        let Some(dseg) = self.dseg.as_ref() else {
            return false;
        };
        // A call-result borrow has no generation in the table (D10
        // Step 2 (2c)) — the per-arm use query cannot see its uses,
        // so the relaxation cannot judge it.
        if dseg.uk.gens_of(&b.name).is_empty() {
            return false;
        }
        let arms = Self::branch_arms(stmt);
        if arms.is_empty() {
            return false;
        }
        // Flat conflicting count (the caller's collection).
        let mut flat_conflict = 0usize;
        for w in flat_writes {
            if b.target.overlaps(w) {
                flat_conflict += 1;
            }
        }
        for (p, _) in flat_borrows {
            if b.target.overlaps(p) {
                flat_conflict += 1;
            }
        }
        if flat_conflict == 0 {
            return false;
        }
        // Per-arm, per-statement positions of the conflicting places.
        // The per-statement contribution is the suffix a prefix walk
        // adds (`collect_conflict_places_in_list` appends in statement
        // order with the scope threaded identically, so the prefix
        // result is a prefix of the longer walk's result).
        let mut arm_conflict = 0usize;
        let mut tail_conflict = 0usize;
        let mut groups: Vec<(crate::dseg::ListId, &[Stmt], usize)> = Vec::new();
        let mut arm_ids: Vec<crate::dseg::ListId> = Vec::new();
        for (arm_stmts, tail) in &arms {
            let Some(arm_id) = dseg.list_id_of(arm_stmts.as_ptr()) else {
                // Empty arms hold no statements (and no writes); a
                // non-empty unmapped arm cannot be reasoned about.
                if arm_stmts.is_empty() {
                    continue;
                }
                return false;
            };
            arm_ids.push(arm_id);
            let mut prev_w: Vec<Place> = Vec::new();
            let mut prev_b: Vec<(Place, bool)> = Vec::new();
            for j in 0..arm_stmts.len() {
                let mut w: Vec<Place> = Vec::new();
                let mut bb: Vec<(Place, bool)> = Vec::new();
                if self
                    .collect_conflict_places_in_list(&arm_stmts[..=j], live, &mut w, &mut bb)
                    .is_err()
                {
                    return false;
                }
                let mut this_stmt = 0usize;
                for p in &w[prev_w.len()..] {
                    if b.target.overlaps(p) {
                        this_stmt += 1;
                    }
                }
                for (p, _) in &bb[prev_b.len()..] {
                    if b.target.overlaps(p) {
                        this_stmt += 1;
                    }
                }
                if this_stmt > 0 {
                    groups.push((arm_id, arm_stmts, j));
                    arm_conflict += this_stmt;
                }
                prev_w = w;
                prev_b = bb;
            }
            // A use of `b` in the arm's tail runs after every
            // statement of the arm on the same path, so it is
            // reachable from any write in the arm; a conflicting
            // place in the tail itself sits in no statement list.
            // Either way the relaxation does not apply.
            if let Some(t) = tail {
                if expr_uses_name(t, &b.name) {
                    return false;
                }
                let mut tw: Vec<Place> = Vec::new();
                let mut tb: Vec<(Place, bool)> = Vec::new();
                if self
                    .collect_conflict_places_in_expr(t, live, &mut tw, &mut tb)
                    .is_err()
                {
                    return false;
                }
                for p in &tw {
                    if b.target.overlaps(p) {
                        tail_conflict += 1;
                    }
                }
                for (p, _) in &tb {
                    if b.target.overlaps(p) {
                        tail_conflict += 1;
                    }
                }
            }
        }
        if tail_conflict > 0 || arm_conflict != flat_conflict {
            return false;
        }
        // A use after the branch in this list is reachable from a
        // write in any arm (br_b): it conflicts regardless of arm.
        if matches!(self.last_use_of(stmts, b), Some(u) if u > i) {
            return false;
        }
        // Bypass path (D5 R2): a conflicting write / borrow after
        // the branch executes on paths that skip the arms — including
        // the fall-through of an `if` without `else` — where no arm
        // release runs. It is covered only when every path through
        // the branch releases `b`: no fall-through, and every arm
        // holds a use of `b` (released after it) or a conflicting
        // write (released at entry). Otherwise the post-join write
        // would meet a live borrow on the unreleased path.
        {
            let mut bw: Vec<Place> = Vec::new();
            let mut bb: Vec<(Place, bool)> = Vec::new();
            if self
                .collect_conflict_places_in_list(&stmts[i + 1..], live, &mut bw, &mut bb)
                .is_err()
            {
                return false;
            }
            let param_root = |p: &Place| self.param_borrows.contains_key(&p.root);
            let has_bypass = bw.iter().any(|w| b.target.overlaps(w) || param_root(w))
                || bb
                    .iter()
                    .any(|(p, _)| b.target.overlaps(p) || param_root(p));
            if has_bypass {
                if Self::branch_has_fallthrough(stmt) {
                    return false;
                }
                for (arm_stmts, _) in &arms {
                    let Some(arm_id) = dseg.list_id_of(arm_stmts.as_ptr()) else {
                        // An empty arm releases nothing; a post-join
                        // write would meet a live borrow on its path.
                        return false;
                    };
                    let to_a = rebind_indices(arm_stmts, &b.name)
                        .into_iter()
                        .next()
                        .unwrap_or(arm_stmts.len());
                    let has_use = dseg
                        .last_use_in_list(arm_id, &b.name, 0, to_a)
                        .is_some();
                    let has_write = groups.iter().any(|(id, _, _)| *id == arm_id);
                    if !has_use && !has_write {
                        return false;
                    }
                }
            }
        }
        // Per write: a use in the same arm at or after the write's
        // statement conflicts (same-statement use + write stays
        // loud, as in `check_assign`); anything earlier in the arm
        // is already dead at the write.
        for (arm_id, arm_stmts, j) in &groups {
            let to_a = rebind_indices(arm_stmts, &b.name)
                .into_iter()
                .next()
                .unwrap_or(arm_stmts.len());
            let use_after = dseg
                .last_use_in_list(*arm_id, &b.name, *j, to_a)
                .is_some();
            if use_after {
                return false;
            }
        }
        for arm_id in arm_ids {
            self.arm_approval
                .entry(arm_id)
                .or_default()
                .insert(b.name.clone());
        }
        true
    }

    fn check_nested(
        &mut self,
        stmt: &Stmt,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<()> {
        let mut writes: Vec<Place> = Vec::new();
        let mut borrows: Vec<(Place, bool)> = Vec::new();
        match stmt {
            Stmt::Let { init: Some(init), .. } => {
                self.collect_nested_lists_places_in_expr(init, live, &mut writes, &mut borrows)?;
            }
            Stmt::Assign { target, value } => {
                self.collect_nested_lists_places_in_expr(value, live, &mut writes, &mut borrows)?;
                // Nested lists inside the target (an index holding
                // an If, a deref of a Block, ...).
                let target_expr = match target {
                    AssignTarget::Path(_) => None,
                    AssignTarget::Field { recv, .. } => Some(recv.as_ref()),
                    AssignTarget::Index { recv, idx } => {
                        self.collect_nested_lists_places_in_expr(
                            idx, live, &mut writes, &mut borrows,
                        )?;
                        Some(recv.as_ref())
                    }
                    AssignTarget::Deref(inner) => Some(inner.as_ref()),
                };
                if let Some(e) = target_expr {
                    self.collect_nested_lists_places_in_expr(
                        e, live, &mut writes, &mut borrows,
                    )?;
                }
            }
            Stmt::Expr(e) => {
                self.collect_nested_lists_places_in_expr(e, live, &mut writes, &mut borrows)?;
            }
            Stmt::Return(Some(e)) => {
                self.collect_nested_lists_places_in_expr(e, live, &mut writes, &mut borrows)?;
            }
            Stmt::Let { init: None, .. }
            | Stmt::Return(None)
            | Stmt::Break
            | Stmt::Continue
            | Stmt::Release(_) => {}
        }
        if writes.is_empty() && borrows.is_empty() {
            return Ok(());
        }
        for b in live.values() {
            if !self.is_live_at(stmts, b, i) {
                continue;
            }
            let has_write = writes.iter().any(|w| b.target.overlaps(w));
            let has_borrow = borrows.iter().any(|(p, _)| b.target.overlaps(p));
            if !has_write && !has_borrow {
                continue;
            }
            // D5: an in-arm release may cover this conflict — the
            // inner per-statement checks validate the ordering
            // inside each arm. Otherwise reject exactly as before.
            if self.try_relax_nested(stmt, i, stmts, live, b, &writes, &borrows) {
                continue;
            }
            // D-IMPL (P1, muse 41201): branch-merge liveness — a
            // write / borrow inside an arm conflicts only when a use
            // of `b` is reachable from it (a use later in the same
            // arm, or a use after this statement). A use confined to
            // a mutually exclusive arm does not make the write live.
            if self.try_relax_branch_dead(stmt, i, stmts, live, b, &writes, &borrows) {
                continue;
            }
            if has_write {
                for w in &writes {
                    if b.target.overlaps(w) {
                        return Err(self.lower_err(format!(
                            "in fn '{}': cannot write `{}` inside a loop / branch while borrow `{}` is live across it (M4: the borrow is used inside or after this statement)",
                            self.fname,
                            w.display(),
                            b.name
                        )));
                    }
                }
            }
            for (p, _m) in &borrows {
                if b.target.overlaps(p) {
                    return Err(self.lower_err(format!(
                        "in fn '{}': cannot borrow `{}` inside a loop / branch while borrow `{}` is live across it (M4: the earlier borrow is used inside or after this statement)",
                        self.fname,
                        p.display(),
                        b.name
                    )));
                }
            }
        }
        Ok(())
    }

    /// D10 Step 3 (3a): the parameter a live borrow is rooted at, if
    /// any. Starts from the binding's target root and follows the
    /// reborrow_of chain (a reborrow's target may name the suspended
    /// borrow rather than the ultimate place). Returns the parameter
    /// name. A root that is neither a parameter nor a live reborrow
    /// source is not param-rooted.
    fn live_borrow_param_root(
        &self,
        name: &str,
        live: &HashMap<String, BorrowBind>,
    ) -> Option<String> {
        let mut cur = name.to_string();
        // Reborrow chains are short (one link per reborrow); bound the
        // walk so a corrupted chain cannot loop forever.
        for _ in 0..live.len().max(1) {
            let b = live.get(&cur)?;
            let root = b.target.root.clone();
            if self.param_borrows.contains_key(&root) {
                return Some(root);
            }
            match &b.reborrow_of {
                Some(src) => cur = src.clone(),
                None => return None,
            }
        }
        None
    }

    /// Escape check for a `return` expression.
    fn check_return(
        &self,
        e: &Expr,
        live: &HashMap<String, BorrowBind>,
        i: usize,
        stmts: &[Stmt],
    ) -> RsaResult<()> {
        // D10 Step 2 (2e): `return f(...)` where `f` returns a borrow
        // — the D8 precheck never judged return position, and the
        // value currently passes silently. Judge it here (see
        // `check_return_call`); anything else falls through to the
        // existing M4 checks below.
        if let Expr::Call { func, args, .. } = e {
            if let Expr::Path(name) = func.as_ref() {
                if !name.contains("::") {
                    if let Some((mangled, info)) =
                        resolve_borrow_callee(name, self.cur, self.cx)
                    {
                        if let Some(ret) = info.ret.as_deref() {
                            if norm_ty(ret).starts_with('&') {
                                return self.check_return_call(name, &mangled, args, live);
                            }
                        }
                    }
                }
            }
        }
        if let Expr::Path(name) = e {
            if live.contains_key(name) {
                // D10 Step 3 (3a): a live borrow rooted at a parameter
                // may be returned — accept iff the root traces to a
                // parameter (following reborrow_of) AND this
                // function's computed return_origin names the same
                // parameter (defensive cross-check against the
                // summary; a mismatch stays loud).
                if let Some(root) = self.live_borrow_param_root(name, live) {
                    let cross_ok = match self.cx.fn_summaries.get(self.fname) {
                        Some(s) => match s.param_names.iter().position(|p| p == &root) {
                            Some(j) => s.return_origin == Some(j),
                            None => false,
                        },
                        None => false,
                    };
                    if cross_ok {
                        // D10 Step 7 (L27, muse 40952): a call-result
                        // borrow is only returnable in the shape the
                        // emitter can inline at the return (a `let
                        // <name> = <call>` in this list, used nowhere
                        // before this return). Anything else would be
                        // emitted cell-backed and rejected by `sla
                        // check` (its borrow points at the dead
                        // cell), so reject it here, loudly, instead
                        // of passing it downstream.
                        if live.get(name).map(|b| b.from_call).unwrap_or(false) {
                            self.check_escaping_call_result_return(name, i, stmts, live)?;
                        }
                        return Ok(());
                    }
                    return Err(self.lower_err(format!(
                        "in fn '{}': cannot return borrow `{name}`: the return origin does not match this function's computed return origin (D10: defensive cross-check)",
                        self.fname
                    )));
                }
                return Err(self.lower_err(format!(
                    "in fn '{}': cannot return borrow `{name}`: borrows cannot escape the function in the M4 slice (M4)",
                    self.fname
                )));
            }
            // Returning a borrow *parameter* is a passthrough (the
            // caller owns the place); SLA decides.
            return Ok(());
        }
        if self.expr_contains_escaping_borrow(e, false) {
            return Err(self.lower_err(format!(
                "in fn '{}': cannot return a borrow: borrows cannot escape the function in the M4 slice (M4)",
                self.fname
            )));
        }
        Ok(())
    }

    /// D10 Step 7 (L27, muse 40952): the rewritability gate for a
    /// returned call-result borrow. Accepts only the shape the
    /// emitter inlines at the return (see
    /// `try_inline_escaping_call_result`): a `let <name> = <call>` in
    /// this list, used nowhere before this return. Every other shape
    /// rejects loudly here — emitting it cell-backed would only move
    /// the failure to `sla check` (BorrowConflict on the dead cell).
    fn check_escaping_call_result_return(
        &self,
        name: &str,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<()> {
        let Some(b) = live.get(name) else {
            return Ok(());
        };
        let reject = |why: &str| {
            self.lower_err(format!(
                "in fn '{}': cannot return call-result borrow `{name}`: {why} (D10-L27: the call cannot be inlined at the return, so the borrow would point at a dead cell; bind the borrow to a place first, or do not return it)",
                self.fname
            ))
        };
        if !b.created_here {
            return Err(reject(
                "the binding was created in an enclosing list, so its call cannot be inlined here",
            ));
        }
        let (func, args, j) = match stmts.get(b.created) {
            Some(Stmt::Let {
                name: n,
                init: Some(Expr::Call { func, args, .. }),
                ..
            }) if n == name => match call_result_flip(func, args, self.cur, self.cx) {
                Some((_, j, _)) => (func, args, j),
                None => {
                    return Err(reject(
                        "the binding was not created by a `let <name> = <call>` in this list",
                    ))
                }
            },
            _ => {
                return Err(reject(
                    "the binding was not created by a `let <name> = <call>` in this list",
                ))
            }
        };
        if let Some(why) = self.escaping_call_result_inlinable(b, func, args, j) {
            return Err(reject(why));
        }
        match self.first_use_at_or_after(stmts, b, b.created + 1) {
            Some(k) if k < i => Err(reject("the binding is used before the return")),
            _ => Ok(()),
        }
    }

    /// D10 Step 7 (L27): can this call-result borrow be inlined at
    /// its return? `func` / `args` are the PRE-rewrite call (from the
    /// defining `let`, so no cell names appear yet). Returns None when
    /// inlinable, else the reason it is not. Three soundness guards,
    /// all about what the inline would move past:
    /// (b) the origin must not be a reborrow of another borrow — its
    /// source binding is released after the call-let, so the inlined
    /// call would use it after release (and a cell-backed source
    /// would dangle);
    /// (c) no other borrow binding may be mentioned in the call — for
    /// the same release reason (params are never released, so they
    /// are exempt);
    /// (d) no other cell-backed argument may appear — a non-origin
    /// cell's copy-back is emitted after the call-let, i.e. before
    /// the inlined call, so the callee's write through it would be
    /// lost.
    fn escaping_call_result_inlinable(
        &self,
        b: &BorrowBind,
        func: &Expr,
        args: &[Expr],
        j: usize,
    ) -> Option<&'static str> {
        if b.reborrow_of.is_some() {
            return Some("the origin argument is a reborrow of another borrow");
        }
        for name in &self.borrow_names {
            if self.param_borrows.contains_key(name) {
                continue;
            }
            if expr_uses_name(func, name)
                || args.iter().any(|a| expr_uses_name(a, name))
            {
                return Some("the call mentions another borrow binding");
            }
        }
        for (k, a) in args.iter().enumerate() {
            let has_other_cell = if k == j {
                // Only the top-level Ref of the origin argument
                // itself may be a `&mut <field/index>` (that is the
                // origin cell the inline removes); anything nested
                // inside it is another cell.
                match a {
                    Expr::Ref { inner, .. } => {
                        Self::expr_has_field_mut(inner)
                            || Self::expr_has_index_borrow(inner, true)
                    }
                    _ => {
                        Self::expr_has_field_mut(a)
                            || Self::expr_has_index_borrow(a, true)
                    }
                }
            } else {
                Self::expr_has_field_mut(a) || Self::expr_has_index_borrow(a, true)
            };
            if has_other_cell {
                return Some("the call has another cell-backed argument");
            }
        }
        None
    }

    /// D10 Step 2 (2e): judge `return f(...)` where `f` returns a
    /// borrow. Accept only when the callee's origin is known, the
    /// origin argument resolves to a place rooted at a parameter of
    /// this function, and this function's own computed return origin
    /// names the same parameter (defensive cross-check against
    /// `return_origin_of`). Anything else rejects loudly.
    fn check_return_call(
        &self,
        name: &str,
        mangled: &str,
        args: &[Expr],
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<()> {
        let unknown = || {
            self.lower_err(format!(
                "in fn '{}': cannot return the result of `{name}(...)`: the call returns a borrow of unknown origin (D10: the origin argument must resolve to a place rooted at a parameter)",
                self.fname
            ))
        };
        let Some(summary) = self.cx.fn_summaries.get(mangled) else {
            return Err(self.lower_err(format!(
                "in fn '{}': cannot return the result of `{name}(...)`: no cross-function summary for this callee (D10)",
                self.fname
            )));
        };
        let Some(j) = summary.return_origin else {
            return Err(unknown());
        };
        let Some(arg) = args.get(j) else {
            return Err(unknown());
        };
        // Resolve the origin argument to a place: strip one outer
        // `&` / `&mut` if present (a bare borrow binding is also a
        // place here), then resolve through the borrows live at the
        // return. A double deref is not a place (classify_ref
        // discipline).
        let inner = match arg {
            Expr::Ref { inner, .. } => inner.as_ref(),
            _ => arg,
        };
        if let Expr::Deref(d) = inner {
            if matches!(d.as_ref(), Expr::Deref(_)) {
                return Err(unknown());
            }
        }
        let Some(place) = effective_place(inner, live) else {
            return Err(unknown());
        };
        if !self.param_borrows.contains_key(&place.root) {
            return Err(self.lower_err(format!(
                "in fn '{}': cannot return the result of `{name}(...)`: the origin argument is not rooted at a parameter of this function (D10)",
                self.fname
            )));
        }
        // Defensive cross-check: this function's own computed return
        // origin must name the same parameter.
        let cross_ok = match self.cx.fn_summaries.get(self.fname) {
            Some(s) => match s.return_origin {
                Some(k) => s
                    .param_names
                    .get(k)
                    .map(|p| p == &place.root)
                    .unwrap_or(false),
                None => false,
            },
            None => false,
        };
        if !cross_ok {
            return Err(self.lower_err(format!(
                "in fn '{}': cannot return the result of `{name}(...)`: the origin does not match this function's computed return origin (D10: defensive cross-check)",
                self.fname
            )));
        }
        Ok(())
    }

    /// All pre-statement validation + conflict checks for statement
    /// `i` of `stmts`, against the borrows live at entry to it.
    fn check_stmt(
        &mut self,
        stmt: &Stmt,
        i: usize,
        stmts: &[Stmt],
        live: &HashMap<String, BorrowBind>,
        loop_depth: usize,
    ) -> RsaResult<()> {
        if matches!(stmt, Stmt::Break | Stmt::Continue) && loop_depth == 0 {
            return Err(self.lower_err(format!(
                "in fn '{}': `break` / `continue` outside a loop in the M4 slice",
                self.fname
            )));
        }
        if let Stmt::Assign { target, .. } = stmt {
            self.check_assign(target, i, stmts, live)?;
        }
        // D5: loop-carried rebind — a rebind of a borrow binding
        // declared outside an enclosing loop, inside the loop body.
        // The old generation cannot be released soundly inside the
        // loop (D0 l_g stays rejected; see DESIGN.md §D5.6).
        // D10 Step 2: a call-result rebind (`m2 = f(...)`) is a
        // rebind too — same rejection when the call flips.
        let loop_rebind_target: Option<&String> = match stmt {
            Stmt::Assign {
                target: AssignTarget::Path(n),
                value: Expr::Ref { .. },
            } => Some(n),
            Stmt::Assign {
                target: AssignTarget::Path(n),
                value: Expr::Call { func, args, .. },
            } if call_result_flip(func, args, self.cur, self.cx).is_some() => Some(n),
            _ => None,
        };
        if let Some(n) = loop_rebind_target {
            if (live.contains_key(n) || self.borrow_names.contains(n)) && self.in_loop_entry(n) {
                return Err(self.lower_err(format!(
                    "in fn '{}': cannot rebind borrow `{}` inside a loop body: the binding is declared outside the loop (D5: loop-carried rebind of an outer borrow; the old generation cannot be released soundly inside the loop)",
                    self.fname, n
                )));
            }
        }
        if let Stmt::Let {
            name: _,
            init: Some(init),
            ..
        } = stmt
        {
            if let Expr::Ref { mutable, inner } = init {
                self.check_borrow_creation(*mutable, inner, i, stmts, live)?;
            }
        }
        self.check_temps(stmt, i, stmts, live)?;
        self.check_mutating_method(stmt, i, stmts, live)?;
        self.check_nested(stmt, i, stmts, live)?;
        if let Stmt::Return(Some(e)) = stmt {
            self.check_return(e, live, i, stmts)?;
        }
        Ok(())
    }
}

impl<'a> BorrowPass<'a> {
    /// Recurse into the nested statement lists inside an expression,
    /// processing each with `process_list` (which inserts releases /
    /// cells for borrows created inside that list). `live` is the
    /// borrow set at this expression's location.
    fn process_expr(
        &mut self,
        e: &mut Expr,
        live: &HashMap<String, BorrowBind>,
        loop_depth: usize,
    ) -> RsaResult<()> {
        match e {
            Expr::If { then, els, .. } => {
                self.process_list(then, live, loop_depth)?;
                if let Some(els) = els {
                    self.process_expr(els, live, loop_depth)?;
                }
            }
            Expr::Match { arms, .. } => {
                for arm in arms {
                    self.process_list(&mut arm.stmts, live, loop_depth)?;
                    if let Some(tail) = &mut arm.tail {
                        self.process_expr(tail, live, loop_depth)?;
                    }
                }
            }
            Expr::Block(stmts) => {
                self.process_list(stmts, live, loop_depth)?;
            }
            Expr::Loop(body) => {
                // D5: names live at entry are outer borrows for this
                // body — never released (or rebound) inside it.
                self.loop_entry.push(live.keys().cloned().collect());
                let r = self.process_list(body, live, loop_depth + 1);
                self.loop_entry.pop();
                r?;
            }
            Expr::While { body, .. } => {
                self.loop_entry.push(live.keys().cloned().collect());
                let r = self.process_list(body, live, loop_depth + 1);
                self.loop_entry.pop();
                r?;
            }
            Expr::For { body, .. } => {
                self.loop_entry.push(live.keys().cloned().collect());
                let r = self.process_list(body, live, loop_depth + 1);
                self.loop_entry.pop();
                r?;
            }
            Expr::Call { func, args, .. } => {
                self.process_expr(func, live, loop_depth)?;
                for a in args {
                    self.process_expr(a, live, loop_depth)?;
                }
            }
            Expr::MethodCall { recv, args, .. } => {
                self.process_expr(recv, live, loop_depth)?;
                for a in args {
                    self.process_expr(a, live, loop_depth)?;
                }
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => {
                self.process_expr(recv, live, loop_depth)?;
            }
            Expr::Index { recv, idx } => {
                self.process_expr(recv, live, loop_depth)?;
                self.process_expr(idx, live, loop_depth)?;
            }
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => {
                self.process_expr(x, live, loop_depth)?;
            }
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.process_expr(l, live, loop_depth)?;
                self.process_expr(r, live, loop_depth)?;
            }
            Expr::Tuple(xs) | Expr::Array(xs) => {
                for x in xs {
                    self.process_expr(x, live, loop_depth)?;
                }
            }
            Expr::StructLit { fields, .. } => {
                for (_, v) in fields {
                    self.process_expr(v, live, loop_depth)?;
                }
            }
            Expr::BuiltinPrint { args, .. } => {
                for a in args {
                    self.process_expr(a, live, loop_depth)?;
                }
            }
            Expr::Ref { inner, .. } => {
                self.process_expr(inner, live, loop_depth)?;
            }
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => {}
        }
        Ok(())
    }

    /// Transform one statement: recurse into its nested lists, apply
    /// the cell rewrite to `&mut <field>` in head positions, and
    /// register new borrow bindings (let creations / rebinds) in
    /// `live`. Cell `let`s go to `pre`, temp copy-backs to `post`;
    /// a creation / rebind cell's copy-back is stored in the binding
    /// and emitted after its last use, not here.
    #[allow(clippy::too_many_arguments)]
    /// D10 Step 2 (2b): resolve a `let` / assignment initializer
    /// that is a call to a borrow-returning callee with a known
    /// origin into the borrow binding to register. Returns the
    /// origin place (resolved against `live`, pre-rewrite), the
    /// reborrow source (if the origin argument is itself a
    /// reborrow), the callee's mutability, and the origin argument
    /// index — or None when the initializer is not a flipping
    /// call-result binding. Errors loudly when the precheck accepted
    /// a binding this pass cannot resolve (never silent: the
    /// precheck and this resolution must agree, and the only way
    /// they can disagree is a place the syntactic test accepts but
    /// `effective_place` cannot resolve).
    fn call_result_binding(
        &self,
        init: &Expr,
        live: &HashMap<String, BorrowBind>,
    ) -> RsaResult<Option<(Place, Option<String>, bool, usize)>> {
        let Expr::Call { func, args, .. } = init else {
            return Ok(None);
        };
        let Some((_, j, mutable)) = call_result_flip(func, args, self.cur, self.cx) else {
            return Ok(None);
        };
        let arg = &args[j];
        let inner = call_result_origin_arg_place(arg).ok_or_else(|| {
            self.lower_err(format!(
                "in fn '{}': call-result borrow: the origin argument does not resolve to a place (D10: internal inconsistency with the precheck)",
                self.fname
            ))
        })?;
        let place = effective_place(inner, live).ok_or_else(|| {
            self.lower_err(format!(
                "in fn '{}': call-result borrow: the origin argument does not resolve to a place the pass can track (D10: the argument names a borrow that is not live here)",
                self.fname
            ))
        })?;
        let reborrow_of = reborrow_source(inner, live);
        Ok(Some((place, reborrow_of, mutable, j)))
    }

    /// D10 Step 2 (2b): after the cell rewrite, find the cell the
    /// rewrite created for the call's j-th argument, if any. The
    /// rewritten argument is `&<cell>`; a plain `&x` / `&mut x`
    /// argument is unchanged by the rewrite and matches no cell
    /// (cell names are fresh `__m4_cell_N`, never a user local).
    fn rewritten_call_arg_cell(init: &Expr, j: usize, cells: &[CellInfo]) -> Option<CellInfo> {
        let Expr::Call { args, .. } = init else {
            return None;
        };
        let arg = args.get(j)?;
        let Expr::Ref { inner, .. } = arg else {
            return None;
        };
        let Expr::Path(cell_name) = inner.as_ref() else {
            return None;
        };
        cells.iter().find(|c| &c.name == cell_name).cloned()
    }

    fn transform_stmt(
        &mut self,
        stmt: &mut Stmt,
        i: usize,
        live: &mut HashMap<String, BorrowBind>,
        loop_depth: usize,
        pre: &mut Vec<Stmt>,
        post: &mut Vec<Stmt>,
    ) -> RsaResult<()> {
        match stmt {
            Stmt::Let { name, init, .. } => {
                if let Some(mut init_e) = init.take() {
                    self.process_expr(&mut init_e, live, loop_depth)?;
                    if matches!(init_e, Expr::Ref { .. }) {
                        // A borrow creation (`let r = &...;`).
                        let (place_opt, cell_opt, inner_cells, inner_guards, guard_opt) = {
                            let Expr::Ref { mutable, inner } = &mut init_e else {
                                unreachable!()
                            };
                            let mutable = *mutable;
                            let (inner_cells, inner_guards) =
                                self.rewrite_field_mut_cells(&mut **inner, live)?;
                            let mut cell_opt = None;
                            if mutable
                                && matches!(**inner, Expr::Field { .. } | Expr::Index { .. })
                            {
                                let c = self.cell_for_place_mut(&**inner, live)?;
                                cell_opt = Some(c);
                            }
                            let place_opt =
                                self.classify_ref(mutable, &**inner, live)?;
                            // A shared index borrow needs a bounds
                            // guard (SLA `&v[i]` reads 0 on OOB);
                            // the `&mut` cell read already traps.
                            let mut guard_opt = None;
                            if !mutable && matches!(**inner, Expr::Index { .. }) {
                                guard_opt = Some(self.fresh_guard(&**inner));
                            }
                            (place_opt, cell_opt, inner_cells, inner_guards, guard_opt)
                        };
                        for c in &inner_cells {
                            pre.push(Self::cell_let_stmt(c));
                            post.push(Self::cell_copyback_stmt(c));
                        }
                        for g in &inner_guards {
                            pre.push(Self::guard_let_stmt(g));
                        }
                        if let Some(g) = &guard_opt {
                            pre.push(Self::guard_let_stmt(g));
                        }
                        if let Some(c) = &cell_opt {
                            pre.push(Self::cell_let_stmt(c));
                            init_e = Expr::Ref {
                                mutable: false,
                                inner: Box::new(Expr::Path(c.name.clone())),
                            };
                        }
                        if let Some((place, m)) = place_opt {
                            // DEF-RSA-PUSH-WHILE-SHARED-LIVE (muse
                            // 36344): remember the shared borrow
                            // for the conservative mutating-method
                            // check (scope, not last use).
                            if !m {
                                self.seen_shared.push((name.clone(), place.clone()));
                            } else {
                                self.seen_mut.push((name.clone(), place.clone()));
                            }
                            // D-core (r_a2): record the reborrow
                            // source (if any) from the final init
                            // (after the cell rewrite: a cell-backed
                            // borrow has no reborrow source).
                            let reborrow_of = match &init_e {
                                Expr::Ref { inner, .. } => reborrow_source(inner, live),
                                _ => None,
                            };
                            let bind = BorrowBind {
                                name: name.clone(),
                                mutable: m,
                                target: place,
                                cell: cell_opt,
                                created: i,
                                created_here: true,
                                reborrow_of,
                                from_call: false,
                            };
                            self.borrow_names.insert(name.clone());
                            live.insert(name.clone(), bind);
                        }
                    } else {
                        // Not a creation: rewrite `&mut <field>` /
                        // `&mut <index>` temps in the init (call
                        // args, ...), and guard shared `&v[i]` temps.
                        // D10 Step 2 (2b): a call-result binding is
                        // resolved here, before the rewrite (the
                        // origin argument is pre-rewrite); its origin
                        // argument's cell, if the rewrite created
                        // one, is attached to the new borrow binding
                        // and its copy-back is withheld from `post`
                        // (Q7: it runs at the binding's release).
                        let call_bind = self.call_result_binding(&init_e, live)?;
                        let (cells, guards) =
                            self.rewrite_field_mut_cells(&mut init_e, live)?;
                        let origin_cell = match &call_bind {
                            Some((_, _, _, j)) => {
                                Self::rewritten_call_arg_cell(&init_e, *j, &cells)
                            }
                            None => None,
                        };
                        for c in &cells {
                            pre.push(Self::cell_let_stmt(c));
                            if origin_cell.as_ref().map_or(true, |o| o.name != c.name) {
                                post.push(Self::cell_copyback_stmt(c));
                            }
                        }
                        for g in &guards {
                            pre.push(Self::guard_let_stmt(g));
                        }
                        if let Some((place, reborrow_of, mutable, _)) = call_bind {
                            if mutable {
                                self.seen_mut.push((name.clone(), place.clone()));
                            } else {
                                self.seen_shared.push((name.clone(), place.clone()));
                            }
                            let bind = BorrowBind {
                                name: name.clone(),
                                mutable,
                                target: place,
                                cell: origin_cell,
                                created: i,
                                created_here: true,
                                reborrow_of,
                                from_call: true,
                            };
                            self.borrow_names.insert(name.clone());
                            live.insert(name.clone(), bind);
                        }
                        // D-IMPL-4-G3 (muse 43317): `let it =
                        // <recv>.split(<sep>);` registers `it` as a
                        // shared borrow of the receiver place (hard
                        // condition, muse 43115 + 43317). While `it`
                        // is live, `check_assign` rejects a rebind of
                        // the receiver and `check_mutating_method`
                        // rejects `push_str` on it (see
                        // MUTATING_METHODS); the pass releases `it`
                        // after its last use (`!it;`, swallowed by the
                        // lowering — there is no SLA binding `it`).
                        // A computed receiver (no place) registers
                        // nothing: there is no local to protect. A
                        // `&`-receiver borrows its inner place.
                        if let Expr::MethodCall {
                            recv,
                            name: mname,
                            args: margs,
                        } = &init_e
                        {
                            if mname == "split" && margs.len() == 1 {
                                let place = match recv.as_ref() {
                                    Expr::Ref { inner, .. } => effective_place(inner, live),
                                    _ => effective_place(recv, live),
                                };
                                if let Some(place) = place {
                                    self.seen_shared.push((name.clone(), place.clone()));
                                    let bind = BorrowBind {
                                        name: name.clone(),
                                        mutable: false,
                                        target: place,
                                        cell: None,
                                        created: i,
                                        created_here: true,
                                        reborrow_of: None,
                                        from_call: false,
                                    };
                                    self.borrow_names.insert(name.clone());
                                    self.iter_borrows.insert(name.clone());
                                    live.insert(name.clone(), bind);
                                }
                            }
                        }
                    }
                    *init = Some(init_e);
                }
            }
            Stmt::Assign { target, value } => {
                self.process_expr(value, live, loop_depth)?;
                match target {
                    AssignTarget::Field { recv, .. } => {
                        self.process_expr(recv, live, loop_depth)?;
                    }
                    AssignTarget::Index { recv, idx } => {
                        self.process_expr(recv, live, loop_depth)?;
                        self.process_expr(idx, live, loop_depth)?;
                    }
                    AssignTarget::Deref(inner) => {
                        self.process_expr(inner, live, loop_depth)?;
                    }
                    AssignTarget::Path(_) => {}
                }
                // A rebind of a borrow binding (`r = &...;`)? The
                // old generation was already released after its last
                // use; register the new generation here.
                let is_rebind = matches!(target, AssignTarget::Path(n) if live.contains_key(n) || self.borrow_names.contains(n))
                    && matches!(value, Expr::Ref { .. });
                if is_rebind {
                    let tname = match target {
                        AssignTarget::Path(n) => n.clone(),
                        _ => unreachable!(),
                    };
                    let (place_opt, cell_opt, inner_cells, inner_guards, guard_opt) = {
                        let Expr::Ref { mutable, inner } = &mut *value else {
                            unreachable!()
                        };
                        let mutable = *mutable;
                        let (inner_cells, inner_guards) =
                            self.rewrite_field_mut_cells(&mut **inner, live)?;
                        let mut cell_opt = None;
                        if mutable
                            && matches!(**inner, Expr::Field { .. } | Expr::Index { .. })
                        {
                            let c = self.cell_for_place_mut(&**inner, live)?;
                            cell_opt = Some(c);
                        }
                        let place_opt = self.classify_ref(mutable, &**inner, live)?;
                        // Shared index rebind: same bounds guard
                        // as a creation (the `&mut` cell read
                        // already traps, so it needs none).
                        let mut guard_opt = None;
                        if !mutable && matches!(**inner, Expr::Index { .. }) {
                            guard_opt = Some(self.fresh_guard(&**inner));
                        }
                        (place_opt, cell_opt, inner_cells, inner_guards, guard_opt)
                    };
                    for c in &inner_cells {
                        pre.push(Self::cell_let_stmt(c));
                        post.push(Self::cell_copyback_stmt(c));
                    }
                    for g in &inner_guards {
                        pre.push(Self::guard_let_stmt(g));
                    }
                    if let Some(g) = &guard_opt {
                        pre.push(Self::guard_let_stmt(g));
                    }
                    if let Some(c) = &cell_opt {
                        pre.push(Self::cell_let_stmt(c));
                        *value = Expr::Ref {
                            mutable: false,
                            inner: Box::new(Expr::Path(c.name.clone())),
                        };
                    }
                    if let Some((place, m)) = place_opt {
                        // DEF-RSA-PUSH-WHILE-SHARED-LIVE (muse
                        // 36344): as for a creation (see above).
                        if !m {
                            self.seen_shared.push((tname.clone(), place.clone()));
                        } else {
                            self.seen_mut.push((tname.clone(), place.clone()));
                        }
                        // D-core (r_a2): as for a creation (see
                        // above); the final value (after the cell
                        // rewrite) carries the Ref, if any.
                        let reborrow_of = match &*value {
                            Expr::Ref { inner, .. } => reborrow_source(inner, live),
                            _ => None,
                        };
                        let bind = BorrowBind {
                            name: tname.clone(),
                            mutable: m,
                            target: place,
                            cell: cell_opt,
                            created: i,
                            created_here: true,
                            reborrow_of,
                            from_call: false,
                        };
                        self.borrow_names.insert(tname.clone());
                        live.insert(tname, bind);
                    }
                    return Ok(());
                }
                // D10 Step 2 (2b): a call-result rebind (`m2 =
                // f(...)` where `m2` is a borrow binding): same
                // registration as the `let` form, with the origin
                // argument's cell attached to the new generation.
                // (The Ref rebind above already returned; a
                // non-flipping call falls through to the generic
                // path below, which drops the old binding.)
                let is_call_rebind = matches!(target, AssignTarget::Path(n) if live.contains_key(n) || self.borrow_names.contains(n))
                    && matches!(value, Expr::Call { .. });
                if is_call_rebind {
                    if let Some((place, reborrow_of, mutable, j)) =
                        self.call_result_binding(value, live)?
                    {
                        let tname = match target {
                            AssignTarget::Path(n) => n.clone(),
                            _ => unreachable!(),
                        };
                        let (all_cells, all_guards) =
                            self.rewrite_field_mut_cells(value, live)?;
                        let origin_cell =
                            Self::rewritten_call_arg_cell(value, j, &all_cells);
                        for c in &all_cells {
                            pre.push(Self::cell_let_stmt(c));
                            if origin_cell.as_ref().map_or(true, |o| o.name != c.name) {
                                post.push(Self::cell_copyback_stmt(c));
                            }
                        }
                        for g in &all_guards {
                            pre.push(Self::guard_let_stmt(g));
                        }
                        if mutable {
                            self.seen_mut.push((tname.clone(), place.clone()));
                        } else {
                            self.seen_shared.push((tname.clone(), place.clone()));
                        }
                        let bind = BorrowBind {
                            name: tname.clone(),
                            mutable,
                            target: place,
                            cell: origin_cell,
                            created: i,
                            created_here: true,
                            reborrow_of,
                            from_call: true,
                        };
                        self.borrow_names.insert(tname.clone());
                        live.insert(tname, bind);
                        return Ok(());
                    }
                    // Not a flipping call: fall through to the generic
                    // path below (rewrite + drop the old binding).
                }
                // Not a rebind: rewrite `&mut <field>` / `&mut <index>`
                // temps in the value and in the target's
                // sub-expressions, and guard shared `&v[i]` temps.
                let (mut all_cells, mut all_guards) =
                    self.rewrite_field_mut_cells(value, live)?;
                match target {
                    AssignTarget::Field { recv, .. } => {
                        let (c, g) = self.rewrite_field_mut_cells(recv, live)?;
                        all_cells.extend(c);
                        all_guards.extend(g);
                    }
                    AssignTarget::Index { recv, idx } => {
                        let (c, g) = self.rewrite_field_mut_cells(recv, live)?;
                        all_cells.extend(c);
                        all_guards.extend(g);
                        let (c, g) = self.rewrite_field_mut_cells(idx, live)?;
                        all_cells.extend(c);
                        all_guards.extend(g);
                    }
                    AssignTarget::Deref(inner) => {
                        let (c, g) = self.rewrite_field_mut_cells(inner, live)?;
                        all_cells.extend(c);
                        all_guards.extend(g);
                    }
                    AssignTarget::Path(_) => {}
                }
                for c in &all_cells {
                    pre.push(Self::cell_let_stmt(c));
                    post.push(Self::cell_copyback_stmt(c));
                }
                for g in &all_guards {
                    pre.push(Self::guard_let_stmt(g));
                }
                // A borrow binding assigned a non-Ref value ends (a
                // type error the lowering rejects; drop the stale
                // binding so later uses do not see it).
                if let AssignTarget::Path(tname) = target {
                    if !matches!(value, Expr::Ref { .. }) {
                        live.remove(tname);
                    }
                }
            }
            Stmt::Expr(e) => {
                self.process_expr(e, live, loop_depth)?;
                let (cells, guards) = self.rewrite_field_mut_cells(e, live)?;
                for c in &cells {
                    pre.push(Self::cell_let_stmt(c));
                    post.push(Self::cell_copyback_stmt(c));
                }
                for g in &guards {
                    pre.push(Self::guard_let_stmt(g));
                }
            }
            Stmt::Return(e) => {
                if let Some(e) = e {
                    self.process_expr(e, live, loop_depth)?;
                    // A `&mut <field>` / `&mut <index>` in a return
                    // value cannot copy back (the function
                    // returns); reject it.
                    if Self::expr_has_field_mut(e)
                        || Self::expr_has_index_borrow(e, true)
                    {
                        return Err(self.lower_err(format!(
                            "in fn '{}': `&mut <field>` / `&mut <index>` in a return value lands after M4 in rust2asm v1: bind it to a `let` before returning",
                            self.fname
                        )));
                    }
                    // Shared `&v[i]` temps in a return value still
                    // need their bounds guard (hoisted to `pre`,
                    // which runs before the return). No cells can
                    // remain here: `&mut` places were rejected above.
                    let (cells, guards) = self.rewrite_field_mut_cells(e, live)?;
                    if !cells.is_empty() {
                        return Err(self.lower_err(format!(
                            "in fn '{}': `&mut <field>` / `&mut <index>` in a return value lands after M4 in rust2asm v1: bind it to a `let` before returning",
                            self.fname
                        )));
                    }
                    for g in &guards {
                        pre.push(Self::guard_let_stmt(g));
                    }
                }
            }
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
        Ok(())
    }

    /// Emit the release (`!r;`, preceded by the cell copy-back if
    /// any) for every borrow created in this list whose last use is
    /// statement `i` (or that was never used and was created by
    /// statement `i`). No release is emitted after the last
    /// statement of the list or after a `return`: the borrow dies
    /// there anyway — except for an entry borrow approved for
    /// release in this list (D-IMPL P1, see below): it continues
    /// past the list end, so its release point may be the last
    /// statement.
    /// D5: emit `!r;` (and `&mut`-cell copy-backs) after statement
    /// `i` for borrows whose release point is here. The DECISION is
    /// dseg-driven when the table is present (see
    /// `is_release_point_for`); the emission is unchanged (rebind
    /// skip, copy-back before `!r;`, `(created, name)` order — the
    /// same sort on every path, so join release order is
    /// consistent). Names already released inside this statement's
    /// subtree (`released_below`) and loop-entry names are never
    /// released here. `&mut self`: emitted releases are recorded
    /// into `released_below` for the enclosing list.
    fn emit_releases(
        &mut self,
        i: usize,
        stmts: &[Stmt],
        live: &mut HashMap<String, BorrowBind>,
        out: &mut Vec<Stmt>,
    ) -> RsaResult<()> {
        // D-IMPL (P1): after the last statement only an entry
        // borrow approved for release in this list may release (its
        // release point is here and it continues past the list end);
        // created-here borrows die with the list and keep the old
        // rule (no release after the last statement).
        let at_last = i + 1 >= stmts.len();
        if at_last
            && !live.values().any(|b| {
                !b.created_here
                    && self.in_cur_approval(&b.name)
                    && self.is_release_point_for(stmts, b, i)
            })
        {
            return Ok(());
        }
        if matches!(stmts[i], Stmt::Return(_)) {
            return Ok(());
        }
        let mut to_release: Vec<BorrowBind> = live
            .values()
            .filter(|b| {
                if self.released_below.contains(&b.name) {
                    return false;
                }
                if self.in_loop_entry(&b.name) {
                    return false;
                }
                // D-IMPL (P1): after the last statement only entry
                // borrows release (see above).
                if at_last && b.created_here {
                    return false;
                }
                if let (Some(dseg), Some(list)) = (self.dseg.as_ref(), self.cur_list) {
                    // D10 Step 2 (2c): a call-result borrow has no
                    // generation in the dseg table — the D2 walker
                    // (`walk_stmt_full`) only creates generations
                    // for Ref inits, so the table cannot place its
                    // release (its `last_use_in_list` is None even
                    // when the borrow IS used, and the "unused"
                    // branch below would release it right after its
                    // creation, before its uses). Fall back to the
                    // per-list scan (the pre-D4 rule) for such names.
                    // The scan is flat, so a call-result borrow used
                    // only inside a branch / loop arm may release
                    // early — D11 (D10-L*).
                    if dseg.uk.gens_of(&b.name).is_empty() {
                        return b.created_here
                            && match self.last_use_of_scan(stmts, b) {
                                Some(j) => j == i,
                                None => b.created == i,
                            };
                    }
                    if self.is_release_point_for(stmts, b, i) {
                        return true;
                    }
                    // Unused borrow: no use of this generation in
                    // the list — released right after its creation,
                    // as before (an entry borrow never releases
                    // here: its release belongs to an enclosing
                    // list).
                    if b.created_here {
                        let (from, to) = Self::release_window(stmts, b);
                        if dseg.last_use_in_list(list, &b.name, from, to).is_none()
                            && b.created == i
                        {
                            return true;
                        }
                    }
                    return false;
                }
                // Fallback (no table / unmapped list): the old rule.
                b.created_here
                    && match self.last_use_of_scan(stmts, b) {
                        Some(j) => j == i,
                        None => b.created == i,
                    }
            })
            .cloned()
            .collect();
        to_release.sort_by(|a, b| a.created.cmp(&b.created).then(a.name.cmp(&b.name)));
        for b in to_release {
            // A rebind of this binding is the next statement: the
            // rebind itself ends the old generation (v40b: SLA
            // accepts a direct rebind after use). Do NOT emit `!r;`
            // here -- it consumes the binding and the rebind becomes
            // a UseAfterMove. A pending cell copy-back still runs
            // before the rebind so the field is updated first.
            if i + 1 < stmts.len() && stmt_rebinds_name(&stmts[i + 1], &b.name) {
                if let Some(cell) = &b.cell {
                    out.push(Self::cell_copyback_stmt(cell));
                }
                live.remove(&b.name);
                continue;
            }
            if let Some(cell) = &b.cell {
                out.push(Self::cell_copyback_stmt(cell));
            }
            out.push(Stmt::Release(b.name.clone()));
            live.remove(&b.name);
            // D5: the enclosing list must not release this name
            // again after the statement that owns this list.
            self.released_below.insert(b.name.clone());
        }
        Ok(())
    }

    /// D10 Step 7 (L27, muse 40952): inline an escaping call-result
    /// borrow at its return, so the emitted `.sla` carries the call
    /// (whose origin argument names the true root place) instead of a
    /// cell-backed local `m2` that `sla check` rejects (BorrowConflict
    /// on the dead cell). Returns the rewritten `return <call>;` when
    /// the shape applies, else None (the original return is kept).
    /// The caller already ran `check_return` (3a), so the borrow is
    /// param-rooted and the cross-check passed; this only fires for
    /// the rewritable shape (same conditions as
    /// `check_escaping_call_result_return`): created by a `let <name>
    /// = <call>` in this list, used nowhere before this return. The
    /// cell-let (if any) is removed from `out` and the origin argument
    /// is re-pointed at the place the cell was copied from; a
    /// cell-less call (`let m2 = id(&p)`) just drops the let. Other
    /// guard-lets in `out` are left untouched.
    fn try_inline_escaping_call_result(
        &self,
        out: &mut Vec<Stmt>,
        lookup: &[Stmt],
        i: usize,
        live: &HashMap<String, BorrowBind>,
        stmt: &Stmt,
    ) -> Option<Stmt> {
        let Stmt::Return(Some(Expr::Path(name))) = stmt else {
            return None;
        };
        let b = live.get(name)?;
        if !b.from_call || !b.created_here {
            return None;
        }
        // Pure return: no use of the binding before this return.
        match self.first_use_at_or_after(lookup, b, b.created + 1) {
            Some(k) if k < i => return None,
            _ => {}
        }
        // The pre-rewrite call (from the defining `let`) decides the
        // soundness guards; the post-rewrite call in `out` below is
        // only used for the emission.
        let (func, args, j) = match lookup.get(b.created) {
            Some(Stmt::Let {
                name: n,
                init: Some(Expr::Call { func, args, .. }),
                ..
            }) if n == name => match call_result_flip(func, args, self.cur, self.cx) {
                Some((_, j, _)) => (func, args, j),
                None => return None,
            },
            _ => return None,
        };
        if self
            .escaping_call_result_inlinable(b, func, args, j)
            .is_some()
        {
            return None;
        }
        // The defining `let <name> = <call>` must already be in this
        // list's output (an earlier iteration emitted it).
        let call_pos = out
            .iter()
            .position(|s| matches!(s, Stmt::Let { name: n, .. } if n == name))?;
        let (func, args) = match &out[call_pos] {
            Stmt::Let {
                init: Some(Expr::Call { func, args, .. }),
                ..
            } => (func.clone(), args.clone()),
            _ => return None,
        };
        let mut call_args = args;
        if let Some(cell) = &b.cell {
            // The cell must not be mentioned anywhere else in this
            // list's output (only the call reads it); otherwise the
            // rewrite would strand a use.
            let cell_used_elsewhere = out.iter().enumerate().any(|(k, s)| {
                k != call_pos && stmt_uses_name(s, &cell.name)
            });
            if cell_used_elsewhere {
                return None;
            }
            let cell_pos = out
                .iter()
                .position(|s| matches!(s, Stmt::Let { name: n, .. } if n == &cell.name))?;
            let place = match &out[cell_pos] {
                Stmt::Let {
                    init: Some(place), ..
                } => place.clone(),
                _ => return None,
            };
            let arg = call_args.get_mut(j)?;
            let Expr::Ref { inner, .. } = arg else {
                return None;
            };
            let Expr::Path(cell_name) = inner.as_mut() else {
                return None;
            };
            if cell_name != &cell.name {
                return None;
            }
            *inner = Box::new(place);
            out.remove(cell_pos);
            let call_pos = if cell_pos < call_pos {
                call_pos - 1
            } else {
                call_pos
            };
            out.remove(call_pos);
        } else {
            out.remove(call_pos);
        }
        Some(Stmt::Return(Some(Expr::Call {
            func,
            ty_args: Vec::new(),
            args: call_args,
        })))
    }

    /// Process one statement list: check each statement, transform
    /// it (releases / cells / registrations), and emit releases
    /// after each statement's last uses. `live_entry` is the borrow
    /// set at entry (from enclosing lists); borrows created here are
    /// scoped to this list and never leak to the caller.
    fn process_list(
        &mut self,
        stmts: &mut Vec<Stmt>,
        live_entry: &HashMap<String, BorrowBind>,
        loop_depth: usize,
    ) -> RsaResult<()> {
        let orig = std::mem::take(stmts);
        // D4: identify this list in the per-function table. The
        // buffer address is stable across the `take` (the buffer is
        // not reallocated); an empty list holds no statements, so it
        // is never queried and keeps `cur_list` unset. Nested calls
        // (via `process_expr`) save and restore the enclosing id.
        // On error the pass is discarded, so the stale value below
        // the early return is harmless.
        let saved_list = self.cur_list;
        if !orig.is_empty() {
            self.cur_list = self
                .dseg
                .as_ref()
                .and_then(|d| d.list_id_of(orig.as_ptr()));
        } else {
            self.cur_list = None;
        }
        // The checks and the release placement read the ORIGINAL
        // statements (indices are stable there); the transform
        // consumes `orig` statement by statement.
        let lookup = orig.clone();
        let mut out: Vec<Stmt> = Vec::with_capacity(orig.len() + 4);
        let mut live_here: HashMap<String, BorrowBind> = live_entry.clone();
        // D5: entry borrows were not created in THIS list — clear
        // the flag on the clones (the D4 quirk: clones kept
        // `created_here = true`, so a nested list could release an
        // outer borrow at a coincidental index). `created_here` now
        // means "created in the list currently being processed".
        // `last_use_of` (checks) still reads `created` as before,
        // so check semantics are unchanged (D4).
        for b in live_here.values_mut() {
            b.created_here = false;
        }
        // D5: approval set for this list: the enclosing branch's
        // recorded approval for this list id, if any. A list with no
        // entry gets an empty set (approval never inherits across a
        // branch boundary); the top list (no owner in the table)
        // keeps `None` (unrestricted); unmapped lists get an empty
        // set (D5-L3). Restored on exit.
        let saved_approval = self.cur_approval.take();
        self.cur_approval = match self.cur_list {
            Some(id) => {
                let is_top = self
                    .dseg
                    .as_ref()
                    .map(|d| !d.cfg.list_owner.contains_key(&id))
                    .unwrap_or(false);
                if is_top {
                    None
                } else {
                    Some(self.arm_approval.get(&id).cloned().unwrap_or_default())
                }
            }
            None => Some(HashSet::new()),
        };
        // DEF-RSA-PUSH-WHILE-SHARED-LIVE (muse 36344) and
        // DEF-RSA-PUSH-WHILE-MUT-LIVE (muse 36408): borrows
        // created inside this list must not leak past it.
        let seen_mark = self.seen_shared.len();
        let seen_mut_mark = self.seen_mut.len();
        // D-IMPL (P1): arm-entry releases. An entry borrow approved
        // for this list, with no use anywhere in it and dead at
        // entry, is released before the first statement when the
        // list holds a conflicting write / borrow for it: the P1
        // branch-dead relaxation proved the borrow dead on every
        // path through this arm, so a write inside the arm needs it
        // released here (the join release is then suppressed via
        // `released_below`, as for `emit_releases`). Only nested
        // lists (`cur_approval` is `Some`); the top list has no
        // approval set. Loop-entry names never release here.
        if let (Some(dseg), Some(list)) = (self.dseg.as_ref(), self.cur_list) {
            if self.cur_approval.is_some() && !lookup.is_empty() {
                let mut hw: Vec<Place> = Vec::new();
                let mut hb: Vec<(Place, bool)> = Vec::new();
                self.collect_conflict_places_in_list(&lookup, &live_here, &mut hw, &mut hb)?;
                let mut head: Vec<BorrowBind> = live_here
                    .values()
                    .filter(|b| {
                        !b.created_here
                            && self.in_cur_approval(&b.name)
                            && !self.in_loop_entry(&b.name)
                            && !stmt_rebinds_name(&lookup[0], &b.name)
                            && (hw.iter().any(|w| b.target.overlaps(w))
                                || hb.iter().any(|(p, _)| b.target.overlaps(p)))
                            && {
                                let (from, to) = Self::release_window(&lookup, b);
                                dseg.last_use_in_list(list, &b.name, from, to).is_none()
                            }
                            && !dseg.is_live_at_point(list, 0, &b.name)
                    })
                    .cloned()
                    .collect();
                head.sort_by(|a, b| a.created.cmp(&b.created).then(a.name.cmp(&b.name)));
                for b in head {
                    if let Some(cell) = &b.cell {
                        out.push(Self::cell_copyback_stmt(cell));
                    }
                    out.push(Stmt::Release(b.name.clone()));
                    live_here.remove(&b.name);
                    self.released_below.insert(b.name.clone());
                }
            }
        }
        for (i, mut stmt) in orig.into_iter().enumerate() {
            self.check_stmt(&stmt, i, &lookup, &live_here, loop_depth)?;
            // D5: releases inside this statement's subtree are
            // recorded separately; `emit_releases` consults them
            // (no double release) and they merge upward after.
            let saved_released = std::mem::take(&mut self.released_below);
            let mut pre: Vec<Stmt> = Vec::new();
            let mut post: Vec<Stmt> = Vec::new();
            self.transform_stmt(&mut stmt, i, &mut live_here, loop_depth, &mut pre, &mut post)?;
            out.append(&mut pre);
            // D10 Step 7 (L27, muse 40952): an escaping call-result
            // borrow leaves through the call itself (the origin place
            // as its argument), not through the cell-backed local.
            match self.try_inline_escaping_call_result(
                &mut out, &lookup, i, &live_here, &stmt,
            ) {
                Some(new_ret) => out.push(new_ret),
                None => out.push(stmt),
            }
            out.append(&mut post);
            self.emit_releases(i, &lookup, &mut live_here, &mut out)?;
            let cur_released = std::mem::take(&mut self.released_below);
            self.released_below = saved_released;
            self.released_below.extend(cur_released);
        }
        self.seen_shared.truncate(seen_mark);
        self.seen_mut.truncate(seen_mut_mark);
        self.cur_list = saved_list;
        self.cur_approval = saved_approval;
        *stmts = out;
        Ok(())
    }
}

/// Collect `let` mutability flags from a statement list (flat; SLA
/// rejects shadowing, so a name has one declaration).
fn collect_muts_stmts(stmts: &[Stmt], out: &mut HashMap<String, bool>) {
    for s in stmts {
        match s {
            Stmt::Let { name, mutable, .. } => {
                out.entry(name.clone()).or_insert(*mutable);
            }
            Stmt::Expr(e) => collect_muts_expr(e, out),
            Stmt::Assign { value, .. } => collect_muts_expr(value, out),
            Stmt::Return(Some(e)) => collect_muts_expr(e, out),
            Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
    }
}

fn collect_muts_expr(e: &Expr, out: &mut HashMap<String, bool>) {
    match e {
        Expr::Block(stmts) => collect_muts_stmts(stmts, out),
        Expr::If { then, els, .. } => {
            collect_muts_stmts(then, out);
            if let Some(els) = els {
                collect_muts_expr(els, out);
            }
        }
        Expr::Loop(body) => collect_muts_stmts(body, out),
        Expr::While { body, .. } => collect_muts_stmts(body, out),
        Expr::For { body, .. } => collect_muts_stmts(body, out),
        Expr::Match { arms, .. } => {
            for arm in arms {
                collect_muts_stmts(&arm.stmts, out);
                if let Some(t) = &arm.tail {
                    collect_muts_expr(t, out);
                }
            }
        }
        Expr::Call { func, args, .. } => {
            collect_muts_expr(func, out);
            for a in args {
                collect_muts_expr(a, out);
            }
        }
        Expr::MethodCall { recv, args, .. } => {
            collect_muts_expr(recv, out);
            for a in args {
                collect_muts_expr(a, out);
            }
        }
        Expr::Field { recv, .. } | Expr::Deref(recv) => collect_muts_expr(recv, out),
        Expr::Index { recv, idx } => {
            collect_muts_expr(recv, out);
            collect_muts_expr(idx, out);
        }
        Expr::Ref { inner, .. } => collect_muts_expr(inner, out),
        Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => collect_muts_expr(x, out),
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            collect_muts_expr(l, out);
            collect_muts_expr(r, out);
        }
        Expr::Tuple(xs) | Expr::Array(xs) => {
            for x in xs {
                collect_muts_expr(x, out);
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_muts_expr(v, out);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                collect_muts_expr(a, out);
            }
        }
        Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => {}
    }
}

/// M4 borrow pass (muse 34590, 34632). Runs on the hoisted body, so
/// S05 temps are ordinary locals downstream. See the module comment
/// at the top of this block for the shape of the pass.
// =====================================================================
// D8 (muse 37928): cross-function parameterized per-function summaries
// (ANALYSIS-D §5.2). One record per FnItem, computed once to a
// fixpoint over the call graph in `emit_sla_crate` and cached in
// `Cx::fn_summaries` (keyed by mangled flat name). Only the
// call-result-borrow precheck consumes a summary in D8
// (`return_origin`); the other fields are computed now so D9-D11 can
// consume them without recomputation. All four fields are
// may-properties: over-approximation is the sound direction, and
// unknown shapes count as writes / escapes / captures.
// =====================================================================

/// D8: per-function summary. `writes_through` / `escapes` /
/// `no_spawn_capture` are per-parameter, parallel to FnItem.params.
/// `return_origin` is the single parameter a returned borrow may
/// derive from; None means no borrow return (`returns_borrow` false)
/// or an origin that could not be pinned down. `param_names` is
/// diagnostic-only (the precheck names the origin parameter); it is
/// parallel to `params` and never consulted by any check.
#[derive(Debug, Clone)]
struct FnSummary {
    writes_through: Vec<bool>,
    return_origin: Option<usize>,
    returns_borrow: bool,
    escapes: Vec<bool>,
    no_spawn_capture: Vec<bool>,
    param_names: Vec<String>,
}

impl FnSummary {
    /// Conservative top: may write / may escape / may capture through
    /// every parameter; origin unknown.
    fn top(param_names: &[String], returns_borrow: bool) -> FnSummary {
        let n = param_names.len();
        FnSummary {
            writes_through: vec![true; n],
            return_origin: None,
            returns_borrow,
            escapes: vec![true; n],
            no_spawn_capture: vec![false; n],
            param_names: param_names.to_vec(),
        }
    }

    /// Bottom: no writes / no escapes / no captures; origin unknown.
    fn bottom(param_names: &[String], returns_borrow: bool) -> FnSummary {
        let n = param_names.len();
        FnSummary {
            writes_through: vec![false; n],
            return_origin: None,
            returns_borrow,
            escapes: vec![false; n],
            no_spawn_capture: vec![true; n],
            param_names: param_names.to_vec(),
        }
    }
}

/// D8: what a local name may alias. `None` = no source (an owned
/// value, a literal, a call result known not to return a borrow, or a
/// call to a callee with no summary);
/// `Ambiguous` = the name was bound from two different sources, or
/// from a borrow-returning call / method call with no single origin
/// (D10 Step 1a), so it may alias any borrow parameter (the
/// conservative direction);
/// `Param(i)` = the value derives from parameter i.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AliasSrc {
    None,
    Ambiguous,
    Param(usize),
}

/// D8: read-only context threaded through the summary scanners.
struct SummaryCx<'a> {
    module: &'a [String],
    func: &'a FnItem,
    summaries: &'a HashMap<String, FnSummary>,
    cx: &'a Cx,
    aliases: &'a HashMap<String, AliasSrc>,
}

impl<'a> SummaryCx<'a> {
    /// Indices of the borrow-typed parameters (`&` / `&mut`).
    fn borrow_params(&self) -> Vec<usize> {
        self.func
            .params
            .iter()
            .enumerate()
            .filter(|(_, p)| norm_ty(&p.ty).starts_with('&'))
            .map(|(i, _)| i)
            .collect()
    }

    /// Resolve a callee to its summary: the callee must be a bare
    /// path naming a function in the current module (or at the crate
    /// root). Anything else (qualified paths, `use` aliases, package
    /// imports, method calls) is unknown (D8-L5). A `use` alias for
    /// the name in the current module also means unknown: the call
    /// does not refer to the same-module / crate-root function of
    /// that name, and resolving to it would mis-attribute the call.
    fn callee_summary(&self, func: &Expr) -> Option<&FnSummary> {
        let name = match func {
            Expr::Path(n) if !n.contains("::") => n,
            _ => return None,
        };
        if self
            .cx
            .aliases
            .get(self.module)
            .map(|a| a.contains_key(name))
            .unwrap_or(false)
            || self
                .cx
                .reexports
                .contains_key(&(self.module.to_vec(), name.clone()))
        {
            return None;
        }
        let root: &[String] = &[];
        for m in [self.module, root] {
            let key = mangle(m, name);
            if let Some(s) = self.summaries.get(&key) {
                return Some(s);
            }
        }
        None
    }
}

/// D8: compute every FnItem's summary to a fixpoint over the call
/// graph and store them in `cx.fn_summaries`. In-place chaotic
/// iteration from the bottom: writes / escapes only move false ->
/// true, `no_spawn_capture` only true -> false, and a return origin
/// only refines from unknown to a single parameter (or back to
/// unknown when two distinct origins appear), so a pass with no
/// change means stability. The pass cap (function count + 2)
/// provably exceeds the longest call chain; hitting it forces every
/// summary to the top rather than trusting a partial fixpoint.
fn compute_fn_summaries(cx: &mut Cx, krate: &Crate) {
    let mut fns: Vec<(&[String], &FnItem)> = Vec::new();
    for m in &krate.modules {
        for item in &m.items {
            if let Item::Fn(f) = item {
                fns.push((&m.path, f));
            }
        }
    }
    let mut cur: HashMap<String, FnSummary> = HashMap::new();
    for (module, f) in &fns {
        let names: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
        let returns_borrow = f
            .ret
            .as_deref()
            .map(|r| norm_ty(r).starts_with('&'))
            .unwrap_or(false);
        cur.insert(
            mangle(module, &f.name),
            FnSummary::bottom(&names, returns_borrow),
        );
    }
    let cap = fns.len() + 2;
    let mut pass = 0;
    while pass < cap {
        let mut changed = false;
        for (module, f) in &fns {
            let key = mangle(module, &f.name);
            let cand = fn_summary_candidate(module, f, &cur, cx);
            let old = cur.get(&key).expect("seeded above");
            if cand.writes_through != old.writes_through
                || cand.return_origin != old.return_origin
                || cand.escapes != old.escapes
                || cand.no_spawn_capture != old.no_spawn_capture
            {
                cur.insert(key, cand);
                changed = true;
            }
        }
        if !changed {
            break;
        }
        pass += 1;
    }
    if pass >= cap {
        // Unreachable in practice (monotone bits, finite height);
        // force the conservative top rather than trusting a partial
        // fixpoint.
        for (_, s) in cur.iter_mut() {
            let names = s.param_names.clone();
            let rb = s.returns_borrow;
            *s = FnSummary::top(&names, rb);
        }
    }
    cx.fn_summaries = cur;
}

/// D8: candidate summary for one function from the current-round
/// summaries. Pure AST scan; never consults checker state.
fn fn_summary_candidate(
    module: &[String],
    f: &FnItem,
    summaries: &HashMap<String, FnSummary>,
    cx: &Cx,
) -> FnSummary {
    let names: Vec<String> = f.params.iter().map(|p| p.name.clone()).collect();
    let returns_borrow = f
        .ret
        .as_deref()
        .map(|r| norm_ty(r).starts_with('&'))
        .unwrap_or(false);
    let n = f.params.len();
    let mut aliases: HashMap<String, AliasSrc> = HashMap::new();
    build_alias_table(&f.body, module, f, summaries, cx, &mut aliases);
    let s = SummaryCx {
        module,
        func: f,
        summaries,
        cx,
        aliases: &aliases,
    };
    let mut writes = vec![false; n];
    for i in 0..n {
        writes[i] = stmts_may_write_through(&f.body, i, &s);
    }
    let origin = if returns_borrow {
        return_origin_of(&f.body, &s)
    } else {
        None
    };
    let mut escapes = vec![false; n];
    let mut no_spawn = vec![true; n];
    scan_escapes(&f.body, &s, &mut escapes, &mut no_spawn);
    if let Some(i) = origin {
        escapes[i] = true;
    }
    FnSummary {
        writes_through: writes,
        return_origin: origin,
        returns_borrow,
        escapes,
        no_spawn_capture: no_spawn,
        param_names: names,
    }
}

/// D8: resolve a name to the parameter it may alias: the alias table
/// first (a `let` binding shadows a parameter of the same name),
/// then the parameter list itself.
fn d8_resolve_name(name: &str, s: &SummaryCx) -> AliasSrc {
    if let Some(&src) = s.aliases.get(name) {
        return src;
    }
    if let Some(i) = s.func.params.iter().position(|p| p.name == name) {
        return AliasSrc::Param(i);
    }
    AliasSrc::None
}

/// D8: the parameter an expression's value may derive from, peeling
/// borrow / deref / field / index chains to the root name. A call
/// contributes its callee summary's single return origin (DESIGN
/// §2.3).
/// D10 Step 1a: a call whose callee returns a borrow but has no
/// single origin is Ambiguous (not None) — the result may alias any
/// parameter, so a write through it must count for every parameter
/// (D8-L9 (a)). A method call has no callee-summary resolve path in
/// this pass (callee_summary only resolves bare function names; no
/// method resolution is invented here): a method on the known
/// value-returning whitelist (push / pop / remove / len / count — the
/// M3 surface, none of which returns a borrow) contributes nothing,
/// while any other method name is Ambiguous (D8-L9 (b)).
/// `return_origin` semantics are untouched: Ambiguous feeds
/// `return_origin_stmts` as unknown, exactly like None did.
fn alias_source(e: &Expr, s: &SummaryCx) -> AliasSrc {
    match e {
        Expr::Path(n) => d8_resolve_name(n, s),
        Expr::Ref { inner, .. } | Expr::Deref(inner) => alias_source(inner, s),
        Expr::Field { recv, .. } | Expr::Index { recv, .. } => alias_source(recv, s),
        Expr::Call { func, args, .. } => {
            let cal = match s.callee_summary(func) {
                Some(c) => c,
                None => return AliasSrc::None,
            };
            if !cal.returns_borrow {
                return AliasSrc::None;
            }
            let j = match cal.return_origin {
                Some(j) => j,
                // D10 Step 1a (D8-L9 (a)): a borrow-returning callee
                // with no single origin — the result may alias any
                // parameter.
                None => return AliasSrc::Ambiguous,
            };
            match args.get(j) {
                Some(arg) => alias_source(arg, s),
                None => AliasSrc::None,
            }
        }
        Expr::MethodCall { name, .. } => {
            // D10 Step 1a (D8-L9 (b)): no resolve path to a callee
            // summary exists for method calls, so the result is
            // Ambiguous unless the method is known not to return a
            // borrow (the M3 whitelist + the args-count special form).
            if matches!(name.as_str(), "push" | "pop" | "remove" | "len" | "count") {
                AliasSrc::None
            } else {
                AliasSrc::Ambiguous
            }
        }
        _ => AliasSrc::None,
    }
}

/// D8: merge a newly observed source for a name into the alias table.
/// The table is flow-insensitive (whole body): the same name bound
/// from two different sources is ambiguous. A binding that shadows a
/// parameter name is ambiguous too, unless it re-derives from that
/// same parameter (the name may still refer to the parameter on
/// paths that run before the shadowing binding).
fn alias_merge(
    aliases: &mut HashMap<String, AliasSrc>,
    name: &str,
    src: AliasSrc,
    func: &FnItem,
) {
    let src = match func.params.iter().position(|p| p.name == name) {
        Some(i) if src == AliasSrc::Param(i) => src,
        Some(_) => AliasSrc::Ambiguous,
        None => src,
    };
    match aliases.get(name) {
        None => {
            aliases.insert(name.to_string(), src);
        }
        Some(&old) if old == src => {}
        Some(_) => {
            aliases.insert(name.to_string(), AliasSrc::Ambiguous);
        }
    }
}

/// D8: build the flow-insensitive alias table for a function body:
/// every `let` binding and every plain-identifier rebinding, mapped
/// to the parameter its value may derive from. Bindings inside
/// nested blocks count too (the table is whole-body).
fn build_alias_table(
    stmts: &[Stmt],
    module: &[String],
    func: &FnItem,
    summaries: &HashMap<String, FnSummary>,
    cx: &Cx,
    aliases: &mut HashMap<String, AliasSrc>,
) {
    for st in stmts {
        match st {
            Stmt::Let {
                name,
                init: Some(init),
                ..
            } => {
                let src = {
                    let s = SummaryCx {
                        module,
                        func,
                        summaries,
                        cx,
                        aliases: &*aliases,
                    };
                    alias_source(init, &s)
                };
                alias_merge(aliases, name, src, func);
            }
            Stmt::Assign {
                target: AssignTarget::Path(name),
                value,
            } => {
                let src = {
                    let s = SummaryCx {
                        module,
                        func,
                        summaries,
                        cx,
                        aliases: &*aliases,
                    };
                    alias_source(value, &s)
                };
                alias_merge(aliases, name, src, func);
            }
            _ => {}
        }
        build_alias_table_nested(st, module, func, summaries, cx, aliases);
    }
}

/// D8: recurse into the statement lists nested inside one statement
/// (blocks, if/loop/while/for bodies, match arms), applying the
/// alias-table build to each.
fn build_alias_table_nested(
    st: &Stmt,
    module: &[String],
    func: &FnItem,
    summaries: &HashMap<String, FnSummary>,
    cx: &Cx,
    aliases: &mut HashMap<String, AliasSrc>,
) {
    match st {
        Stmt::Let {
            init: Some(e), ..
        } => build_alias_table_expr(e, module, func, summaries, cx, aliases),
        Stmt::Assign { target, value } => {
            build_alias_table_expr(value, module, func, summaries, cx, aliases);
            match target {
                AssignTarget::Field { recv, .. } => {
                    build_alias_table_expr(recv, module, func, summaries, cx, aliases);
                }
                AssignTarget::Index { recv, idx } => {
                    build_alias_table_expr(recv, module, func, summaries, cx, aliases);
                    build_alias_table_expr(idx, module, func, summaries, cx, aliases);
                }
                AssignTarget::Deref(inner) => {
                    build_alias_table_expr(inner, module, func, summaries, cx, aliases);
                }
                AssignTarget::Path(_) => {}
            }
        }
        Stmt::Return(Some(e)) => build_alias_table_expr(e, module, func, summaries, cx, aliases),
        Stmt::Expr(e) => build_alias_table_expr(e, module, func, summaries, cx, aliases),
        _ => {}
    }
}

/// D8: recurse into the statement lists nested inside one expression.
fn build_alias_table_expr(
    e: &Expr,
    module: &[String],
    func: &FnItem,
    summaries: &HashMap<String, FnSummary>,
    cx: &Cx,
    aliases: &mut HashMap<String, AliasSrc>,
) {
    match e {
        Expr::Block(stmts) => build_alias_table(stmts, module, func, summaries, cx, aliases),
        Expr::If { cond, then, els } => {
            build_alias_table_expr(cond, module, func, summaries, cx, aliases);
            build_alias_table(then, module, func, summaries, cx, aliases);
            if let Some(els) = els {
                build_alias_table_expr(els, module, func, summaries, cx, aliases);
            }
        }
        Expr::Loop(body) => build_alias_table(body, module, func, summaries, cx, aliases),
        Expr::While { cond, body } => {
            build_alias_table_expr(cond, module, func, summaries, cx, aliases);
            build_alias_table(body, module, func, summaries, cx, aliases);
        }
        Expr::For { iter, body, .. } => {
            build_alias_table_expr(iter, module, func, summaries, cx, aliases);
            build_alias_table(body, module, func, summaries, cx, aliases);
        }
        Expr::Match { scrutinee, arms } => {
            build_alias_table_expr(scrutinee, module, func, summaries, cx, aliases);
            for arm in arms {
                build_alias_table(&arm.stmts, module, func, summaries, cx, aliases);
                if let Some(t) = &arm.tail {
                    build_alias_table_expr(t, module, func, summaries, cx, aliases);
                }
            }
        }
        Expr::Call { func: f, args, .. } => {
            build_alias_table_expr(f, module, func, summaries, cx, aliases);
            for a in args {
                build_alias_table_expr(a, module, func, summaries, cx, aliases);
            }
        }
        Expr::MethodCall { recv, args, .. } => {
            build_alias_table_expr(recv, module, func, summaries, cx, aliases);
            for a in args {
                build_alias_table_expr(a, module, func, summaries, cx, aliases);
            }
        }
        Expr::Field { recv, .. } => build_alias_table_expr(recv, module, func, summaries, cx, aliases),
        Expr::Index { recv, idx } => {
            build_alias_table_expr(recv, module, func, summaries, cx, aliases);
            build_alias_table_expr(idx, module, func, summaries, cx, aliases);
        }
        Expr::Ref { inner, .. }
        | Expr::Deref(inner)
        | Expr::Cast(inner, _)
        | Expr::Try(inner)
        | Expr::Unary(_, inner) => {
            build_alias_table_expr(inner, module, func, summaries, cx, aliases);
        }
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            build_alias_table_expr(l, module, func, summaries, cx, aliases);
            build_alias_table_expr(r, module, func, summaries, cx, aliases);
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                build_alias_table_expr(v, module, func, summaries, cx, aliases);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for e in es {
                build_alias_table_expr(e, module, func, summaries, cx, aliases);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                build_alias_table_expr(a, module, func, summaries, cx, aliases);
            }
        }
        _ => {}
    }
}

/// D8: the parameter an assignment target may write through (its
/// root name resolved through the alias table).
fn assign_target_source(target: &AssignTarget, s: &SummaryCx) -> AliasSrc {
    match target {
        AssignTarget::Path(n) => d8_resolve_name(n, s),
        AssignTarget::Field { recv, .. } | AssignTarget::Index { recv, .. } => {
            alias_source(recv, s)
        }
        AssignTarget::Deref(inner) => alias_source(inner, s),
    }
}

/// D8: whether any statement in the list may write through parameter
/// `idx`.
fn stmts_may_write_through(stmts: &[Stmt], idx: usize, s: &SummaryCx) -> bool {
    stmts.iter().any(|st| stmt_may_write_through(st, idx, s))
}

fn stmt_may_write_through(st: &Stmt, idx: usize, s: &SummaryCx) -> bool {
    match st {
        Stmt::Let {
            init: Some(e), ..
        } => expr_may_write_through(e, idx, s),
        Stmt::Let { init: None, .. } => false,
        Stmt::Assign { target, value } => {
            let tsrc = assign_target_source(target, s);
            let target_is_param = matches!(tsrc, AliasSrc::Param(i) if i == idx)
                || matches!(tsrc, AliasSrc::Ambiguous);
            target_is_param
                || assign_target_may_write(target, idx, s)
                || expr_may_write_through(value, idx, s)
        }
        Stmt::Return(Some(e)) => expr_may_write_through(e, idx, s),
        Stmt::Return(None) => false,
        Stmt::Expr(e) => expr_may_write_through(e, idx, s),
        Stmt::Break | Stmt::Continue | Stmt::Release(_) => false,
    }
}

/// D8: whether an assignment target's sub-expressions (receivers,
/// indices) may write through parameter `idx`. The target itself is
/// handled by the caller.
fn assign_target_may_write(target: &AssignTarget, idx: usize, s: &SummaryCx) -> bool {
    match target {
        AssignTarget::Path(_) => false,
        AssignTarget::Field { recv, .. } => expr_may_write_through(recv, idx, s),
        AssignTarget::Index { recv, idx: ix } => {
            expr_may_write_through(recv, idx, s) || expr_may_write_through(ix, idx, s)
        }
        AssignTarget::Deref(inner) => expr_may_write_through(inner, idx, s),
    }
}

/// D8: whether an expression may write through parameter `idx`.
/// Mirrors the pre-D8 `nodeMayWriteThroughParam` arms (Zig side),
/// with one change in the `.call_expr` arm: forwarding the parameter
/// to a callee parameter that is read-only is not a write (the D8
/// relaxation); forwarding to a writing or unknown callee still is.
/// A reborrow (`&` / `&*`) of the parameter still counts as a write
/// (an escaping reborrow may be written through later) — except when
/// the borrow is itself the forwarded argument of a read-only call,
/// where the call arm adjudicates and the spine is only scanned for
/// nested writes hidden in index expressions (see
/// `place_chain_may_write`).
fn expr_may_write_through(e: &Expr, idx: usize, s: &SummaryCx) -> bool {
    match e {
        Expr::Path(_) | Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) => false,
        Expr::Call { func, args, .. } => {
            let cal = s.callee_summary(func);
            for (j, arg) in args.iter().enumerate() {
                let src = alias_source(arg, s);
                let is_forward = matches!(src, AliasSrc::Param(i) if i == idx)
                    || matches!(src, AliasSrc::Ambiguous);
                if is_forward {
                    let writes = cal
                        .map(|c| j < c.writes_through.len() && c.writes_through[j])
                        .unwrap_or(true);
                    if writes {
                        return true;
                    }
                    if place_chain_may_write(arg, idx, s) {
                        return true;
                    }
                } else if expr_may_write_through(arg, idx, s) {
                    return true;
                }
            }
            expr_may_write_through(func, idx, s)
        }
        Expr::MethodCall { recv, args, .. } => {
            // A mutating method on the parameter's value writes
            // through it; arguments are scanned for nested writes.
            let rsrc = alias_source(recv, s);
            if matches!(rsrc, AliasSrc::Param(i) if i == idx)
                || matches!(rsrc, AliasSrc::Ambiguous)
            {
                return true;
            }
            if expr_may_write_through(recv, idx, s) {
                return true;
            }
            args.iter().any(|a| expr_may_write_through(a, idx, s))
        }
        Expr::Ref { inner, .. } => {
            let isrc = alias_source(inner, s);
            if matches!(isrc, AliasSrc::Param(i) if i == idx)
                || matches!(isrc, AliasSrc::Ambiguous)
            {
                return true;
            }
            expr_may_write_through(inner, idx, s)
        }
        Expr::Deref(inner) => expr_may_write_through(inner, idx, s),
        Expr::Field { recv, .. } => expr_may_write_through(recv, idx, s),
        Expr::Index { recv, idx: ix } => {
            expr_may_write_through(recv, idx, s) || expr_may_write_through(ix, idx, s)
        }
        Expr::Cast(inner, _) | Expr::Try(inner) | Expr::Unary(_, inner) => {
            expr_may_write_through(inner, idx, s)
        }
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            expr_may_write_through(l, idx, s) || expr_may_write_through(r, idx, s)
        }
        Expr::Block(stmts) => stmts_may_write_through(stmts, idx, s),
        Expr::If { cond, then, els } => {
            expr_may_write_through(cond, idx, s)
                || stmts_may_write_through(then, idx, s)
                || els
                    .as_deref()
                    .map(|e| expr_may_write_through(e, idx, s))
                    .unwrap_or(false)
        }
        Expr::Loop(body) => stmts_may_write_through(body, idx, s),
        Expr::While { cond, body } => {
            expr_may_write_through(cond, idx, s) || stmts_may_write_through(body, idx, s)
        }
        Expr::For { iter, body, .. } => {
            expr_may_write_through(iter, idx, s) || stmts_may_write_through(body, idx, s)
        }
        Expr::Match { scrutinee, arms } => {
            if expr_may_write_through(scrutinee, idx, s) {
                return true;
            }
            arms.iter().any(|a| {
                stmts_may_write_through(&a.stmts, idx, s)
                    || a.tail
                        .as_ref()
                        .map(|t| expr_may_write_through(t, idx, s))
                        .unwrap_or(false)
            })
        }
        Expr::StructLit { fields, .. } => fields
            .iter()
            .any(|(_, v)| expr_may_write_through(v, idx, s)),
        Expr::Tuple(es) | Expr::Array(es) => es.iter().any(|e| expr_may_write_through(e, idx, s)),
        Expr::BuiltinPrint { args, .. } => args.iter().any(|a| expr_may_write_through(a, idx, s)),
    }
}

/// D8: scan a forwarded place for nested writes without re-counting
/// the forward itself. The place spine (`&` / `*` / field / index)
/// only hides writes inside index expressions; any other shape on
/// the spine (a call producing the place) is scanned whole.
fn place_chain_may_write(e: &Expr, idx: usize, s: &SummaryCx) -> bool {
    match e {
        Expr::Ref { inner, .. } | Expr::Deref(inner) => place_chain_may_write(inner, idx, s),
        Expr::Field { recv, .. } => place_chain_may_write(recv, idx, s),
        Expr::Index { recv, idx: ix } => {
            place_chain_may_write(recv, idx, s) || expr_may_write_through(ix, idx, s)
        }
        Expr::Path(_) => false,
        other => expr_may_write_through(other, idx, s),
    }
}

/// D8: the single parameter a returned borrow may derive from, or
/// None when the origin cannot be pinned down (an unmappable return
/// shape, or two distinct origins). Only called for
/// borrow-returning functions.
fn return_origin_of(stmts: &[Stmt], s: &SummaryCx) -> Option<usize> {
    let mut found: Option<usize> = None;
    let mut unknown = false;
    return_origin_stmts(stmts, s, &mut found, &mut unknown);
    if unknown {
        None
    } else {
        found
    }
}

fn return_origin_stmts(
    stmts: &[Stmt],
    s: &SummaryCx,
    found: &mut Option<usize>,
    unknown: &mut bool,
) {
    for st in stmts {
        if let Stmt::Return(Some(v)) = st {
            match alias_source(v, s) {
                AliasSrc::Param(i) => match *found {
                    None => *found = Some(i),
                    Some(j) if j != i => *unknown = true,
                    Some(_) => {}
                },
                // An ambiguous or unresolvable return value means the
                // origin cannot be pinned down.
                AliasSrc::Ambiguous | AliasSrc::None => *unknown = true,
            }
        }
        return_origin_nested(st, s, found, unknown);
    }
}

fn return_origin_nested(
    st: &Stmt,
    s: &SummaryCx,
    found: &mut Option<usize>,
    unknown: &mut bool,
) {
    match st {
        Stmt::Let {
            init: Some(e), ..
        } => return_origin_expr(e, s, found, unknown),
        Stmt::Assign { target, value } => {
            return_origin_expr(value, s, found, unknown);
            match target {
                AssignTarget::Field { recv, .. } => {
                    return_origin_expr(recv, s, found, unknown);
                }
                AssignTarget::Index { recv, idx } => {
                    return_origin_expr(recv, s, found, unknown);
                    return_origin_expr(idx, s, found, unknown);
                }
                AssignTarget::Deref(inner) => {
                    return_origin_expr(inner, s, found, unknown);
                }
                AssignTarget::Path(_) => {}
            }
        }
        Stmt::Return(Some(e)) => return_origin_expr(e, s, found, unknown),
        Stmt::Expr(e) => return_origin_expr(e, s, found, unknown),
        _ => {}
    }
}

fn return_origin_expr(
    e: &Expr,
    s: &SummaryCx,
    found: &mut Option<usize>,
    unknown: &mut bool,
) {
    match e {
        Expr::Block(stmts) => return_origin_stmts(stmts, s, found, unknown),
        Expr::If { cond, then, els } => {
            return_origin_expr(cond, s, found, unknown);
            return_origin_stmts(then, s, found, unknown);
            if let Some(els) = els {
                return_origin_expr(els, s, found, unknown);
            }
        }
        Expr::Loop(body) => return_origin_stmts(body, s, found, unknown),
        Expr::While { cond, body } => {
            return_origin_expr(cond, s, found, unknown);
            return_origin_stmts(body, s, found, unknown);
        }
        Expr::For { iter, body, .. } => {
            return_origin_expr(iter, s, found, unknown);
            return_origin_stmts(body, s, found, unknown);
        }
        Expr::Match { scrutinee, arms } => {
            return_origin_expr(scrutinee, s, found, unknown);
            for arm in arms {
                return_origin_stmts(&arm.stmts, s, found, unknown);
                if let Some(t) = &arm.tail {
                    return_origin_expr(t, s, found, unknown);
                }
            }
        }
        Expr::Call { func: f, args, .. } => {
            return_origin_expr(f, s, found, unknown);
            for a in args {
                return_origin_expr(a, s, found, unknown);
            }
        }
        Expr::MethodCall { recv, args, .. } => {
            return_origin_expr(recv, s, found, unknown);
            for a in args {
                return_origin_expr(a, s, found, unknown);
            }
        }
        Expr::Field { recv, .. } => return_origin_expr(recv, s, found, unknown),
        Expr::Index { recv, idx } => {
            return_origin_expr(recv, s, found, unknown);
            return_origin_expr(idx, s, found, unknown);
        }
        Expr::Ref { inner, .. }
        | Expr::Deref(inner)
        | Expr::Cast(inner, _)
        | Expr::Try(inner)
        | Expr::Unary(_, inner) => return_origin_expr(inner, s, found, unknown),
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            return_origin_expr(l, s, found, unknown);
            return_origin_expr(r, s, found, unknown);
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                return_origin_expr(v, s, found, unknown);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for e in es {
                return_origin_expr(e, s, found, unknown);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                return_origin_expr(a, s, found, unknown);
            }
        }
        _ => {}
    }
}

/// D8: fill `escapes` / `no_spawn_capture` for one function by
/// scanning its body. `escapes[i]` is set when a borrow of parameter
/// i may leave the function; `no_spawn_capture[i]` is cleared when
/// parameter i may be captured by a spawn/go closure (rsa has no
/// spawn/go/closures, so only forwarding to a capturing callee or an
/// unknown callee clears it). Neither field is consumed by any check
/// in D8 (D8-L3); they are computed for D9-D11.
fn scan_escapes(stmts: &[Stmt], s: &SummaryCx, escapes: &mut [bool], no_spawn: &mut [bool]) {
    for st in stmts {
        scan_escapes_stmt(st, s, escapes, no_spawn);
    }
}

fn scan_escapes_stmt(st: &Stmt, s: &SummaryCx, escapes: &mut [bool], no_spawn: &mut [bool]) {
    match st {
        Stmt::Assign { target, value } => {
            // Storing the parameter's borrow into a field / index /
            // deref target lets it escape the function.
            if matches!(
                target,
                AssignTarget::Field { .. } | AssignTarget::Index { .. } | AssignTarget::Deref(_)
            ) {
                match alias_source(value, s) {
                    AliasSrc::Param(i) => escapes[i] = true,
                    AliasSrc::Ambiguous => {
                        for i in s.borrow_params() {
                            escapes[i] = true;
                        }
                    }
                    AliasSrc::None => {}
                }
            }
            scan_escapes_assign_target(target, s, escapes, no_spawn);
            scan_escapes_expr(value, s, escapes, no_spawn);
        }
        Stmt::Let {
            init: Some(e), ..
        } => scan_escapes_expr(e, s, escapes, no_spawn),
        Stmt::Return(Some(e)) => scan_escapes_expr(e, s, escapes, no_spawn),
        Stmt::Expr(e) => scan_escapes_expr(e, s, escapes, no_spawn),
        _ => {}
    }
}

fn scan_escapes_assign_target(
    target: &AssignTarget,
    s: &SummaryCx,
    escapes: &mut [bool],
    no_spawn: &mut [bool],
) {
    match target {
        AssignTarget::Path(_) => {}
        AssignTarget::Field { recv, .. } => scan_escapes_expr(recv, s, escapes, no_spawn),
        AssignTarget::Index { recv, idx } => {
            scan_escapes_expr(recv, s, escapes, no_spawn);
            scan_escapes_expr(idx, s, escapes, no_spawn);
        }
        AssignTarget::Deref(inner) => scan_escapes_expr(inner, s, escapes, no_spawn),
    }
}

fn scan_escapes_expr(e: &Expr, s: &SummaryCx, escapes: &mut [bool], no_spawn: &mut [bool]) {
    match e {
        Expr::Call { func, args, .. } => {
            let cal = s.callee_summary(func);
            for (j, arg) in args.iter().enumerate() {
                let src = alias_source(arg, s);
                apply_forward_escapes(src, j, cal, arg, s, escapes, no_spawn);
                scan_escapes_expr(arg, s, escapes, no_spawn);
            }
            scan_escapes_expr(func, s, escapes, no_spawn);
        }
        Expr::MethodCall { recv, args, .. } => {
            scan_escapes_expr(recv, s, escapes, no_spawn);
            for a in args {
                scan_escapes_expr(a, s, escapes, no_spawn);
            }
        }
        Expr::Block(stmts) => scan_escapes(stmts, s, escapes, no_spawn),
        Expr::If { cond, then, els } => {
            scan_escapes_expr(cond, s, escapes, no_spawn);
            scan_escapes(then, s, escapes, no_spawn);
            if let Some(els) = els {
                scan_escapes_expr(els, s, escapes, no_spawn);
            }
        }
        Expr::Loop(body) => scan_escapes(body, s, escapes, no_spawn),
        Expr::While { cond, body } => {
            scan_escapes_expr(cond, s, escapes, no_spawn);
            scan_escapes(body, s, escapes, no_spawn);
        }
        Expr::For { iter, body, .. } => {
            scan_escapes_expr(iter, s, escapes, no_spawn);
            scan_escapes(body, s, escapes, no_spawn);
        }
        Expr::Match { scrutinee, arms } => {
            scan_escapes_expr(scrutinee, s, escapes, no_spawn);
            for arm in arms {
                scan_escapes(&arm.stmts, s, escapes, no_spawn);
                if let Some(t) = &arm.tail {
                    scan_escapes_expr(t, s, escapes, no_spawn);
                }
            }
        }
        Expr::Field { recv, .. } => scan_escapes_expr(recv, s, escapes, no_spawn),
        Expr::Index { recv, idx } => {
            scan_escapes_expr(recv, s, escapes, no_spawn);
            scan_escapes_expr(idx, s, escapes, no_spawn);
        }
        Expr::Ref { inner, .. }
        | Expr::Deref(inner)
        | Expr::Cast(inner, _)
        | Expr::Try(inner)
        | Expr::Unary(_, inner) => scan_escapes_expr(inner, s, escapes, no_spawn),
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            scan_escapes_expr(l, s, escapes, no_spawn);
            scan_escapes_expr(r, s, escapes, no_spawn);
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                scan_escapes_expr(v, s, escapes, no_spawn);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for e in es {
                scan_escapes_expr(e, s, escapes, no_spawn);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                scan_escapes_expr(a, s, escapes, no_spawn);
            }
        }
        _ => {}
    }
}

/// D8: apply the escape / spawn-capture effect of forwarding one
/// argument to a callee parameter. `src` is the argument's alias
/// source; `cal` is the callee summary (None = unknown callee).
fn apply_forward_escapes(
    src: AliasSrc,
    j: usize,
    cal: Option<&FnSummary>,
    arg: &Expr,
    s: &SummaryCx,
    escapes: &mut [bool],
    no_spawn: &mut [bool],
) {
    let targets: Vec<usize> = match src {
        AliasSrc::Param(i) => vec![i],
        AliasSrc::Ambiguous => s.borrow_params(),
        AliasSrc::None => return,
    };
    match cal {
        Some(c) => {
            if j < c.escapes.len() && c.escapes[j] {
                for i in &targets {
                    escapes[*i] = true;
                }
            }
            if j < c.no_spawn_capture.len() && !c.no_spawn_capture[j] {
                for i in &targets {
                    no_spawn[*i] = false;
                }
            }
        }
        None => {
            // Unknown callee: a borrow-form argument may escape, and
            // the callee may capture it in a spawn/go closure.
            let borrow_form = matches!(arg, Expr::Ref { .. })
                || targets
                    .iter()
                    .any(|&i| norm_ty(&s.func.params[i].ty).starts_with('&'));
            if borrow_form {
                for i in &targets {
                    escapes[*i] = true;
                }
            }
            for i in &targets {
                no_spawn[*i] = false;
            }
        }
    }
}

/// D8 (§3.2): reject a `let x = f(...)` / `x = f(...)` whose callee
/// returns a borrow. The result is never tracked (it enters neither
/// live nor seen_*), so a later push or use would silently accept a
/// dangling borrow (P-M2); the precise tracking is D10's work.
/// Bare statement calls (value discarded) and `return f(...)` are not
/// covered: the former has no binding to dangle, the latter is D10's
/// territory.
fn check_call_result_borrows(body: &[Stmt], cur: &[String], cx: &Cx) -> RsaResult<()> {
    for st in body {
        check_call_result_borrows_stmt(st, cur, cx)?;
    }
    Ok(())
}

fn check_call_result_borrows_stmt(st: &Stmt, cur: &[String], cx: &Cx) -> RsaResult<()> {
    match st {
        Stmt::Let {
            name,
            init: Some(init),
            ..
        } => {
            if let Expr::Call { func, args, .. } = init {
                check_call_binding(&format!("let {name}"), func, args, cur, cx, true)?;
            }
            check_call_result_borrows_expr(init, cur, cx)?;
        }
        Stmt::Assign { target, value } => {
            if let Expr::Call { func, args, .. } = value {
                // D10 Step 2 (2a): only a plain-path target is a
                // trackable rebind; a borrow stored into a field /
                // index / deref target keeps the D8 rejection.
                let trackable = matches!(target, AssignTarget::Path(_));
                check_call_binding(&place_to_string(target), func, args, cur, cx, trackable)?;
            }
            check_call_result_borrows_expr(value, cur, cx)?;
            check_call_result_borrows_target(target, cur, cx)?;
        }
        Stmt::Return(Some(e)) => check_call_result_borrows_expr(e, cur, cx)?,
        Stmt::Expr(e) => check_call_result_borrows_expr(e, cur, cx)?,
        _ => {}
    }
    Ok(())
}

fn check_call_result_borrows_target(target: &AssignTarget, cur: &[String], cx: &Cx) -> RsaResult<()> {
    match target {
        AssignTarget::Path(_) => Ok(()),
        AssignTarget::Field { recv, .. } => check_call_result_borrows_expr(recv, cur, cx),
        AssignTarget::Index { recv, idx } => {
            check_call_result_borrows_expr(recv, cur, cx)?;
            check_call_result_borrows_expr(idx, cur, cx)
        }
        AssignTarget::Deref(inner) => check_call_result_borrows_expr(inner, cur, cx),
    }
}

fn check_call_result_borrows_expr(e: &Expr, cur: &[String], cx: &Cx) -> RsaResult<()> {
    match e {
        Expr::Block(stmts) => check_call_result_borrows(stmts, cur, cx),
        Expr::If { cond, then, els } => {
            check_call_result_borrows_expr(cond, cur, cx)?;
            check_call_result_borrows(then, cur, cx)?;
            if let Some(els) = els {
                check_call_result_borrows_expr(els, cur, cx)?;
            }
            Ok(())
        }
        Expr::Loop(body) => check_call_result_borrows(body, cur, cx),
        Expr::While { cond, body } => {
            check_call_result_borrows_expr(cond, cur, cx)?;
            check_call_result_borrows(body, cur, cx)
        }
        Expr::For { iter, body, .. } => {
            check_call_result_borrows_expr(iter, cur, cx)?;
            check_call_result_borrows(body, cur, cx)
        }
        Expr::Match { scrutinee, arms } => {
            check_call_result_borrows_expr(scrutinee, cur, cx)?;
            for arm in arms {
                check_call_result_borrows(&arm.stmts, cur, cx)?;
                if let Some(t) = &arm.tail {
                    check_call_result_borrows_expr(t, cur, cx)?;
                }
            }
            Ok(())
        }
        Expr::Call { func, args, .. } => {
            check_call_result_borrows_expr(func, cur, cx)?;
            for a in args {
                check_call_result_borrows_expr(a, cur, cx)?;
            }
            Ok(())
        }
        Expr::MethodCall { recv, args, .. } => {
            check_call_result_borrows_expr(recv, cur, cx)?;
            for a in args {
                check_call_result_borrows_expr(a, cur, cx)?;
            }
            Ok(())
        }
        Expr::Field { recv, .. } => check_call_result_borrows_expr(recv, cur, cx),
        Expr::Index { recv, idx } => {
            check_call_result_borrows_expr(recv, cur, cx)?;
            check_call_result_borrows_expr(idx, cur, cx)
        }
        Expr::Ref { inner, .. }
        | Expr::Deref(inner)
        | Expr::Cast(inner, _)
        | Expr::Try(inner)
        | Expr::Unary(_, inner) => check_call_result_borrows_expr(inner, cur, cx),
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            check_call_result_borrows_expr(l, cur, cx)?;
            check_call_result_borrows_expr(r, cur, cx)
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                check_call_result_borrows_expr(v, cur, cx)?;
            }
            Ok(())
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for e in es {
                check_call_result_borrows_expr(e, cur, cx)?;
            }
            Ok(())
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                check_call_result_borrows_expr(a, cur, cx)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// D8: resolve a call's callee to its in-crate item: a bare name in
/// the current module or at the crate root. A `use` alias for the
/// name (D8-L5), a qualified path, or a package import is unknown:
/// the precheck cannot tell whether it returns a borrow, so it stays
/// silent for that call.
fn resolve_borrow_callee<'a>(
    name: &str,
    cur: &[String],
    cx: &'a Cx,
) -> Option<(String, &'a ItemInfo)> {
    if cx
        .aliases
        .get(cur)
        .map(|a| a.contains_key(name))
        .unwrap_or(false)
        || cx
            .reexports
            .contains_key(&(cur.to_vec(), name.to_string()))
    {
        return None;
    }
    let root: &[String] = &[];
    for m in [cur, root] {
        if let Some(info) = cx.items.get(&(m.to_vec(), name.to_string())) {
            if info.kind == Kind::Fn {
                return Some((mangle(m, name), info));
            }
        }
    }
    None
}

/// D10 Step 2 (2a): resolve the origin argument of a borrow-returning
/// call to the place it denotes, syntactically. The precheck has no
/// `live` map, so this is a shape test only: the argument must be a
/// `&` / `&mut` reference whose inner is a Path / Field / Index /
/// Deref chain with a local root (a double deref is not a place here,
/// same discipline as `classify_ref`). A bare-Path argument (a borrow
/// binding passed directly) is not accepted here — it stays a loud
/// unknown-origin reject (D10-L*: the reborrow/release analysis for
/// that shape is not done in this step). Returns the inner place
/// expression. The BorrowPass re-resolves the same argument against
/// `live` at registration time; anything this accepts but the pass
/// cannot resolve is a loud error there, never a silent hole.
fn call_result_origin_arg_place(arg: &Expr) -> Option<&Expr> {
    let inner = match arg {
        Expr::Ref { inner, .. } => inner.as_ref(),
        _ => return None,
    };
    if let Expr::Deref(d) = inner {
        if matches!(d.as_ref(), Expr::Deref(_)) {
            return None;
        }
    }
    if expr_root_name(inner).is_some() {
        Some(inner)
    } else {
        None
    }
}

/// D10 Step 2 (2a): the flip decision for a call-result binding.
/// Returns the callee's mangled name, its origin parameter index, and
/// whether the callee returns `&mut` (vs `&`) when the call flips to
/// a tracked call-result borrow: the callee resolves, returns a
/// borrow, has a known single origin, and the origin argument
/// resolves to a place. Returns None otherwise.
fn call_result_flip(
    func: &Expr,
    args: &[Expr],
    cur: &[String],
    cx: &Cx,
) -> Option<(String, usize, bool)> {
    let Expr::Path(name) = func else {
        return None;
    };
    if name.contains("::") {
        return None;
    }
    let (mangled, info) = resolve_borrow_callee(name, cur, cx)?;
    let ret = info.ret.as_deref()?;
    if !norm_ty(ret).starts_with('&') {
        return None;
    }
    let summary = cx.fn_summaries.get(&mangled)?;
    let j = summary.return_origin?;
    let arg = args.get(j)?;
    call_result_origin_arg_place(arg)?;
    Some((mangled, j, norm_ty(ret).starts_with("&mut")))
}

/// D8: the call-result-borrow rejection for one `let` / assignment
/// binding whose initializer is a call. D10 Step 2 (2a): a trackable
/// binding (a `let`, or an assignment to a plain path) whose origin
/// argument resolves to a place is accepted — the BorrowPass tracks
/// it; anything else keeps the D8 rejection.
fn check_call_binding(
    label: &str,
    func: &Expr,
    args: &[Expr],
    cur: &[String],
    cx: &Cx,
    trackable: bool,
) -> RsaResult<()> {
    let name = match func {
        Expr::Path(n) if !n.contains("::") => n.as_str(),
        _ => return Ok(()),
    };
    let (mangled, info) = match resolve_borrow_callee(name, cur, cx) {
        Some(found) => found,
        None => return Ok(()),
    };
    let returns_borrow = info
        .ret
        .as_deref()
        .map(|r| norm_ty(r).starts_with('&'))
        .unwrap_or(false);
    if !returns_borrow {
        return Ok(());
    }
    let summary = match cx.fn_summaries.get(&mangled) {
        Some(s) => s,
        None => {
            return Err(RsaError::lower(format!(
                "`{label} = {name}(...)`: call to `{name}` returns a borrow but its origin cannot be determined (D8: no cross-function summary for this callee)"
            )));
        }
    };
    match summary.return_origin {
        Some(j) => {
            // D10 Step 2 (2a): a trackable binding whose origin
            // argument resolves to a place is accepted — the
            // BorrowPass registers the call-result borrow and tracks
            // it (see 2b). Any other shape keeps the D8 rejection
            // (the pass cannot track a borrow stored into a field /
            // index / deref target).
            if trackable {
                match call_result_flip(func, args, cur, cx) {
                    Some(_) => Ok(()),
                    None => Err(RsaError::lower(format!(
                        "`{label} = {name}(...)`: call to `{name}` returns a borrow of unknown origin; call-result borrows are not tracked yet (D8)"
                    ))),
                }
            } else {
                let pname = summary
                    .param_names
                    .get(j)
                    .map(|p| p.as_str())
                    .unwrap_or("?");
                let arg = args
                    .get(j)
                    .map(expr_to_string)
                    .unwrap_or_else(|| "?".to_string());
                Err(RsaError::lower(format!(
                    "`{label} = {name}(...)`: call to `{name}` returns a borrow of parameter `{pname}` (argument `{arg}`); call-result borrows are not tracked yet (D8)"
                )))
            }
        }
        None => Err(RsaError::lower(format!(
            "`{label} = {name}(...)`: call to `{name}` returns a borrow of unknown origin; call-result borrows are not tracked yet (D8)"
        ))),
    }
}

/// D8: render an argument expression as written, for the
/// call-result-borrow diagnostic. Only the common place shapes are
/// rendered faithfully; anything else is `?`.
fn expr_to_string(e: &Expr) -> String {
    match e {
        Expr::Path(n) => n.clone(),
        Expr::Ref { mutable, inner } => {
            if *mutable {
                format!("&mut {}", expr_to_string(inner))
            } else {
                format!("&{}", expr_to_string(inner))
            }
        }
        Expr::Deref(inner) => format!("*{}", expr_to_string(inner)),
        Expr::Field { recv, name } => format!("{}.{}", expr_to_string(recv), name),
        Expr::Index { recv, idx } => format!("{}[{}]", expr_to_string(recv), expr_to_string(idx)),
        Expr::Call { func, .. } => format!("{}(...)", expr_to_string(func)),
        Expr::MethodCall { recv, name, .. } => {
            format!("{}.{}", expr_to_string(recv), name) + "(...)"
        }
        Expr::Int(n) => n.clone(),
        Expr::Bool(b) => b.to_string(),
        Expr::Str(s) => format!("\"{s}\""),
        Expr::Char(c) => format!("'{c}'"),
        _ => "?".to_string(),
    }
}

/// D8: render an assignment target as written, for the
/// call-result-borrow diagnostic.
fn place_to_string(target: &AssignTarget) -> String {
    match target {
        AssignTarget::Path(n) => n.clone(),
        AssignTarget::Field { recv, name } => format!("{}.{}", expr_to_string(recv), name),
        AssignTarget::Index { recv, idx } => {
            format!("{}[{}]", expr_to_string(recv), expr_to_string(idx))
        }
        AssignTarget::Deref(inner) => format!("*{}", expr_to_string(inner)),
    }
}

fn desugar_borrows(
    f: &mut FnItem,
    mangled: &str,
    cur: &[String],
    cx: &Cx,
    str_kinds: &HashMap<String, StrKind>,
) -> RsaResult<()> {
    // D8 (muse 37928, §3.2): call-result borrows are not tracked yet —
    // reject a `let x = f(...)` / `x = f(...)` whose callee returns a
    // borrow before the borrow pass runs, so the untracked alias can
    // never reach a push / use silently (P-M2).
    check_call_result_borrows(&f.body, cur, cx)?;
    let mut muts: HashMap<String, bool> = HashMap::new();
    for p in &f.params {
        muts.insert(p.name.clone(), p.mutable);
    }
    collect_muts_stmts(&f.body, &mut muts);
    // Borrow-typed params: name -> `&mut`? Their targets live in
    // the caller, so they need no release and never conflict with
    // writes in this body; they DO take part in the P08 checks.
    let mut param_borrows: HashMap<String, bool> = HashMap::new();
    for p in &f.params {
        let t = norm_ty(&p.ty);
        if t.starts_with('&') {
            param_borrows.insert(p.name.clone(), t.starts_with("&mut"));
        }
    }
    let taken = collect_locals(f);
    // D4 (muse 36833; ANALYSIS-D §2.2): run the dseg analysis once
    // per function on the hoisted body, before any `check_stmt`.
    // Read-only; `BorrowPass` consults it for `last_use_of` /
    // `is_live_at`. Params are taken from `param_borrows` above
    // (same rule, sorted for a deterministic table).
    let mut dseg_params: Vec<(String, bool)> =
        param_borrows.iter().map(|(n, m)| (n.clone(), *m)).collect();
    dseg_params.sort();
    let dseg_table = crate::dseg::DsegTable::analyze(&f.body, &dseg_params);
    // D6 (G5 gate, muse 37225): places of possibly-escaping `&`s in
    // this function, converted to the pass's `Place` (same overlap
    // rule as `seen_*`). Computed once, before the pass mutates the body.
    let escape_ref_places: Vec<Place> = dseg_table
        .escaping_ref_places(&f.body)
        .iter()
        .map(|p| Place {
            root: p.root.clone(),
            segs: p
                .segs
                .iter()
                .map(|s| match s {
                    crate::dseg::UseSeg::Field(f) => PlaceSeg::Field(f.clone()),
                    crate::dseg::UseSeg::Index => PlaceSeg::Index,
                })
                .collect(),
        })
        .collect();
    let mut pass = BorrowPass {
        fname: mangled,
        cur,
        cx,
        str_kinds,
        muts,
        param_borrows,
        cell_n: 0,
        guard_n: 0,
        taken,
        borrow_names: HashSet::new(),
        iter_borrows: HashSet::new(),
        seen_shared: Vec::new(),
        seen_mut: Vec::new(),
        escape_ref_places,
        dseg: Some(dseg_table),
        cur_list: None,
        // D5: loop-entry stack, per-arm approval, current approval
        // (top list: unrestricted), released-in-subtree set — all
        // start empty; `process_list` maintains them.
        loop_entry: Vec::new(),
        arm_approval: HashMap::new(),
        cur_approval: None,
        released_below: HashSet::new(),
    };
    let live_entry: HashMap<String, BorrowBind> = HashMap::new();
    pass.process_list(&mut f.body, &live_entry, 0)
}

/// D10 Step 4 (muse 38375, Q1=A): the `-> &T[p]` annotation suffix for a
/// function whose summary pins its returned borrow to a single
/// parameter. Only the Zig v1 contract forms `&[u8]` / `&ptr` are
/// annotated; every other borrow return stays bare. Returns `None`
/// when no annotation applies.
fn ret_borrow_annotation(
    f: &FnItem,
    mangled: &str,
    ret_ty: &str,
    cx: &Cx,
) -> Option<String> {
    if ret_ty != "&[u8]" && ret_ty != "&ptr" {
        return None;
    }
    let summary = cx.fn_summaries.get(mangled)?;
    if !summary.returns_borrow {
        return None;
    }
    let j = summary.return_origin?;
    let name = &f.params.get(j)?.name;
    Some(format!("[{name}]"))
}

// ---------- Cluster 6 (muse 44477/44585): println!/format! desugar ----------
// Root cause (proven, see /media/vdb/ruili/cluster6/PROGRESS.md): SLA
// println!/format! only handle plain `{}` and evaluate args lazily
// (streaming), so side-effecting args print in the wrong order and
// Debug/radix/width/named/positional/escape specs mis-render. Fix:
// parse the fmt string at lower time and rewrite every println! into
// `println!("{}", format!(<simplified fmt>, <args>))` and every
// format! into a simplified format! whose fmt holds only plain `{}`.
// SLA format! evaluates its args eagerly left-to-right (probed), so
// the build-then-print shape restores Rust evaluation order. Literal
// braces from `{{`/`}}` cannot stay in the fmt (SLA would read them
// as placeholders), so each becomes a `{}` hole fed by a `"{"`/`"}"`
// literal argument. Bind reordered/repeated arguments before the
// string-view hoist: any coercion prelude in a saved argument stays
// in that argument's binding, rather than escaping to the statement.

/// A placeholder's argument reference in a Rust format string.
#[derive(Debug, Clone, PartialEq, Eq)]
enum FmtArgRef {
    /// `{}` — the next implicit argument, in order.
    Implicit,
    /// `{N}` — the N-th argument (0-based). The implicit counter is
    /// independent of explicit positions (probed: `"{1} {} {0}"` on
    /// `("a", "b")` gives `"b a a"`).
    Positional(usize),
    /// `{name}` — a local in scope.
    Named(String),
}

/// The parsed spec of one `{...}` placeholder (Rust fmt grammar, v1
/// subset). `align`: None is the Rust default (right for numbers,
/// left for strings); Some(0) is `<`, Some(1) is `>`, Some(2) is `^`.
/// `fill` is a rune code (32 = space).
#[derive(Debug, Clone, PartialEq, Eq)]
struct FmtSpec {
    debug: bool,
    radix: Option<i64>,
    upper: bool,
    width: Option<u64>,
    fill: i32,
    /// True when the fill char was written explicitly (`{:*>5}`,
    /// `{:0>5}`); the `0` flag alone does not set it.
    fill_set: bool,
    align: Option<i32>,
    zero_pad: bool,
}

impl FmtSpec {
    fn plain() -> Self {
        FmtSpec {
            debug: false,
            radix: None,
            upper: false,
            width: None,
            fill: 32,
            fill_set: false,
            align: None,
            zero_pad: false,
        }
    }

    /// True when the placeholder is a bare `{}` / `{arg}` with no
    /// formatting work to do.
    fn is_plain(&self) -> bool {
        !self.debug
            && self.radix.is_none()
            && !self.upper
            && self.width.is_none()
            && self.fill == 32
            && !self.fill_set
            && self.align.is_none()
            && !self.zero_pad
    }
}

/// One segment of a parsed format string.
#[derive(Debug, Clone, PartialEq, Eq)]
enum FmtSeg {
    Lit(String),
    Hole {
        arg: FmtArgRef,
        spec: FmtSpec,
        /// Raw text between the braces, for diagnostics.
        raw: String,
    },
}

fn fmt_align_code(c: char) -> i32 {
    match c {
        '<' => 0,
        '>' => 1,
        _ => 2,
    }
}

fn fmt_is_ident(s: &str) -> bool {
    let mut it = s.chars();
    match it.next() {
        Some(c) if c.is_ascii_alphabetic() || c == '_' => {}
        _ => return false,
    }
    it.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn fmt_push_lit(lit: &mut String, segs: &mut Vec<FmtSeg>) {
    if !lit.is_empty() {
        segs.push(FmtSeg::Lit(std::mem::take(lit)));
    }
}

/// Parse a Rust format string into literal / placeholder segments.
/// `{{` and `}}` are literal braces; a lone `}` or an unclosed `{`
/// is a loud error (rustc rejects those files too).
fn parse_fmt(fmt: &str, fname: &str) -> RsaResult<Vec<FmtSeg>> {
    let chars: Vec<char> = fmt.chars().collect();
    let mut segs: Vec<FmtSeg> = Vec::new();
    let mut lit = String::new();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '{' => {
                if i + 1 < chars.len() && chars[i + 1] == '{' {
                    lit.push('{');
                    i += 2;
                } else {
                    let mut j = i + 1;
                    let mut inner = String::new();
                    while j < chars.len() && chars[j] != '}' {
                        inner.push(chars[j]);
                        j += 1;
                    }
                    if j >= chars.len() {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': unclosed '{{' in format string \"{fmt}\""
                        )));
                    }
                    fmt_push_lit(&mut lit, &mut segs);
                    segs.push(parse_fmt_hole(&inner, fname)?);
                    i = j + 1;
                }
            }
            '}' => {
                if i + 1 < chars.len() && chars[i + 1] == '}' {
                    lit.push('}');
                    i += 2;
                } else {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': unmatched '}}' in format string \"{fmt}\""
                    )));
                }
            }
            c => {
                lit.push(c);
                i += 1;
            }
        }
    }
    fmt_push_lit(&mut lit, &mut segs);
    Ok(segs)
}

fn parse_fmt_hole(inner: &str, fname: &str) -> RsaResult<FmtSeg> {
    let (arg_part, spec_part) = match inner.find(':') {
        Some(p) => (&inner[..p], Some(&inner[p + 1..])),
        None => (inner, None),
    };
    let arg = if arg_part.is_empty() {
        FmtArgRef::Implicit
    } else if !arg_part.is_empty() && arg_part.chars().all(|c| c.is_ascii_digit()) {
        match arg_part.parse::<usize>() {
            Ok(n) => FmtArgRef::Positional(n),
            Err(_) => {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': positional argument '{{{inner}}}' is out of range"
                )));
            }
        }
    } else if fmt_is_ident(arg_part) {
        FmtArgRef::Named(arg_part.to_string())
    } else {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': invalid format argument '{{{inner}}}'"
        )));
    };
    let spec = match spec_part {
        None => FmtSpec::plain(),
        Some(s) => parse_fmt_spec(s, fname)?,
    };
    Ok(FmtSeg::Hole {
        arg,
        spec,
        raw: inner.to_string(),
    })
}

/// Parse the spec after `:` in a placeholder: `[fill][align]`
/// `[sign][#][0][width][.precision][type]`. Sign, `#` and precision
/// are loud rejections in v1 (registered, not silently ignored);
/// unknown types are too.
fn parse_fmt_spec(s: &str, fname: &str) -> RsaResult<FmtSpec> {
    let mut spec = FmtSpec::plain();
    let ch: Vec<char> = s.chars().collect();
    let mut i = 0;
    if i < ch.len() {
        if matches!(ch[i], '<' | '>' | '^') {
            spec.align = Some(fmt_align_code(ch[i]));
            i += 1;
        } else if i + 1 < ch.len() && matches!(ch[i + 1], '<' | '>' | '^') {
            spec.fill = ch[i] as i32;
            spec.fill_set = true;
            spec.align = Some(fmt_align_code(ch[i + 1]));
            i += 2;
        }
    }
    if i < ch.len() && (ch[i] == '+' || ch[i] == '-') {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': format sign flag '{0}' is not in the v1 slice (registered gap)"
        , ch[i])));
    }
    if i < ch.len() && ch[i] == '#' {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': format alternate form '#' is not in the v1 slice (registered gap)"
        )));
    }
    // An explicit fill character and the numeric sign-aware `0` flag
    // are distinct. The flag overrides fill/alignment for numbers;
    // strings ignore it. Resolve that type-dependent rule below.
    if i < ch.len() && ch[i] == '0' {
        spec.zero_pad = true;
        i += 1;
    }
    let mut w: u64 = 0;
    let mut any = false;
    while i < ch.len() && ch[i].is_ascii_digit() {
        w = w.saturating_mul(10).saturating_add(ch[i] as u64 - '0' as u64);
        any = true;
        i += 1;
    }
    if any {
        spec.width = Some(w);
    }
    if i < ch.len() && ch[i] == '.' {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': format precision is not in the v1 slice (registered gap)"
        )));
    }
    if i < ch.len() {
        match ch[i] {
            'x' => spec.radix = Some(16),
            'X' => {
                spec.radix = Some(16);
                spec.upper = true;
            }
            'b' => spec.radix = Some(2),
            'o' => spec.radix = Some(8),
            '?' => spec.debug = true,
            other => {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': format type '{other}' is not in the v1 slice (registered gap)"
                )));
            }
        }
        i += 1;
    }
    if i != ch.len() {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': unsupported format spec '{{:{s}}}'"
        )));
    }
    Ok(spec)
}

/// Cluster 6 desugar, step 2 (muse 44477/44585): radix/width/Debug.
/// Local-type map: params + `let` annotations + init inference, in
/// statement order. Only what the fmt step needs: int widths for
/// radix/width, String/&str for Debug/padding, Option/Result payloads
/// for the `{:?}` match desugar. Anything unprovable is None — the
/// rewrite loud-rejects specs that need a type it cannot prove.
/// Match bindings and `for` vars get no entry (their element /
/// payload type is not tracked); a width/Debug on one is a loud
/// rejection, not a guess.
fn collect_local_tys(f: &FnItem, cur: &[String], cx: &Cx) -> HashMap<String, String> {
    let mut tys: HashMap<String, String> = HashMap::new();
    for p in &f.params {
        tys.insert(p.name.clone(), norm_ty(&p.ty));
    }
    collect_local_tys_stmts(&f.body, &mut tys, cur, cx);
    tys
}

fn collect_local_tys_stmts(
    stmts: &[Stmt],
    tys: &mut HashMap<String, String>,
    cur: &[String],
    cx: &Cx,
) {
    for st in stmts {
        match st {
            Stmt::Let { name, ty, init, .. } => {
                // Compute the type from the pre-let map (an init may
                // shadow an outer binding of the same name), recurse
                // into the init, then record.
                let t = match ty {
                    Some(t) => Some(norm_ty(t)),
                    None => init.as_ref().and_then(|e| infer_expr_ty(e, tys, cur, cx)),
                };
                if let Some(e) = init {
                    collect_local_tys_expr(e, tys, cur, cx);
                }
                if let Some(t) = t {
                    tys.insert(name.clone(), t);
                }
            }
            Stmt::Return(Some(e)) => collect_local_tys_expr(e, tys, cur, cx),
            Stmt::Expr(e) => collect_local_tys_expr(e, tys, cur, cx),
            Stmt::Assign { target, value } => {
                if let AssignTarget::Path(n) = target {
                    if let Some(t) = infer_expr_ty(value, tys, cur, cx) {
                        tys.insert(n.clone(), t);
                    }
                }
                collect_local_tys_expr(value, tys, cur, cx);
                match target {
                    AssignTarget::Field { recv, .. } => {
                        collect_local_tys_expr(recv, tys, cur, cx)
                    }
                    AssignTarget::Index { recv, idx } => {
                        collect_local_tys_expr(recv, tys, cur, cx);
                        collect_local_tys_expr(idx, tys, cur, cx);
                    }
                    AssignTarget::Deref(x) => collect_local_tys_expr(x, tys, cur, cx),
                    AssignTarget::Path(_) => {}
                }
            }
            _ => {}
        }
    }
}

fn collect_local_tys_expr(
    e: &Expr,
    tys: &mut HashMap<String, String>,
    cur: &[String],
    cx: &Cx,
) {
    match e {
        Expr::Call { func, args, .. } | Expr::MethodCall { recv: func, args, .. } => {
            collect_local_tys_expr(func, tys, cur, cx);
            for a in args {
                collect_local_tys_expr(a, tys, cur, cx);
            }
        }
        Expr::Binary(_, l, r) | Expr::Index { recv: l, idx: r } | Expr::Range(l, r) => {
            collect_local_tys_expr(l, tys, cur, cx);
            collect_local_tys_expr(r, tys, cur, cx);
        }
        Expr::Unary(_, x)
        | Expr::Deref(x)
        | Expr::Ref { inner: x, .. }
        | Expr::Field { recv: x, .. }
        | Expr::Cast(x, _)
        | Expr::Try(x) => {
            collect_local_tys_expr(x, tys, cur, cx);
        }
        Expr::Block(stmts) => collect_local_tys_stmts(stmts, tys, cur, cx),
        Expr::If { cond, then, els } => {
            collect_local_tys_expr(cond, tys, cur, cx);
            collect_local_tys_stmts(then, tys, cur, cx);
            if let Some(els) = els {
                collect_local_tys_expr(els, tys, cur, cx);
            }
        }
        Expr::While { cond, body } => {
            collect_local_tys_expr(cond, tys, cur, cx);
            collect_local_tys_stmts(body, tys, cur, cx);
        }
        Expr::For { iter, body, .. } => {
            collect_local_tys_expr(iter, tys, cur, cx);
            collect_local_tys_stmts(body, tys, cur, cx);
        }
        Expr::Loop(stmts) => collect_local_tys_stmts(stmts, tys, cur, cx),
        Expr::Match { scrutinee, arms } => {
            collect_local_tys_expr(scrutinee, tys, cur, cx);
            for arm in arms {
                collect_local_tys_stmts(&arm.stmts, tys, cur, cx);
                if let Some(t) = &arm.tail {
                    collect_local_tys_expr(t, tys, cur, cx);
                }
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_local_tys_expr(v, tys, cur, cx);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                collect_local_tys_expr(a, tys, cur, cx);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for x in es {
                collect_local_tys_expr(x, tys, cur, cx);
            }
        }
        _ => {}
    }
}

/// The type of an int literal, from its suffix (`255i32` -> `i32`);
/// unsuffixed literals are `i32`.
fn int_lit_ty(s: &str) -> String {
    for suf in [
        "i8", "i16", "i32", "i64", "isize", "u8", "u16", "u32", "u64", "usize",
    ] {
        if let Some(n) = s.strip_suffix(suf) {
            if !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) {
                return suf.to_string();
            }
        }
    }
    "i32".to_string()
}

/// Strip a Rust int suffix (`255i32` -> `255`); SLA has no suffixed
/// literals, so helper-call arguments must go through bare digits.
fn strip_int_suffix(s: &str) -> &str {
    for suf in [
        "i8", "i16", "i32", "i64", "isize", "u8", "u16", "u32", "u64", "usize",
    ] {
        if let Some(n) = s.strip_suffix(suf) {
            if !n.is_empty() && n.chars().all(|c| c.is_ascii_digit()) {
                return n;
            }
        }
    }
    s
}

/// (signed, bits) for an integer type, or None.
pub(crate) fn int_ty_info(ty: &str) -> Option<(bool, u32)> {
    Some(match norm_ty(ty).as_str() {
        "i8" => (true, 8),
        "i16" => (true, 16),
        "i32" => (true, 32),
        "i64" => (true, 64),
        "isize" => (true, 64),
        "u8" => (false, 8),
        "u16" => (false, 16),
        "u32" => (false, 32),
        "u64" => (false, 64),
        "usize" => (false, 64),
        _ => return None,
    })
}

/// Infer an expression's type from the local-type map (params, lets,
/// and the shapes above). Returns None when it cannot be proven.
fn infer_expr_ty(
    e: &Expr,
    tys: &HashMap<String, String>,
    cur: &[String],
    cx: &Cx,
) -> Option<String> {
    match e {
        Expr::Int(s) => Some(int_lit_ty(s)),
        Expr::Str(_) => Some("&str".to_string()),
        Expr::Char(_) => Some("char".to_string()),
        Expr::Bool(_) => Some("bool".to_string()),
        Expr::Path(p) => tys.get(p).cloned(),
        Expr::Cast(_, ty) => Some(norm_ty(ty)),
        Expr::Call { func, args, .. } => {
            if let Expr::Path(p) = func.as_ref() {
                if p == "String::new" && args.is_empty() {
                    return Some("String".to_string());
                }
                if p == "String::from" && args.len() == 1 {
                    return Some("String".to_string());
                }
                if p == "Some" && args.len() == 1 {
                    let inner = infer_expr_ty(&args[0], tys, cur, cx)?;
                    return Some(format!("Option<{inner}>"));
                }
                if p == "Ok" || p == "Err" {
                    // The other side's type is unprovable here.
                    return None;
                }
                if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                    if let Some(Some(ret)) = cx.fn_ret(&mangled) {
                        return Some(norm_ty(&ret));
                    }
                }
            }
            None
        }
        Expr::MethodCall { recv, name, .. } => match name.as_str() {
            "to_string" => {
                let is_int = infer_expr_ty(recv, tys, cur, cx)
                    .is_some_and(|t| ty_is_int(&t))
                    || expr_is_int(recv, cur, cx);
                if is_int {
                    Some("String".to_string())
                } else {
                    None
                }
            }
            "len" => Some("usize".to_string()),
            _ => None,
        },
        Expr::BuiltinPrint { name, .. } if is_format_builtin(name) => {
            Some("String".to_string())
        }
        Expr::Ref { inner, .. } => {
            let t = infer_expr_ty(inner, tys, cur, cx)?;
            Some(format!("&{t}"))
        }
        Expr::Deref(inner) => {
            let t = infer_expr_ty(inner, tys, cur, cx)?;
            norm_ty(&t).strip_prefix('&').map(|s| s.to_string())
        }
        Expr::Binary(op, l, r) => {
            if matches!(op.as_str(), "+" | "-" | "*" | "/" | "%") {
                let lt = infer_expr_ty(l, tys, cur, cx)?;
                let rt = infer_expr_ty(r, tys, cur, cx)?;
                if ty_is_int(&lt) && ty_is_int(&rt) {
                    Some(lt)
                } else {
                    None
                }
            } else {
                None
            }
        }
        Expr::Unary(op, inner) => {
            if op == "-" {
                let t = infer_expr_ty(inner, tys, cur, cx)?;
                if ty_is_int(&t) {
                    Some(t)
                } else {
                    None
                }
            } else {
                None
            }
        }
        _ => None,
    }
}

/// A call to a fmt helper, by bare name (lowered by the
/// `rsa_fmt_*` arms in `lower_expr`).
fn fmt_call(name: &str, args: Vec<Expr>) -> Expr {
    Expr::Call {
        func: Box::new(Expr::Path(name.to_string())),
        ty_args: Vec::new(),
        args,
    }
}

/// `format!("{}", e)` — a non-moving copy of a String/Str value
/// (probed: SLA format! does not move String locals). Every
/// String-typed argument to a by-value helper goes through one:
/// SLA enforces UseAfterMove on by-value String arguments, so a
/// bare local would be unusable after the call.
fn fmt_copy(e: Expr) -> Expr {
    Expr::BuiltinPrint {
        name: "format".to_string(),
        args: vec![Expr::Str("{}".to_string()), e],
    }
}

/// The value argument of `rsa_fmt_int_base`: the expression cast to
/// `i64` (suffixes stripped first). Known limitation (registered):
/// u64/usize values above i64::MAX mis-render through the cast.
fn fmt_int_arg(arg: Expr) -> Expr {
    let arg = match &arg {
        Expr::Int(s) => Expr::Int(strip_int_suffix(s).to_string()),
        _ => arg,
    };
    Expr::Cast(Box::new(arg), "i64".to_string())
}

/// Resolve (width, fill, align, sign-aware zero) for the helpers. An
/// explicit `0` fill is just another character, even on negative numbers.
/// The independent numeric `0` flag overrides both fill and alignment;
/// only it may put zeros after a sign. Text ignores the numeric flag.
fn fmt_pad_params(spec: &FmtSpec, for_number: bool) -> (u64, i32, i32, bool) {
    let width = spec.width.unwrap_or(0);
    if for_number && spec.zero_pad {
        (width, b'0' as i32, 1, true)
    } else {
        (width, spec.fill, spec.align.unwrap_or(if for_number { 1 } else { 0 }), false)
    }
}

/// Build the `{:?}` rendering of `arg` (known type `ty`) as an
/// expression producing a String. Ints/bools render as Display;
/// strings go through `rsa_debug_string` (of a non-moving copy);
/// Option/Result become a match over the payload's own Debug form.
/// Anything else is a loud rejection.
fn fmt_debug_expr(arg: Expr, ty: &str, fname: &str) -> RsaResult<Expr> {
    let t = norm_ty(ty);
    if ty_is_int(&t) || t == "bool" {
        return Ok(arg);
    }
    if ty_is_str_like(&t) {
        return Ok(fmt_call("rsa_debug_string", vec![fmt_copy(arg)]));
    }
    if t == "char" {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': `{{:?}}` on char is not in the v1 slice (registered gap)"
        )));
    }
    if let Some((base, args)) = split_generic(&t) {
        if base == "Option" && args.len() == 1 {
            let inner_ty = args[0].clone();
            let v = Expr::Path("__fmt_v".to_string());
            let some_tail = Expr::BuiltinPrint {
                name: "format".to_string(),
                args: vec![
                    Expr::Str("Some({})".to_string()),
                    fmt_debug_expr(v, &inner_ty, fname)?,
                ],
            };
            let none_tail = Expr::BuiltinPrint {
                name: "format".to_string(),
                args: vec![Expr::Str("None".to_string())],
            };
            return Ok(Expr::Match {
                scrutinee: Box::new(arg),
                arms: vec![
                    MatchArm {
                        if_let: None,
                        pattern: Pattern::Variant {
                            path: "Some".to_string(),
                            bindings: vec!["__fmt_v".to_string()],
                        },
                        stmts: vec![],
                        tail: Some(some_tail),
                    },
                    MatchArm {
                        if_let: None,
                        pattern: Pattern::Variant {
                            path: "None".to_string(),
                            bindings: vec![],
                        },
                        stmts: vec![],
                        tail: Some(none_tail),
                    },
                ],
            });
        }
        if base == "Result" && args.len() == 2 {
            let ok_ty = args[0].clone();
            let err_ty = args[1].clone();
            let ok_tail = Expr::BuiltinPrint {
                name: "format".to_string(),
                args: vec![
                    Expr::Str("Ok({})".to_string()),
                    fmt_debug_expr(Expr::Path("__fmt_v".to_string()), &ok_ty, fname)?,
                ],
            };
            let err_tail = Expr::BuiltinPrint {
                name: "format".to_string(),
                args: vec![
                    Expr::Str("Err({})".to_string()),
                    fmt_debug_expr(Expr::Path("__fmt_e".to_string()), &err_ty, fname)?,
                ],
            };
            return Ok(Expr::Match {
                scrutinee: Box::new(arg),
                arms: vec![
                    MatchArm {
                        if_let: None,
                        pattern: Pattern::Variant {
                            path: "Ok".to_string(),
                            bindings: vec!["__fmt_v".to_string()],
                        },
                        stmts: vec![],
                        tail: Some(ok_tail),
                    },
                    MatchArm {
                        if_let: None,
                        pattern: Pattern::Variant {
                            path: "Err".to_string(),
                            bindings: vec!["__fmt_e".to_string()],
                        },
                        stmts: vec![],
                        tail: Some(err_tail),
                    },
                ],
            });
        }
    }
    Err(RsaError::lower(format!(
        "in fn '{fname}': `{{:?}}` on type '{t}' is not in the v1 slice (only ints, bools, strings, Option and Result of those)"
    )))
}

/// Cluster 6 desugar (muse 44477/44585): rewrite every println!/
/// format! in the fn body (post-order, so nested format strings are
/// simplified first).
fn desugar_fmt(f: &mut FnItem, fname: &str, cur: &[String], cx: &Cx) -> RsaResult<()> {
    let mut names = FmtNames { taken: collect_locals(f), next: 0 };
    let mut scope = FmtScope::default();
    for param in &f.params {
        scope.bind(&param.name, Some(norm_ty(&param.ty)));
    }
    desugar_fmt_stmts(&mut f.body, fname, &mut names, &mut scope, cur, cx)
}

/// Unlike the broader lowering type census, formatting must not pick up a
/// later binding of the same spelling. Distinguish in-scope but unproven
/// bindings, since plain named captures do not require a proven type.
#[derive(Clone, Default)]
struct FmtScope {
    locals: HashSet<String>,
    tys: HashMap<String, String>,
}

impl FmtScope {
    fn bind(&mut self, name: &str, ty: Option<String>) {
        self.locals.insert(name.to_string());
        if let Some(ty) = ty {
            self.tys.insert(name.to_string(), ty);
        } else {
            self.tys.remove(name);
        }
    }
}

fn desugar_fmt_stmts(
    stmts: &mut [Stmt],
    fname: &str,
    names: &mut FmtNames,
    scope: &mut FmtScope,
    cur: &[String],
    cx: &Cx,
) -> RsaResult<()> {
    for st in stmts {
        match st {
            Stmt::Let { name, ty, init, .. } => {
                let binding_ty = ty.as_deref().map(norm_ty).or_else(|| {
                    infer_expr_ty(init.as_ref()?, &scope.tys, cur, cx)
                });
                if let Some(expr) = init {
                    desugar_fmt_expr(expr, fname, names, scope, cur, cx)?;
                }
                scope.bind(name, binding_ty);
            }
            Stmt::Return(Some(e)) => desugar_fmt_expr(e, fname, names, scope, cur, cx)?,
            Stmt::Expr(Expr::BuiltinPrint { name, args }) if name == "print" => {
                for arg in args.iter_mut() {
                    desugar_fmt_expr(arg, fname, names, scope, cur, cx)?;
                }
                let value = rewrite_print("format", std::mem::take(args), fname, names, scope, cur, cx)?;
                *name = PRINT_FORMATTED.to_string();
                args.push(value);
            }
            Stmt::Expr(e) => desugar_fmt_expr(e, fname, names, scope, cur, cx)?,
            Stmt::Assign { target, value } => {
                desugar_fmt_expr(value, fname, names, scope, cur, cx)?;
                match target {
                    AssignTarget::Field { recv, .. } => {
                        desugar_fmt_expr(recv, fname, names, scope, cur, cx)?
                    }
                    AssignTarget::Index { recv, idx } => {
                        desugar_fmt_expr(recv, fname, names, scope, cur, cx)?;
                        desugar_fmt_expr(idx, fname, names, scope, cur, cx)?;
                    }
                    AssignTarget::Deref(x) => {
                        desugar_fmt_expr(x, fname, names, scope, cur, cx)?
                    }
                    AssignTarget::Path(name) => {
                        if scope.locals.contains(name) && !scope.tys.contains_key(name) {
                            let ty = infer_expr_ty(value, &scope.tys, cur, cx);
                            scope.bind(name, ty);
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(())
}

fn desugar_fmt_expr(
    e: &mut Expr,
    fname: &str,
    names: &mut FmtNames,
    scope: &FmtScope,
    cur: &[String],
    cx: &Cx,
) -> RsaResult<()> {
    match e {
        Expr::BuiltinPrint { name, args } if name == SCALAR_STATEMENT_SCOPE => {
            let [Expr::Block(stmts)] = args.as_mut_slice() else {
                return Err(RsaError::lower("invalid checked scalar statement block"));
            };
            for stmt in stmts.iter() {
                if let Stmt::Expr(Expr::BuiltinPrint { name, args }) = stmt {
                    let Some(Expr::Str(fmt)) = args.first() else {
                        return Err(RsaError::lower("invalid checked scalar statement block format"));
                    };
                    if name != "println" || parse_fmt(fmt, fname)?.iter().any(|seg| match seg {
                        FmtSeg::Hole { arg, spec, .. } => matches!(arg, FmtArgRef::Named(_)) || !spec.is_plain(),
                        FmtSeg::Lit(_) => false,
                    }) {
                        // A named capture could silently pick the
                        // same-spelled outer source name rather than
                        // the new block's hygienic local.
                        return Err(RsaError::lower(
                            "scalar statement block supports only plain positional println! formats",
                        ));
                    }
                }
            }
            desugar_fmt_stmts(stmts, fname, names, &mut scope.clone(), cur, cx)?;
        }
        Expr::Call { func, args, .. } => {
            desugar_fmt_expr(func, fname, names, scope, cur, cx)?;
            for a in args.iter_mut() {
                desugar_fmt_expr(a, fname, names, scope, cur, cx)?;
            }
        }
        Expr::MethodCall { recv, args, .. } => {
            desugar_fmt_expr(recv, fname, names, scope, cur, cx)?;
            for a in args.iter_mut() {
                desugar_fmt_expr(a, fname, names, scope, cur, cx)?;
            }
        }
        Expr::Binary(_, l, r) | Expr::Index { recv: l, idx: r } | Expr::Range(l, r) => {
            desugar_fmt_expr(l, fname, names, scope, cur, cx)?;
            desugar_fmt_expr(r, fname, names, scope, cur, cx)?;
        }
        Expr::Unary(_, x)
        | Expr::Deref(x)
        | Expr::Ref { inner: x, .. }
        | Expr::Field { recv: x, .. }
        | Expr::Cast(x, _)
        | Expr::Try(x) => {
            desugar_fmt_expr(x, fname, names, scope, cur, cx)?;
        }
        Expr::Block(stmts) => desugar_fmt_stmts(stmts, fname, names, &mut scope.clone(), cur, cx)?,
        Expr::If { cond, then, els } => {
            desugar_fmt_expr(cond, fname, names, scope, cur, cx)?;
            desugar_fmt_stmts(then, fname, names, &mut scope.clone(), cur, cx)?;
            if let Some(els) = els {
                desugar_fmt_expr(els, fname, names, scope, cur, cx)?;
            }
        }
        Expr::While { cond, body } => {
            desugar_fmt_expr(cond, fname, names, scope, cur, cx)?;
            desugar_fmt_stmts(body, fname, names, &mut scope.clone(), cur, cx)?;
        }
        Expr::For { var, iter, body, .. } => {
            desugar_fmt_expr(iter, fname, names, scope, cur, cx)?;
            let mut body_scope = scope.clone();
            // This narrow pass does not prove iterator element types;
            // a loop variable still shadows any same-spelled outer local.
            body_scope.bind(var, None);
            desugar_fmt_stmts(body, fname, names, &mut body_scope, cur, cx)?;
        }
        Expr::Loop(stmts) => desugar_fmt_stmts(stmts, fname, names, &mut scope.clone(), cur, cx)?,
        Expr::Match { scrutinee, arms } => {
            desugar_fmt_expr(scrutinee, fname, names, scope, cur, cx)?;
            let scalar_option = arms.first().is_some_and(|a| a.if_let == Some(IfLetKind::ScalarOption));
            for arm in arms {
                let mut arm_scope = scope.clone();
                if let Pattern::Variant { bindings, .. } = &arm.pattern {
                    for binding in bindings {
                        arm_scope.bind(binding, None);
                    }
                }
                if scalar_option {
                    for stmt in &arm.stmts {
                        if let Stmt::Expr(Expr::BuiltinPrint { args, .. }) = stmt {
                            let Some(Expr::Str(fmt)) = args.first() else {
                                return Err(RsaError::lower("invalid scalar Option if let format"));
                            };
                            if parse_fmt(fmt, fname)?.iter().any(|seg| match seg {
                                FmtSeg::Hole { arg, spec, .. } => !matches!(arg, FmtArgRef::Implicit) || !spec.is_plain(),
                                FmtSeg::Lit(_) => false,
                            }) {
                                // No implicit capture of an original
                                // spelling that was renamed in this arm,
                                // or introduced argument-order temporaries.
                                return Err(RsaError::lower(
                                    "scalar Option if let supports only plain implicit positional println! formats",
                                ));
                            }
                        }
                    }
                }
                desugar_fmt_stmts(&mut arm.stmts, fname, names, &mut arm_scope, cur, cx)?;
                if let Some(t) = arm.tail.as_mut() {
                    desugar_fmt_expr(t, fname, names, &arm_scope, cur, cx)?;
                }
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields.iter_mut() {
                desugar_fmt_expr(v, fname, names, scope, cur, cx)?;
            }
        }
        Expr::BuiltinPrint { name, args } => {
            for a in args.iter_mut() {
                desugar_fmt_expr(a, fname, names, scope, cur, cx)?;
            }
            if name == "println" || name == "format" {
                let nm = name.clone();
                let old_args = std::mem::take(args);
                *e = rewrite_print(&nm, old_args, fname, names, scope, cur, cx)?;
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for x in es.iter_mut() {
                desugar_fmt_expr(x, fname, names, scope, cur, cx)?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Unique temporary names within the function, including user locals,
/// parameters and pattern bindings. Reserve fresh names for every site.
struct FmtNames {
    taken: HashSet<String>,
    next: usize,
}

impl FmtNames {
    fn argument(&mut self) -> String {
        loop {
            let name = format!("__rsa_fmt_arg_{}", self.next);
            self.next += 1;
            if self.taken.insert(name.clone()) {
                return name;
            }
        }
    }
}

fn fmt_literal(arg: &Expr) -> bool {
    matches!(arg, Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_))
}

/// Resolve source argument uses before constructing any render expressions.
/// A hole can read a binding repeatedly, but can never re-run its initializer.
fn rewrite_print(
    name: &str,
    args: Vec<Expr>,
    fname: &str,
    names: &mut FmtNames,
    scope: &FmtScope,
    cur: &[String],
    cx: &Cx,
) -> RsaResult<Expr> {
    let fmt = match args.first() {
        Some(Expr::Str(s)) => s,
        _ => {
            return Ok(Expr::BuiltinPrint {
                name: name.to_string(),
                args,
            });
        }
    };
    let segs = parse_fmt(fmt, fname)?;
    let rest = &args[1..];
    let mut implicit = 0;
    let mut used = vec![false; rest.len()];
    let mut order = Vec::new();
    let mut slots = Vec::with_capacity(segs.len());
    for seg in &segs {
        let slot = match seg {
            FmtSeg::Hole { arg: FmtArgRef::Implicit, .. } => {
                let i = implicit;
                implicit += 1;
                if i >= rest.len() {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': not enough arguments for format string \"{fmt}\" (placeholder needs argument {i})"
                    )));
                }
                Some(i)
            }
            FmtSeg::Hole { arg: FmtArgRef::Positional(i), .. } => {
                if *i >= rest.len() {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': format string \"{fmt}\" refers to argument {i}, but only {} were given",
                        rest.len()
                    )));
                }
                Some(*i)
            }
            _ => None,
        };
        if let Some(i) = slot {
            used[i] = true;
            order.push(i);
        }
        slots.push(slot);
    }
    if let Some(i) = used.iter().position(|used| !used) {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': argument never used (index {i}) in format string \"{fmt}\""
        )));
    }

    // Ordinary one-to-one positional formatting is already in evaluation
    // order. Literal-only reordering/reuse is also observationally inert.
    let sequence = !order.iter().copied().eq(0..rest.len())
        && rest.iter().any(|arg| !fmt_literal(arg));

    let mut setup = Vec::new();
    let mut render_tys = std::borrow::Cow::Borrowed(&scope.tys);
    let mut values = Vec::with_capacity(rest.len());
    for (i, arg) in args.into_iter().skip(1).enumerate() {
        if !sequence || fmt_literal(&arg) {
            values.push(arg);
            continue;
        }
        let ty = infer_expr_ty(&arg, &scope.tys, cur, cx)
            .map(|ty| expand_alias_ty(&ty, cur, cx))
            .filter(|ty| int_ty_info(ty).is_some() || matches!(ty.as_str(), "bool" | "char") || ty_is_str_like(ty))
            .ok_or_else(|| RsaError::lower(format!(
                "in fn '{fname}': reordered or repeated format argument {i} needs a proven scalar or string type; bind it with a supported type annotation"
            )))?;
        let temp = names.argument();
        // Rust formatting reads a String without moving it out of its
        // source binding. Use a rendering copy when saving string bytes;
        // scalars can be captured as-is. The copy's input runs only once.
        let init = if ty_is_str_like(&ty) { fmt_copy(arg) } else { arg };
        render_tys.to_mut().insert(temp.clone(), ty);
        setup.push(Stmt::Let {
            name: temp.clone(),
            mutable: false,
            ty: None,
            init: Some(init),
        });
        values.push(Expr::Path(temp));
    }

    let mut out_fmt = String::new();
    let mut out_args = Vec::new();
    for (seg, slot) in segs.iter().zip(slots) {
        match seg {
            FmtSeg::Lit(text) => {
                for c in text.chars() {
                    if c == '{' || c == '}' {
                        out_fmt.push_str("{}");
                        out_args.push(Expr::Str(c.to_string()));
                    } else {
                        out_fmt.push(c);
                    }
                }
            }
            FmtSeg::Hole { arg, spec, raw } => {
                let value = if let Some(i) = slot {
                    values[i].clone()
                } else if let FmtArgRef::Named(nm) = arg {
                    if !scope.locals.contains(nm) {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': named format argument '{{{nm}}}' is not a local in scope"
                        )));
                    }
                    Expr::Path(nm.clone())
                } else {
                    unreachable!("positional format hole has no resolved slot");
                };
                out_args.push(rewrite_hole(value, spec, raw, fname, &render_tys, cur, cx)?);
                out_fmt.push_str("{}");
            }
        }
    }
    let mut fmt_args = Vec::with_capacity(out_args.len() + 1);
    fmt_args.push(Expr::Str(out_fmt));
    fmt_args.extend(out_args);
    let mut inner = Expr::BuiltinPrint {
        name: "format".to_string(),
        args: fmt_args,
    };
    if !setup.is_empty() {
        inner = scoped_value(ORDERED_FORMAT, setup, inner);
    }
    if name == "println" {
        Ok(Expr::BuiltinPrint {
            name: "println".to_string(),
            args: vec![Expr::Str("{}".to_string()), inner],
        })
    } else {
        Ok(inner)
    }
}

fn scoped_value(name: &str, mut setup: Vec<Stmt>, value: Expr) -> Expr {
    setup.push(Stmt::Expr(value));
    Expr::BuiltinPrint {
        name: name.to_string(),
        args: vec![Expr::Block(setup)],
    }
}

/// Rewrite one placeholder's argument: plain `{}` passes through
/// (except Display on a proven Option/Result, which Rust rejects);
/// `{:?}` builds the Debug rendering (a match for Option/Result);
/// a radix builds an `rsa_fmt_int_base` call; a width builds an
/// `rsa_fmt_int_base` (base 10) or `rsa_fmt_pad_string` call.
fn rewrite_hole(
    arg: Expr,
    spec: &FmtSpec,
    raw: &str,
    fname: &str,
    tys: &HashMap<String, String>,
    cur: &[String],
    cx: &Cx,
) -> RsaResult<Expr> {
    if spec.is_plain() {
        if let Some(t) = infer_expr_ty(&arg, tys, cur, cx) {
            // Cluster 8 (muse 44846): SLA has no char type or
            // literal (probed: q_char.sla), so a char keeps its
            // integer code internally and is rendered as a 1-char
            // Str here, via `str_from_rune` (str.sla).
            if norm_ty(&t) == "char" {
                return Ok(fmt_call("str_from_rune", vec![arg]));
            }
            if let Some((base, _)) = split_generic(&norm_ty(&t)) {
                if base == "Option" || base == "Result" {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `{{}}` on type '{t}' is not in the v1 slice (Display is not implemented for Option/Result; use `{{:?}}`)"
                    )));
                }
            }
        }
        return Ok(arg);
    }
    let ty = infer_expr_ty(&arg, tys, cur, cx).ok_or_else(|| {
        RsaError::lower(format!(
            "in fn '{fname}': format placeholder '{{{raw}}}' needs a provable argument type (bind the argument to a `let` with an annotation first)"
        ))
    })?;
    let t = norm_ty(&ty);
    if spec.debug {
        let dbg = fmt_debug_expr(arg, &t, fname)?;
        if spec.width.is_some() {
            let (w, fill, align, _) = fmt_pad_params(spec, false);
            return Ok(fmt_call(
                "rsa_fmt_pad_string",
                vec![
                    fmt_copy(dbg),
                    Expr::Int(w.to_string()),
                    Expr::Int(fill.to_string()),
                    Expr::Int(align.to_string()),
                ],
            ));
        }
        return Ok(dbg);
    }
    if let Some(base) = spec.radix {
        let (_, bits) = int_ty_info(&t).ok_or_else(|| {
            RsaError::lower(format!(
                "in fn '{fname}': radix format '{{{raw}}}' needs an integer argument (got '{t}')"
            ))
        })?;
        // Two's-complement digit counts (probed against rustc 1.75):
        // hex = bits/4, binary = bits, octal = ceil(bits/3).
        let digits: i64 = match base {
            16 => (bits / 4) as i64,
            2 => bits as i64,
            8 => ((bits + 2) / 3) as i64,
            _ => unreachable!(),
        };
        let (w, fill, align, sign_aware_zero) = fmt_pad_params(spec, true);
        return Ok(fmt_call(
            "rsa_fmt_int_base",
            vec![
                fmt_int_arg(arg),
                Expr::Int(base.to_string()),
                Expr::Int(digits.to_string()),
                Expr::Bool(spec.upper),
                Expr::Int(w.to_string()),
                Expr::Int(fill.to_string()),
                Expr::Int(align.to_string()),
                Expr::Bool(sign_aware_zero),
            ],
        ));
    }
    // Width / fill / align with no radix and no debug.
    if int_ty_info(&t).is_some() {
        let (w, fill, align, sign_aware_zero) = fmt_pad_params(spec, true);
        return Ok(fmt_call(
            "rsa_fmt_int_base",
            vec![
                fmt_int_arg(arg),
                Expr::Int("10".to_string()),
                Expr::Int("0".to_string()),
                Expr::Bool(false),
                Expr::Int(w.to_string()),
                Expr::Int(fill.to_string()),
                Expr::Int(align.to_string()),
                Expr::Bool(sign_aware_zero),
            ],
        ));
    }
    if ty_is_str_like(&t) || t == "bool" || t == "char" {
        let (w, fill, align, _) = fmt_pad_params(spec, false);
        // Cluster 8 (muse 44846): a char pads like a string, after
        // the `str_from_rune` rendering (see the plain branch).
        let arg = if t == "char" {
            fmt_copy(fmt_call("str_from_rune", vec![arg]))
        } else {
            fmt_copy(arg)
        };
        return Ok(fmt_call(
            "rsa_fmt_pad_string",
            vec![
                arg,
                Expr::Int(w.to_string()),
                Expr::Int(fill.to_string()),
                Expr::Int(align.to_string()),
            ],
        ));
    }
    Err(RsaError::lower(format!(
        "in fn '{fname}': width format '{{{raw}}}' on type '{t}' is not in the v1 slice (only ints, bools and strings)"
    )))
}

fn lower_fn(f: &FnItem, mangled: &str, cur: &[String], cx: &Cx) -> RsaResult<String> {
    let ctx = format!("fn '{mangled}'");
    // Match only source unit signatures, not every type that happens
    // to lower to i32 (or cannot be mapped at all).
    let source_unit = source_unit_return(f.ret.as_deref());
    if source_unit && mangled == "main" && !f.params.is_empty() {
        return Err(RsaError::lower(
            "ordinary Rust `main` must not declare parameters (rustc E0580)",
        ));
    }
    if !f.generics.is_empty() {
        return Err(RsaError::lower(format!(
            "in fn '{mangled}': generic fn without a turbofish instantiation or an inferable plain call is not in the D11 Step 4 subset (instantiate it with f::<T>(...) in the same module, or call it with arguments whose types determine its type parameters)"
        )));
    }
    // S05 fix (muse 34483): hoist `format!` results out of
    // Str-expectation positions before lowering, so the view is taken
    // of a temp local and the value is evaluated exactly once.
    let mut f_owned = f.clone();
    // Cluster 6 (muse 44477/44585): println!/format! desugar — build the string with format! first, then one println!("{}", built).
    desugar_fmt(&mut f_owned, mangled, cur, cx)?;
    hoist_str_views(&mut f_owned, cur, cx);
    // Cluster 1 (muse 43632, clxvii): borrow/move check (E0382 /
    // E0505 / E0506 / E0502) on the hoisted body, before the borrow
    // desugar — it is the only pass that knows the split / collect /
    // derived / for holder kinds. typeck runs inside it, so it must
    // see the ORIGINAL arithmetic: its constant-zero-divisor,
    // negative-to-unsigned and literal-overflow rejects fire on the
    // pre-desugar shapes (the transitional cluster 7 order ran the
    // arith desugar first and silently disabled all three — 16 lib
    // failures on 2026-12-10).
    crate::moveck::check_fn(&f_owned, mangled, cur, cx)?;
    // Release-profile integer width, shift/bitwise, and div/rem guards.
    // Runs after desugar_fmt (whose type
    // inference must see the original expressions) and after the
    // borrow/move check (typeck must see the original arithmetic —
    // see above), and before the borrow desugar (which sees the
    // final AST).
    crate::typeck::arithmetic::desugar(&mut f_owned, mangled, cur, cx)?;
    // M4: borrow desugar + P07/P08 checks (B desugar: shared `&` by
    // last-use minimal scope via `!r;` release; `&mut` field / index
    // borrows via the ref_field_cell_ty cell; shared `&v[i]` with a
    // bounds guard). Runs on the hoisted body, so S05 temps are
    // ordinary locals downstream.
    let str_kinds = collect_local_strs(&f_owned, cur, cx);
    desugar_borrows(&mut f_owned, mangled, cur, cx, &str_kinds)?;
    let f = &f_owned;
    if let Some(floats) = cx.f64_locals.get(mangled) {
        floats.check_formatted(f, mangled)?;
    }
    let mut locals = collect_locals(f);
    if let Some(local) = cx.fixed_scalar_locals.get(mangled) {
        local.verify_use_closure(f, true)?;
        locals.remove(&local.name);
    }
    let maybe_item_call = cx.local_item_call(cur, &f.name);
    let (body, direct_call) = if let Some(call) = maybe_item_call {
        let args = call.checked_args(&f.body)?;
        if args.len() != call.arity() {
            return Err(RsaError::lower("checked local function item call changed its argument count"));
        }
        locals.remove(&call.binding);
        (&f.body[..f.body.len() - 2], Some((call, args)))
    } else {
        (f.body.as_slice(), None)
    };
    // S07 fix: which locals the frontend can prove are strings.
    let local_strs = collect_local_strs(f, cur, cx);
    let mut s = String::new();
    s.push_str("fn ");
    s.push_str(mangled);
    s.push('(');
    for (i, p) in f.params.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        s.push_str(&p.name);
        s.push_str(": ");
        s.push_str(&map_ty(&p.ty, &ctx, cur, cx)?);
    }
    s.push(')');
    // Omitted or directly spelled `()` returns use the existing i32
    // unit convention (main exits 0; other callers ignore the value).
    let ret_ty = match &f.ret {
        Some(r) if !source_unit => map_ty(r, &ctx, cur, cx)?,
        _ => "i32".to_string(),
    };
    s.push_str(" -> ");
    s.push_str(&ret_ty);
    // D10 Step 4 (muse 38375, 4a/4b + Q1=A): emit the `-> &T[p]`
    // borrow annotation only when the summary pins the returned borrow
    // to a single parameter AND the mapped return type is one of the
    // Zig v1 contract forms (`&[u8]` / `&ptr`). Scalar borrows
    // (`&i32`, `&Pair`, ...) and `Str` returns stay bare.
    if let Some(ann) = ret_borrow_annotation(f, mangled, &ret_ty, cx) {
        s.push_str(&ann);
    }
    s.push_str(" {\n");
    let in_main = mangled == "main";
    let mut end_after_return = None;
    let ordered = cx.ordered_named_locals.get(mangled);
    let mut ordered_names = ordered.map(|_| {
        let mut taken = collect_locals(f);
        taken.extend(cx.items.values().map(|item| item.mangled.clone()));
        taken.extend(cx.external_fn_params.keys().cloned());
        (taken, 0usize)
    });
    let mut ordered_seen = HashSet::new();
    for (index, stmt) in body.iter().enumerate() {
        let staged = if let Stmt::Let { name, .. } = stmt {
            if ordered.is_some_and(|names| names.contains(name)) {
                if !ordered_seen.insert(name.as_str()) {
                    return Err(RsaError::lower("ordered struct local no longer has one declaration"));
                }
                let Some(names) = ordered_names.as_mut() else {
                    return Err(RsaError::lower("ordered struct local lost its scalar temporary names"));
                };
                Some(lower_ordered_named_local(stmt, names, in_main, &ret_ty, mangled,
                    cur, &locals, &local_strs, cx)?)
            } else {
                None
            }
        } else {
            None
        };
        if let Some(staged) = staged {
            s.push_str(&staged);
        } else if let Some(plan) = pop_string::prove(stmt, &body[..index], f, cur, cx, &locals) {
            s.push_str(&plan.lower(in_main, &ret_ty, mangled, cur, &locals, &local_strs, cx)?);
        } else {
            s.push_str(&lower_stmt(stmt, 1, in_main, &ret_ty, mangled, cur, &locals, &local_strs, cx)?);
        }
        if source_unit
            && f.closed_dead_tail
            && end_after_return.is_none()
            && matches!(stmt, Stmt::Return(None))
        {
            end_after_return = Some(s.len());
        }
    }
    if ordered.is_some_and(|names| names.len() != ordered_seen.len()) {
        return Err(RsaError::lower("ordered struct local lost its source declaration"));
    }
    if let Some((call, args)) = direct_call {
        // The source item itself has no evaluation effect. Its sole
        // use becomes the same direct call as a written item name,
        // with the ordinary ordered argument lowerer and no object.
        let args = lower_args(args, Some(&call.params), StrSite::View, in_main, mangled,
            &ret_ty, cur, &locals, &local_strs, cx)?;
        s.push_str(&format!("    {}({args});\n", call.target));
    }
    // Scope, type/ownership and lowering all saw the complete body.
    // Only now omit the proven literal suffix from emitted SLA: neither
    // backend can always terminate the otherwise unreachable block.
    if let Some(end) = end_after_return {
        s.truncate(end);
    }
    let ends_returning = end_after_return.is_some() || match f.body.last() {
        Some(Stmt::Return(_)) => true,
        Some(Stmt::Expr(Expr::Match { arms, .. })) if has_i32_match_patterns(arms) => {
            // This source match emitted an if/else chain. If every
            // target arm already returns, an appended zero would be
            // unreachable; do not claim other forms of divergence.
            arms.iter()
                .all(|arm| matches!(arm.stmts.last(), Some(Stmt::Return(_))))
        }
        Some(Stmt::Expr(e @ Expr::If { els: Some(_), .. })) => {
            // An exhaustive `if` still falls through if a branch only
            // performs statements. Unit functions then need the target
            // epilogue; fully exiting branches and the existing checked
            // non-unit tail lowering need no added return. Look at the
            // emitted tail, not earlier returns that do not type it.
            !source_unit || expr_exits_fn(e)
        }
        _ => false,
    };
    if !ends_returning {
        if is_int_ty(&ret_ty) {
            s.push_str("    return 0;\n");
        } else {
            return Err(RsaError::lower(format!(
                "in fn '{mangled}': must end with `return` in the M1 preview slice"
            )));
        }
    }
    s.push_str("}\n");
    Ok(s)
}

/// Keep both source expressions in the checked source tree; after
/// validation sample their values left to right in written field order.
/// The ordinary constructor still owns the only record allocation;
/// target reordering of its now-pure scalar slot reads is unobservable.
#[allow(clippy::too_many_arguments)]
fn lower_ordered_named_local(
    stmt: &Stmt,
    names: &mut (HashSet<String>, usize),
    in_main: bool,
    ret_ty: &str,
    fname: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let Stmt::Let { name, ty, init: Some(init @ Expr::StructLit { name: nominal, .. }),
        mutable: false } = stmt else {
        return Err(RsaError::lower("ordered struct local changed its source form"));
    };
    let Some(fields) = cx.reversed_i32_named_fields(cur, ty.as_deref(), init) else {
        return Err(RsaError::lower("ordered struct local changed its nominal fields"));
    };
    let mut emitted = String::new();
    let mut staged = Vec::with_capacity(fields.len());
    let mut constructor_locals = locals.clone();
    for (field, source) in fields {
        let slot = loop {
            let slot = format!("__rsa_ordered_field_{}", names.1);
            names.1 += 1;
            if names.0.insert(slot.clone()) {
                break slot;
            }
        };
        let value = lower_expected(
            source, "i32", StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx,
        )?;
        emitted.push_str(&format!("    let {slot}: i32 = {value};\n"));
        constructor_locals.insert(slot.clone());
        staged.push((field.clone(), Expr::Path(slot)));
    }
    let constructor = Stmt::Let {
        name: name.clone(), mutable: false, ty: ty.clone(),
        init: Some(Expr::StructLit { name: nominal.clone(), fields: staged }),
    };
    emitted.push_str(&lower_stmt(
        &constructor, 1, in_main, ret_ty, fname, cur, &constructor_locals, local_strs, cx,
    )?);
    Ok(emitted)
}

#[allow(clippy::too_many_arguments)]
fn lower_stmt(
    stmt: &Stmt,
    ind: usize,
    in_main: bool,
    ret_ty: &str,
    fname: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let pad = "    ".repeat(ind);
    match stmt {
        Stmt::Let { name, ty, init, mutable } => {
            if let Some(decimal) = cx.f64_locals.get(fname).and_then(|floats| floats.value(name)) {
                return Ok(format!("{pad}let {name}: f64 = {};\n", decimal.target));
            }
            if let Some(local) = cx.fixed_scalar_locals.get(fname).filter(|local| &local.name == name) {
                let elements = local.initialized_elements(*mutable, ty.as_deref(), init.as_ref())?;
                let mut out = String::new();
                for (slot, element) in local.slots.iter().zip(elements) {
                    let value = lower_expected(
                        element, "i32", StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                    )?;
                    out.push_str(&format!("{pad}let {slot}: i32 = {value};\n"));
                }
                return Ok(out);
            }
            let init = init.as_ref().ok_or_else(|| {
                RsaError::lower(format!(
                    "in fn '{fname}': `let {name}` without initializer is not in the M1 preview slice"
                ))
            })?;
            // D-IMPL-4-G3 (muse 43317): `let it =
            // <recv>.split(<sep>);` is an iterator binding, not a
            // value: it desugars to the two synthetic bindings the
            // helper call fills (arm selection reuses the for/collect
            // split — `split_call_views`, so the separator is still
            // literal-only, G1/G2 rules unchanged). No binding for
            // `it` itself is emitted (there is no SLA iterator
            // value); `it` is only usable through `.next()` (and
            // `.unwrap_or(...)` on it). The borrow pass has already
            // registered `it` as a shared borrow of the receiver (see
            // `transform_stmt`), so a mutation of the receiver while
            // `it` lives never reaches here. An annotated iterator
            // let has no type to name in v1 and is a loud rejection.
            // (`let mut it` is accepted like `let it`: the synthetic
            // cursor, not `it`, is what gets assigned.)
            if let Expr::MethodCall { recv, name: mname, args } = init {
                if mname == "split" {
                    if ty.is_some() {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': `let {name}: <type> = <recv>.split(...)` has no iterator type to name in v1: write it without an annotation (`let {name} = <recv>.split(...)`)"
                        )));
                    }
                    let (recv_view, sep_view, arm) = split_call_views(
                        recv, args, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                    )?;
                    let call = match arm {
                        SplitArm::Single => {
                            format!("rsa_str_split_collect({recv_view}, {sep_view})")
                        }
                        SplitArm::Multi => {
                            format!("rsa_str_split_collect_multi({recv_view}, {sep_view})")
                        }
                        SplitArm::Empty => {
                            format!("rsa_str_split_collect_empty({recv_view})")
                        }
                    };
                    let parts = split_iter_parts_name(name);
                    let idx = split_iter_idx_name(name);
                    return Ok(format!(
                        "{pad}let {parts}: Vec<Str> = {call};
{pad}let {idx}: u64 = 0;
"
                    ));
                }
            }
            let mut s = format!("{pad}let {name}");
            if let Some(t) = ty {
                s.push_str(": ");
                s.push_str(&map_ty(t, &format!("fn '{fname}'"), cur, cx)?);
            }
            s.push_str(" = ");
            if let Some(t) = ty {
                // S05 fix (muse 34483) + S06 (muse 35183): the
                // annotation routes through lower_expected — a raw
                // String bound to a String/&str annotation takes the
                // Str view here, and a Some/Ok/Err construction bound
                // to a Result/Option annotation with a string payload
                // takes the view at the payload.
                s.push_str(&lower_expected(
                    init, t, StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                )?);
            } else {
                s.push_str(&lower_expr(init, in_main, fname, ret_ty, cur, locals, local_strs, cx)?);
            }
            s.push_str(";\n");
            Ok(s)
        }
        Stmt::Assign { target, value } => {
            // D-IMPL-4-G3 (muse 43317): a split iterator binding
            // cannot be reassigned (`it = ...`): the synthetic
            // bindings are owned by the creation site, and a rebind
            // would strand them. Re-create the iterator with a fresh
            // `let` instead.
            if let AssignTarget::Path(n) = target {
                if is_split_iter(n, locals) {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': cannot reassign split iterator `{n}` in v1: create a new iterator with a fresh `let` instead (see D-IMPL-4-G3)"
                    )));
                }
            }
            let mut s = String::new();
            match target {
                AssignTarget::Path(name) => {
                    s.push_str(&format!("{pad}{name} = "));
                }
                AssignTarget::Field { recv, name } => {
                    let r = lower_expr(recv, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
                    // Desugar batch (muse 35798): same parens rule as
                    // the Field expression arm (`(*r).a = ...`).
                    let r = if matches!(recv.as_ref(), Expr::Deref(_)) {
                        format!("({r})")
                    } else {
                        r
                    };
                    s.push_str(&format!("{pad}{r}.{name} = "));
                }
                AssignTarget::Index { recv, idx } => {
                    s.push_str(&format!(
                        "{pad}{}[{}] = ",
                        lower_expr(recv, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
                        lower_expr(idx, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                    ));
                }
                AssignTarget::Deref(x) => {
                    s.push_str(&format!(
                        "{pad}*{} = ",
                        lower_expr(x, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                    ));
                }
            }
            // S05: a raw String assigned to a Str local takes the view.
            if let AssignTarget::Path(name) = target {
                if local_strs.get(name) == Some(&StrKind::Str)
                    && expr_str_kind(value, local_strs, cur, cx).is_some_and(StrKind::is_raw)
                {
                    s.push_str(&lower_str_view_arg(
                        value, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                    )?);
                } else {
                    s.push_str(&lower_expr(
                        value, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                    )?);
                }
            } else {
                s.push_str(&lower_expr(
                    value, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                )?);
            }
            s.push_str(";\n");
            Ok(s)
        }
        Stmt::Break => Ok(format!("{pad}break;\n")),
        Stmt::Continue => Ok(format!("{pad}continue;\n")),
        // M4 (B desugar): explicit borrow release, emitted by the
        // borrow pass after the binding's last use.
        // D-IMPL-4-G3 (muse 43317): the borrow pass releases a split
        // iterator after its last use (`!it;`), but there is no SLA
        // binding `it` to release (the iterator is only its two
        // synthetic bindings) — emit nothing for it. A real borrow
        // still releases verbatim.
        Stmt::Release(name) => {
            if is_split_iter(name, locals) {
                Ok(String::new())
            } else {
                Ok(format!("{pad}!{name};\n"))
            }
        }
        Stmt::Return(e) => {
            match e {
                Some(Expr::Tuple(items)) if items.is_empty() && cx.uses_unit_return_abi(fname) => {
                    return Ok(format!("{pad}return 0;\n"));
                }
                Some(expr @ Expr::BuiltinPrint { name, .. })
                    if name == "println" && cx.uses_unit_return_abi(fname) =>
                {
                    // Evaluate the source unit result once as a normal
                    // statement; a target void value cannot be returned
                    // directly through the existing i32 unit convention.
                    let effects = lower_expr_stmt(
                        expr, ind, in_main, ret_ty, fname, cur, locals, local_strs, cx,
                    )?;
                    return Ok(format!("{effects}{pad}return 0;\n"));
                }
                _ => {}
            }
            let mut s = format!("{pad}return");
            match e {
                Some(x) => {
                    s.push(' ');
                    if ret_ty == "Str" {
                        if let Some(kind) = expr_str_kind(x, local_strs, cur, cx) {
                            // S05 fix (muse 34483): a String returned
                            // from a String/&str fn must be COPIED
                            // (str_from_bytes): a view of a frame-local
                            // String dangles once the frame is gone
                            // (r1/r2 probes, REPORT section 3).
                            s.push_str(&lower_str_copy_arg(
                                x, kind, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                            )?);
                        } else {
                            s.push_str(&lower_expr(x, in_main, fname, ret_ty, cur, locals, local_strs, cx)?);
                        }
                    } else {
                        // S06 fix (muse 35183): a constructor value
                        // returned from the fn takes the owned copy
                        // for its string slots (a view of a
                        // frame-local String would dangle, S05 4.1);
                        // anything else lowers normally.
                        s.push_str(&lower_expected(
                            x, ret_ty, StrSite::Copy, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                        )?);
                    }
                }
                None => {
                    if is_int_ty(ret_ty) {
                        s.push_str(" 0");
                    }
                }
            }
            s.push_str(";\n");
            Ok(s)
        }
        Stmt::Expr(e) => lower_expr_stmt(e, ind, in_main, ret_ty, fname, cur, locals, local_strs, cx),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_expr_stmt(
    e: &Expr,
    ind: usize,
    in_main: bool,
    ret_ty: &str,
    fname: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let pad = "    ".repeat(ind);
    if let Some((local, places)) = cx.f64_locals.get(fname).and_then(|floats| floats.formatted_argument(e)) {
        let printer = cx.f64_printer.as_deref()
            .ok_or_else(|| RsaError::lower("checked f64 local lost its native print helper"))?;
        return Ok(format!("{pad}{printer}({local}, {places});\n"));
    }
    if let Some(stmts) = scalar_statement_scope_stmts(e) {
        // Retain a lexical target scope; the body has already
        // passed all ordinary visitors and the checked scalar
        // binding rules, with no written return/break/continue.
        let mut out = format!("{pad}if true {{\n");
        for stmt in stmts {
            out.push_str(&lower_stmt(stmt, ind + 1, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
        }
        out.push_str(&format!("{pad}}};\n"));
        return Ok(out);
    }
    match e {
        // `std::process::exit(code);` as a statement lowers to
        // `return code;` in main (the return value is the exit code).
        Expr::Call { func, args, .. } => {
            if let Expr::Path(p) = func.as_ref() {
                if p == "std::process::exit" {
                    if !in_main {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': std::process::exit is only lowered in main in v1"
                        )));
                    }
                    if args.len() != 1 {
                        return Err(RsaError::lower(
                            "std::process::exit takes exactly one argument",
                        ));
                    }
                    return Ok(format!(
                        "{pad}return {};\n",
                        lower_expr(&args[0], in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                    ));
                }
            }
            Ok(format!(
                "{pad}{};\n",
                lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
            ))
        }
        // D-IMPL-3 (muse 42420): `s.push_str(x)` is a statement
        // (it returns `()`); it lowers to an assignment, so it is
        // handled here rather than in `lower_expr`, which rejects
        // it in value position.
        Expr::MethodCall { recv, name, args } if name == "push_str" => Ok(format!(
            "{pad}{};\n",
            lower_push_str(recv, args, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
        )),
        // `f()?;` lowers through the same match expansion as value
        // `?` (SLA accepts a match with value arms as a statement —
        // probed in probe_stmt.sla). It must not go through the
        // `match`-as-statement check below, whose value-arm rejection
        // is about written `match`, not the `?` expansion.
        Expr::Try(_) => Ok(format!(
            "{pad}{};\n",
            lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
        )),
        Expr::If { cond, then, els } => Ok(format!(
            "{pad}{};\n",
            lower_if(cond, then, els, ind, in_main, ret_ty, fname, cur, locals, local_strs, cx)?
        )),
        Expr::While { cond, body } => {
            let mut s = format!("{pad}while {} {{\n", lower_expr(cond, in_main, fname, ret_ty, cur, locals, local_strs, cx)?);
            for st in body {
                s.push_str(&lower_stmt(st, ind + 1, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
            }
            s.push_str(&format!("{pad}}}\n"));
            Ok(s)
        }
        Expr::Loop(body) => {
            // M4: Rust `loop` desugars to SLA `while true` (SLA has no
            // `loop` keyword; q35 probes `while true` + break +
            // continue). Block shape mirrors the `while` arm above.
            let mut s = format!("{pad}while true {{\n");
            for st in body {
                s.push_str(&lower_stmt(st, ind + 1, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
            }
            s.push_str(&format!("{pad}}}\n"));
            Ok(s)
        }
        Expr::For { var, iter, inclusive: true, body } => lower_inclusive_for(
            var, iter, body, ind, in_main, ret_ty, fname, cur, locals, local_strs, cx,
        ),
        Expr::For { var, iter, inclusive: false, body } => lower_for(
            var, iter, body, ind, in_main, ret_ty, fname, cur, locals, local_strs, cx,
        ),
        Expr::Block(_) => Err(RsaError::lower(format!(
            "in fn '{fname}': bare block as a statement is not in the M1 preview slice"
        ))),
        Expr::Match { scrutinee, arms } if has_i32_match_patterns(arms) => lower_i32_match_stmt(
            scrutinee, arms, ind, in_main, ret_ty, fname, cur, locals, local_strs, cx,
        ),
        Expr::Match { arms, .. } => {
            // A match used as a statement must not have value arms.
            for arm in arms {
                if arm.tail.is_some() {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `match` as a statement must not have value arms in the M2 first slice"
                    )));
                }
            }
            Ok(format!(
                "{}{};\n",
                pad,
                lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
            ))
        }
        _ => Ok(format!(
            "{pad}{};\n",
            lower_expr(e, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
        )),
    }
}

// The shared target surface has enum patterns, not integer patterns.
// All arms were checked as a Match, then emitted as a lazy ordered chain.
// The proved scrutinee is a pure initialized i32 local read or literal, so
// repeating the read while selecting an arm cannot repeat any effects.
#[allow(clippy::too_many_arguments)]
fn lower_i32_match_stmt(
    scrutinee: &Expr,
    arms: &[MatchArm],
    ind: usize,
    in_main: bool,
    ret_ty: &str,
    fname: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let pad = "    ".repeat(ind);
    let value = lower_expr(scrutinee, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
    let mut result = pad.clone();
    for (index, arm) in arms.iter().enumerate() {
        if index != 0 {
            result.push_str(" else ");
        }
        match arm.pattern {
            Pattern::I32Literal(n) => result.push_str(&format!("if ({value} == ({n} as i32)) {{\n")),
            Pattern::Wildcard if index + 1 == arms.len() => result.push_str("{\n"),
            _ => return Err(RsaError::lower("unexpected pattern in checked integer match")),
        }
        for stmt in &arm.stmts {
            result.push_str(&lower_stmt(
                stmt, ind + 1, in_main, ret_ty, fname, cur, locals, local_strs, cx,
            )?);
        }
        result.push_str(&pad);
        result.push('}');
    }
    result.push_str(";\n");
    Ok(result)
}

/// Lower `s.push_str(x)` (D-IMPL-3, muse 42420) as a statement: it
/// returns `()`, so it lowers to an assignment to the receiver.
/// The receiver must be a bare local with a proven string kind;
/// a field/index receiver is loudly rejected (the frontend cannot
/// prove its type, and the lowering evaluates the receiver twice).
/// - Raw receiver (a `format!` result or string local): the
///   `format!` route keeps the value raw — `s = format("{}{}", s, x)`
///   (probed: p_s02b_format_route, `hi!`). The `str_concat` route
///   cannot reassign into a raw-String local: SLA rejects it with
///   `TypeMismatch: expected String, actual Str` (probed:
///   p_s02a_concat_view).
/// - Str receiver (an annotated `String` / `&str` binding): the
///   `str_concat` route keeps the value a Str —
///   `s = str_concat(s, <view of x>)` (probed: string-probe s02,
///   `hi!`). The `format!` route would assign a raw String to a
///   Str local and is rejected the same way.
/// The argument must be a `&str`: a string literal, a `&`-borrow
/// of a String (which lowers to the Str view, S05), or an already-
/// `&str` value. A bare String value (`s.push_str(t)` where `t`
/// is a String) is invalid Rust — it is loudly rejected, not
/// silently accepted via `format!` (which would take the value).
#[allow(clippy::too_many_arguments)]
fn lower_push_str(
    recv: &Expr,
    args: &[Expr],
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    if args.len() != 1 {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': '.push_str()' takes exactly one argument"
        )));
    }
    let recv_name = match recv {
        Expr::Path(p) if !p.contains("::") && locals.contains(p) => p.clone(),
        _ => {
            return Err(RsaError::lower(format!(
                "in fn '{fname}': `.push_str()` receiver must be a local String binding in the D-IMPL-3 slice (a field/index receiver has no proven string type here)"
            )));
        }
    };
    let arg = &args[0];
    let arg_is_str = match arg {
        Expr::Str(_) => true,
        Expr::Ref { .. } => true,
        _ => expr_str_kind(arg, local_strs, cur, cx) == Some(StrKind::Str),
    };
    if !arg_is_str {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': `.push_str()` takes a `&str` argument: pass a string literal, a `&str` value, or `&s` (a bare String value needs `&`)"
        )));
    }
    let arg_s = lower_expr(arg, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
    match expr_str_kind(recv, local_strs, cur, cx) {
        Some(StrKind::Raw | StrKind::RawBuf) => Ok(format!(
            "{recv_name} = format(\"{{}}{{}}\", {recv_name}, {arg_s})"
        )),
        Some(StrKind::Str) => {
            // A literal arg takes the direct Str view (probed:
            // string-probe s02); a `&str` / `&`-borrow arg already
            // lowers to a Str value.
            let arg_str = match arg {
                Expr::Str(_) => str_view_of(&arg_s),
                _ => arg_s,
            };
            Ok(format!("{recv_name} = str_concat({recv_name}, {arg_str})"))
        }
        _ => Err(RsaError::lower(format!(
            "in fn '{fname}': `.push_str()` receiver '{recv_name}' has no proven string type (bind it from a string literal, `format!`, or an annotated `String` first)"
        ))),
    }
}

/// A proved i32 inclusive range. Do not compute `end + 1`, since
/// the endpoint can be i32::MAX. Snapshot both bounds in source
/// order. Set up the next iteration before the source body so a
/// `continue` still advances, and an inclusive last item never steps.
/// The hidden state is purely local; stepping only when cursor <
/// end proves the addition is in range.
#[allow(clippy::too_many_arguments)]
fn lower_inclusive_for(
    var: &str,
    iter: &Expr,
    body: &[Stmt],
    ind: usize,
    in_main: bool,
    ret_ty: &str,
    fname: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let Expr::Range(lo, hi) = iter else {
        return Err(RsaError::lower("invalid checked inclusive for"));
    };
    let bound = |expr: &Expr| {
        if let Some(n) = crate::typeck::scalar_int_literal_value(expr) {
            let n = i32::try_from(n).map_err(|_| RsaError::lower("invalid checked i32 range literal"))?;
            return Ok(n.to_string());
        }
        if let Expr::Call { func, args, ty_args } = expr {
            // Keep the exact source function, not a target builtin.
            if let Expr::Path(path) = func.as_ref() {
                if args.is_empty() && ty_args.is_empty() {
                    if let Some((mangled, ty)) = cx.resolve_scalar_callee(cur, path) {
                        if ty == "i32" {
                            return Ok(format!("{mangled}()"));
                        }
                    }
                }
            }
            return Err(RsaError::lower("invalid checked inclusive for call"));
        }
        if let Expr::Path(name) = expr {
            if locals.contains(name) {
                return Ok(name.clone());
            }
        }
        Err(RsaError::lower("invalid checked inclusive for endpoint"))
    };
    let fresh = |role: &str| {
        let base = format!("__rsa_inclusive_{role}_{ind}");
        let mut name = base.clone();
        let mut suffix = 2;
        while locals.contains(&name)
            || cx.items.values().any(|item| item.mangled == name)
            || cx.external_fn_params.contains_key(&name)
        {
            name = format!("{base}_{suffix}");
            suffix += 1;
        }
        name
    };
    let (cursor, end, active) = (fresh("cursor"), fresh("end"), fresh("active"));
    let pad = "    ".repeat(ind);
    // The ordinary scoped target if keeps all three compiler locals
    // private to this loop; the nesting depth distinguishes inner
    // loops, and disjoint loops can reuse the same private names.
    let mut out = format!(
        "{pad}if true {{
{pad}    let {cursor}: i32 = {};
{pad}    let {end}: i32 = {};
{pad}    let {active}: bool = {cursor} <= {end};
{pad}    while {active} {{
",
        bound(lo)?, bound(hi)?,
    );
    if var != "_" {
        out.push_str(&format!("{pad}        let {var}: i32 = {cursor};
"));
    }
    out.push_str(&format!(
        "{pad}        if {cursor} < {end} {{
{pad}            {cursor} = {cursor} + 1;
{pad}        }} else {{
{pad}            {active} = false;
{pad}        }};
"
    ));
    for st in body {
        out.push_str(&lower_stmt(st, ind + 2, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
    }
    out.push_str(&format!("{pad}    }}
{pad}}};
"));
    Ok(out)
}

/// `for..in` (M3 first slice).
/// - `for i in a..b` lowers verbatim to SLA `for i in a..b`.
/// - `for x in v` (v a Vec binding or a field of one) desugars to an
///   index loop: `for __m3_<x>_idx in 0..len(v) { let x = v[idx]; ... }`.
///   The range bound is evaluated once at loop entry (probed in
///   m3-vec-probe/probe_range_bound.sla: t=2, len=4), so the desugar
///   matches Rust's fixed-length iteration; the generated index name
///   is loop-scoped, so it cannot collide across loops (it is still
///   uniquified against user locals).
/// - Any other iterable (calls, method calls, index expressions,
///   iterators) is a loud rejection.
#[allow(clippy::too_many_arguments)]
fn lower_for(
    var: &str,
    iter: &Expr,
    body: &[Stmt],
    ind: usize,
    in_main: bool,
    ret_ty: &str,
    fname: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let pad = "    ".repeat(ind);
    match iter {
        Expr::Range(lo, hi) => {
            let mut s = format!(
                "{pad}for {var} in {}..{} {{\n",
                lower_expr(lo, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
                lower_expr(hi, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
            );
            for st in body {
                s.push_str(&lower_stmt(st, ind + 1, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
            }
            s.push_str(&format!("{pad}}}\n"));
            Ok(s)
        }
        Expr::Path(_) | Expr::Field { .. } => {
            let iter_s = lower_expr(iter, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
            let mut idx = format!("__m3_{var}_idx");
            let mut n = 2;
            while locals.contains(&idx) {
                idx = format!("__m3_{var}_idx_{n}");
                n += 1;
            }
            let mut s = format!("{pad}for {idx} in 0..len({iter_s}) {{\n");
            s.push_str(&format!("{pad}    let {var} = {iter_s}[{idx}];\n"));
            for st in body {
                s.push_str(&lower_stmt(st, ind + 1, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
            }
            s.push_str(&format!("{pad}}}\n"));
            Ok(s)
        }
        Expr::MethodCall { recv, name, args } if name == "chars" => {
            if !args.is_empty() {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `.chars()` takes no arguments"
                )));
            }
            // D-IMPL-3 (muse 42420): `for c in s.chars()` desugars
            // to a `str_rune_step` while loop (string-probe S08).
            // The receiver must be a proven string: a Str receiver
            // is used directly, a raw String receiver is viewed
            // (a literal or bare local only — anything else would
            // evaluate twice). The loop variable is a Str (a single
            // char via `str_from_rune`), so `println!("{}", c)`
            // prints the character, matching Rust.
            let kind = match expr_str_kind(recv, local_strs, cur, cx) {
                Some(k) => k,
                None => {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `.chars()` receiver has no proven string type (bind it from a string literal, `format!`, or an annotated `String` first)"
                    )));
                }
            };
            let recv_s = lower_expr(recv, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
            let view = match kind {
                StrKind::Str => recv_s,
                StrKind::Raw | StrKind::RawBuf => {
                    if !is_view_coercible(recv) {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': `.chars()` receiver must be a local String binding or a string literal (a computed String value has no proven view here)"
                        )));
                    }
                    if kind == StrKind::RawBuf {
                        str_view_of_buf(&recv_s)
                    } else {
                        str_view_of(&recv_s)
                    }
                }
            };
            let mut idx = format!("__s08_{var}_idx");
            let mut n = 2;
            while locals.contains(&idx) {
                idx = format!("__s08_{var}_idx_{n}");
                n += 1;
            }
            let mut st = format!("__s08_{var}_st");
            let mut m = 2;
            while locals.contains(&st) || st == idx {
                st = format!("__s08_{var}_st_{m}");
                m += 1;
            }
            // The body sees the loop variable as a Str.
            let mut body_strs = local_strs.clone();
            body_strs.insert(var.to_string(), StrKind::Str);
            let mut s = format!("{pad}let {idx}: u64 = 0;\n");
            s.push_str(&format!("{pad}while {idx} < str_len({view}) {{\n"));
            s.push_str(&format!(
                "{pad}    let {st} = str_rune_step({view}, {idx});\n"
            ));
            s.push_str(&format!(
                "{pad}    let {var} = str_from_rune({st}.r);\n"
            ));
            // The receiver, rune step and display binding stay single
            // evaluations. Only a verified cast can refer to the step.
            let projected = char_projection::projected(body, var, &st);
            let mut scoped;
            let scope = if projected.is_some() {
                scoped = locals.clone();
                scoped.insert(st.clone());
                &scoped
            } else {
                locals
            };
            for stmt in projected.as_deref().unwrap_or(body) {
                s.push_str(&lower_stmt(
                    stmt, ind + 1, in_main, ret_ty, fname, cur, scope, &body_strs, cx,
                )?);
            }
            s.push_str(&format!("{pad}    {idx} = {idx} + {st}.w;\n"));
            s.push_str(&format!("{pad}}}\n"));
            Ok(s)
        }
        Expr::MethodCall { recv, name, args } if name == "split" => {
            // D-IMPL-4 (muse 42833): `for part in s.split(sep) { ... }`
            // desugars to one helper call plus the existing M3 Vec
            // loop: the helper eagerly collects the parts (d2 shape),
            // then the loop variable iterates the collected `Vec<Str>`
            // — so `part` is a Str in the body, like the `chars` arm.
            // Eager, not lazy: a `break` still splits the whole
            // string (extra work, same answers); `.next()` / bare
            // value position stays rejected (see `lower_expr`).
            // D-IMPL-4-G1 (muse 43115): the helper is picked by the
            // separator arm — single-rune keeps the owned-element
            // helper, multi-rune takes the `index_of` helper.
            let (recv_view, sep_view, arm) = split_call_views(
                recv, args, in_main, fname, ret_ty, cur, locals, local_strs, cx,
            )?;
            // D-IMPL-4-G2 (muse 43115): the empty separator
            // takes the per-rune helper, which takes only the
            // receiver (the separator is unused there).
            let call = match arm {
                SplitArm::Single => {
                    format!("rsa_str_split_collect({recv_view}, {sep_view})")
                }
                SplitArm::Multi => {
                    format!("rsa_str_split_collect_multi({recv_view}, {sep_view})")
                }
                SplitArm::Empty => {
                    format!("rsa_str_split_collect_empty({recv_view})")
                }
            };
            let mut parts = format!("__s09_{var}_parts");
            let mut n = 2;
            while locals.contains(&parts) {
                parts = format!("__s09_{var}_parts_{n}");
                n += 1;
            }
            let mut body_strs = local_strs.clone();
            body_strs.insert(var.to_string(), StrKind::Str);
            // The synthesized `parts` binding is a real local from
            // here on: the Vec arm resolves its iterable through
            // `lower_expr`, which requires bare names to be locals.
            let mut for_locals = locals.clone();
            for_locals.insert(parts.clone());
            let mut s = format!("{pad}let {parts}: Vec<Str> = {call};\n");
            s.push_str(&lower_for(
                var,
                &Expr::Path(parts),
                body,
                ind,
                in_main,
                ret_ty,
                fname,
                cur,
                &for_locals,
                &body_strs,
                cx,
            )?);
            Ok(s)
        }
        _ => Err(RsaError::lower(format!(
            "in fn '{fname}': `for..in` over this iterable is not in the M3 slice: iterate a Vec binding/field or a range 'a..b' (iterators and call results land later)"
        ))),
    }
}

/// Lower `if`/`else if`/`else` as a value-less chain: no leading pad, no
/// trailing `;` (the statement caller adds both).
#[allow(clippy::too_many_arguments)]
fn lower_if(
    cond: &Expr,
    then: &[Stmt],
    els: &Option<Box<Expr>>,
    ind: usize,
    in_main: bool,
    ret_ty: &str,
    fname: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let pad = "    ".repeat(ind);
    let mut s = format!("if {} {{\n", lower_expr(cond, in_main, fname, ret_ty, cur, locals, local_strs, cx)?);
    for st in then {
        s.push_str(&lower_stmt(st, ind + 1, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
    }
    s.push_str(&format!("{pad}}}"));
    if let Some(el) = els {
        match el.as_ref() {
            Expr::Block(stmts) => {
                s.push_str(" else {\n");
                for st in stmts {
                    s.push_str(&lower_stmt(st, ind + 1, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
                }
                s.push_str(&format!("{pad}}}"));
            }
            Expr::If {
                cond: c2,
                then: t2,
                els: e2,
            } => {
                s.push_str(" else ");
                s.push_str(&lower_if(c2, t2, e2, ind, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
            }
            _ => {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `else` must be a block or `else if` in the M1 preview slice"
                )));
            }
        }
    }
    Ok(s)
}

#[allow(clippy::too_many_arguments)]
fn lower_expr(
    e: &Expr,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    match e {
        Expr::Int(s) => Ok(s.clone()),
        Expr::Str(s) => Ok(format!("\"{s}\"")),
        Expr::Char(s) => char_code(s, fname),
        Expr::Bool(b) => Ok(b.to_string()),
        Expr::Path(p) => {
            if p == "Some" || p == "Ok" || p == "Err" {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': use '{p}(...)' as a call, not a bare path"
                )));
            }
            if p == "None" {
                return Ok("None".to_string());
            }
            if p.contains("::") {
                // Enum variant used as a value (`Shape::Dot`).
                if let Some((v, _)) = cx.resolve_variant(cur, p) {
                    return Ok(v);
                }
                return match cx.resolve_name(cur, p) {
                    Ok(Resolved::Local(mangled)) => Ok(mangled),
                    Ok(Resolved::External(bare)) => Ok(bare),
                    Err(e) => Err(RsaError::lower(format!("in fn '{fname}': {e}"))),
                };
            }
            // D-IMPL-4-G3 (muse 43317): a split iterator has no
            // value form — only `it.next()` (and `.unwrap_or(...)`
            // on it) lowers. A bare `it` (rebind, call argument,
            // print, ...) is a loud rejection, not a use of an
            // unbound SLA name.
            if is_split_iter(p, locals) {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': split iterator `{p}` has no value form in v1: only `{p}.next()` lowers (a bare iterator cannot be rebound, borrowed, or passed as an argument - see D-IMPL-4-G3)"
                )));
            }
            // Bare name: a local bound in this fn wins (verbatim);
            // otherwise it must be an in-crate item (or an alias).
            if locals.contains(p) {
                return Ok(p.clone());
            }
            match cx.resolve_name(cur, p) {
                Ok(Resolved::Local(mangled)) => Ok(mangled),
                Ok(Resolved::External(bare)) => Ok(bare),
                Err(_) => Err(RsaError::lower(format!(
                    "in fn '{fname}': unresolved name '{p}' (not a local, item, or import in scope)"
                ))),
            }
        }
        Expr::Call { func, args, .. } => match func.as_ref() {
            Expr::Path(p) if p == "std::process::exit" => Err(RsaError::lower(format!(
                "in fn '{fname}': use std::process::exit(...) as a statement in main"
            ))),
            Expr::Path(p) if p == "std::env::args" => Err(RsaError::lower(format!(
                "in fn '{fname}': std::env::args() has no value form in v1; use .count()"
            ))),
            Expr::Path(p) if p == "None" => {
                if args.is_empty() {
                    Ok("None".to_string())
                } else {
                    Err(RsaError::lower(format!(
                        "in fn '{fname}': None takes no arguments"
                    )))
                }
            }
            Expr::Path(p) if p == "Some" || p == "Ok" || p == "Err" => {
                if args.len() != 1 {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': '{p}(...)' takes exactly one argument"
                    )));
                }
                Ok(format!(
                    "{}({})",
                    p,
                    lower_expr(&args[0], in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                ))
            }
            Expr::Path(p) if p.contains("::") => {
                // M3 Vec whitelist (m3-vec-probe/REPORT.md): only
                // Vec::new has an SLA surface. Any other Vec::
                // associated function names the whitelist instead
                // of falling through to an unresolved-name error.
                if p.starts_with("Vec::") {
                    let rest = &p["Vec::".len()..];
                    if rest == "new" {
                        if !args.is_empty() {
                            return Err(RsaError::lower(format!(
                                "in fn '{fname}': Vec::new() takes no arguments"
                            )));
                        }
                        return Ok("Vec::new()".to_string());
                    }
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': 'Vec::{rest}()' is not on the M3 Vec whitelist (SLA Vec surface: Vec::new only; with_capacity/insert/clear/... have no SLA surface — see m3-vec-probe/REPORT.md)"
                    )));
                }
                // D-IMPL-3 (muse 42420): `String::new()` lowers to
                // `format("")` (SLA form, no `!` — L2; probed:
                // probes-n p_n06a_new — empty string prints an empty
                // line, str_len=0). `String` is not an in-crate item,
                // so without this the call falls through to the
                // unresolved-name error below.
                if p == "String::new" {
                    if !args.is_empty() {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': `String::new()` takes no arguments"
                        )));
                    }
                    return Ok("format(\"\")".to_string());
                }
                // D-IMPL-3 (muse 42420): `String::from(x)` lowers to
                // `format("lit")` for a string literal, or
                // `format("{}", v)` for a Str value (SLA form, no `!`
                // — L2; probed: probes-n p_n06b_from_lit /
                // p_n06b_from_str — both ran `hi`). `String` is not
                // an in-crate item, so without this the call falls
                // through to the unresolved-name error below.
                if p == "String::from" {
                    if args.len() != 1 {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': `String::from()` takes exactly one argument"
                        )));
                    }
                    let arg = &args[0];
                    // Literal: embed in the format string itself
                    // (the probed form). A literal containing `{` or
                    // `}` would be read as a placeholder, so it is
                    // loudly rejected: bind it to a `let` first and
                    // pass `&s`. Escapes stay verbatim (the lexer
                    // keeps them as source text, as for `Expr::Str`
                    // emission elsewhere).
                    if let Expr::Str(lit) = arg {
                        if lit.contains('{') || lit.contains('}') {
                            return Err(RsaError::lower(format!(
                                "in fn '{fname}': `String::from()` literal must not contain `{{` or `}}` (they would be read as format placeholders): bind the literal to a `let` first and pass `&s`"
                            )));
                        }
                        return Ok(format!("format(\"{lit}\")"));
                    }
                    // Str value: a bare Str local, or `&raw` (borrow
                    // of a raw String local) — the view is taken once,
                    // no double evaluation (S05). A bare String value
                    // is not a `&str` (Rust: `String::from` takes
                    // `&str`), so it is loudly rejected, as is any
                    // value with no proven string type. A computed Str
                    // value (e.g. `s.trim()` inline) must be bound to
                    // a `let` first — `str_view_expr` only takes a
                    // proven view of a local.
                    return match expr_str_kind(arg, local_strs, cur, cx) {
                        Some(StrKind::Str) => {
                            if !matches!(arg, Expr::Path(_) | Expr::Ref { .. }) {
                                return Err(RsaError::lower(format!(
                                    "in fn '{fname}': cannot pass a computed Str value to `String::from()` here: bind it to a `let` first (S05 view coercion needs a local to take the view of)"
                                )));
                            }
                            let view = str_view_expr(
                                arg, StrKind::Str, "`String::from()`", in_main, fname, ret_ty,
                                cur, locals, local_strs, cx,
                            )?;
                            Ok(format!("format(\"{{}}\", {view})"))
                        }
                        Some(StrKind::Raw | StrKind::RawBuf) => Err(RsaError::lower(format!(
                            "in fn '{fname}': `String::from()` takes a `&str`: pass a string literal, a `&str` value, or `&s` (a bare String value needs `&`)"
                        ))),
                        None => Err(RsaError::lower(format!(
                            "in fn '{fname}': `String::from()` argument has no proven string type (pass a string literal, a `&str` value, or `&s`)"
                        ))),
                    }
                }
                // Enum variant construction (`Shape::Circle(5)`).
                // S06 fix (muse 35183): payload types route through
                // lower_args, so a raw String payload of a String
                // variant takes the Str view here.
                if let Some((v, payloads)) = cx.resolve_variant(cur, p) {
                    return Ok(format!(
                        "{}({})",
                        v,
                        lower_args(args, Some(&payloads), StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                    ));
                }
                // Desugar batch (muse 35798): same tuple-struct
                // construction through a module path.
                if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                    if cx.item_kind(&mangled) == Some(Kind::Struct) {
                        if cx.is_tuple_struct(&mangled) {
                            return lower_tuple_struct_call(
                                p, &mangled, args, StrSite::View, in_main, fname, ret_ty, cur,
                                locals, local_strs, cx,
                            );
                        }
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': '{p}' is a named-field struct; use the struct literal form `{p} {{ ... }}` (only tuple structs use the call form)"
                        )));
                    }
                }
                match cx.resolve_name(cur, p) {
                    Ok(Resolved::Local(mangled)) => Ok(format!(
                        "{}({})",
                        mangled,
                        lower_args(
                            args,
                            cx.fn_params(&mangled).as_deref(),
                            StrSite::View,
                            in_main,
                            fname,
                            ret_ty,
                            cur,
                            locals,
                            local_strs,
                            cx,
                        )?
                    )),
                    // S06 fix (muse 35183): an imported fn's call
                    // site coerces the same way, from the parameter
                    // types the driver scanned from its `.sla`.
                    Ok(Resolved::External(bare)) => Ok(format!(
                        "{}({})",
                        bare,
                        lower_args(
                            args,
                            cx.external_fn_params(&bare).as_deref(),
                            StrSite::View,
                            in_main,
                            fname,
                            ret_ty,
                            cur,
                            locals,
                            local_strs,
                            cx,
                        )?
                    )),
                    Err(e) => Err(RsaError::lower(format!("in fn '{fname}': {e}"))),
                }
            }
            // Cluster 6 (muse 44477/44585): the fmt helper calls
            // built by `desugar_fmt` — bare names the crate never
            // declares, lowered to direct SLA calls (String::new
            // precedent). Arity is fixed per helper; arguments lower
            // plainly (casts, format! copies and matches included).
            // Cluster 7 (muse 44732, extended muse 44811): same
            // treatment for the per-width div/rem panic helpers built
            // by `desugar_arith`. Cluster 8 (muse 44846): same for
            // `str_from_rune`, the char rendering built by
            // `desugar_fmt`.
            Expr::Path(p)
                if p == "rsa_fmt_int_base"
                    || p == "rsa_fmt_pad_str"
                    || p == "rsa_fmt_pad_string"
                    || p == "rsa_debug_str"
                    || p == "rsa_debug_string"
                    || p == "str_from_rune"
                    || p.starts_with("rsa_div_raw")
                    || p.starts_with("rsa_rem_raw") =>
            {
                let want = match p.as_str() {
                    "rsa_fmt_int_base" => 8,
                    "rsa_fmt_pad_str" => 5,
                    "rsa_fmt_pad_string" => 4,
                    "rsa_debug_str" | "rsa_debug_string" => 1,
                    "str_from_rune" => 1,
                    _ if p.starts_with("rsa_div_raw") || p.starts_with("rsa_rem_raw") => 2,
                    _ => unreachable!(),
                };
                if args.len() != want {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': internal fmt helper `{p}` takes {want} arguments (got {})",
                        args.len()
                    )));
                }
                let mut parts = Vec::with_capacity(args.len());
                for a in args {
                    parts.push(lower_expr(
                        a, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                    )?);
                }
                Ok(format!("{p}({})", parts.join(", ")))
            }
            Expr::Path(p) => {
                // Call position: a local can never be called (no fn
                // pointers / closures in the subset), so a bare call
                // name must resolve to a fn item — or be loud.
                // Desugar batch (muse 35798): a struct name in call
                // position constructs it when it is a tuple struct;
                // a named-field struct is loud (use the literal form).
                if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                    if cx.item_kind(&mangled) == Some(Kind::Struct) {
                        if cx.is_tuple_struct(&mangled) {
                            return lower_tuple_struct_call(
                                p, &mangled, args, StrSite::View, in_main, fname, ret_ty, cur,
                                locals, local_strs, cx,
                            );
                        }
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': '{p}' is a named-field struct; use the struct literal form `{p} {{ ... }}` (only tuple structs use the call form)"
                        )));
                    }
                }
                match cx.resolve_name(cur, p) {
                    Ok(Resolved::Local(mangled)) => Ok(format!(
                        "{}({})",
                        mangled,
                        lower_args(
                            args,
                            cx.fn_params(&mangled).as_deref(),
                            StrSite::View,
                            in_main,
                            fname,
                            ret_ty,
                            cur,
                            locals,
                            local_strs,
                            cx,
                        )?
                    )),
                    // S06 fix (muse 35183): same as above, bare spelling.
                    Ok(Resolved::External(bare)) => Ok(format!(
                        "{}({})",
                        bare,
                        lower_args(
                            args,
                            cx.external_fn_params(&bare).as_deref(),
                            StrSite::View,
                            in_main,
                            fname,
                            ret_ty,
                            cur,
                            locals,
                            local_strs,
                            cx,
                        )?
                    )),
                    Err(_) => Err(RsaError::lower(format!(
                        "in fn '{fname}': unresolved function '{p}' (not an item or import in scope)"
                    ))),
                }
            }
            _ => Err(RsaError::lower(format!(
                "in fn '{fname}': call target must be a plain function name in v1"
            ))),
        },
        Expr::MethodCall { recv, name, args } => {
            if name == "count" && args.is_empty() {
                if let Expr::Call { func, args: cargs, .. } = recv.as_ref() {
                    if let Expr::Path(p) = func.as_ref() {
                        if p == "std::env::args" && cargs.is_empty() {
                            return Ok("rsa_args_count()".to_string());
                        }
                    }
                }
            }
            // D-IMPL-3 (muse 42420): `.to_string()` on an integer
            // lowers to `format!` (string-probe S04: SLA
            // `format!("{}", 42)` runs `42`). The receiver must be
            // provably an integer (`expr_is_int`); anything else is
            // a loud rejection, not a whitelist miss — the lowering
            // carries no local-int map (D-IMPL-3-L3), so a bare
            // variable receiver is not yet in this slice.
            if name == "to_string" {
                if !args.is_empty() {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `.to_string()` takes no arguments"
                    )));
                }
                if !expr_is_int(recv, cur, cx) {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `.to_string()` in the D-IMPL-3 slice takes an integer literal or integer expression receiver (a bare variable, bool, or String receiver is not yet in this slice - see D-IMPL-3-L3)"
                    )));
                }
                let recv_s = lower_expr(recv, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
                return Ok(format!("format(\"{{}}\", {recv_s})"));
            }
            // D-IMPL-3 (muse 42420): `.trim()` lowers to the guarded
            // helper `rsa_str_trim_guarded` (probed: probes-n
            // p_n04a_trim + p_n04a_helper — the wrap externs give (lo,
            // hi) with hi an END index; an all-whitespace input yields
            // lo > hi, and `str_slice` would underflow, so the helper
            // returns an empty Str). The receiver must be a proven
            // string: a raw String (literal/local) or a Str (local, or
            // `&raw`). A computed String/Str value has no proven view
            // here (S05) and is a loud rejection.
            if name == "trim" {
                if !args.is_empty() {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `.trim()` takes no arguments"
                    )));
                }
                let recv_kind = match expr_str_kind(recv, local_strs, cur, cx) {
                    Some(k) => k,
                    None => {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': `.trim()` receiver has no proven string type (bind it from a string literal, `format!`, or an annotated `String` first)"
                        )));
                    }
                };
                let view = str_view_expr(
                    recv, recv_kind, ".trim()", in_main, fname, ret_ty, cur, locals, local_strs,
                    cx,
                )?;
                return Ok(format!("rsa_str_trim_guarded({view})"));
            }
            // D-IMPL-3 (muse 42420): `.contains()` lowers to the
            // wrap-string extern `sla_string_index_of` (probed:
            // probes-n p_n03_index_of — index, or -1 on miss, 0 for
            // an empty needle), so `s.contains(n)` is
            // `sla_string_index_of(hay, ndl, 0) >= 0`. Both sides
            // must be proven strings: a raw String (literal/local)
            // or a Str (local, or `&raw`). A bare String value as
            // the pattern is not a Pattern in Rust (`&String` is),
            // so it is a loud rejection, like S02's `push_str` arg
            // rule; a computed String/Str value has no proven view
            // here (S05) and is rejected the same way.
            if name == "contains" {
                if args.len() != 1 {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `.contains()` takes exactly one argument"
                    )));
                }
                let recv_kind = match expr_str_kind(recv, local_strs, cur, cx) {
                    Some(k) => k,
                    None => {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': `.contains()` receiver has no proven string type (bind it from a string literal, `format!`, or an annotated `String` first)"
                        )));
                    }
                };
                let arg = &args[0];
                let arg_kind = match arg {
                    Expr::Str(_) => Some(StrKind::Raw),
                    Expr::Ref { mutable, inner } => {
                        if !mutable
                            && expr_str_kind(inner, local_strs, cur, cx).is_some_and(StrKind::is_raw)
                        {
                            Some(StrKind::Str)
                        } else {
                            None
                        }
                    }
                    _ => expr_str_kind(arg, local_strs, cur, cx),
                };
                let arg_kind = match arg_kind {
                    Some(StrKind::Str) => StrKind::Str,
                    Some(StrKind::Raw | StrKind::RawBuf) => {
                        // A string literal is a `&str` pattern; a
                        // bare String local is not (it needs `&`).
                        if matches!(arg, Expr::Str(_)) {
                            StrKind::Raw
                        } else {
                            return Err(RsaError::lower(format!(
                                "in fn '{fname}': `.contains()` takes a `&str` pattern: pass a string literal, a `&str` value, or `&s` (a bare String value needs `&`)"
                            )));
                        }
                    }
                    None => {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': `.contains()` takes a `&str` pattern: pass a string literal, a `&str` value, or `&s` (a bare String value needs `&`)"
                        )));
                    }
                };
                let (hay_ptr, hay_len) = str_ptr_len_parts(
                    recv, recv_kind, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                )?;
                let (ndl_ptr, ndl_len) = str_ptr_len_parts(
                    arg, arg_kind, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                )?;
                return Ok(format!(
                    "(sla_string_index_of({hay_ptr}, {hay_len}, {ndl_ptr}, {ndl_len}, 0) >= 0)"
                ));
            }
            // D-IMPL-3 (muse 42420): `.chars()` only lowers as a
            // `for..in` iterable (see `lower_for`); in value position
            // it is a loud rejection, not a whitelist miss.
            if name == "chars" {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `.chars()` only lowers as a `for..in` iterable, not as a value"
                )));
            }
            // D-IMPL-4-G3 (muse 43317): `it.next()` on a split
            // iterator lowers to the if-else expression the prep
            // probed (g3g shape; P1 `.sla` probe: SLA accepts
            // if-else as a value, with statements in the branches).
            // Exhaustion returns None and the cursor stays put (no
            // rollback). A `.next()` on a non-iterator name falls
            // through to the M3 whitelist rejection below. `.nth()`
            // / `.count()` / `.last()` are not in v1 and take the
            // same fall-through.
            if name == "next" {
                if !args.is_empty() {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `.next()` takes no arguments"
                    )));
                }
                if let Expr::Path(n) = recv.as_ref() {
                    if is_split_iter(n, locals) {
                        return Ok(split_iter_next_expr(n));
                    }
                }
            }
            // D-IMPL-4-G3 (muse 43317): `it.next().unwrap_or(d)` —
            // v1 only on a direct `.next()` receiver (the only
            // `.next()` in the subset). Desugars to a match over the
            // next() if-expression (pure tails, the `describe`
            // shape; P6 `.sla` probe): `match <next> {
            // Some(__g3_uo_v) => { __g3_uo_v }, None => { <view of
            // d> }, }`. The default lowers against `&str` (View
            // site), so a string literal / String local takes the Str
            // view here.
            if name == "unwrap_or" {
                if args.len() != 1 {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `.unwrap_or()` takes exactly one argument"
                    )));
                }
                if let Expr::MethodCall {
                    recv: nrecv,
                    name: nname,
                    args: nargs,
                } = recv.as_ref()
                {
                    if nname == "next" && nargs.is_empty() {
                        if let Expr::Path(n) = nrecv.as_ref() {
                            if is_split_iter(n, locals) {
                                let next_s = split_iter_next_expr(n);
                                let dflt = lower_expected(
                                    &args[0],
                                    "&str",
                                    StrSite::View,
                                    in_main,
                                    fname,
                                    ret_ty,
                                    cur,
                                    locals,
                                    local_strs,
                                    cx,
                                )?;
                                return Ok(format!(
                                    "match {next_s} {{\n    Some(__g3_uo_v) => {{ __g3_uo_v }},\n    None => {{ {dflt} }},\n}}"
                                ));
                            }
                        }
                    }
                }
            }
            // D-IMPL-4 (muse 42833): `.split()` only lowers as a
            // `for..in` iterable (see `lower_for`) or with `.collect()`
            // (see below) — except the `let it = ...` iterator
            // binding (see the Stmt::Let arm, D-IMPL-4-G3). Any other
            // bare value is an iterator in Rust, which has no lowering
            // here — a loud rejection, not a whitelist miss (same
            // shape as the `.chars()` rule above).
            if name == "split" {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `.split()` only lowers as a `for..in` iterable or with `.collect()`, not as a bare value"
                )));
            }
            // D-IMPL-4 (muse 42833): `.collect()` only lowers on a
            // `.split()` receiver, to the desugar helper (d2 shape);
            // any other receiver falls through to the M3 whitelist
            // rejection below (same message as the m2/m3 evidence).
            if name == "collect" {
                if !args.is_empty() {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': `.collect()` takes no arguments"
                    )));
                }
                if let Expr::MethodCall {
                    recv: srecv,
                    name: sname,
                    args: sargs,
                } = recv.as_ref()
                {
                    if sname.as_str() == "split" {
                        let (recv_view, sep_view, arm) = split_call_views(
                            srecv, sargs, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                        )?;
                        // D-IMPL-4-G2 (muse 43115): the empty
                        // separator takes the per-rune helper, which
                        // takes only the receiver.
                        let call = match arm {
                            SplitArm::Single => format!(
                                "rsa_str_split_collect({recv_view}, {sep_view})"
                            ),
                            SplitArm::Multi => format!(
                                "rsa_str_split_collect_multi({recv_view}, {sep_view})"
                            ),
                            SplitArm::Empty => format!(
                                "rsa_str_split_collect_empty({recv_view})"
                            ),
                        };
                        return Ok(call);
                    }
                }
            }
            // D-IMPL-3 (muse 42420): `.push_str()` returns
            // `()` and lowers to an assignment, so it is only handled
            // as a statement (see `lower_expr_stmt`); in value
            // position it is a loud rejection, not a whitelist miss.
            if name == "push_str" {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': `.push_str()` returns `()`; use it as a statement, not a value"
                )));
            }
            // Cluster 8 (muse 44846): `.len()` on a proven string
            // lowers to `str_len(<Str view>)` — never to SLA
            // `.len()`: on a string literal SLA `.len()` returns a
            // constant 2 (probed: q_len3.sla), and on a Str value it
            // emits `EXPAND len` -> UndefinedMacro at SA build
            // (probed: q_len4.sla; D-IMPL-4-F1-LEN). A non-string
            // receiver falls through to the Vec whitelist below.
            if name == "len" {
                if !args.is_empty() {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': '.len()' takes no arguments"
                    )));
                }
                if let Some(kind) = expr_str_kind(recv, local_strs, cur, cx) {
                    let view = str_view_expr(
                        recv, kind, ".len()", in_main, fname, ret_ty, cur, locals, local_strs,
                        cx,
                    )?;
                    return Ok(format!("str_len({view})"));
                }
            }
            // M3 Vec whitelist (m3-vec-probe/REPORT.md): the SLA text
            // backend (a29ba05) surfaces exactly push / pop / remove /
            // len for Vec, plus `v[i]` read. The frontend does no
            // type inference, so the method NAME carries the check
            // and the SLA compiler verifies the receiver is a Vec
            // (a non-Vec receiver fails loudly there as
            // "Undefined call"). Anything else names the whitelist.
            if !matches!(name.as_str(), "push" | "pop" | "remove" | "len") {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': method '.{name}()' is not on the M3 Vec whitelist (SLA Vec surface: push/pop/remove/len only; see m3-vec-probe/REPORT.md)"
                )));
            }
            let recv_s = lower_expr(recv, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
            match name.as_str() {
                "push" => {
                    if args.len() != 1 {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': '.push()' takes exactly one argument"
                        )));
                    }
                    Ok(format!(
                        "{recv_s}.push({})",
                        lower_args(args, None, StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                    ))
                }
                "pop" => {
                    if !args.is_empty() {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': '.pop()' takes no arguments"
                        )));
                    }
                    Ok(format!("{recv_s}.pop()"))
                }
                "remove" => {
                    if args.len() != 1 {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': '.remove()' takes exactly one argument (the index)"
                        )));
                    }
                    Ok(format!(
                        "{recv_s}.remove({})",
                        lower_args(args, None, StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                    ))
                }
                "len" => {
                    if !args.is_empty() {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': '.len()' takes no arguments"
                        )));
                    }
                    Ok(format!("{recv_s}.len()"))
                }
                _ => unreachable!(),
            }
        }
        Expr::Field { recv, name } => {
            if let Some(local) = cx.fixed_scalar_locals.get(fname) {
                if let Some(index) = local.tuple_field(recv, name) {
                    return Ok(local.slots[index].clone());
                }
            }
            let r = lower_expr(recv, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
            // Desugar batch (muse 35798): a field access through a
            // deref (`(*r).a`) keeps its parens -- SLA parses `*r.a`
            // as `*(r.a)` (probed: DereferenceNonPointer on i32).
            let r = if matches!(recv.as_ref(), Expr::Deref(_)) {
                format!("({r})")
            } else {
                r
            };
            Ok(format!("{r}.{name}"))
        }
        Expr::Index { recv, idx } => {
            if let Some(array) = cx.fixed_scalar_locals.get(fname) {
                if array.kind == FixedScalarKind::Array && array.has_direct_receiver(recv) {
                    let Some(index) = array.index_literal(idx) else {
                        return Err(RsaError::lower("checked fixed local array lost its in-bounds index"));
                    };
                    return Ok(array.slots[index].clone());
                }
            }
            Ok(format!(
                "{}[{}]",
                lower_expr(recv, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
                lower_expr(idx, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
            ))
        }
        Expr::Ref { mutable, inner } => {
            // D-IMPL-4-G3 (muse 43317): a split iterator cannot be
            // borrowed (`&it` / `&mut it`): it is not a value. (The
            // borrow pass already rejects this as a nested borrow in
            // most positions; this is the lowering-side guard for the
            // positions it does not reach.)
            if let Expr::Path(n) = inner.as_ref() {
                if is_split_iter(n, locals) {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': cannot borrow split iterator `{n}` in v1: only `{n}.next()` lowers (see D-IMPL-4-G3)"
                    )));
                }
            }
            // M4 (s05f): `&m` of a raw String is the Str view, not a
            // borrow — the view is taken of the inner value here, so
            // let-init / call-arg / return sites all see it.
            if !mutable {
                if expr_str_kind(inner, local_strs, cur, cx).is_some_and(StrKind::is_raw) {
                    return lower_str_view_arg(
                        inner, in_main, fname, ret_ty, cur, locals, local_strs, cx,
                    );
                }
                if expr_str_kind(inner, local_strs, cur, cx) == Some(StrKind::Str) {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': borrowing a Str value (`&s` where `s` is already a String/`&str`) lands after M4 in rust2asm v1: pass the Str value directly"
                    )));
                }
            }
            // The borrow pass has already validated the shape and
            // inserted releases/cells; a Ref reaching here lowers
            // verbatim to SLA `&` (SLA `&` covers `&mut` too). Any
            // other inner shape was rejected by the pass; reject
            // defensively here as well.
            match inner.as_ref() {
                // Index borrow (muse 36151): the borrow pass has
                // already validated the shape, emitted the bounds
                // guard (shared) or the cell (`&mut`), and placed
                // the release; a shared `&v[i]` lowers direct.
                Expr::Path(_) | Expr::Field { .. } | Expr::Index { .. } => Ok(format!(
                    "&{}",
                    lower_expr(inner, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                )),
                // Desugar batch (muse 35798): a reborrow passes
                // through verbatim as `&(*r)` (the parenthesized
                // form is the one the SLA probes verified).
                Expr::Deref(_) => Ok(format!(
                    "&({})",
                    lower_expr(inner, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                )),
                _ => Err(RsaError::lower(format!(
                    "in fn '{fname}': borrow of this shape only lowers in `let` / call-argument position in the M4 slice"
                ))),
            }
        }
        Expr::Deref(x) => Ok(format!(
            "*{}",
            lower_expr(x, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
        )),
        Expr::Unary(op, x) => Ok(format!(
            "({op}{})",
            lower_expr(x, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
        )),
        Expr::Binary(op, l, r) => {
            // Cluster 5 (muse 44318): SLA `&&`/`||` evaluate both
            // sides (eager), but Rust short-circuits: the right side
            // must not run when the left decides the result (Hark B1:
            // `t(false) && t(true)` printed `eval true` on the chain;
            // `v.len() > 0 && v[0] > 0` indexed out of bounds on an
            // empty Vec). Desugar to an SLA `if` expression, which
            // only evaluates the taken arm (probed in
            // /media/vdb/ruili/cluster5/probe_if_value.sla and
            // probe_if_positions.sla: `if` as a value works in
            // let-init, condition, return, call-arg and while-condition
            // positions). `a && b` -> `(if a { b } else { false })`,
            // `a || b` -> `(if a { true } else { b })`. Operands are
            // bool (typeck enforces it), so no move/borrow hazard is
            // introduced; moveck/typeck still see the original `&&`.
            if op == "&&" || op == "||" {
                let ls =
                    lower_expr(l, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
                let rs = if scalar_block_parts(r).is_some() {
                    // Render the checked value block only inside the
                    // taken right-hand arm, never as a prelude.
                    lower_expected(r, "bool", StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                } else {
                    lower_expr(r, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                };
                return Ok(if op == "&&" {
                    format!("(if {ls} {{ {rs} }} else {{ false }})")
                } else {
                    format!("(if {ls} {{ true }} else {{ {rs} }})")
                });
            }
            // S07 fix (muse 34135): SLA `==` on strings compares
            // handles, so a string `==`/`!=` must lower to a content
            // comparison - `str_eq` for raw Strings, `str_equal`
            // for Str. Anything the frontend cannot prove a string
            // is loudly rejected instead of silently comparing
            // handles (or mixing raw String with Str, which do not
            // interoperate - S05). Non-string operands pass through
            // verbatim, as before.
            if op == "==" || op == "!=" {
                let kl = expr_str_kind(l, local_strs, cur, cx);
                let kr = expr_str_kind(r, local_strs, cur, cx);
                match (kl, kr) {
                    (Some(a), Some(b)) if a.is_raw() && b.is_raw() => {
                        let call = format!(
                            "str_eq({}, {})",
                            lower_expr(l, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
                            lower_expr(r, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                        );
                        if op == "==" {
                            Ok(format!("({call})"))
                        } else {
                            Ok(format!("(!{call})"))
                        }
                    }
                    (Some(StrKind::Str), Some(StrKind::Str)) => {
                        let call = format!(
                            "str_equal({}, {})",
                            lower_expr(l, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
                            lower_expr(r, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                        );
                        if op == "==" {
                            Ok(format!("({call})"))
                        } else {
                            Ok(format!("(!{call})"))
                        }
                    }
                    (Some(_), Some(_)) => Err(RsaError::lower(format!(
                        "in fn '{fname}': string '{op}' with mixed String/Str operands: one side is a raw String and the other a Str (they do not interoperate - see S05); compare values of the same string form"
                    ))),
                    (Some(_), None) | (None, Some(_)) => Err(RsaError::lower(format!(
                        "in fn '{fname}': string '{op}' against a non-string operand: the other side cannot be proven a string (string '{op}' lowers to a content comparison only when both sides are proven strings - S07 fix, muse 34135)"
                    ))),
                    (None, None) => Ok(format!(
                        "({} {op} {})",
                        lower_expr(l, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
                        lower_expr(r, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                    )),
                }
            } else {
                Ok(format!(
                    "({} {op} {})",
                    lower_expr(l, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
                    lower_expr(r, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
                ))
            }
        }
        Expr::Range(..) => Err(RsaError::lower(format!(
            "in fn '{fname}': range 'a..b' only lowers as a for-loop iterable in M3"
        ))),
        Expr::Cast(x, ty) => Ok(format!(
            "({} as {})",
            lower_expr(x, in_main, fname, ret_ty, cur, locals, local_strs, cx)?,
            map_ty(ty, &format!("fn '{fname}'"), cur, cx)?
        )),
        Expr::Try(inner) => lower_try(inner, in_main, fname, ret_ty, cur, locals, local_strs, cx),
        Expr::Block(_) => Err(RsaError::lower(format!(
            "in fn '{fname}': block as a value is not in the M1 preview slice"
        ))),
        Expr::If { .. } => Err(RsaError::lower(format!(
            "in fn '{fname}': `if` as a value lands in M2; use `if` as a statement"
        ))),
        Expr::While { .. } | Expr::Loop(_) | Expr::For { .. } => Err(RsaError::lower(
            format!("in fn '{fname}': loop as a value is not in the M1 preview slice"),
        )),
        Expr::Match { scrutinee, arms } => {
            let mut s = format!(
                "match {} {{\n",
                lower_expr(scrutinee, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
            );
            let arms = expand_wildcard_arms(arms, cur, cx, fname)?;
            for arm in &arms {
                s.push_str("    ");
                s.push_str(&lower_pattern(&arm.pattern, cur, cx, fname)?);
                s.push_str(" => { ");
                for st in &arm.stmts {
                    s.push_str(&lower_stmt(st, 0, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
                }
                if let Some(tail) = &arm.tail {
                    s.push_str(&lower_expr(tail, in_main, fname, ret_ty, cur, locals, local_strs, cx)?);
                    s.push(' ');
                }
                s.push_str("},\n");
            }
            s.push('}');
            Ok(s)
        }
        Expr::StructLit { name, fields } => {
            lower_struct_lit(name, fields, StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx)
        }
        Expr::BuiltinPrint { name, args } => {
            lower_builtin_print(name, args, in_main, fname, ret_ty, cur, locals, local_strs, cx)
        }
        Expr::Tuple(_) => Err(RsaError::lower(format!(
            "in fn '{fname}': tuple lowering lands in M2"
        ))),
        Expr::Array(_) => Err(RsaError::lower(format!(
            "in fn '{fname}': array literal lowering lands in M3"
        ))),
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_args(
    args: &[Expr],
    param_tys: Option<&[String]>,
    site: StrSite,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let mut parts = Vec::new();
    for (i, a) in args.iter().enumerate() {
        match param_tys.and_then(|tys| tys.get(i)) {
            // S05 fix (muse 34483) + S06 (muse 35183): each argument
            // lowers against its declared parameter type, which
            // takes the view/copy for a string slot (or a
            // Result/Option payload slot) and lowers everything else
            // normally. Unknown parameters (None) lower plainly.
            Some(ty) => parts.push(lower_expected(
                a, ty, site, in_main, fname, ret_ty, cur, locals, local_strs, cx,
            )?),
            None => parts.push(lower_expr(a, in_main, fname, ret_ty, cur, locals, local_strs, cx)?),
        }
    }
    Ok(parts.join(", "))
}

/// `expr?` (PLAN.md §2): expand to a match with an early
/// `return Err(e)`. Only same-error-type passthrough: the enclosing
/// fn must return `Result<T, E>`; when the `?` operand is a direct
/// call to a known fn returning `Result<T2, E2>`, `E2` must equal
/// `E` (no `From` conversion in the subset). `?` on `Option` and
/// `?` in `main` (whose return is the i32 exit code) are loud
/// rejections in v1, registered for later steps.
#[allow(clippy::too_many_arguments)]
fn lower_try(
    inner: &Expr,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    if in_main {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': `?` in main is rejected in v1: main must return i32 (the exit code); use `?` in a helper returning Result and match on it in main"
        )));
    }
    let err_ty = match split_generic(&norm_ty(ret_ty)) {
        Some((base, args)) if base == "Result" && args.len() == 2 => args[1].clone(),
        _ => {
            return Err(RsaError::lower(format!(
                "in fn '{fname}': `?` requires the enclosing function to return Result<T, E> in v1 (the enclosing function returns '{ret_ty}'; `?` on Option lands later)"
            )));
        }
    };
    // Cross-type check, where the operand's error type is known: a
    // direct call to a same-crate fn with a declared Result return.
    // Anything else has no inferable error type at this stage (no
    // type inference in the frontend); the SLA compiler verifies the
    // match arms, and that limit is registered in the step REPORT.
    if let Expr::Call { func, .. } = inner {
        if let Expr::Path(p) = func.as_ref() {
            if let Ok(Resolved::Local(mangled)) = cx.resolve_name(cur, p) {
                if let Some(Some(callee_ret)) = cx.fn_ret(&mangled) {
                    if let Some((base, args)) = split_generic(&norm_ty(&callee_ret)) {
                        if base == "Result" && args.len() == 2 && args[1] != err_ty {
                            return Err(RsaError::lower(format!(
                                "in fn '{fname}': cross-error-type `?` is rejected: '{p}' returns Result<_, {}> but the enclosing function returns Result<_, {err_ty}> (From conversions are out of the subset)",
                                args[1]
                            )));
                        }
                    }
                }
            }
        }
    }
    let inner_s = lower_expr(inner, in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
    Ok(format!(
        "match {inner_s} {{\n    Ok(v) => {{ v }},\n    Err(e) => {{ return Err(e); }},\n}}"
    ))
}

/// Lower a struct literal, checking field names against the declaration
/// (unknown / repeated / missing fields are all loud errors).
#[allow(clippy::too_many_arguments)]
/// Desugar batch (muse 35798): lower a tuple-struct construction
/// `S(a, b, ...)` as a struct literal with the synthetic `__tuple_N`
/// field names. `site` is View for a value position and Copy for a
/// return position (a returned struct's string fields must own their
/// bytes, S05/S06). Arity is checked loudly; a call on a named-field
/// struct is rejected by the caller.
#[allow(clippy::too_many_arguments)]
fn lower_tuple_struct_call(
    name: &str,
    mangled: &str,
    args: &[Expr],
    site: StrSite,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let declared = cx.struct_field_tys(mangled).ok_or_else(|| {
        RsaError::lower(format!(
            "in fn '{fname}': tuple struct '{name}' has no struct declaration in scope"
        ))
    })?;
    if args.len() != declared.len() {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': tuple struct '{name}' takes exactly {} arguments, got {}",
            declared.len(),
            args.len()
        )));
    }
    let fields: Vec<(String, Expr)> = declared
        .iter()
        .zip(args.iter())
        .map(|((fname2, _), a)| (fname2.clone(), a.clone()))
        .collect();
    lower_struct_lit(
        name, &fields, site, in_main, fname, ret_ty, cur, locals, local_strs, cx,
    )
}

fn lower_struct_lit(
    name: &str,
    fields: &[(String, Expr)],
    site: StrSite,
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    let mangled = match cx.resolve_name(cur, name) {
        Ok(Resolved::Local(m)) => m,
        Ok(Resolved::External(bare)) => {
            return Err(RsaError::lower(format!(
                "in fn '{fname}': struct literal '{bare}' names a package item, not a struct"
            )));
        }
        Err(_) => {
            return Err(RsaError::lower(format!(
                "in fn '{fname}': struct literal '{name}' has no struct declaration in scope (M2 second step is multi-file within the crate; cross-crate structs land later)"
            )));
        }
    };
    let declared = cx.struct_field_tys(&mangled).ok_or_else(|| {
        RsaError::lower(format!(
            "in fn '{fname}': struct literal '{name}' has no struct declaration in scope"
        ))
    })?;
    let declared_names: Vec<String> = declared.iter().map(|(n, _)| n.clone()).collect();
    let mut seen: Vec<String> = Vec::new();
    let mut s = format!("{mangled} {{ ");
    for (i, (fname2, fexpr)) in fields.iter().enumerate() {
        if !declared_names.contains(fname2) {
            return Err(RsaError::lower(format!(
                "in fn '{fname}': struct literal '{name}' has unknown field '{fname2}'"
            )));
        }
        if seen.contains(fname2) {
            return Err(RsaError::lower(format!(
                "in fn '{fname}': struct literal '{name}' repeats field '{fname2}'"
            )));
        }
        seen.push(fname2.clone());
        if i > 0 {
            s.push_str(", ");
        }
        // S06 fix (muse 35183): each field lowers against its
        // declared type, so a raw String field takes the view (or
        // the owned copy in return position), and a Some/Ok/Err
        // field value takes it at the payload.
        let fty = declared
            .iter()
            .find(|(n, _)| n == fname2)
            .map(|(_, t)| t.clone())
            .unwrap_or_default();
        s.push_str(&format!(
            "{fname2}: {}",
            lower_expected(fexpr, &fty, site, in_main, fname, ret_ty, cur, locals, local_strs, cx)?
        ));
    }
    if declared.len() != fields.len() {
        let missing: Vec<&String> = declared_names
            .iter()
            .filter(|f| !seen.contains(*f))
            .collect();
        return Err(RsaError::lower(format!(
            "in fn '{fname}': struct literal '{name}' is missing field(s): {}",
            missing
                .iter()
                .map(|m| m.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        )));
    }
    s.push_str(" }");
    Ok(s)
}

/// Cluster 4 (muse 44191): expand a `_` arm into explicit arms for the
/// variants it covers. SLA's match parser has no wildcard arm form
/// (`parse_enum_pattern` only accepts a variant head), so a verbatim `_`
/// fails `sla build-exe` with a syntax error. The expansion preserves
/// semantics: typeck has already proved the match exhaustive (E0004,
/// via the moveck check in the emit pipeline), so the `_` arm covers
/// exactly the variants no earlier arm covers; arms after it are
/// unreachable in Rust and are dropped. Payload variants take unused
/// `__wild` bindings (probed: SLA accepts an unused binding, and
/// `Err(__wild)` builds and runs). When the scrutinee's enum cannot be
/// determined from the sibling arms (a wildcard-only match, or a bare
/// user-enum variant), this rejects loudly instead of emitting
/// unparseable SLA.
fn expand_wildcard_arms(
    arms: &[MatchArm],
    cur: &[String],
    cx: &Cx,
    fname: &str,
) -> RsaResult<Vec<MatchArm>> {
    if has_i32_match_patterns(arms) {
        return Err(RsaError::lower("integer literal match is only supported as a statement"));
    }
    if arms.first().is_some_and(|arm| arm.if_let == Some(IfLetKind::UnitEnum)) {
        let [matched, otherwise] = arms else {
            return Err(RsaError::lower("invalid checked if-let arms"));
        };
        let Pattern::Variant { path, bindings } = &matched.pattern else {
            return Err(RsaError::lower("invalid checked if-let pattern"));
        };
        let Some((ty, variant)) = path.rsplit_once("::") else {
            return Err(RsaError::lower("missing checked if-let enum type"));
        };
        let source = cx.source_unit_enum(cur, ty)?;
        if !bindings.is_empty() || !matches!(otherwise.pattern, Pattern::Wildcard)
            || !source.variants().any(|v| v == variant)
        {
            return Err(RsaError::lower("invalid checked if-let pattern or fallback"));
        }
        let mut expanded = vec![matched.clone()];
        for name in source.variants().filter(|name| *name != variant) {
            // Expand with variants of the actual enum, not the
            // built-in Option/Result rule for bare names.
            expanded.push(MatchArm {
                if_let: None,
                pattern: Pattern::Variant {
                    path: format!("{ty}::{name}"),
                    bindings: Vec::new(),
                },
                stmts: otherwise.stmts.clone(),
                tail: otherwise.tail.clone(),
            });
        }
        return Ok(expanded);
    }
    let Some(wild_idx) = arms
        .iter()
        .position(|a| matches!(a.pattern, Pattern::Wildcard))
    else {
        return Ok(arms.to_vec());
    };
    // The enum is determined from the sibling variant arms before the
    // wildcard (arms after it are unreachable). Bare `Some`/`None` mean
    // Option, bare `Ok`/`Err` mean Result, a qualified `T::V` resolves
    // through `Cx::enum_variants`.
    let mut covered: Vec<String> = Vec::new();
    // (path prefix for emitted arms, variant list as (name, payload arity))
    let mut found: Option<(String, Vec<(String, usize)>)> = None;
    for arm in &arms[..wild_idx] {
        let Pattern::Variant { path, .. } = &arm.pattern else {
            continue;
        };
        let bare = path.rsplit("::").next().unwrap_or(path).to_string();
        covered.push(bare.clone());
        if found.is_some() {
            continue;
        }
        found = Some(match bare.as_str() {
            "Some" | "None" => (
                String::new(),
                vec![("Some".to_string(), 1), ("None".to_string(), 0)],
            ),
            "Ok" | "Err" => (
                String::new(),
                vec![("Ok".to_string(), 1), ("Err".to_string(), 1)],
            ),
            _ => {
                if let Some((ty_path, _)) = path.rsplit_once("::") {
                    // Qualified builtin spellings (`Option::Some`,
                    // `Result::Err`) resolve the same way as the bare
                    // ones; anything else goes through the crate enum
                    // table.
                    if ty_path == "Option" {
                        (
                            String::new(),
                            vec![("Some".to_string(), 1), ("None".to_string(), 0)],
                        )
                    } else if ty_path == "Result" {
                        (
                            String::new(),
                            vec![("Ok".to_string(), 1), ("Err".to_string(), 1)],
                        )
                    } else {
                        match cx.enum_variants(cur, ty_path) {
                            Some(vs) => (
                                ty_path.to_string(),
                                vs.into_iter().map(|(n, p)| (n, p.len())).collect(),
                            ),
                            None => {
                                return Err(RsaError::lower(format!(
                                    "in fn '{fname}': match pattern '{path}' names an unknown enum; cannot expand the `_` arm"
                                )))
                            }
                        }
                    }
                } else {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': match pattern '{path}' is a bare user-enum variant; cannot expand the `_` arm (qualify it as `Enum::{bare}`)"
                    )));
                }
            }
        });
    }
    let Some((prefix, variants)) = found else {
        return Err(RsaError::lower(format!(
            "in fn '{fname}': a `_` arm with no sibling variant arm cannot be expanded: the scrutinee's enum is not known at lowering (write the variants out explicitly)"
        )));
    };
    // Every sibling arm must belong to the determined enum; a mixed
    // match is an invalid program typeck should have caught.
    for c in &covered {
        if !variants.iter().any(|(n, _)| n == c) {
            return Err(RsaError::lower(format!(
                "in fn '{fname}': match arm '{c}' is not a variant of the enum the `_` arm expands over; cannot expand the `_` arm"
            )));
        }
    }
    let wild = &arms[wild_idx];
    let mut out: Vec<MatchArm> = arms[..wild_idx].to_vec();
    for (vname, arity) in &variants {
        if covered.iter().any(|c| c == vname) {
            continue;
        }
        let path = if prefix.is_empty() {
            vname.clone()
        } else {
            format!("{prefix}::{vname}")
        };
        let bindings = (0..*arity)
            .map(|i| {
                if i == 0 {
                    "__wild".to_string()
                } else {
                    format!("__wild_{i}")
                }
            })
            .collect();
        out.push(MatchArm {
            if_let: None,
            pattern: Pattern::Variant { path, bindings },
            stmts: wild.stmts.clone(),
            tail: wild.tail.clone(),
        });
    }
    Ok(out)
}

fn lower_pattern(p: &Pattern, cur: &[String], cx: &Cx, fname: &str) -> RsaResult<String> {
    match p {
        Pattern::Wildcard => Ok("_".to_string()),
        Pattern::I32Literal(_) => Err(RsaError::lower(
            "integer literal match is only supported as a statement",
        )),
        Pattern::Variant { path, bindings } => {
            // `Type::Variant`: resolve the type part so cross-module
            // enums mangle (`helper::Shape::Circle` ->
            // `helper__Shape::Circle`). Single-segment paths (Some /
            // None / bare variants) pass through unchanged.
            let lowered_path = if path.contains("::") {
                let mut parts: Vec<&str> = path.split("::").collect();
                let variant = parts.pop().unwrap();
                let ty_path = parts.join("::");
                match cx.resolve_name(cur, &ty_path) {
                    Ok(Resolved::Local(mangled)) => {
                        let is_enum = cx
                            .items
                            .values()
                            .any(|info| info.mangled == mangled && info.kind == Kind::Enum);
                        if !is_enum {
                            return Err(RsaError::lower(format!(
                                "in fn '{fname}': match pattern '{path}' names '{ty_path}', which is not an enum"
                            )));
                        }
                        format!("{mangled}::{variant}")
                    }
                    Ok(Resolved::External(_)) => {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': match pattern '{path}' names a package item, not an enum"
                        )));
                    }
                    Err(_) => {
                        return Err(RsaError::lower(format!(
                            "in fn '{fname}': match pattern '{path}' has an unresolved enum type '{ty_path}'"
                        )));
                    }
                }
            } else {
                path.clone()
            };
            if bindings.is_empty() {
                Ok(lowered_path)
            } else {
                Ok(format!("{}({})", lowered_path, bindings.join(", ")))
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn lower_builtin_print(
    name: &str,
    args: &[Expr],
    in_main: bool,
    fname: &str,
    ret_ty: &str,
    cur: &[String],
    locals: &HashSet<String>,
    local_strs: &HashMap<String, StrKind>,
    cx: &Cx,
) -> RsaResult<String> {
    match name {
        SCALAR_LITERAL_ARRAY_READ => {
            let [block] = args else {
                return Err(RsaError::lower("invalid checked literal array read"));
            };
            if scalar_block_parts(block).is_none() {
                return Err(RsaError::lower("literal array read lost its checked element block"));
            }
            lower_expected(block, "i32", StrSite::View, in_main, fname, ret_ty, cur, locals, local_strs, cx)
        }
        ORDERED_FORMAT | SCOPED_BOOL => {
            let [Expr::Block(stmts)] = args else {
                return Err(RsaError::lower("invalid internal sequenced expression"));
            };
            let Some((Stmt::Expr(tail), setup)) = stmts.split_last() else {
                return Err(RsaError::lower("missing result in internal sequenced expression"));
            };
            // SLA does not have a bare value-block expression. A constant
            // if-expression provides a lexical block at the same evaluation
            // point; enclosing branches and short-circuiting stay lazy.
            let mut out = String::from("(if true {\n");
            for st in setup {
                out.push_str(&lower_stmt(st, 1, in_main, ret_ty, fname, cur, locals, local_strs, cx)?);
            }
            out.push_str(&lower_expr(tail, in_main, fname, ret_ty, cur, locals, local_strs, cx)?);
            out.push_str(if name == ORDERED_FORMAT {
                " } else { format(\"\") })"
            } else {
                " } else { false })"
            });
            Ok(out)
        }
        "println" | "format" => {
            let (fmt, rest) = split_fmt_args(args, fname, name)?;
            let mut s = format!("{name}(\"{fmt}\"");
            for a in rest {
                s.push_str(", ");
                s.push_str(&lower_expr(a, in_main, fname, ret_ty, cur, locals, local_strs, cx)?);
            }
            s.push(')');
            Ok(s)
        }
        // Desugar batch (muse 35798): the hoist pass rewrites a
        // statement-level `print!` into `print_str!` of a temp-bound
        // format! result; it lowers to str_print of the Str view
        // (no trailing newline, S05 machinery).
        "print_str" => {
            if args.len() != 1 {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': internal `print_str!` takes exactly one argument"
                )));
            }
            // Desugar batch (muse 35798): the hoisted temp is
            // always a format! result -- a String buffer, not a
            // slice -- so the view must go through STRING_BUF_AS_STR
            // (the form the SLA codegen itself uses for String
            // values, println.rs emit_print_string_value). Probed:
            // STR_LEN on a format!-with-args result reads the buffer
            // length (28), not the content length, so the direct
            // form prints trailing NULs; the nested form prints
            // exactly. A string literal takes the direct form
            // (BUF_AS_STR on a literal reads one byte too many).
            // The temp is a bare local, so expanding the macro twice
            // (once per field) evaluates nothing twice (S05 rule).
            let v = if matches!(&args[0], Expr::Path(_)) {
                let lowered =
                    lower_expr(&args[0], in_main, fname, ret_ty, cur, locals, local_strs, cx)?;
                format!(
                    "Str {{ ptr: STR_PTR(STRING_BUF_AS_STR({lowered})) as u64, len: STR_LEN(STRING_BUF_AS_STR({lowered})) }}"
                )
            } else {
                lower_str_view_arg(
                    &args[0], in_main, fname, ret_ty, cur, locals, local_strs, cx,
                )?
            };
            Ok(format!("str_print({v})"))
        }
        "print" => Err(RsaError::lower(format!(
            "in fn '{fname}': `print!` is only supported as a statement in v1 (a `print!` in value position has no verified SLA form); use println!"
        ))),
        "eprintln" => Err(RsaError::lower(format!(
            "in fn '{fname}': `eprintln!` has no verified SLA form in v1; use println!"
        ))),
        _ => Err(RsaError::lower(format!(
            "in fn '{fname}': builtin `{name}!` is not handled by lowering"
        ))),
    }
}

fn split_fmt_args<'a>(
    args: &'a [Expr],
    fname: &str,
    name: &str,
) -> RsaResult<(String, &'a [Expr])> {
    match args.first() {
        Some(Expr::Str(s)) => Ok((s.clone(), &args[1..])),
        Some(_) => Err(RsaError::lower(format!(
            "in fn '{fname}': `{name}!` first argument must be a string literal in v1"
        ))),
        None => Err(RsaError::lower(format!(
            "in fn '{fname}': `{name}!` needs a format string"
        ))),
    }
}

/// A char literal lowers to its rune code as an integer literal.
fn char_code(s: &str, fname: &str) -> RsaResult<String> {
    let mut it = s.chars();
    match (it.next(), it.next(), it.next()) {
        (Some(c), None, None) => Ok((c as u32).to_string()),
        (Some('\\'), Some(e), None) => {
            let v = match e {
                'n' => 10,
                't' => 9,
                'r' => 13,
                '\\' => 92,
                '\'' => 39,
                '0' => 0,
                _ => {
                    return Err(RsaError::lower(format!(
                        "in fn '{fname}': char escape '\\{e}' is not in the M1 preview slice"
                    )));
                }
            };
            Ok(v.to_string())
        }
        _ => Err(RsaError::lower(format!(
            "in fn '{fname}': char literal '{s}' is not in the M1 preview slice"
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::{Crate, LoadedModule, Package};
    use crate::parser::parse_source;

    fn emit(src: &str) -> String {
        emit_sla(&parse_source(src).unwrap()).unwrap()
    }

    /// Build a crate from (module path, source) pairs, no packages.
    fn krate(modules: &[(&[&str], &str)]) -> Crate {
        let mut ms = Vec::new();
        for (path, src) in modules {
            ms.push(LoadedModule {
                path: path.iter().map(|s| s.to_string()).collect(),
                items: parse_source(src).unwrap().items,
                file_path: PathBuf::new(),
                dir: PathBuf::new(),
            });
        }
        Crate {
            modules: ms,
            packages: Vec::new(),
            pkg_symbols: HashMap::new(),
        }
    }

    fn emit_krate(modules: &[(&[&str], &str)]) -> String {
        emit_sla_crate(&krate(modules)).unwrap()
    }

    #[test]
    fn emits_minimal_main() {
        let sla = emit("fn main() { println!(\"hi\"); }");
        assert!(sla.contains("fn main() -> i32"), "{sla}");
        assert!(sla.contains("println(\"{}\", format(\"hi\"));"), "{sla}");
        assert!(sla.contains("return 0;"), "{sla}");
        assert!(sla.contains("@import \"sa_std/io/print.sai\""), "{sla}");
    }

    // Cluster 6 slice 1 (muse 44477/44585): println!/format! desugar —
    // build with format! first, then one println!("{}", built).
    #[test]
    fn cluster6_println_wraps_format() {
        let sla = emit("fn main() -> i32 { println!(\"outer={}\", 1); return 0; }");
        assert!(
            sla.contains("println(\"{}\", format(\"outer={}\", 1));"),
            "{sla}"
        );
    }

    #[test]
    fn cluster6_escape_braces_become_args() {
        let sla = emit("fn main() -> i32 { println!(\"{{}} {}\", 1); return 0; }");
        assert!(
            sla.contains("println(\"{}\", format(\"{}{} {}\", \"{\", \"}\", 1));"),
            "{sla}"
        );
    }

    #[test]
    fn cluster6_named_and_positional_args() {
        let sla = emit(
            "fn main() -> i32 { let n = 4; println!(\"{n} {}\", 5); println!(\"{1} {0}\", \"a\", \"b\"); return 0; }",
        );
        assert!(
            sla.contains("println(\"{}\", format(\"{} {}\", n, 5));"),
            "{sla}"
        );
        assert!(
            sla.contains("println(\"{}\", format(\"{} {}\", \"b\", \"a\"));"),
            "{sla}"
        );
    }

    #[test]
    fn cluster6_format_value_position() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a={}\", 1); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let s = format(\"a={}\", 1);"), "{sla}");
        assert!(
            sla.contains("println(\"{}\", format(\"{}\", s));"),
            "{sla}"
        );
    }

    #[test]
    fn cluster6_spec_rejected_in_slice1() {
        // Slice 2 landed radix support, so `{:x}` now lowers; precision
        // stays a loud rejection.
        let e = emit_err("fn main() -> i32 { println!(\"{:.2}\", 255); return 0; }");
        assert!(e.contains("precision is not in the v1 slice"), "{e}");
        let e = emit_err("fn main() -> i32 { println!(\"{} {}\", 1); return 0; }");
        assert!(e.contains("not enough arguments"), "{e}");
    }

    // Cluster 6 slice 2 (muse 44477/44585): radix/width/Debug.
    #[test]
    fn cluster6_hex_and_width_helpers() {
        let sla = emit(
            "fn main() -> i32 { println!(\"{:x} {:X} {:b}\", 255, 255, 5); println!(\"[{:>5}] [{:<3}] [{:05}]\", 42, 7, 13); return 0; }",
        );
        assert!(sla.contains("fn rsa_fmt_int_base"), "{sla}");
        assert!(
            sla.contains("rsa_fmt_int_base((255 as i64), 16, 8, false, 0, 32, 1, false)"),
            "{sla}"
        );
        assert!(
            sla.contains("rsa_fmt_int_base((255 as i64), 16, 8, true, 0, 32, 1, false)"),
            "{sla}"
        );
        assert!(
            sla.contains("rsa_fmt_int_base((5 as i64), 2, 32, false, 0, 32, 1, false)"),
            "{sla}"
        );
        assert!(
            sla.contains("rsa_fmt_int_base((42 as i64), 10, 0, false, 5, 32, 1, false)"),
            "{sla}"
        );
        assert!(
            sla.contains("rsa_fmt_int_base((7 as i64), 10, 0, false, 3, 32, 0, false)"),
            "{sla}"
        );
        assert!(
            sla.contains("rsa_fmt_int_base((13 as i64), 10, 0, false, 5, 48, 1, true)"),
            "{sla}"
        );
    }

    #[test]
    fn cluster6_debug_option_match() {
        let sla = emit(
            "fn main() -> i32 { let o: Option<i32> = Some(3); println!(\"{:?}\", o); return 0; }",
        );
        assert!(sla.contains("match o {"), "{sla}");
        assert!(
            sla.contains("Some(__fmt_v) => { format(\"Some({})\", __fmt_v) },"),
            "{sla}"
        );
        assert!(sla.contains("None => { format(\"None\") },"), "{sla}");
    }

    #[test]
    fn cluster6_debug_string_and_width() {
        let sla = emit(
            "fn main() -> i32 { println!(\"{:?}\", \"hi\"); println!(\"[{:>5}]\", \"ab\"); return 0; }",
        );
        assert!(sla.contains("fn rsa_debug_string"), "{sla}");
        assert!(
            sla.contains("rsa_debug_string(format(\"{}\", \"hi\"))"),
            "{sla}"
        );
        assert!(sla.contains("fn rsa_fmt_pad_string"), "{sla}");
        assert!(
            sla.contains("rsa_fmt_pad_string(format(\"{}\", \"ab\"), 5, 32, 1)"),
            "{sla}"
        );
    }

    #[test]
    fn cluster6_no_helpers_for_plain_fmt() {
        let sla = emit("fn main() -> i32 { println!(\"hi {}\", 1); return 0; }");
        assert!(!sla.contains("rsa_fmt_"), "{sla}");
        assert!(!sla.contains("rsa_debug_"), "{sla}");
    }

    #[test]
    fn cluster6_spec_rejects() {
        let e = emit_err("fn main() -> i32 { println!(\"{:?}\", 'a'); return 0; }");
        assert!(e.contains("`{:?}` on char"), "{e}");
        let e = emit_err("fn main() -> i32 { println!(\"{:x}\", \"hi\"); return 0; }");
        assert!(e.contains("radix format"), "{e}");
        let e = emit_err(
            "struct P { x: i32 } fn main() -> i32 { let p = P { x: 1 }; println!(\"{:>5}\", p.x); return 0; }",
        );
        assert!(e.contains("needs a provable argument type"), "{e}");
    }

    // Cluster 7 (muse 44732): i32 arithmetic wraps to 32 bits.
    #[test]
    fn cluster7_i32_add_wraps() {
        let sla = emit(
            "fn main() -> i32 { let mut x: i32 = 2147483647; let k = 1; x = x + k; println!(\"{}\", x); return 0; }",
        );
        assert!(sla.contains("((((x + k) as i64) << 32) >> 32)"), "{sla}");
    }

    // Cluster 7: `as u32` masks, `as u64` is unchanged.
    #[test]
    fn cluster7_cast_masks() {
        let sla = emit(
            "fn main() -> i32 { let a: i32 = -1; println!(\"{} {}\", a as u32, a as u64); return 0; }",
        );
        assert!(sla.contains("((a & 4294967295) as u32)"), "{sla}");
        assert!(sla.contains("(a as u64)"), "{sla}");
    }

    // Cluster 7: i32 `/` becomes the zero-check helper (+ wrap).
    #[test]
    fn cluster7_div_zero_helper() {
        let sla = emit(
            "fn d(a: i32, b: i32) -> i32 { return a / b; } fn main() -> i32 { println!(\"{}\", d(10, 0)); return 0; }",
        );
        assert!(sla.contains("fn rsa_div_raw_i32(a: i64, b: i64) -> i64"), "{sla}");
        assert!(sla.contains("panic(1804)"), "{sla}");
        assert!(sla.contains("(((rsa_div_raw_i32(a, b) as i64) << 32) >> 32)"), "{sla}");
        assert!(!sla.contains("return (a / b);"), "{sla}");
    }

    // Cluster 7: i32 `%` becomes the zero-check helper (no wrap).
    #[test]
    fn cluster7_rem_zero_helper() {
        let sla = emit(
            "fn d(a: i32, b: i32) -> i32 { return a % b; } fn main() -> i32 { println!(\"{}\", d(10, 0)); return 0; }",
        );
        assert!(sla.contains("fn rsa_rem_raw_i32(a: i64, b: i64) -> i64"), "{sla}");
        assert!(sla.contains("panic(1805)"), "{sla}");
        assert!(sla.contains("return rsa_rem_raw_i32(a, b);"), "{sla}");
        assert!(!sla.contains("return (a % b);"), "{sla}");
    }

    // Cluster 7: u64 `/` takes the unsigned helper (SLA `/` is
    // unsigned on u64); the signed helper must not be used.
    #[test]
    fn cluster7_u64_div_unsigned() {
        let sla = emit(
            "fn main() -> i32 { let a: u64 = 10; let b: u64 = 3; println!(\"{}\", a / b); return 0; }",
        );
        assert!(sla.contains("fn rsa_div_raw_u(a: u64, b: u64) -> u64"), "{sla}");
        assert!(sla.contains("rsa_div_raw_u(a, b)"), "{sla}");
        assert!(!sla.contains("rsa_div_raw(a, b)"), "{sla}");
    }

    // Cluster 7 (muse 44811): i32 MIN/-1 panics 1806 in the
    // per-width div helper (probed: p_mindiv32.sla).
    #[test]
    fn cluster7_min_div_overflow_i32() {
        let sla = emit(
            "fn d(a: i32, b: i32) -> i32 { return a / b; } fn main() -> i32 { println!(\"{}\", d(10, 0)); return 0; }",
        );
        assert!(sla.contains("fn rsa_div_raw_i32(a: i64, b: i64) -> i64"), "{sla}");
        assert!(sla.contains("if a == (0 - 2147483647 - 1) { panic(1806); }"), "{sla}");
    }

    // Cluster 7 (muse 44811): i64 MIN%-1 panics 1807 in the
    // per-width rem helper (probed: p_minrem.sla).
    #[test]
    fn cluster7_min_rem_overflow_i64() {
        let sla = emit(
            "fn d(a: i64, b: i64) -> i64 { return a % b; } fn main() -> i32 { println!(\"{}\", d(10, 0)); return 0; }",
        );
        assert!(sla.contains("fn rsa_rem_raw_i64(a: i64, b: i64) -> i64"), "{sla}");
        assert!(sla.contains("if a == (-9223372036854775807 - 1) { panic(1807); }"), "{sla}");
    }

    // Cluster 7: u32 `/` uses the signed i32 helper (values are
    // >= 0, so signed division is exact and the MIN check can never
    // fire); the unsigned helper must not be used.
    #[test]
    fn cluster7_u32_div_signed_helper() {
        let sla = emit(
            "fn main() -> i32 { let a: u32 = 10; let b: u32 = 3; println!(\"{}\", a / b); return 0; }",
        );
        assert!(sla.contains("rsa_div_raw_i32(a, b)"), "{sla}");
        assert!(!sla.contains("rsa_div_raw_u(a, b)"), "{sla}");
    }

    // Cluster 7: i64 arithmetic needs no wrap and no helpers.
    #[test]
    fn cluster7_i64_no_wrap() {
        let sla = emit(
            "fn main() -> i32 { let x: i64 = 5; let y: i64 = 3; println!(\"{} {}\", x + y, x / y); return 0; }",
        );
        assert!(sla.contains("(x + y)"), "{sla}");
        assert!(sla.contains("rsa_div_raw_i64(x, y)"), "{sla}");
        assert!(!sla.contains("<<"), "{sla}");
    }

    // Cluster 7: an unprovable operand type (struct field) passes
    // through as a plain `/` — no wrap, no helper call, no
    // regression. (The helper fns are still emitted crate-wide
    // whenever any `/` is present — scan superset, SLA accepts
    // unused fns — so only the call site is asserted here.)
    #[test]
    fn cluster7_projection_retains_integer_width() {
        let sla = emit(
            "struct P { x: i32 } fn main() -> i32 { let p = P { x: 10 }; println!(\"{}\", p.x / 2); return 0; }",
        );
        assert!(sla.contains("rsa_div_raw_i32(p.x, 2)"), "{sla}");
        assert!(!sla.contains("(p.x / 2)"), "{sla}");
    }

    // Cluster 8 (muse 44846): a char local prints as the character,
    // not its code — `str_from_rune` of the i32 code (SLA has no
    // char type or literal, probed: q_char.sla).
    #[test]
    fn cluster8_char_print_local() {
        let sla = emit(
            "fn main() -> i32 { let c = 'x'; println!(\"{}\", c); return 0; }",
        );
        assert!(sla.contains("str_from_rune(c)"), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
    }

    // Cluster 8: a call returning char renders the same way (the
    // scan must import str.sla for it too — the literal/local-only
    // scan missed this shape and the SLA build failed with
    // `Undefined call: str_from_rune`).
    #[test]
    fn cluster8_char_fnret() {
        let sla = emit(
            "fn get() -> char { return 'A'; } fn main() -> i32 { println!(\"{}\", get()); return 0; }",
        );
        assert!(sla.contains("str_from_rune(get())"), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
    }

    // Cluster 8: a char literal in a format hole renders the same way.
    #[test]
    fn cluster8_char_print_literal() {
        let sla = emit(
            "fn main() -> i32 { println!(\"{}\", 'x'); return 0; }",
        );
        assert!(sla.contains("str_from_rune(120)"), "{sla}");
    }

    // Cluster 8: a width on a char pads like a string, after the
    // `str_from_rune` rendering.
    #[test]
    fn cluster8_char_print_width() {
        let sla = emit(
            "fn main() -> i32 { let c = 'x'; println!(\"{:5}\", c); return 0; }",
        );
        assert!(sla.contains("str_from_rune(c)"), "{sla}");
        assert!(sla.contains("rsa_fmt_pad_string"), "{sla}");
    }

    // Cluster 8: `.len()` on a string literal is `str_len` of the
    // S05 view — never SLA `.len()` (which returns a constant 2,
    // probed: q_len3.sla).
    #[test]
    fn cluster8_strlen_literal() {
        let sla = emit(
            "fn main() -> i32 { println!(\"{}\", \"abc\".len()); return 0; }",
        );
        assert!(
            sla.contains("str_len(Str { ptr: STR_PTR(\"abc\") as u64, len: STR_LEN(\"abc\") })"),
            "{sla}"
        );
        assert!(!sla.contains(".len()"), "{sla}");
    }

    // Cluster 8: `.len()` on a local bound from a literal takes the
    // direct slice view.
    #[test]
    fn cluster8_strlen_raw_local() {
        let sla = emit(
            "fn main() -> i32 { let s = \"abc\"; println!(\"{}\", s.len()); return 0; }",
        );
        assert!(
            sla.contains("str_len(Str { ptr: STR_PTR(s) as u64, len: STR_LEN(s) })"),
            "{sla}"
        );
        assert!(!sla.contains(".len()"), "{sla}");
    }

    // Cluster 8: `.len()` on a String buffer takes the
    // STRING_BUF_AS_STR view (D-IMPL-4-F1: a direct STR_LEN would
    // read the capacity).
    #[test]
    fn cluster8_strlen_string_buf() {
        let sla = emit(
            "fn main() -> i32 { let s = String::from(\"ab\"); println!(\"{}\", s.len()); return 0; }",
        );
        assert!(
            sla.contains("str_len(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) })"),
            "{sla}"
        );
        assert!(!sla.contains(".len()"), "{sla}");
    }

    // Cluster 8: `.len()` on a `&str` parameter is `str_len` of the
    // Str local itself (D-IMPL-4-F1-LEN: SLA `.len()` on a Str value
    // emits `EXPAND len` -> UndefinedMacro, probed: q_len4.sla).
    #[test]
    fn cluster8_strlen_str_param() {
        let sla = emit(
            "fn f(s: &str) -> i32 { let n = s.len(); return n as i32; } fn main() -> i32 { println!(\"{}\", f(\"abc\")); return 0; }",
        );
        assert!(sla.contains("str_len(s)"), "{sla}");
        assert!(!sla.contains(".len()"), "{sla}");
    }

    // Cluster 8: `.len()` on a Vec still lowers to SLA `.len()`
    // (the string arm only fires for proven-string receivers).
    #[test]
    fn cluster8_strlen_vec_unchanged() {
        let sla = emit(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); println!(\"{}\", v.len()); return 0; }",
        );
        assert!(sla.contains("v.len()"), "{sla}");
        assert!(!sla.contains("str_len("), "{sla}");
    }

    #[test]
    fn and_or_desugar_to_lazy_if() {
        let sla = emit(
            "fn t(x: bool) -> bool { return x; }\nfn main() -> i32 { let r = t(false) && t(true); let s = t(true) || t(false); println!(\"{}\", r); println!(\"{}\", s); return 0; }",
        );
        assert!(
            sla.contains("let r = (if t(false) { t(true) } else { false });"),
            "{sla}"
        );
        assert!(
            sla.contains("let s = (if t(true) { true } else { t(false) });"),
            "{sla}"
        );
        assert!(!sla.contains("&&"), "{sla}");
        assert!(!sla.contains("||"), "{sla}");
    }

    #[test]
    fn and_guard_in_if_condition() {
        let sla = emit(
            "fn first_pos(v: &Vec<i32>) -> i32 { if v.len() > 0 && v[0] > 0 { return 1; } return 0; }\nfn main() -> i32 { let v: Vec<i32> = Vec::new(); println!(\"{}\", first_pos(&v)); return 0; }",
        );
        assert!(
            sla.contains("if (if (v.len() > 0) { (v[0] > 0) } else { false }) {"),
            "{sla}"
        );
        assert!(!sla.contains("&&"), "{sla}");
    }

    #[test]
    fn emits_fact_recursion() {
        let sla = emit(
            "fn fact(n: i32) -> i32 { if n <= 1 { return 1; } else { return n * fact(n - 1); } }\nfn main() -> i32 { let f = fact(10); println!(\"fact(10)={}\", f); return 0; }",
        );
        assert!(sla.contains("fn fact(n: i32) -> i32"), "{sla}");
        assert!(sla.contains("if (n <= 1) {"), "{sla}");
        // Cluster 7: the i32 `*` (and the inner `n - 1`) wrap to 32 bits.
        assert!(
            sla.contains("return ((((n * fact(((((n - 1) as i64) << 32) >> 32))) as i64) << 32) >> 32);"),
            "{sla}"
        );
        assert!(sla.contains("println(\"{}\", format(\"fact(10)={}\", f));"), "{sla}");
    }

    #[test]
    fn emits_args_count_with_helper() {
        let sla = emit(
            "fn main() -> i32 { let argc = std::env::args().count(); println!(\"argc={}\", argc); return 0; }",
        );
        assert!(sla.contains("@import \"sla_std/wrap/env.sla\""), "{sla}");
        assert!(sla.contains("fn rsa_args_count() -> u64"), "{sla}");
        assert!(sla.contains("let argc = rsa_args_count();"), "{sla}");
        // cxxvi: count comes straight from the argc primitive; the old
        // quote-counting body (quotes/2 over sla_env_args_json) silently
        // miscounted arguments containing a literal quote.
        assert!(sla.contains("return sla_env_argc();"), "{sla}");
        assert!(!sla.contains("sla_env_args_json()"), "{sla}");
        assert!(!sla.contains("quotes / 2"), "{sla}");
        assert!(!sla.contains("== 34"), "{sla}");
    }

    #[test]
    fn emits_format_and_exit_code() {
        let sla = emit(
            "fn add(a: i32, b: i32) -> i32 { return a + b; }\nfn main() -> i32 { let s = add(40, 2); let msg = format!(\"40+2={}\", s); println!(\"{}\", msg); return 3; }",
        );
        assert!(sla.contains("fn add(a: i32, b: i32) -> i32"), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
        assert!(sla.contains("format(\"40+2={}\", s)"), "{sla}");
        assert!(sla.contains("println(\"{}\", format(\"{}\", msg));"), "{sla}");
        assert!(sla.contains("return 3;"), "{sla}");
    }

    #[test]
    fn emits_struct_item() {
        let sla = emit("struct Point { x: i32, y: i32 } fn main() {}");
        assert!(sla.contains("struct Point {"), "{sla}");
        assert!(sla.contains("x: i32,"), "{sla}");
        assert!(sla.contains("y: i32,"), "{sla}");
    }

    #[test]
    fn emits_struct_literal_and_field() {
        let sla = emit(
            "struct Point { x: i32, y: i32 }\nfn bump(p: Point) -> Point { return Point { x: p.x + 1, y: p.y }; }\nfn main() -> i32 { let p = Point { x: 7, y: 2 }; println!(\"a={} b={}\", p.x, p.y); return 0; }",
        );
        assert!(sla.contains("struct Point {"), "{sla}");
        assert!(sla.contains("Point { x: ((((p.x + 1) as i64) << 32) >> 32), y: p.y }"), "{sla}");
        assert!(sla.contains("Point { x: 7, y: 2 }"), "{sla}");
        assert!(sla.contains("println(\"{}\", format(\"a={} b={}\", p.x, p.y));"), "{sla}");
    }

    #[test]
    fn emits_option_match() {
        let sla = emit(
            "fn pick(flag: i32) -> Option<i32> { if flag == 0 { return None; } else { return Some(flag * 2); } }\nfn describe(m: Option<i32>) -> i32 { return match m { Some(v) => v, None => 0, }; }\nfn main() -> i32 { let a = describe(pick(21)); println!(\"a={}\", a); return 0; }",
        );
        assert!(sla.contains("@import \"sa_std/core/option.sa\""), "{sla}");
        assert!(sla.contains("fn pick(flag: i32) -> Option<i32>"), "{sla}");
        assert!(sla.contains("match m {"), "{sla}");
        assert!(sla.contains("Some(v) => { v },"), "{sla}");
        assert!(sla.contains("None => { 0 },"), "{sla}");
    }

    #[test]
    fn emits_result_match() {
        let sla = emit(
            "fn halve(x: i32) -> Result<i32, i32> { if x == 0 { return Err(1); } else { return Ok(x / 2); } }\nfn describe(r: Result<i32, i32>) -> i32 { return match r { Ok(v) => v, Err(e) => 0 - e, }; }\nfn main() -> i32 { return 0; }",
        );
        assert!(sla.contains("@import \"sa_std/core/result.sa\""), "{sla}");
        assert!(sla.contains("fn halve(x: i32) -> Result<i32, i32>"), "{sla}");
        assert!(sla.contains("Ok(v) => { v },"), "{sla}");
        assert!(sla.contains("Err(e) => { ((((0 - e) as i64) << 32) >> 32) },"), "{sla}");
    }

    #[test]
    fn expands_option_wildcard_arm_to_none() {
        // Cluster 4 (muse 44191): a `_` arm on Option expands to the
        // uncovered variant; no verbatim `_` reaches the .sla.
        let sla = emit(
            "fn main() -> i32 { let o: Option<i32> = Some(3); match o { Some(v) => { println!(\"{}\", v); }, _ => { println!(\"other\"); } } return 0; }",
        );
        assert!(sla.contains("Some(v) => {"), "{sla}");
        assert!(sla.contains("None => {"), "{sla}");
        assert!(!sla.contains("_ =>"), "{sla}");
    }

    #[test]
    fn expands_result_wildcard_arm_with_unused_binding() {
        // Cluster 4 (muse 44191): a payload variant the `_` arm covers
        // takes an unused `__wild` binding; the value position goes
        // through lower_expr_ret.
        let sla = emit(
            "fn halve(x: i32) -> Result<i32, i32> { if x == 0 { return Err(1); } else { return Ok(x / 2); } }\nfn describe(r: Result<i32, i32>) -> i32 { return match r { Ok(v) => v, _ => 0, }; }\nfn main() -> i32 { return 0; }",
        );
        assert!(sla.contains("Ok(v) => { v },"), "{sla}");
        assert!(sla.contains("Err(__wild) => { 0 },"), "{sla}");
        assert!(!sla.contains("_ =>"), "{sla}");
    }

    #[test]
    fn expands_user_enum_wildcard_arm() {
        // Cluster 4 (muse 44191): a `_` arm on a user enum expands to
        // every uncovered variant, with one `__wild` binding per
        // payload slot; arms after the wildcard are unreachable and
        // are dropped.
        let sla = emit(
            "enum E { A(i32), B, C(i32, i32) }\nfn main() -> i32 { let e = E::A(5); match e { E::A(x) => { println!(\"{}\", x); }, _ => { println!(\"other\"); }, E::B => { println!(\"b\"); } } return 0; }",
        );
        assert!(sla.contains("E::A(x) => {"), "{sla}");
        assert!(sla.contains("E::B => {"), "{sla}");
        assert!(sla.contains("E::C(__wild, __wild_1) => {"), "{sla}");
        assert!(!sla.contains("_ =>"), "{sla}");
        // The E::B arm after the wildcard is unreachable: it appears
        // exactly once, as the expansion of `_`, not twice.
        assert_eq!(sla.matches("E::B =>").count(), 1, "{sla}");
    }

    #[test]
    fn rejects_wildcard_only_match() {
        // Cluster 4 (muse 44191): a `_` arm with no sibling variant
        // arm cannot be expanded — the scrutinee's enum is not known
        // at lowering — so it rejects loudly instead of emitting
        // unparseable SLA.
        let f = parse_source(
            "fn main() -> i32 { let o: Option<i32> = Some(3); match o { _ => { println!(\"x\"); } } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("cannot be expanded"),
            "{e}"
        );
    }

    #[test]
    fn tuple_struct_desugars_to_named_fields() {
        // Desugar batch (muse 35798): `struct P(i32)` is a tuple
        // struct; construction `P(1)` and access `p.0` desugar to
        // the synthetic `__tuple_0` field.
        let f = parse_source(
            "struct P(i32); fn main() { let p = P(1); println!(\"{}\", p.0); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("__tuple_0: i32"), "{sla}");
        assert!(sla.contains("P { __tuple_0: 1 }"), "{sla}");
        assert!(sla.contains("p.__tuple_0"), "{sla}");
    }

    #[test]
    fn reborrow_through_deref_lowers() {
        // Desugar batch (muse 35798): `let s = &mut *r` passes the
        // reborrow through as `&(*r)` in the .sla.
        let f = parse_source(
            "fn main() { let mut x = 5; let r = &mut x; let s = &mut *r; *s = 7; println!(\"{}\", x); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("&(*r)"), "{sla}");
    }

    #[test]
    fn reborrow_write_then_use_source_lowers() {
        // D-core (r_a2): `*s = 9` through the reborrow, `s` read
        // after, then `*r = 1` once `s` is dead. The write through
        // `s` exempts its source `r` (D-core rule); the .sla releases
        // `s` after the print and `r` after the assign.
        let f = parse_source(
            "fn main() -> i32 { let mut x = 5; let r = &mut x; let s = &mut *r; *s = 9; println!(\"{}\", *s); *r = 1; println!(\"{}\", x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("&(*r)"), "{sla}");
        let w = sla.find("*s = 9").expect("write through s");
        let rs = sla.find("!s;").expect("release s");
        let ra = sla.find("*r = 1").expect("assign through r");
        let rr = sla.find("!r;").expect("release r");
        assert!(w < rs && rs < ra && ra < rr, "{sla}");
    }

    #[test]
    fn reborrow_write_as_last_use_then_use_source_lowers() {
        // D-IMPL-2 (muse 41268, supersedes D-core-L1 / D0 R-a):
        // the write through `s` IS `s`'s last use, and that still
        // exempts the source `r` — rustc 1.75 accepts this shape
        // (rc=0, muse oracle). The .sla releases `s` after the
        // write and `r` after the assign.
        let f = parse_source(
            "fn main() -> i32 { let mut x = 5; let r = &mut x; let s = &mut *r; *s = 9; *r = 1; println!(\"{}\", x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("&(*r)"), "{sla}");
        let w = sla.find("*s = 9").expect("write through s");
        let rs = sla.find("!s;").expect("release s");
        let ra = sla.find("*r = 1").expect("assign through r");
        let rr = sla.find("!r;").expect("release r");
        assert!(w < rs && rs < ra && ra < rr, "{sla}");
    }

    #[test]
    fn branch_write_in_other_arm_lowers() {
        // D-IMPL (P1 / D probes br_a): the only use of `r` is in
        // the then-arm, the write is in the else-arm, nothing uses
        // `r` after the join — the write cannot reach a use. The
        // .sla releases `r` in both arms (after the use in then,
        // before the write in else) and not after the join.
        let f = parse_source(
            "fn f(c: bool) -> i32 { let mut x = 0; let r = &x; if c { println!(\"{}\", *r); } else { x = 1; } println!(\"x={}\", x); return 0; } fn main() -> i32 { println!(\"t={}\", f(true)); println!(\"f={}\", f(false)); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert_eq!(sla.matches("!r;").count(), 2, "{sla}");
        let use_r = sla.find("*r").expect("use of r");
        let rel_then = sla.find("!r;").expect("then-arm release");
        let write_x = sla.find("x = 1;").expect("else-arm write");
        let rel_else = sla.rfind("!r;").expect("else-arm release");
        assert!(use_r < rel_then && rel_then < write_x, "{sla}");
        assert!(rel_else < write_x, "{sla}");
    }

    #[test]
    fn rejects_branch_write_with_post_join_use() {
        // D-IMPL (P1 / D probes br_b): the write is in the then-arm
        // and `r` is used after the join — the write can reach that
        // use, so it still rejects.
        let f = parse_source(
            "fn f(c: bool) -> i32 { let mut x = 0; let r = &x; if c { x = 1; } else { println!(\"x={}\", x); } println!(\"{}\", *r); return 0; } fn main() -> i32 { println!(\"t={}\", f(true)); println!(\"f={}\", f(false)); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("live across it"),
            "{e}"
        );
    }

    #[test]
    fn nested_branch_write_in_outer_else_lowers() {
        // D-IMPL (P1 / D probes br_c): the use is nested in the
        // inner then-arm, the write is in the outer else-arm, no use
        // after the join — the write cannot reach the use.
        let f = parse_source(
            "fn f(c: bool, d: bool) -> i32 { let mut x = 0; let r = &x; if c { if d { println!(\"{}\", *r); } } else { x = 1; } println!(\"x={}\", x); return 0; } fn main() -> i32 { println!(\"a={}\", f(true, true)); println!(\"b={}\", f(true, false)); println!(\"c={}\", f(false, true)); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert_eq!(sla.matches("!r;").count(), 2, "{sla}");
    }

    #[test]
    fn rejects_one_armed_branch_write_with_post_join_write() {
        // D-IMPL (P1, R2/bypass): one-armed `if` (no `else`) — the
        // fall-through path never releases `r`, so a conflicting
        // write after the join cannot be covered by arm releases
        // and still rejects (conservative; NLL would accept). The
        // in-arm write itself is fine (use before it in the arm).
        let f = parse_source(
            "fn f(c: bool) -> i32 { let mut x = 0; let r = &x; if c { println!(\"{}\", *r); x = 1; } x = 2; println!(\"x={}\", x); return 0; } fn main() -> i32 { println!(\"t={}\", f(true)); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("live across it"),
            "{e}"
        );
    }

    #[test]
    fn branch_cond_use_then_arm_write_lowers() {
        // D-IMPL (P1): the only use of `r` is in the branch
        // condition, which runs before the arms — the write in the
        // arm cannot reach it.
        let f = parse_source(
            "fn f(c: bool) -> i32 { let mut x = 0; let r = &x; if *r == 0 { x = 1; } println!(\"x={}\", x); return 0; } fn main() -> i32 { println!(\"t={}\", f(true)); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("!r;"), "{sla}");
    }

    #[test]
    fn reborrow_write_names_chain_in_diagnostic() {
        // D-IMPL (P4): the write goes through reborrow `s` while
        // its source `r` is used again before the chain is dead
        // (`*s` is printed after `*r = 1`) — the diagnostic names
        // the reborrow chain `s -> r`; the verdict stays a
        // rejection. (The original rb_b shape no longer rejects:
        // see `reborrow_write_two_level_chain_lowers`, muse 41268.)
        let f = parse_source(
            "fn main() -> i32 { let mut x = 5; let r = &mut x; let s = &mut *r; *s = 9; *r = 1; println!(\"{}\", *s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("reborrow chain `s -> r`"),
            "{e}"
        );
    }

    #[test]
    fn reborrow_write_two_level_chain_lowers() {
        // D-IMPL-2 (muse 41268 / D probes rb_b): two-level `&mut`
        // reborrow chain; the leaf write `*t = 9` is `t`'s last
        // use, so the middle layer `*s = 8` is legal — rustc 1.75
        // accepts (rc=0, muse oracle; `t`'s region ends after
        // `*t = 9`). The existing `reborrow_write_exempts` chain
        // walk covers the two-level chain; no new machinery.
        let f = parse_source(
            "fn main() -> i32 { let mut x = 5; let r = &mut x; let s = &mut *r; let t = &mut *s; *t = 9; *s = 8; println!(\"x={}\", x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("&(*s)"), "{sla}");
        let wt = sla.find("*t = 9").expect("write through t");
        let rt = sla.find("!t;").expect("release t");
        let ws = sla.find("*s = 8").expect("write through s");
        let rs = sla.find("!s;").expect("release s");
        assert!(wt < rt && rt < ws && ws < rs, "{sla}");
    }

    #[test]
    fn rejects_use_of_source_while_reborrow_live() {
        // `*r = 1` while `s` is still used after: the source's next
        // use comes before the reborrow's last use, so no exemption.
        let f = parse_source(
            "fn main() -> i32 { let mut x = 5; let r = &mut x; let s = &mut *r; *s = 9; *r = 1; println!(\"{}\", *s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("still live"), "{e}");
    }

    #[test]
    fn rejects_same_statement_use_of_source_through_reborrow() {
        // `*s = *r;` uses the source in the same statement as the
        // write through its reborrow: no exemption (same-statement
        // use + write stays loud).
        let f = parse_source(
            "fn main() -> i32 { let mut x = 5; let r = &mut x; let s = &mut *r; *s = *r; println!(\"{}\", *s); *r = 1; return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("still live"), "{e}");
    }

    #[test]
    fn rejects_reborrow_shared_as_mut() {
        let f = parse_source("fn main() { let x = 5; let r = &x; let s = &mut *r; }").unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("shared borrow"), "{e}");
    }

    #[test]
    fn shared_index_borrow_lowers_with_guard() {
        // Index borrow (muse 36151): `let r = &v[0]` lowers direct
        // as `&v[0]` with a bounds-guard read before it (SLA `&v[i]`
        // alone reads 0 on OOB -- see PROBES.log s3).
        let f = parse_source(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v[0]; println!(\"{}\", *r); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("__ib_guard_0"), "{sla}");
        assert!(sla.contains("&v[0]"), "{sla}");
        assert!(sla.contains("!r;"), "{sla}");
    }

    #[test]
    fn mut_index_borrow_lowers_via_cell() {
        // Index borrow (muse 36151): `&mut v[0]` goes through the
        // M4 cell, like `&mut p.a`, with copy-back `v[0] = cell`.
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &mut v[0]; *r = 42; println!(\"{}\", v[0]); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("__m4_cell_0"), "{sla}");
        assert!(sla.contains("v[0] = __m4_cell_0"), "{sla}");
    }

    #[test]
    fn rejects_impure_index_borrow() {
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &mut v[v.len()]; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("impure index"), "{e}");
    }

    #[test]
    fn rejects_mut_index_borrow_of_immutable() {
        // P07 via the cell copy-back (probe p3): `&mut v[0]` of an
        // immutable Vec is loud, like a direct assign would be.
        let f = parse_source(
            "fn bump(x: &mut i32) -> i32 { *x = 42; return 0; } fn build() -> Vec<i32> { let mut v: Vec<i32> = Vec::new(); v.push(10); return v; } fn main() { let v = build(); bump(&mut v[0]); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("immutable local"), "{e}");
    }

    #[test]
    fn rejects_two_live_index_borrows() {
        // Conservative overlap: the pass never proves two indices
        // disjoint, so two live index borrows conflict.
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); v.push(20); let a = &v[0]; let b = &v[1]; println!(\"{} {}\", *a, *b); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("still live"), "{e}");
    }

    #[test]
    fn rejects_push_while_shared_live() {
        // DEF-RSA-PUSH-WHILE-SHARED-LIVE (muse 36344): `v.push(..)`
        // while `r = &v` is in scope is loud, even though SLA
        // silently accepts it (segment probe p1).
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; v.push(30); println!(\"{}\", r[0]); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("DEF-RSA-PUSH-WHILE-SHARED-LIVE"), "{e}");
    }

    #[test]
    fn rejects_pop_while_shared_index_borrow_live() {
        // Same defect via `pop` and an index borrow.
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v[0]; v.pop(); println!(\"{}\", *r); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("DEF-RSA-PUSH-WHILE-SHARED-LIVE"), "{e}");
    }

    #[test]
    fn push_after_dead_shared_borrow_lowers() {
        // D6 (muse 37225): the borrow's last use precedes the push,
        // so this is NLL-legal Rust; the precise-NLL relaxation lets
        // it through. Was `rejects_push_after_dead_shared_borrow`
        // (known over-rejection, conservative form, muse 36344).
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; println!(\"{}\", r[0]); v.push(30); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("push(30)"), "{sla}");
    }

    #[test]
    fn push_before_borrow_lowers() {
        // Positive control: no shared borrow exists yet at the push.
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); v.push(20); let r = &v; println!(\"{}\", r[0]); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("v.push(10)"), "{sla}");
    }

    #[test]
    fn rejects_push_while_mut_borrow_live() {
        // DEF-RSA-PUSH-WHILE-MUT-LIVE (muse 36408, gap A under
        // (cxiv)): `v.push(..)` while `m = &mut v` is in scope
        // is loud, even though SLA silently accepts it (segment
        // probe a1).
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let m = &mut v; v.push(30); println!(\"{}\", m[0]); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("DEF-RSA-PUSH-WHILE-MUT-LIVE"), "{e}");
    }

    #[test]
    fn rejects_pop_while_mut_index_borrow_live() {
        // Same defect via `pop` and an `&mut` index borrow.
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let m = &mut v[0]; v.pop(); println!(\"{}\", *m); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("DEF-RSA-PUSH-WHILE-MUT-LIVE"), "{e}");
    }

    #[test]
    fn push_after_dead_mut_borrow_lowers() {
        // D6 (muse 37225): same relaxation as the shared case, same
        // calibre for `seen_mut`. Was `rejects_push_after_dead_mut_borrow`
        // (known over-rejection, conservative form, muse 36408).
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let m = &mut v; println!(\"{}\", m[0]); v.push(30); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("push(30)"), "{sla}");
    }

    #[test]
    fn pop_after_dead_shared_borrow_lowers() {
        // D6: the relaxation covers every MUTATING_METHODS name, not
        // just `push`.
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; println!(\"{}\", r[0]); v.pop(); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("pop()"), "{sla}");
    }

    #[test]
    fn push_after_if_arm_use_lowers() {
        // D6 (probe P-F): the borrow is used in the `if` arm, then
        // the push runs at the join — dead at the push, let through.
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; if true { println!(\"{}\", r[0]); } v.push(30); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("push(30)"), "{sla}");
    }

    #[test]
    fn push_after_body_created_borrow_use_lowers() {
        // D6: borrow created inside the loop body, used, then pushed
        // in the same body — the D5 in-body release fires after the
        // use and the push is let through (next iteration re-borrows).
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let mut i = 0; while i < 3 { let r = &v; println!(\"{}\", r[0]); v.push(30); i = i + 1; } }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("push(30)"), "{sla}");
    }

    #[test]
    fn rejects_push_before_match_tail_use() {
        // D6: a match-arm TAIL use after the push is a use after the
        // push — the list-level query counts it at its head statement
        // and the relaxation stays off (the block-level query alone
        // would miss it: tail uses are edge-uses).
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; v.push(30); let y = match Some(1) { Some(n) => *r, None => 0, }; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("DEF-RSA-PUSH-WHILE-SHARED-LIVE"),
            "{e}"
        );
    }

    #[test]
    fn rejects_push_after_escaping_call_result() {
        // D10 Step 2 (muse 38375): the binding is now accepted and
        // tracked — `m2 = f(&mut v[0])` enters live/seen_* — so the
        // rejection moves from the binding to the push. The push is
        // rejected via the shared borrow `r` (check_mutating_method
        // checks seen_shared first); `m2`'s own tracking is asserted
        // by rejects_call_result_borrow_cell below. (D8: the precheck
        // rejected at the binding with "call-result borrows are not
        // tracked yet (D8)".)
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; let m2 = f(&mut v[0]); v.push(30); println!(\"{}\", *m2); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("DEF-RSA-PUSH-WHILE-SHARED-LIVE"),
            "{e}"
        );
        assert!(
            e.to_string()
                .contains("while shared borrow `r` is still in scope"),
            "{e}"
        );
    }

    #[test]
    fn rejects_call_result_borrow_cell() {
        // D10 Step 2 (muse 38375): the binding is now accepted and
        // tracked — `m2 = f(&mut v[0])` enters live/seen_* with the
        // origin argument's cell attached (Q7: its copy-back runs at
        // `m2`'s release, not in `post`) — so the push is rejected
        // via `m2` itself (DEF-RSA-PUSH-WHILE-MUT-LIVE). (D8: the
        // precheck rejected at the binding with "call-result borrows
        // are not tracked yet (D8)".)
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let m2 = f(&mut v[0]); v.push(30); println!(\"{}\", *m2); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("DEF-RSA-PUSH-WHILE-MUT-LIVE"),
            "{e}"
        );
        assert!(
            e.to_string()
                .contains("while mutable borrow `m2` is still in scope"),
            "{e}"
        );
    }

    #[test]
    fn rejects_call_result_borrow_plain_local() {
        // D10 Step 2 (muse 38375): the binding is now accepted and
        // tracked — `m2 = f(&mut x)` enters live — so `x = 1` after
        // the binding is rejected by check_assign (`m2` is still
        // live, used in the println after). (D8: the precheck
        // rejected at the binding with "call-result borrows are not
        // tracked yet (D8)".)
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn main() { let mut x: i32 = 5; let m2 = f(&mut x); x = 1; println!(\"{}\", *m2); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string()
                .contains("cannot assign to `x` while borrow `m2` is still live"),
            "{e}"
        );
    }

    #[test]
    fn rejects_call_result_borrow_unknown_origin() {
        // D8: a callee returning a borrow from two different
        // parameters has no single origin — still loud, without
        // naming a parameter.
        let f = parse_source(
            "fn pick(c: i32, a: &i32, b: &i32) -> &i32 { if c > 0 { return a; } else { return b; } } fn main() { let x: i32 = 1; let y: i32 = 2; let m = pick(1, &x, &y); println!(\"{}\", *m); }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains(
                "missing lifetime specifier"
            ),
            "{e}"
        );
    }

    #[test]
    fn rejects_call_result_borrow_field_target() {
        // D10 Step 5 audit (muse 38375): a call-result borrow stored
        // into a non-trackable target (field / index / deref) keeps the
        // D8 rejection -- the BorrowPass cannot track a borrow stored
        // into a field (Step 2 2a design). The pre-check fires before
        // any type check, so the shape is rejected even though the
        // assignment itself is type-mismatched (p.a is i32).
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn f(m: &mut i32) -> &mut i32 { return m; } fn main() -> i32 { let mut p = Pair { a: 1, b: 2 }; let mut x: i32 = 5; p.a = f(&mut x); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains(
                "mismatched types: expected `i32`, found `&mut i32` (rustc E0308)"
            ),
            "{e}"
        );
    }

    #[test]
    fn bare_call_result_borrow_discarded_lowers() {
        // D8 positive control: a bare statement call discards the
        // borrow result, so there is no binding to dangle and the
        // precheck stays silent.
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn main() { let mut x: i32 = 5; f(&mut x); println!(\"{}\", x); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn main() -> i32"), "{sla}");
    }

    #[test]
    fn call_result_borrow_cell_binding_lowers() {
        // D10 Step 2 (muse 38375, 2b): a call-result borrow of a
        // cell-backed place lowers — `m2` enters live/seen_* with the
        // origin argument's cell attached, so `*m2 = 7` writes through
        // to `v[0]` and the copy-back runs at `m2`'s release.
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let m2 = f(&mut v[0]); *m2 = 7; println!(\"{}\", v[0]); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("!m2;"), "{sla}");
    }

    #[test]
    fn call_result_borrow_plain_binding_lowers() {
        // D10 Step 2 (muse 38375, 2b): a call-result borrow of a plain
        // local lowers — `m2` enters live, so `*m2 = 7` writes through
        // to `x`.
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn main() -> i32 { let mut x: i32 = 5; let m2 = f(&mut x); *m2 = 7; println!(\"{}\", x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("!m2;"), "{sla}");
    }

    #[test]
    fn call_result_borrow_assign_rebind_lowers() {
        // D10 Step 2 (muse 38375, 2b): a call-result rebind (`m2 =
        // f(...)`) re-registers the new generation — the old borrow of
        // `x` ends at the rebind and `*m2 = 7` writes through to `y`.
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn main() -> i32 { let mut x: i32 = 5; let mut y: i32 = 6; let mut m2 = f(&mut x); m2 = f(&mut y); *m2 = 7; println!(\"{}\", y); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("!m2;"), "{sla}");
    }

    #[test]
    fn call_result_borrow_return_param_rooted_accepted() {
        // D10 Step 2 (muse 38375, 2e): `return f(p)` where `p` is a
        // parameter of this function is accepted — the callee origin
        // is known, the origin argument is param-rooted, and this
        // function's own computed return origin agrees.
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn g(p: &mut i32) -> &mut i32 { return f(p); } fn main() -> i32 { let mut x: i32 = 5; let m = g(&mut x); *m = 7; println!(\"{}\", x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn g("), "{sla}");
    }

    #[test]
    fn call_result_borrow_return_local_root_rejected() {
        // D10 Step 2 (muse 38375, 2e): `return f(&mut x)` where `x`
        // is a local (not a parameter) is rejected — the origin is
        // not param-rooted.
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn g(_p: &mut i32) -> &mut i32 { let mut x: i32 = 5; return f(&mut x); } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string()
                .contains("is not rooted at a parameter of this function"),
            "{e}"
        );
    }

    #[test]
    fn call_result_borrow_return_unknown_origin_rejected() {
        // D10 Step 2 (muse 38375, 2e): `return pick(...)` where the
        // callee has no single origin is rejected (unknown origin).
        let f = parse_source(
            "fn pick(c: i32, a: &i32, b: &i32) -> &i32 { if c > 0 { return a; } else { return b; } } fn g(c: i32, a: &i32, b: &i32) -> &i32 { return pick(c, a, b); } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("missing lifetime specifier"),
            "{e}"
        );
    }

    #[test]
    fn call_result_borrow_bare_path_arg_rejected() {
        // D10 Step 2 (muse 38375, 2a): a bare borrow binding passed
        // directly (`f(r)`) stays a loud unknown-origin reject — the
        // reborrow/release analysis for that shape is not done in
        // this step (D10-L*).
        let f = parse_source(
            "fn f(m: &mut i32) -> &mut i32 { return m; } fn main() -> i32 { let mut x: i32 = 5; let r = &mut x; let m2 = f(r); println!(\"{}\", *m2); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("returns a borrow of unknown origin"),
            "{e}"
        );
    }

    #[test]
    fn return_param_field_borrow_lowers() {
        // D10 Step 3 (muse 38375, 3a): `return r` where `r` is a live
        // borrow rooted at a parameter is accepted — the return origin
        // cross-check agrees (the summary pins the same parameter).
        // (Struct field shape; a `&Vec<i32>` parameter also maps since D11 Step 1.)
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn first(p: &Pair) -> &i32 { let r = &p.a; return r; } fn main() -> i32 { let q = Pair { a: 7, b: 8 }; let x = first(&q); println!(\"{}\", *x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn first("), "{sla}");
    }

    #[test]
    fn return_reborrow_of_param_borrow_lowers() {
        // D10 Step 3 (muse 38375, 3a): a reborrow chain rooted at a
        // parameter is accepted — `s = &*r` takes `r`'s target, so the
        // trace reaches the parameter (directly and via reborrow_of).
        // (Struct field shape; `&Vec<i32>` parameters map since D11 Step 1.)
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn first(p: &Pair) -> &i32 { let r = &p.a; let s = &*r; return s; } fn main() -> i32 { let q = Pair { a: 7, b: 8 }; let x = first(&q); println!(\"{}\", *x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn first("), "{sla}");
    }

    #[test]
    fn return_call_result_borrow_param_rooted_lowers() {
        // D10 Step 3 (muse 38375, 3a + Step 2 2b): returning a
        // call-result borrow rooted at a parameter is accepted — `m2`
        // targets the logical origin place `p.a` and the summary
        // cross-check agrees. (Step 6 must verify what SLA does with
        // the cell-backed borrow on the return path; D10-L22. Struct
        // field shape; `&Vec<i32>` parameters map since D11 Step 1.)
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn id(m: &mut i32) -> &mut i32 { return m; } fn get(p: &mut Pair) -> &mut i32 { let m2 = id(&mut p.a); return m2; } fn main() -> i32 { let mut q = Pair { a: 5, b: 6 }; let x = get(&mut q); println!(\"{}\", *x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn get("), "{sla}");
    }

    #[test]
    fn return_call_result_borrow_param_rooted_emits_inline_call() {
        // D10 Step 7 (L27, muse 40952, A案): the escaping
        // call-result borrow is emitted as the call itself at the
        // return — no cell, no `let m2` — so `sla check` sees the
        // origin place (`&p.a`) instead of a cell-backed local.
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn id(m: &mut i32) -> &mut i32 { return m; } fn get(p: &mut Pair) -> &mut i32 { let m2 = id(&mut p.a); return m2; } fn main() -> i32 { let mut q = Pair { a: 5, b: 6 }; let x = get(&mut q); println!(\"{}\", *x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("return id(&p.a);"), "{sla}");
        assert!(!sla.contains("let m2 ="), "{sla}");
        assert!(!sla.contains("__m4_cell_"), "{sla}");
    }

    #[test]
    fn rejects_return_call_result_borrow_reborrow_origin() {
        // D10 Step 7 (L27 boundary): a reborrow origin (`&*r`) stays
        // rejected — its source binding is released after the
        // call-let, so the inlined call would use it after release.
        // (A `&mut` reborrow of a cell-backed borrow is rejected even
        // earlier, upstream: "the cell copy-back cannot see through
        // the reborrow".) Follow-up: whitelist param sources, which
        // are never released (D10-L31).
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn id(m: &i32) -> &i32 { return m; } fn get(p: &Pair) -> &i32 { let r = &p.a; let m2 = id(&*r); return m2; } fn main() -> i32 { let q = Pair { a: 5, b: 6 }; let x = get(&q); println!(\"{}\", *x); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("cannot return call-result borrow `m2`"),
            "{e}"
        );
    }

    #[test]
    fn rejects_return_call_result_borrow_other_cell_arg() {
        // D10 Step 7 (L27 boundary): another cell-backed argument
        // (`&mut p.b`) stays rejected — its copy-back is emitted
        // after the call-let, i.e. before the inlined call, so the
        // callee's write through it would be lost.
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn f(m: &mut i32, n: &mut i32) -> &mut i32 { return m; } fn get(p: &mut Pair) -> &mut i32 { let m2 = f(&mut p.a, &mut p.b); return m2; } fn main() -> i32 { let mut q = Pair { a: 5, b: 6 }; let x = get(&mut q); println!(\"{}\", *x); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("missing lifetime specifier"),
            "{e}"
        );
    }

    #[test]
    fn rejects_return_call_result_borrow_used_before_return() {
        // D10 Step 7 (L27 boundary): a call-result borrow used
        // before the return cannot be inlined (the cell copy-back
        // would be lost and the borrow would dangle), so the return
        // is rejected loudly here instead of failing in `sla check`.
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn id(m: &mut i32) -> &mut i32 { return m; } fn get(p: &mut Pair) -> &mut i32 { let m2 = id(&mut p.a); *m2 = 7; return m2; } fn main() -> i32 { let mut q = Pair { a: 5, b: 6 }; let x = get(&mut q); println!(\"{}\", *x); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("cannot return call-result borrow `m2`"),
            "{e}"
        );
    }

    #[test]
    fn rejects_return_call_result_borrow_rebind() {
        // D10 Step 7 (L27 boundary): a rebind-created call-result
        // borrow (`m2 = id(...)`) has no `let` to inline from, so
        // its return is rejected loudly (follow-up: extend the
        // inline to rebinds, D10-L31).
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn id(m: &mut i32) -> &mut i32 { return m; } fn get(p: &mut Pair) -> &mut i32 { let mut m2 = id(&mut p.a); m2 = id(&mut p.b); return m2; } fn main() -> i32 { let mut q = Pair { a: 5, b: 6 }; let x = get(&mut q); println!(\"{}\", *x); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("cannot return call-result borrow `m2`"),
            "{e}"
        );
    }

    #[test]
    fn rejects_return_borrow_of_local() {
        // D10 Step 3 (muse 38375, 3a guard): `return r` where `r`
        // borrows a local stays rejected — the M4 diagnostic is
        // unchanged.
        let f = parse_source(
            "fn f(_p: &i32) -> &i32 { let x: i32 = 5; let r = &x; return r; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("cannot return borrow `r`"),
            "{e}"
        );
    }

    #[test]
    fn rejects_return_borrow_cross_origin_mismatch() {
        // D10 Step 3 (muse 38375, 3a cross-check): two returns naming
        // different parameters leave return_origin unknown, so a
        // param-rooted `return r` is still rejected — now with the D10
        // defensive cross-check diagnostic, not the M4 one.
        let f = parse_source(
            "fn f(v: &Vec<i32>, w: &Vec<i32>, c: i32) -> &i32 { let r = &v[0]; let s = &w[0]; if c > 0 { return r; } else { return s; } } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains(
                "missing lifetime specifier"
            ),
            "{e}"
        );
    }

    #[test]
    fn rejects_return_borrow_expr() {
        // D10 Step 3 (muse 38375, 3b guard): `return &v[0]` (a
        // non-Path borrow expression) stays rejected — the
        // expr_contains_escaping_borrow arm is untouched.
        let f = parse_source(
            "fn f(v: &Vec<i32>) -> &i32 { return &v[0]; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string()
                .contains("cannot return a borrow: borrows cannot escape"),
            "{e}"
        );
    }

    #[test]
    fn ret_borrow_annotation_slice_u8_emitted() {
        // D10 Step 4 (muse 38375, 4a/4b + Q5): a `&[u8]` return pinned
        // to a parameter emits `-> &[u8][v]` — the only annotation form
        // reachable from rsa (Q1=A; the Zig v1 contract accepts only
        // `&[u8]` / `&ptr`).
        let f = parse_source(
            "fn first(v: &[u8]) -> &[u8] { return v; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("-> &[u8][v]"), "{sla}");
    }

    #[test]
    fn ret_borrow_annotation_scalar_stays_bare() {
        // D10 Step 4 (muse 38375, Q1=A): scalar borrow returns stay
        // bare — `&i32` never takes an annotation, even when the
        // summary pins the origin (the Zig v1 contract accepts only
        // `&[u8]` / `&ptr`).
        let f = parse_source(
            "struct Pair { a: i32, b: i32 } fn first(p: &Pair) -> &i32 { let r = &p.a; return r; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("-> &i32 {"), "{sla}");
        assert!(!sla.contains("-> &i32["), "{sla}");
    }

    #[test]
    fn ret_borrow_annotation_mut_slice_u8_emitted() {
        // D10 Step 4 (muse 38375, Q5): `&mut [u8]` maps to SLA `&[u8]`
        // (SLA `&` covers read and write; no `&mut` in SLA), so it
        // takes the same annotation as `&[u8]`.
        let f = parse_source(
            "fn first(v: &mut [u8]) -> &mut [u8] { return v; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("-> &[u8][v]"), "{sla}");
    }

    #[test]
    fn ret_borrow_annotation_vec_i32_bare() {
        // D11 Step 1 (muse 41011/41012): `&Vec<i32>` now maps (borrow
        // of a concrete generic), so a param-rooted `&Vec<i32>` return
        // lowers — and stays bare, like scalar borrows: only `&[u8]` /
        // `&ptr` take an annotation (D10 Step 4, Q1=A).
        let f = parse_source(
            "fn get_vec(v: &Vec<i32>) -> &Vec<i32> { return v; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("-> &Vec<i32> {"), "{sla}");
        assert!(!sla.contains("-> &Vec<i32>["), "{sla}");
    }

    #[test]
    fn borrow_of_vec_param_lowers() {
        // D11 Step 1 (muse 41011/41012): a `&Vec<i32>` parameter maps
        // (borrow of a concrete generic) and `.len()` lowers through it.
        let f = parse_source(
            "fn vlen(v: &Vec<i32>) -> i32 { return v.len() as i32; } fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); v.push(20); println!(\"{}\", vlen(&v)); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn vlen(v: &Vec<i32>) -> i32 {"), "{sla}");
    }

    #[test]
    fn borrow_of_vec_index_read_lowers() {
        // D11 Step 1 (muse 41011/41012): index read through a
        // `&Vec<i32>` parameter lowers verbatim.
        let f = parse_source(
            "fn first(v: &Vec<i32>) -> i32 { return v[0]; } fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); v.push(20); println!(\"{}\", first(&v)); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn first(v: &Vec<i32>) -> i32 {"), "{sla}");
        assert!(sla.contains("v[0]"), "{sla}");
    }

    #[test]
    fn borrow_of_option_and_result_params_map() {
        // D11 Step 1 (muse 41011/41012): `&Option<T>` / `&Result<T, E>`
        // parameters map the same way as `&Vec<T>`.
        let f = parse_source(
            "fn opt_len(o: &Option<i32>) -> i32 { return 0; } fn res_len(r: &Result<i32, i32>) -> i32 { return 0; } fn main() -> i32 { let o: Option<i32> = Some(7); let r: Result<i32, i32> = Ok(7); println!(\"{}\", opt_len(&o)); println!(\"{}\", res_len(&r)); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn opt_len(o: &Option<i32>) -> i32 {"), "{sla}");
        assert!(sla.contains("fn res_len(r: &Result<i32, i32>) -> i32 {"), "{sla}");
    }

    #[test]
    fn rejects_mut_string_param() {
        // D11 Step 1 (muse 41011/41012): `&mut String` still has no
        // lowering — a Str view cannot be written through (M4 s05f).
        let f = parse_source(
            "fn f(s: &mut String) -> i32 { return 0; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("`&mut String` has no lowering in the M4 slice"),
            "{e}"
        );
    }
    #[test]
    fn type_alias_plain_maps() {
        // D11 Step 2 (muse 41011/41012): `type MyInt = i32;` expands
        // in a let annotation.
        let f = parse_source(
            "type MyInt = i32; fn main() -> i32 { let x: MyInt = 5; println!(\"{}\", x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("let x: i32 = 5;"), "{sla}");
    }

    #[test]
    fn rejects_type_alias_bare_reference() {
        // Cluster 11 (muse 46638): `type R = &i32;` is rustc E0106
        // (missing lifetime specifier); rust2asm v1 rejects it at
        // parse. (Was `type_alias_borrow_param_maps`: the D11 Step
        // 2 form is now a loud rejection, not a lowering case.)
        let e = parse_source(
            "type R = &i32; fn get(r: R) -> i32 { return *r; } fn main() -> i32 { let a = 5; println!(\"{}\", get(&a)); return 0; }",
        )
        .unwrap_err();
        assert!(e.to_string().contains("lifetime"), "{e}");
    }

    #[test]
    fn type_alias_generic_borrowed_maps() {
        // D11 Step 2 (muse 41011/41012): `type V = Vec<i32>;` expands
        // under a borrow (`&V` -> `&Vec<i32>`, Step 1 + Step 2).
        let f = parse_source(
            "type V = Vec<i32>; fn vlen(v: &V) -> i32 { return v.len() as i32; } fn main() -> i32 { let mut v: V = Vec::new(); v.push(10); println!(\"{}\", vlen(&v)); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("fn vlen(v: &Vec<i32>) -> i32 {"), "{sla}");
        assert!(sla.contains("let v: Vec<i32> = Vec::new();"), "{sla}");
    }

    #[test]
    fn type_alias_chain_maps() {
        // D11 Step 2 (muse 41011/41012): alias-to-alias chains expand.
        let f = parse_source(
            "type A = i32; type B = A; fn main() -> i32 { let x: B = 5; println!(\"{}\", x); return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("let x: i32 = 5;"), "{sla}");
    }

    #[test]
    fn rejects_type_alias_cycle() {
        // D11 Step 2 (muse 41011/41012): a cyclic alias pair is a
        // loud depth error at first use, not an infinite loop.
        let f = parse_source(
            "type A = B; type B = A; fn main() -> i32 { let x: A = 5; return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("type expansion is too deep"),
            "{e}"
        );
    }

    #[test]
    fn rejects_duplicate_type_alias() {
        // D11 Step 2 (muse 41011/41012): two aliases with the same
        // name in one module are loud.
        let f = parse_source(
            "type A = i32; type A = i64; fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("duplicate type alias"), "{e}");
    }

    #[test]
    fn rejects_type_alias_item_collision_alias_first() {
        // D11 Step 2 (muse 41011/41012): an item declared after an
        // alias of the same name is loud.
        let f = parse_source(
            "type Pair = i32; struct Pair { a: i32 } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("conflicts with a type alias"),
            "{e}"
        );
    }

    #[test]
    fn rejects_type_alias_item_collision_item_first() {
        // D11 Step 2 (muse 41011/41012): an alias declared after an
        // item of the same name is loud.
        let f = parse_source(
            "struct Pair { a: i32 } type Pair = i32; fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("conflicts with an item"),
            "{e}"
        );
    }

    #[test]
    fn rejects_generic_type_alias() {
        // D11 Step 2 (muse 41011/41012): generic aliases are not
        // in the D11 Step 3 subset (fn monomorphization only) —
        // parse-time loud reject.
        let e = parse_source("type V<T> = Vec<T>; fn main() -> i32 { return 0; }")
            .unwrap_err();
        assert!(
            e.to_string().contains("generic type aliases"),
            "{e}"
        );
    }

    #[test]
    fn rejects_alias_builtin_name() {
        // D11 Step 2 (muse 41011/41012): an alias cannot shadow a
        // built-in type name.
        let f = parse_source(
            "type i32 = bool; fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("shadows a built-in type name"),
            "{e}"
        );
    }

    // --- D11 Step 3: turbofish monomorphization (muse 41060) ---

    #[test]
    fn turbofish_id_i32_lowers() {
        let sla = emit(
            "fn id<T>(x: &T) -> &T { return x; }\nfn main() -> i32 { let a = 5; let r = id::<i32>(&a); println!(\"r={}\", *r); return 0; }",
        );
        assert!(sla.contains("fn id__mono__i32(x: &i32) -> &i32"), "{sla}");
        assert!(sla.contains("let r = id__mono__i32(&a);"), "{sla}");
        assert!(!sla.contains("fn id<"), "{sla}");
    }

    #[test]
    fn turbofish_two_instances_lower() {
        let sla = emit(
            "fn id<T>(x: &T) -> &T { return x; }\nfn main() -> i32 { let a = 5; let b: i64 = 6; let ra = id::<i32>(&a); let rb = id::<i64>(&b); println!(\"a={} b={}\", *ra, *rb); return 0; }",
        );
        assert!(sla.contains("fn id__mono__i32(x: &i32) -> &i32"), "{sla}");
        assert!(sla.contains("fn id__mono__i64(x: &i64) -> &i64"), "{sla}");
        assert!(sla.contains("id__mono__i32(&a)"), "{sla}");
        assert!(sla.contains("id__mono__i64(&b)"), "{sla}");
    }

    #[test]
    fn turbofish_value_generic_lowers() {
        let sla = emit(
            "fn id<T>(x: T) -> T { return x; }\nfn main() -> i32 { let a = id::<i32>(5); println!(\"a={}\", a); return 0; }",
        );
        assert!(sla.contains("fn id__mono__i32(x: i32) -> i32"), "{sla}");
        assert!(sla.contains("let a = id__mono__i32(5);"), "{sla}");
    }

    #[test]
    fn turbofish_bound_fn_lowers() {
        // Bounds are name-parsed only (unchanged); the instantiation
        // itself is what matters here.
        let sla = emit(
            "fn id<T: Clone>(x: &T) -> &T { return x; }\nfn main() -> i32 { let a = 5; let r = id::<i32>(&a); println!(\"r={}\", *r); return 0; }",
        );
        assert!(sla.contains("fn id__mono__i32(x: &i32) -> &i32"), "{sla}");
    }

    #[test]
    fn turbofish_vec_param_lowers() {
        let sla = emit(
            "fn vlen<T>(v: &Vec<T>) -> i32 { return v.len() as i32; }\nfn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); v.push(20); println!(\"len={}\", vlen::<i32>(&v)); return 0; }",
        );
        assert!(sla.contains("fn vlen__mono__i32(v: &Vec<i32>) -> i32"), "{sla}");
        assert!(sla.contains("vlen__mono__i32(&v)"), "{sla}");
    }

    #[test]
    fn turbofish_nested_arg_lowers() {
        // Nested generic arg exercises the `>>` split in parse_type.
        let sla = emit(
            "fn id<T>(x: T) -> T { return x; }\nfn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(7); let w = id::<Vec<i32>>(v); println!(\"n={}\", w.len() as i32); return 0; }",
        );
        assert!(
            sla.contains("fn id__mono__Vec_i32_(x: Vec<i32>) -> Vec<i32>"),
            "{sla}"
        );
        assert!(sla.contains("id__mono__Vec_i32_(v)"), "{sla}");
    }

    #[test]
    fn turbofish_chained_instantiation_lowers() {
        // g<U> instantiated from main calls f::<U> with its own
        // parameter: substitution makes it f::<i32> before the
        // instantiation walk. Value types: threading a borrow through
        // two fns hits the pre-existing D8 precheck (bare-Path origin
        // arg), hand-written code fails identically, so the chain is
        // exercised on values here.
        let sla = emit(
            "fn f<T>(x: T) -> T { return x; }\nfn g<U>(x: U) -> U { let y = f::<U>(x); return y; }\nfn main() -> i32 { let a = g::<i32>(5); println!(\"a={}\", a); return 0; }",
        );
        assert!(sla.contains("fn f__mono__i32(x: i32) -> i32"), "{sla}");
        assert!(sla.contains("fn g__mono__i32(x: i32) -> i32"), "{sla}");
        assert!(sla.contains("f__mono__i32(x)"), "{sla}");
    }

    #[test]
    fn nested_generic_type_parses() {
        // `>>` split in parse_type: Vec<Vec<i32>> parses and lowers.
        let sla = emit(
            "fn main() -> i32 { let v: Vec<Vec<i32>> = Vec::new(); return 0; }",
        );
        assert!(sla.contains("let v: Vec<Vec<i32>> = Vec::new();"), "{sla}");
    }

    #[test]
    fn rejects_uncalled_generic_fn() {
        // A generic fn with no instantiation at all is still loudly
        // rejected by `lower_fn` (Step 4 changes plain calls with
        // inferable arguments, not uncalled templates).
        let f = parse_source(
            "fn id<T>(x: &T) -> &T { return x; }\nfn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("without a turbofish instantiation"),
            "{e}"
        );
    }

    #[test]
    fn rejects_turbofish_nongeneric() {
        let f = parse_source(
            "fn f(x: i32) -> i32 { return x; }\nfn main() -> i32 { let a = f::<i32>(5); println!(\"a={}\", a); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("non-generic fn"), "{e}");
    }

    #[test]
    fn rejects_turbofish_arity() {
        let f = parse_source(
            "fn id<T>(x: &T) -> &T { return x; }\nfn main() -> i32 { let a = 5; let r = id::<i32, i64>(&a); println!(\"r={}\", *r); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("arity mismatch"), "{e}");
    }

    #[test]
    fn rejects_turbofish_recursive() {
        let f = parse_source(
            "fn f<T>(x: T) -> T { let y = f::<T>(x); return y; }\nfn main() -> i32 { let a = f::<i32>(5); println!(\"a={}\", a); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("recursive generic fn"), "{e}");
    }

    #[test]
    fn rejects_turbofish_cross_module() {
        let k = krate(&[
            (
                &[],
                "mod helper;\nfn main() -> i32 { let a = 5; let r = helper::id::<i32>(&a); println!(\"r={}\", *r); return 0; }",
            ),
            (&["helper"], "pub fn id<T>(x: &T) -> &T { return x; }"),
        ]);
        let e = emit_sla_crate(&k).unwrap_err();
        assert!(e.to_string().contains("cross-module"), "{e}");
    }

    #[test]
    fn rejects_turbofish_self_param_arg() {
        // `f::<T>` inside g<U>: T is the callee's own parameter, not
        // a concrete type.
        let f = parse_source(
            "fn f<T>(x: &T) -> &T { return x; }\nfn g<U>(x: &U) -> &U { let r = f::<T>(x); return r; }\nfn main() -> i32 { let a = 5; let r = g::<i32>(&a); println!(\"r={}\", *r); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("type parameter of the callee"),
            "{e}"
        );
    }

    #[test]
    fn rejects_turbofish_nested_borrow() {
        // `id::<&i32>` on `&T` substitutes to `&&i32`: nested borrow.
        let f = parse_source(
            "fn id<T>(x: &T) -> &T { return x; }\nfn main() -> i32 { let a = 5; let r = id::<&i32>(&a); println!(\"r={}\", *r); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("mismatched types: expected `&&i32`, found `&integer literal` (rustc E0308)"), "{e}");
    }

    // --- D11 Step 4: call-site inference (muse 41115, A2) ---

    #[test]
    fn infer_plain_call_literal_lowers() {
        // Argument inference from an integer literal: `id(5)` infers T = i32.
        let sla = emit(
            "fn id<T>(x: T) -> T { return x; }\nfn main() -> i32 { let a = id(5); println!(\"a={}\", a); return 0; }",
        );
        assert!(sla.contains("fn id__mono__i32(x: i32) -> i32"), "{sla}");
        assert!(sla.contains("let a = id__mono__i32(5);"), "{sla}");
    }

    #[test]
    fn infer_plain_call_borrow_lowers() {
        // p4 shape: `let a = 5; id(&a)` — the literal-typed `let`
        // gives `a: i32`, so `&a: &i32` infers T = i32.
        let sla = emit(
            "fn id<T>(x: &T) -> &T { return x; }\nfn main() -> i32 { let a = 5; let r = id(&a); println!(\"r={}\", *r); return 0; }",
        );
        assert!(sla.contains("fn id__mono__i32(x: &i32) -> &i32"), "{sla}");
        assert!(sla.contains("let r = id__mono__i32(&a);"), "{sla}");
    }

    #[test]
    fn infer_plain_call_annotated_let_lowers() {
        // p17 shape: annotated `let a: i32` pins `&a: &i32`.
        let sla = emit(
            "fn id<T>(x: &T) -> &T { return x; }\nfn main() -> i32 { let a: i32 = 5; let r = id(&a); println!(\"r={}\", *r); return 0; }",
        );
        assert!(sla.contains("fn id__mono__i32(x: &i32) -> &i32"), "{sla}");
    }

    #[test]
    fn infer_plain_call_vec_pattern_lowers() {
        // p5 shape: `&Vec<T>` against `&Vec<i32>` binds T = i32.
        let sla = emit(
            "fn vlen<T>(v: &Vec<T>) -> i32 { return v.len() as i32; }\nfn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); v.push(20); println!(\"len={}\", vlen(&v)); return 0; }",
        );
        assert!(sla.contains("fn vlen__mono__i32(v: &Vec<i32>) -> i32"), "{sla}");
        assert!(sla.contains("vlen__mono__i32(&v)"), "{sla}");
    }

    #[test]
    fn infer_return_only_annotated_let_lowers() {
        // Return-only type parameter: T appears only in the return
        // type, so the annotated `let` is the only inference source.
        let sla = emit(
            "fn empty<T>() -> Vec<T> { return Vec::new(); }\nfn main() -> i32 { let mut v: Vec<i32> = empty(); v.push(7); println!(\"n={}\", v.len() as i32); return 0; }",
        );
        assert!(sla.contains("fn empty__mono__i32() -> Vec<i32>"), "{sla}");
        assert!(sla.contains("let v: Vec<i32> = empty__mono__i32();"), "{sla}");
    }

    #[test]
    fn infer_return_only_return_pos_lowers() {
        // Return-only parameter inferred from the `return` position's
        // expected type.
        let sla = emit(
            "fn empty<T>() -> Vec<T> { return Vec::new(); }\nfn get() -> Vec<i32> { return empty(); }\nfn main() -> i32 { let v = get(); println!(\"n={}\", v.len() as i32); return 0; }",
        );
        assert!(sla.contains("fn empty__mono__i32() -> Vec<i32>"), "{sla}");
        assert!(sla.contains("return empty__mono__i32();"), "{sla}");
    }

    #[test]
    fn infer_return_only_known_param_lowers() {
        // Return-only parameter inferred from a known-parameter
        // argument position of a concrete callee.
        let sla = emit(
            "fn empty<T>() -> Vec<T> { return Vec::new(); }\nfn take(v: Vec<i32>) -> i32 { return v.len() as i32; }\nfn main() -> i32 { println!(\"n={}\", take(empty())); return 0; }",
        );
        assert!(sla.contains("fn empty__mono__i32() -> Vec<i32>"), "{sla}");
        assert!(sla.contains("take(empty__mono__i32())"), "{sla}");
    }

    #[test]
    fn infer_nested_call_lowers() {
        // Chained inference: the inner call's inferred return type
        // feeds the outer call's argument inference.
        let sla = emit(
            "fn id<T>(x: T) -> T { return x; }\nfn main() -> i32 { let a = id(id(5)); println!(\"a={}\", a); return 0; }",
        );
        assert!(sla.contains("fn id__mono__i32(x: i32) -> i32"), "{sla}");
        assert!(sla.contains("id__mono__i32(id__mono__i32(5))"), "{sla}");
    }

    #[test]
    fn infer_multi_param_agree_lowers() {
        // Two arguments agreeing on T = i32.
        let sla = emit(
            "fn pair<T>(a: T, b: T) -> T { return a; }\nfn main() -> i32 { let a = pair(5, 6); println!(\"a={}\", a); return 0; }",
        );
        assert!(sla.contains("fn pair__mono__i32(a: i32, b: i32) -> i32"), "{sla}");
    }

    #[test]
    fn rejects_plain_call_uninferable() {
        // Return-only parameter with no annotation anywhere: nothing
        // determines T, so the call is loudly rejected.
        let f = parse_source(
            "fn empty<T>() -> Vec<T> { return Vec::new(); }\nfn main() -> i32 { let v = empty(); println!(\"n={}\", v.len() as i32); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("cannot infer type arguments"),
            "{e}"
        );
    }

    #[test]
    fn rejects_plain_call_conflict() {
        // Two arguments disagree on T: ambiguous, loud rejection.
        let f = parse_source(
            "fn pair<T>(a: T, b: T) -> T { return a; }\nfn main() -> i32 { let a = pair(5, \"s\"); println!(\"a={}\", a); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("cannot infer type arguments"),
            "{e}"
        );
    }

    #[test]
    fn rejects_plain_call_cross_module() {
        let k = krate(&[
            (
                &[],
                "mod helper;\nfn main() -> i32 { let a = 5; let r = helper::id(&a); println!(\"r={}\", *r); return 0; }",
            ),
            (&["helper"], "pub fn id<T>(x: &T) -> &T { return x; }"),
        ]);
        let e = emit_sla_crate(&k).unwrap_err();
        assert!(e.to_string().contains("cross-module"), "{e}");
    }

    #[test]
    fn ret_borrow_annotation_slice_i32_unmapped() {
        // D10 Step 4 (muse 38375, Q5): only `[u8]` maps among slice
        // types — `&[i32]` still has no SLA mapping.
        let f = parse_source(
            "fn first(v: &[i32]) -> &[i32] { return v; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string()
                .contains("has no SLA mapping in the M2 second step"),
            "{e}"
        );
    }

    #[test]
    fn ret_borrow_annotation_raw_ptr_unmapped() {
        // D10 Step 4 (muse 38375, Q5): raw pointers have no SLA
        // mapping, so the `&ptr` annotation form is unreachable from
        // rsa in v1.
        let f = parse_source(
            "fn get_ptr(v: *const u8) -> *const u8 { return v; } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string()
                .contains("has no SLA mapping in the M2 second step"),
            "{e}"
        );
    }

    #[test]
    fn call_result_borrow_slice_annotation_chain_lowers() {
        // D10 Step 5 (muse 38375, DESIGN 2 Step 5): the slice/ptr
        // annotation-form sound variant -- a call-result borrow flowing
        // through a helper (return first(v) in g, 2e param-rooted
        // + Step 3 Path relax) carries the origin annotation on both
        // signatures. No &[u8] value can be built in main (D10-L25),
        // so the verdict-level evidence is lowering + the Zig check,
        // not a run.
        let f = parse_source(
            "fn first(v: &[u8]) -> &[u8] { return v; } fn g(v: &[u8]) -> &[u8] { return first(v); } fn main() -> i32 { return 0; }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(
            sla.contains("fn first(v: &[u8]) -> &[u8][v] {"),
            "{sla}"
        );
        assert!(sla.contains("fn g(v: &[u8]) -> &[u8][v] {"), "{sla}");
    }

    #[test]
    fn fn_summaries_track_writes_and_origin() {
        // D8 (muse 37928): direct assertions on the computed
        // summaries — transitive read-only forwarding stays
        // read-only, a writing callee stays a write, and a borrow
        // returned through a call keeps its origin parameter.
        let k = krate(&[(
            &[],
            "fn read_it(x: &i32) -> i32 { return *x; } fn fwd(a: &i32, b: &i32) -> i32 { let u = read_it(a); let v = read_it(b); return u + v; } fn mid(m: &mut i32) -> i32 { *m = 1; return 0; } fn fwd_w(a: &i32, b: &i32) -> i32 { let u = mid(a); let v = mid(b); return u + v; } fn id(m: &i32) -> &i32 { return g(m); } fn g(x: &i32) -> &i32 { return x; } fn main() -> i32 { return 0; }",
        )]);
        let mut cx = Cx::build(&k).unwrap();
        compute_fn_summaries(&mut cx, &k);
        let fwd = cx.fn_summaries.get("fwd").unwrap();
        assert!(!fwd.writes_through[0] && !fwd.writes_through[1], "{fwd:?}");
        assert!(!fwd.returns_borrow);
        assert_eq!(fwd.return_origin, None);
        let fwd_w = cx.fn_summaries.get("fwd_w").unwrap();
        assert!(fwd_w.writes_through[0] && fwd_w.writes_through[1], "{fwd_w:?}");
        let id = cx.fn_summaries.get("id").unwrap();
        assert!(id.returns_borrow);
        assert_eq!(id.return_origin, Some(0), "{id:?}");
        let g = cx.fn_summaries.get("g").unwrap();
        assert!(g.returns_borrow);
        assert_eq!(g.return_origin, Some(0), "{g:?}");
    }

    #[test]
    fn fn_summaries_d10_unknown_origin_call_result_writes_all() {
        // D10 Step 1a/1c (D8-L9 (a)): `let s = pick(1, r, q)` where
        // pick returns a borrow of unknown origin (two return sites)
        // makes s Ambiguous, so `*s = 1` writes through every
        // parameter.
        let k = krate(&[(
            &[],
            "fn pick(c: i32, a: &mut i32, b: &mut i32) -> &mut i32 { if c > 0 { return a; } else { return b; } } fn f(r: &mut i32, q: &mut i32) -> i32 { let s = pick(1, r, q); *s = 1; return 0; } fn main() -> i32 { return 0; }",
        )]);
        let mut cx = Cx::build(&k).unwrap();
        compute_fn_summaries(&mut cx, &k);
        let pick = cx.fn_summaries.get("pick").unwrap();
        assert!(pick.returns_borrow, "{pick:?}");
        assert_eq!(pick.return_origin, None, "{pick:?}");
        let f = cx.fn_summaries.get("f").unwrap();
        assert!(f.writes_through[0] && f.writes_through[1], "{f:?}");
    }

    #[test]
    fn fn_summaries_d10_reborrow_alias_writes_origin_only() {
        // D10 Step 1c regression nail: `let s = &mut *r; *s = 1;` was
        // already attributed by the D8 alias table — this pins that
        // the Step 1a change did not rebuild the table, and that the
        // write is attributed to r only (precision, not mark-all).
        let k = krate(&[(
            &[],
            "fn f(r: &mut i32, q: &mut i32) -> i32 { let s = &mut *r; *s = 1; return 0; } fn main() -> i32 { return 0; }",
        )]);
        let mut cx = Cx::build(&k).unwrap();
        compute_fn_summaries(&mut cx, &k);
        let f = cx.fn_summaries.get("f").unwrap();
        assert!(f.writes_through[0], "{f:?}");
        assert!(!f.writes_through[1], "{f:?}");
    }

    #[test]
    fn fn_summaries_d10_known_origin_call_result_writes_origin_only() {
        // D10 Step 1a control: a call with a KNOWN single origin keeps
        // precise attribution — `let t = g(r); *t = 1;` writes through
        // r only, proving the Ambiguous change is scoped to unknown
        // origins.
        let k = krate(&[(
            &[],
            "fn g(x: &mut i32) -> &mut i32 { return x; } fn f(r: &mut i32, q: &mut i32) -> i32 { let t = g(r); *t = 1; return 0; } fn main() -> i32 { return 0; }",
        )]);
        let mut cx = Cx::build(&k).unwrap();
        compute_fn_summaries(&mut cx, &k);
        let g = cx.fn_summaries.get("g").unwrap();
        assert_eq!(g.return_origin, Some(0), "{g:?}");
        let f = cx.fn_summaries.get("f").unwrap();
        assert!(f.writes_through[0], "{f:?}");
        assert!(!f.writes_through[1], "{f:?}");
    }

    #[test]
    fn fn_summaries_d10_method_call_result_is_ambiguous() {
        // D10 Step 1a/1c (D8-L9 (b)): a method call outside the known
        // value-returning whitelist has no callee summary, so its
        // result is Ambiguous and `*s = 1` writes through every
        // parameter. The len() control pins the whitelist: a known
        // value-returning method contributes nothing. (Summary-only
        // test: get_mut is not on the M3 lowering whitelist, so this
        // program is never lowered.)
        let k = krate(&[(
            &[],
            "fn f(r: &mut i32, q: &mut i32) -> i32 { let mut v: Vec<i32> = Vec::new(); let s = v.get_mut(0); *s = 1; return 0; } fn g(r: &mut i32, q: &mut i32) -> i32 { let mut v: Vec<i32> = Vec::new(); let n = v.len(); *n = 1; return 0; } fn main() -> i32 { return 0; }",
        )]);
        let mut cx = Cx::build(&k).unwrap();
        compute_fn_summaries(&mut cx, &k);
        let f = cx.fn_summaries.get("f").unwrap();
        assert!(f.writes_through[0] && f.writes_through[1], "{f:?}");
        let g = cx.fn_summaries.get("g").unwrap();
        assert!(!g.writes_through[0] && !g.writes_through[1], "{g:?}");
    }

    #[test]
    fn push_through_mut_borrow_lowers() {
        // Positive control: pushing through the `&mut` borrow
        // itself stays legal (the exemption in
        // check_mutating_method).
        let f = parse_source(
            "fn main() { let mut v: Vec<i32> = Vec::new(); v.push(10); let m = &mut v; m.push(30); println!(\"{}\", m[0]); }",
        )
        .unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("push(30)"), "{sla}");
    }

    #[test]
    fn rejects_tuple_struct_arity() {
        let f = parse_source("struct P(i32, i32); fn main() { let p = P(1); }").unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("takes exactly 2 arguments"), "{e}");
    }

    #[test]
    fn rejects_unknown_struct_literal_field() {
        let f = parse_source(
            "struct Point { x: i32, y: i32 } fn main() { let p = Point { x: 1, z: 2 }; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("unknown field 'z'"), "{e}");
    }

    #[test]
    fn rejects_missing_struct_literal_field() {
        let f =
            parse_source("struct Point { x: i32, y: i32 } fn main() { let p = Point { x: 1 }; }")
                .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("missing field"), "{e}");
    }

    #[test]
    fn rejects_other_method_calls() {
        // `.len()` joined the M3 Vec whitelist, so the "other method"
        // example is now `.clear()` (no SLA Vec surface, probed).
        let f =
            parse_source("fn main() -> i32 { let n = std::env::args().clear(); return 0; }").unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains(".clear()"), "{e}");
    }

    // --- M3 first slice: Vec ---

    #[test]
    fn emits_vec_push_len_index() {
        let sla = emit(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); v.push(20); println!(\"len={}\", v.len()); println!(\"v0={}\", v[0]); return 0; }",
        );
        assert!(sla.contains("@import \"sa_std/vec.sa\""), "{sla}");
        assert!(sla.contains("let v: Vec<i32> = Vec::new();"), "{sla}");
        assert!(sla.contains("v.push(10);"), "{sla}");
        assert!(sla.contains("v.len()"), "{sla}");
        assert!(sla.contains("v[0]"), "{sla}");
    }

    #[test]
    fn emits_vec_pop_remove() {
        let sla = emit(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); match v.pop() { Some(x) => { println!(\"{}\", x); }, None => { println!(\"none\"); }, } let r = v.remove(0); println!(\"{}\", r); return 0; }",
        );
        assert!(sla.contains("v.pop()"), "{sla}");
        assert!(sla.contains("v.remove(0)"), "{sla}");
        assert!(sla.contains("@import \"sa_std/core/option.sa\""), "{sla}");
    }

    #[test]
    fn emits_for_range_verbatim() {
        let sla = emit(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); for i in 0..v.len() { println!(\"{}\", v[i]); } return 0; }",
        );
        assert!(sla.contains("for i in 0..v.len() {"), "{sla}");
    }

    #[test]
    fn emits_for_each_desugared_to_index_loop() {
        let sla = emit(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); for x in v { println!(\"{}\", x); } return 0; }",
        );
        assert!(sla.contains("for __m3_x_idx in 0..len(v) {"), "{sla}");
        assert!(sla.contains("let x = v[__m3_x_idx];"), "{sla}");
    }

    #[test]
    fn rejects_vec_clear_not_on_whitelist() {
        let f =
            parse_source("fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.clear(); return 0; }")
                .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("not on the M3 Vec whitelist"),
            "{e}"
        );
    }

    #[test]
    fn rejects_vec_with_capacity_not_on_whitelist() {
        let f = parse_source(
            "fn main() -> i32 { let v: Vec<i32> = Vec::with_capacity(8); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("'Vec::with_capacity()' is not on the M3 Vec whitelist"),
            "{e}"
        );
    }

    // --- D-IMPL-3 (muse 42420): String methods ---

    #[test]
    fn emits_push_str_raw_receiver_via_format() {
        let sla = emit(
            "fn main() -> i32 { let mut s = format!(\"hi\"); s.push_str(\"!\"); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("s = format(\"{}{}\", s, \"!\");"), "{sla}");
        assert!(sla.contains("@import \"sa_std/fmt.sai\""), "{sla}");
    }

    #[test]
    fn emits_push_str_str_receiver_via_concat() {
        let sla = emit(
            "fn main() -> i32 { let mut s: String = format!(\"hi\"); s.push_str(\"!\"); println!(\"{}\", s); return 0; }",
        );
        assert!(
            sla.contains("s = str_concat(s, Str { ptr: STR_PTR(\"!\") as u64, len: STR_LEN(\"!\") });"),
            "{sla}"
        );
    }

    #[test]
    fn rejects_push_str_string_value_arg() {
        let f = parse_source(
            "fn main() -> i32 { let mut s = format!(\"hi\"); let t = format!(\"yo\"); s.push_str(t); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("mismatched types: expected `&str`, found `String` (rustc E0308)"), "{e}");
    }

    #[test]
    fn rejects_push_str_as_value() {
        let f = parse_source(
            "fn main() -> i32 { let mut s = format!(\"hi\"); let x = s.push_str(\"!\"); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("use it as a statement"), "{e}");
    }

    #[test]
    fn rejects_push_str_field_receiver() {
        let f = parse_source(
            "struct Pair { s: String } fn main() -> i32 { let mut p = Pair { s: format!(\"hi\") }; p.s.push_str(\"!\"); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("must be a local String binding"),
            "{e}"
        );
    }

    // --- D-IMPL-3 (muse 42420): `.to_string()` ---

    #[test]
    fn emits_to_string_int_literal_via_format() {
        let sla = emit(
            "fn main() -> i32 { let s = 42.to_string(); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let s = format(\"{}\", 42);"), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
    }

    #[test]
    fn emits_to_string_int_expr_via_format() {
        let sla = emit(
            "fn main() -> i32 { let s = (40 + 2).to_string(); println!(\"{}\", s); return 0; }",
        );
        // Cluster 7: the i32 literal add wraps to 32 bits (value unchanged).
        assert!(sla.contains("let s = format(\"{}\", ((((40 + 2) as i64) << 32) >> 32));"), "{sla}");
    }

    #[test]
    fn rejects_to_string_bool_receiver() {
        let f = parse_source(
            "fn main() -> i32 { let s = true.to_string(); println!(\"{}\", s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("integer literal or integer expression"),
            "{e}"
        );
    }

    #[test]
    fn rejects_to_string_variable_receiver() {
        let f = parse_source(
            "fn main() -> i32 { let n = 42; let s = n.to_string(); println!(\"{}\", s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("integer literal or integer expression"),
            "{e}"
        );
    }

    #[test]
    fn rejects_to_string_with_args() {
        let f = parse_source(
            "fn main() -> i32 { let s = 42.to_string(1); println!(\"{}\", s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("takes no arguments"), "{e}");
    }

    // --- D-IMPL-3 (muse 42420): `.chars()` ---

    #[test]
    fn emits_chars_raw_receiver_via_rune_step() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"h\u{e9}llo\"); for c in s.chars() { println!(\"{}\", c); } return 0; }",
        );
        assert!(sla.contains("str_rune_step("), "{sla}");
        assert!(sla.contains("let c = str_from_rune("), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
    }

    #[test]
    fn emits_chars_str_receiver_direct() {
        let sla = emit(
            "fn main() -> i32 { let s: String = format!(\"hi\"); for c in s.chars() { println!(\"{}\", c); } return 0; }",
        );
        assert!(sla.contains("str_rune_step(s, "), "{sla}");
    }

    #[test]
    fn rejects_chars_int_receiver() {
        let f = parse_source(
            "fn main() -> i32 { let n = 42; for c in n.chars() { println!(\"{}\", c); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("no proven string type"), "{e}");
    }

    #[test]
    fn rejects_chars_with_args() {
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"hi\"); for c in s.chars(1) { println!(\"{}\", c); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("takes no arguments"), "{e}");
    }

    #[test]
    fn rejects_chars_vec_receiver() {
        let f = parse_source(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); for c in v.chars() { println!(\"{}\", c); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("no proven string type"), "{e}");
    }

    // --- D-IMPL-4 (muse 42833): `.split()` ---

    #[test]
    fn emits_split_for_via_helper() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a,b,c\"); for part in s.split(\",\") { println!(\"{}\", part); } return 0; }",
        );
        assert!(sla.contains("fn rsa_str_split_collect(s: Str, sep: Str) -> Vec<Str> {"), "{sla}");
        assert!(sla.contains("let __s09_part_parts: Vec<Str> = rsa_str_split_collect(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, Str { ptr: STR_PTR(\",\") as u64, len: STR_LEN(\",\") });"), "{sla}");
        assert!(sla.contains("for __m3_part_idx in 0..len(__s09_part_parts) {"), "{sla}");
        assert!(sla.contains("let part = __s09_part_parts[__m3_part_idx];"), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
        assert!(sla.contains("@import \"sa_std/string.sa\""), "{sla}");
        assert!(sla.contains("@import \"sa_std/vec.sa\""), "{sla}");
        assert!(sla.contains("@import \"sa_std/fmt.sai\""), "{sla}");
    }

    #[test]
    fn emits_split_collect_via_helper() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a,b,c\"); let parts: Vec<&str> = s.split(\",\").collect(); println!(\"{}\", parts[0]); return 0; }",
        );
        assert!(sla.contains("let parts: Vec<Str> = rsa_str_split_collect(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, Str { ptr: STR_PTR(\",\") as u64, len: STR_LEN(\",\") });"), "{sla}");
        assert!(sla.contains("fn rsa_str_split_collect(s: Str, sep: Str) -> Vec<Str> {"), "{sla}");
    }

    #[test]
    fn emits_split_char_sep_via_rune() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a,b,c\"); for part in s.split(',') { println!(\"{}\", part); } return 0; }",
        );
        assert!(sla.contains("rsa_str_split_collect(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, str_from_rune(44))"), "{sla}");
    }

    #[test]
    fn emits_split_helper_imports_fmt_without_print() {
        // No `println!` / `format!` in the file: the fmt.sai import
        // for the helper's `format("")` must still arrive (split sets
        // `uses_print` in the scan pass for exactly this).
        let sla = emit(
            "fn main() -> i32 { let s = \"a,b\"; let parts: Vec<&str> = s.split(\",\").collect(); return parts.len() as i32; }",
        );
        assert!(sla.contains("@import \"sa_std/fmt.sai\""), "{sla}");
        assert!(sla.contains("fn rsa_str_split_collect(s: Str, sep: Str) -> Vec<Str> {"), "{sla}");
    }

    // --- D-IMPL-4-G1 (muse 43115): multi-rune separators ---

    #[test]
    fn emits_split_multichar_sep_via_index_of() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a::b\"); for part in s.split(\"::\") { println!(\"{}\", part); } return 0; }",
        );
        assert!(sla.contains("fn rsa_str_split_collect_multi(s: Str, sep: Str) -> Vec<Str> {"), "{sla}");
        assert!(sla.contains("let __s09_part_parts: Vec<Str> = rsa_str_split_collect_multi(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, Str { ptr: STR_PTR(\"::\") as u64, len: STR_LEN(\"::\") });"), "{sla}");
        assert!(sla.contains("@import \"sla_std/wrap/string.sla\""), "{sla}");
        assert!(!sla.contains("fn rsa_str_split_collect(s: Str, sep: Str) -> Vec<Str> {"), "{sla}");
        assert!(!sla.contains("= rsa_str_split_collect("), "{sla}");
    }

    #[test]
    fn emits_split_multichar_collect_via_index_of() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a::b::c\"); let parts: Vec<&str> = s.split(\"::\").collect(); println!(\"{}\", parts[1]); return 0; }",
        );
        assert!(sla.contains("let parts: Vec<Str> = rsa_str_split_collect_multi(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, Str { ptr: STR_PTR(\"::\") as u64, len: STR_LEN(\"::\") });"), "{sla}");
        assert!(sla.contains("fn rsa_str_split_collect_multi(s: Str, sep: Str) -> Vec<Str> {"), "{sla}");
        assert!(sla.contains("@import \"sla_std/wrap/string.sla\""), "{sla}");
    }

    #[test]
    fn emits_split_multichar_parts_as_owned_copies() {
        // D-IMPL-4-G1-R1 (muse 43196): the multi-rune helper must push
        // owned copies, same shape as the single-rune arm — a bare
        // `str_slice` view dangles after a receiver rebind (g1k, G1
        // R1). Each part is `str_concat` of an empty view with the
        // slice, and `str_concat` returns a fresh owned buffer.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a::b\"); let parts: Vec<&str> = s.split(\"::\").collect(); println!(\"{}\", parts[1]); return 0; }",
        );
        assert!(sla.contains("parts.push(str_concat(__split_empty_str, str_slice(s, start, s.len)))"), "{sla}");
        assert!(sla.contains("parts.push(str_concat(__split_empty_str, str_slice(s, start, idx as u64)))"), "{sla}");
        assert!(sla.contains("let __split_empty_str: Str = Str { ptr: STR_PTR(__split_empty) as u64, len: STR_LEN(__split_empty) };"), "{sla}");
        assert!(!sla.contains("parts.push(str_slice(s,"), "{sla}");
    }

    #[test]
    fn emits_split_escape_str_sep_via_char_arm() {
        // An escape that decodes to a single rune routes to the char
        // arm (muse 43115): `"\n"` lowers as `str_from_rune(10)`,
        // not as a verbatim view, and takes the single helper.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a\\nb\"); for part in s.split(\"\\n\") { println!(\"{}\", part); } return 0; }",
        );
        assert!(sla.contains("rsa_str_split_collect(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, str_from_rune(10))"), "{sla}");
        assert!(!sla.contains("fn rsa_str_split_collect_multi("), "{sla}");
        assert!(!sla.contains("@import \"sla_std/wrap/string.sla\""), "{sla}");
    }

    #[test]
    fn emits_split_multibyte_multichar_sep_via_index_of() {
        // Multi-byte separators take the same arm as ASCII
        // multi-character ones (muse 43115).
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"aééb\"); let parts: Vec<&str> = s.split(\"éé\").collect(); println!(\"{}\", parts[0]); return 0; }",
        );
        assert!(sla.contains("rsa_str_split_collect_multi(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, Str { ptr: STR_PTR(\"éé\") as u64, len: STR_LEN(\"éé\") })"), "{sla}");
    }

    #[test]
    fn emits_split_single_multibyte_rune_keeps_single_arm() {
        // A single multi-byte rune is still a single rune: it keeps
        // the owned-element helper with a literal view.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"aéb\"); for part in s.split(\"é\") { println!(\"{}\", part); } return 0; }",
        );
        assert!(sla.contains("rsa_str_split_collect(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, Str { ptr: STR_PTR(\"é\") as u64, len: STR_LEN(\"é\") })"), "{sla}");
        assert!(!sla.contains("fn rsa_str_split_collect_multi("), "{sla}");
    }

    #[test]
    fn rejects_split_computed_sep() {
        // Literals only this segment (muse 43115): a computed
        // separator is a loud rejection, deferred.
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"a,b\"); let parts: Vec<&str> = s.split(format!(\",\")).collect(); println!(\"{}\", parts[0]); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("takes a literal separator"), "{e}");
    }

    #[test]
    fn rejects_split_undecodable_escape_sep() {
        // `\u{...}` cannot be decoded here (D-IMPL-4-F2): loud
        // rejection, not a guessed separator.
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"aAb\"); for part in s.split(\"\\u{41}\") { println!(\"{}\", part); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("D-IMPL-4-F2"), "{e}");
    }

    #[test]
    fn rejects_split_sla_unsafe_escape_sep() {
        // A multi-rune separator containing an escape SLA does not
        // decode (`\0`: SLA rejects the literal, p_g1_escape3) is a
        // loud rejection, not a verbatim view that fails later.
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"aAb\"); for part in s.split(\"a\\0b\") { println!(\"{}\", part); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("does not decode"), "{e}");
    }

    // --- D-IMPL-4-G2 (muse 43115): empty separator ---

    #[test]
    fn emits_split_empty_sep_for_via_helper() {
        // An empty separator splits per rune (D-IMPL-4-G2, muse
        // 43115): the `for` form takes the per-rune helper, which
        // takes only the receiver — no single/multi helper.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"ab\"); for part in s.split(\"\") { println!(\"{}\", part); } return 0; }",
        );
        assert!(sla.contains("fn rsa_str_split_collect_empty(s: Str) -> Vec<Str> {"), "{sla}");
        assert!(sla.contains("let __s09_part_parts: Vec<Str> = rsa_str_split_collect_empty(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) });"), "{sla}");
        assert!(!sla.contains("fn rsa_str_split_collect(s: Str, sep: Str) -> Vec<Str> {"), "{sla}");
        assert!(!sla.contains("fn rsa_str_split_collect_multi("), "{sla}");
    }

    #[test]
    fn emits_split_empty_sep_collect_via_helper() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"ab\"); let parts: Vec<&str> = s.split(\"\").collect(); println!(\"{}\", parts[1]); return 0; }",
        );
        assert!(sla.contains("let parts: Vec<Str> = rsa_str_split_collect_empty(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) });"), "{sla}");
        assert!(sla.contains("fn rsa_str_split_collect_empty(s: Str) -> Vec<Str> {"), "{sla}");
    }

    #[test]
    fn emits_split_empty_sep_empty_input() {
        // Empty input still takes the per-rune helper (the helper
        // itself yields the two empty parts; runtime in minim g2c/g2d).
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"\"); for part in s.split(\"\") { println!(\"{}\", part); } return 0; }",
        );
        assert!(sla.contains("rsa_str_split_collect_empty(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) })"), "{sla}");
    }

    #[test]
    fn emits_split_empty_sep_single_char_input() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a\"); let parts: Vec<&str> = s.split(\"\").collect(); println!(\"{}\", parts[1]); return 0; }",
        );
        assert!(sla.contains("rsa_str_split_collect_empty(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) })"), "{sla}");
    }

    #[test]
    fn emits_split_empty_sep_multibyte_input() {
        // A multi-byte receiver takes the same per-rune helper
        // (`str_rune_step` steps by rune, S08); runtime in minim g2f/g2g.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"é\"); for part in s.split(\"\") { println!(\"{}\", part); } return 0; }",
        );
        assert!(sla.contains("rsa_str_split_collect_empty(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) })"), "{sla}");
    }

    #[test]
    fn rejects_split_empty_sep_local() {
        // Literals only (muse 43115): a `&str` local separator is a
        // loud rejection even when it is empty.
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"ab\"); let sep: &str = \"\"; for part in s.split(sep) { println!(\"{}\", part); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("takes a literal separator"), "{e}");
    }

    #[test]
    fn rejects_split_local_sep() {
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"a,b\"); let sep: &str = \",\"; for part in s.split(sep) { println!(\"{}\", part); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("takes a literal separator"), "{e}");
    }

    #[test]
    fn rejects_split_iter_bare_use() {
        // D-IMPL-4-G3 (muse 43317): the G3 flip of the old
        // `rejects_split_bare_value` — `let parts = s.split(",")`
        // itself now lowers (it is an iterator binding), but using
        // the bare iterator as a value (`parts.len()`) is still a
        // loud rejection, now with the iterator message.
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"a,b\"); let parts = s.split(\",\"); println!(\"{}\", parts.len()); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("has no value form in v1"), "{e}");
    }

    // --- D-IMPL-4-G3 (muse 43317): split iterator value position ---

    #[test]
    fn emits_split_iter_next() {
        // `let mut it = s.split(",")` desugars to the two synthetic
        // bindings; `it.next()` to the if-else expression (P1 probe
        // shape). No binding for `it` itself is emitted, and no
        // `!it;` release reaches the `.sla`.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a,b,c\"); let mut it = s.split(\",\"); let first = it.next(); match first { Some(v) => { println!(\"got {}\", v); }, None => { println!(\"got none\"); }, } return 0; }",
        );
        assert!(sla.contains("let __g3_it_parts: Vec<Str> = rsa_str_split_collect(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) }, Str { ptr: STR_PTR(\",\") as u64, len: STR_LEN(\",\") });"), "{sla}");
        assert!(sla.contains("let __g3_it_idx: u64 = 0;"), "{sla}");
        assert!(sla.contains("let first = if __g3_it_idx < __g3_it_parts.len() { let __g3_it_v = __g3_it_parts[__g3_it_idx]; __g3_it_idx = __g3_it_idx + 1; Some(__g3_it_v) } else { None };"), "{sla}");
        assert!(!sla.contains("let it ="), "{sla}");
        assert!(!sla.contains("!it;"), "{sla}");
        assert!(sla.contains("@import \"sa_std/core/option.sa\""), "{sla}");
    }

    #[test]
    fn emits_split_iter_next_multi_sep() {
        // The multi-rune arm (G1) is reused by the iterator binding.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a::b\"); let mut it = s.split(\"::\"); let first = it.next(); match first { Some(v) => { println!(\"got {}\", v); }, None => { println!(\"got none\"); }, } return 0; }",
        );
        assert!(sla.contains("rsa_str_split_collect_multi("), "{sla}");
        assert!(sla.contains("let __g3_it_parts: Vec<Str> = rsa_str_split_collect_multi("), "{sla}");
    }

    #[test]
    fn emits_split_iter_next_empty_sep() {
        // The empty arm (G2) is reused by the iterator binding.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"ab\"); let mut it = s.split(\"\"); let first = it.next(); match first { Some(v) => { println!(\"got {}\", v); }, None => { println!(\"got none\"); }, } return 0; }",
        );
        assert!(sla.contains("let __g3_it_parts: Vec<Str> = rsa_str_split_collect_empty("), "{sla}");
    }

    #[test]
    fn emits_split_iter_unwrap_or() {
        // `it.next().unwrap_or(d)` desugars to a match over the
        // next() if-expression; the string-literal default takes the
        // Str view in the None arm (P6 probe shape).
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"a,b\"); let mut it = s.split(\",\"); let a = it.next().unwrap_or(\"none\"); println!(\"a={}\", a); return 0; }",
        );
        assert!(sla.contains("match if __g3_it_idx < __g3_it_parts.len()"), "{sla}");
        assert!(sla.contains("Some(__g3_uo_v) => { __g3_uo_v },"), "{sla}");
        assert!(sla.contains("None => { Str { ptr: STR_PTR(\"none\") as u64, len: STR_LEN(\"none\") } },"), "{sla}");
    }

    #[test]
    fn rejects_split_iter_mutate_while_live() {
        // Hard condition (muse 43115 + 43317): `s.push_str(..)`
        // while `it` is live is a loud DEF-RSA-PUSH-WHILE-SHARED-LIVE
        // rejection — the borrow pass registers `it` as a shared
        // borrow of `s`.
        let f = parse_source(
            "fn main() -> i32 { let mut s = format!(\"a,b\"); let mut it = s.split(\",\"); s.push_str(\",c\"); let first = it.next(); match first { Some(v) => { println!(\"got {}\", v); }, None => { println!(\"got none\"); }, } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("DEF-RSA-PUSH-WHILE-SHARED-LIVE"), "{e}");
    }

    #[test]
    fn rejects_split_iter_rebind_assign_while_live() {
        // A rebind of the receiver while `it` is live is the same
        // hard condition through `check_assign` (M4 write-vs-live).
        let f = parse_source(
            "fn main() -> i32 { let mut s = format!(\"a,b\"); let mut it = s.split(\",\"); s = format!(\"x,y\"); let first = it.next(); match first { Some(v) => { println!(\"got {}\", v); }, None => { println!(\"got none\"); }, } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("while borrow `it` is still live"), "{e}");
    }

    #[test]
    fn emits_split_iter_push_str_after_dead() {
        // NLL: once `it` is dead (last `next()` before the push),
        // `s.push_str(..)` lowers fine — and no `!it;` release
        // reaches the `.sla`.
        let sla = emit(
            "fn main() -> i32 { let mut s = format!(\"a,b\"); let mut it = s.split(\",\"); let first = it.next(); match first { Some(v) => { println!(\"got {}\", v); }, None => { println!(\"got none\"); }, } s.push_str(\",c\"); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("s = format(\"{}{}\", s, \",c\");"), "{sla}");
        assert!(!sla.contains("!it;"), "{sla}");
    }

    #[test]
    fn rejects_split_iter_rebind() {
        // `let it2 = it;` — a bare iterator use.
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"a,b\"); let it = s.split(\",\"); let it2 = it; println!(\"done\"); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("has no value form in v1"), "{e}");
    }

    #[test]
    fn rejects_split_iter_borrow() {
        // `&it` — the borrow pass rejects it as a nested borrow.
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"a,b\"); let it = s.split(\",\"); let r = &it; println!(\"done\"); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("nested borrow"), "{e}");
    }

    #[test]
    fn rejects_split_iter_call_arg() {
        // `it` as a function argument — a bare iterator use.
        let f = parse_source(
            "fn take(x: i32) -> i32 { return x; }\nfn main() -> i32 { let s = format!(\"a,b\"); let it = s.split(\",\"); let r = take(it); println!(\"{}\", r); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("mismatched types: expected `i32`, found `<split iterator>` (rustc E0308)"), "{e}");
    }

    #[test]
    fn rejects_split_iter_nth() {
        // `.nth()` is not in v1 (G3 scope): the M3 whitelist
        // rejection, not a silent lowering.
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"a,b,c\"); let it = s.split(\",\"); let second = it.nth(1); println!(\"done\"); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("not on the M3 Vec whitelist"), "{e}");
    }

    #[test]
    fn rejects_split_iter_assign() {
        // `it = ...` — a split iterator binding cannot be reassigned.
        let f = parse_source(
            "fn main() -> i32 { let mut s = format!(\"a,b\"); let mut it = s.split(\",\"); it = s.split(\",\"); println!(\"done\"); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("cannot reassign split iterator"), "{e}");
    }

    #[test]
    fn rejects_collect_non_split() {
        let f = parse_source(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); let w = v.collect(); println!(\"{}\", w); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("not on the M3 Vec whitelist"), "{e}");
    }

    // --- D-IMPL-3 (muse 42420): `.contains()` ---

    #[test]
    fn emits_contains_raw_receiver_via_index_of() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"hello\"); if s.contains(\"ell\") { println!(\"yes\"); } else { println!(\"no\"); } return 0; }",
        );
        assert!(
            sla.contains("sla_string_index_of(STR_PTR(STRING_BUF_AS_STR(s)), STR_LEN(STRING_BUF_AS_STR(s)), STR_PTR(\"ell\"), STR_LEN(\"ell\"), 0) >= 0"),
            "{sla}"
        );
        assert!(sla.contains("@import \"sla_std/wrap/string.sla\""), "{sla}");
        assert!(sla.contains("@import \"sa_std/string.sa\""), "{sla}");
    }

    #[test]
    fn emits_contains_str_receiver_direct() {
        let sla = emit(
            "fn main() -> i32 { let t = format!(\"hello\"); let s = &t; if s.contains(\"ell\") { println!(\"yes\"); } else { println!(\"no\"); } return 0; }",
        );
        assert!(
            sla.contains("sla_string_index_of(s.ptr as ptr, s.len, STR_PTR(\"ell\"), STR_LEN(\"ell\"), 0) >= 0"),
            "{sla}"
        );
    }

    #[test]
    fn emits_contains_ref_needle_via_index_of() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"hello\"); let n = format!(\"ell\"); if s.contains(&n) { println!(\"yes\"); } else { println!(\"no\"); } return 0; }",
        );
        assert!(
            sla.contains("sla_string_index_of(STR_PTR(STRING_BUF_AS_STR(s)), STR_LEN(STRING_BUF_AS_STR(s)), STR_PTR(STRING_BUF_AS_STR(n)), STR_LEN(STRING_BUF_AS_STR(n)), 0) >= 0"),
            "{sla}"
        );
    }

    #[test]
    fn rejects_contains_int_receiver() {
        let f = parse_source(
            "fn main() -> i32 { let n = 42; if n.contains(\"4\") { println!(\"yes\"); } else { println!(\"no\"); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("no proven string type"), "{e}");
    }

    #[test]
    fn rejects_contains_bare_string_needle() {
        let f = parse_source(
            "fn main() -> i32 { let s = format!(\"hello\"); let n = format!(\"ell\"); if s.contains(n) { println!(\"yes\"); } else { println!(\"no\"); } return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("takes a `&str` pattern"), "{e}");
    }

    // --- D-IMPL-3 (muse 42420): `.trim()` ---

    #[test]
    fn emits_trim_raw_receiver_via_helper() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"  hi  \"); let t = s.trim(); println!(\"{}\", t); return 0; }",
        );
        assert!(
            sla.contains("rsa_str_trim_guarded(Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) })"),
            "{sla}"
        );
        assert!(sla.contains("fn rsa_str_trim_guarded(sv: Str) -> Str"), "{sla}");
        assert!(sla.contains("@import \"sla_std/wrap/string.sla\""), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
    }

    #[test]
    fn emits_trim_str_receiver_direct() {
        let sla = emit(
            "fn main() -> i32 { let t = format!(\"hi\"); let s = &t; let u = s.trim(); println!(\"{}\", u); return 0; }",
        );
        assert!(sla.contains("rsa_str_trim_guarded(s)"), "{sla}");
    }

    #[test]
    fn emits_trim_helper_guards_all_whitespace() {
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"   \"); let t = s.trim(); println!(\"{}\", t); return 0; }",
        );
        assert!(
            sla.contains("if lo >= hi {\n        return Str { ptr: sv.ptr, len: 0 };"),
            "{sla}"
        );
    }

    #[test]
    fn rejects_trim_int_receiver() {
        let f = parse_source(
            "fn main() -> i32 { let n = 42; let t = n.trim(); println!(\"{}\", t); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("no proven string type"), "{e}");
    }

    #[test]
    fn rejects_trim_computed_receiver() {
        let f = parse_source(
            "fn main() -> i32 { let t = format!(\"  hi  \").trim(); println!(\"{}\", t); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("no proven view"), "{e}");
    }

    // --- D-IMPL-3 (muse 42420): `String::new()` (N06a) ---

    #[test]
    fn emits_string_new_via_format() {
        let sla = emit(
            "fn main() -> i32 { let mut s = String::new(); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let s = format(\"\");"), "{sla}");
        assert!(sla.contains("@import \"sa_std/fmt.sai\""), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
    }

    #[test]
    fn emits_string_new_push_str_via_format() {
        let sla = emit(
            "fn main() -> i32 { let mut s = String::new(); s.push_str(\"hi\"); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let s = format(\"\");"), "{sla}");
        assert!(sla.contains("s = format(\"{}{}\", s, \"hi\");"), "{sla}");
    }

    #[test]
    fn rejects_string_new_with_args() {
        let f = parse_source(
            "fn main() -> i32 { let mut s = String::new(\"x\"); println!(\"{}\", s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("`String::new()` takes no arguments"),
            "{e}"
        );
    }

    #[test]
    fn rejects_string_new_bare_path() {
        let f = parse_source(
            "fn main() -> i32 { let f = String::new; println!(\"{}\", f); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("unresolved name 'String::new'"),
            "{e}"
        );
    }

    #[test]
    fn emits_string_new_annotated_let() {
        // L5 (muse 42972): H2 hoists any needs_str_temp init, so an
        // annotated String let-init from String::new() binds the
        // format("") buffer to a temp and takes the buf view of it.
        let sla = emit(
            "fn main() -> i32 { let s: String = String::new(); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"\");"), "{sla}");
        assert!(
            sla.contains("let s: Str = Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) };"),
            "{sla}"
        );
    }

    // --- D-IMPL-3 (muse 42420): `String::from(x)` (N06b) ---

    #[test]
    fn emits_string_from_lit_via_format() {
        let sla = emit(
            "fn main() -> i32 { let s = String::from(\"hi\"); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let s = format(\"hi\");"), "{sla}");
        assert!(sla.contains("@import \"sa_std/fmt.sai\""), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
    }

    #[test]
    fn emits_string_from_str_via_format() {
        // `t` is Str (trim result), so `String::from(t)` takes the
        // Str value directly: `format("{}", t)`.
        let sla = emit(
            "fn main() -> i32 { let mut s = String::from(\"hi\"); let t = s.trim(); let u = String::from(t); println!(\"{}\", u); return 0; }",
        );
        assert!(sla.contains("let u = format(\"{}\", t);"), "{sla}");
    }

    #[test]
    fn emits_string_from_ref_via_format() {
        // `&s` of a raw String local takes the Str view once.
        let sla = emit(
            "fn main() -> i32 { let s = String::from(\"hi\"); let u = String::from(&s); println!(\"{}\", u); return 0; }",
        );
        assert!(
            sla.contains(
                "let u = format(\"{}\", Str { ptr: STR_PTR(STRING_BUF_AS_STR(s)) as u64, len: STR_LEN(STRING_BUF_AS_STR(s)) });"
            ),
            "{sla}"
        );
    }

    #[test]
    fn rejects_string_from_two_args() {
        let f = parse_source(
            "fn main() -> i32 { let s = String::from(\"a\", \"b\"); println!(\"{}\", s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string()
                .contains("`String::from()` takes exactly one argument"),
            "{e}"
        );
    }

    #[test]
    fn rejects_string_from_brace_literal() {
        let f = parse_source(
            "fn main() -> i32 { let s = String::from(\"a{b}\"); println!(\"{}\", s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("must not contain `{` or `}`"),
            "{e}"
        );
    }

    #[test]
    fn rejects_string_from_bare_string() {
        let f = parse_source(
            "fn main() -> i32 { let s = String::from(\"hi\"); let u = String::from(s); println!(\"{}\", u); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("takes a `&str`"), "{e}");
    }

    #[test]
    fn rejects_string_from_int_arg() {
        let f = parse_source(
            "fn main() -> i32 { let s = String::from(42); println!(\"{}\", s); return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("mismatched types: expected `&str`, found `integer literal` (rustc E0308)"),
            "{e}"
        );
    }

    #[test]
    fn emits_string_from_annotated_let() {
        // L5 (muse 42972): same H2 expansion for String::from("hi"):
        // the format("hi") buffer is temp-bound, the annotated let
        // takes the buf view of the temp.
        let sla = emit(
            "fn main() -> i32 { let s: String = String::from(\"hi\"); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("let s: Str = Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) };"),
            "{sla}"
        );
    }

    #[test]
    fn rejects_range_as_value() {
        let f =
            parse_source("fn main() -> i32 { let r = 0..3; println!(\"{}\", r); return 0; }")
                .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(
            e.to_string().contains("only lowers as a for-loop iterable"),
            "{e}"
        );
    }

    #[test]
    fn print_bang_lowers_to_str_print() {
        // Desugar batch (muse 35798): statement-level `print!`
        // lowers to str_print of a temp-bound format! result.
        let f = parse_source("fn main() { print!(\"ab\"); println!(\"c\"); }").unwrap();
        let sla = emit_sla(&f).unwrap();
        assert!(sla.contains("str_print("), "{sla}");
        assert!(sla.contains("format(\"ab\")"), "{sla}");
    }

    #[test]
    fn rejects_eprintln_bang() {
        let f = parse_source("fn main() { eprintln!(\"x\"); }").unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("`eprintln!`"), "{e}");
    }

    #[test]
    fn rejects_external_crate_use() {
        let f = parse_source("use std::collections::HashMap; fn main() {}").unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("only 'rsa_std'"), "{e}");
    }

    #[test]
    fn rejects_unresolved_name() {
        let f = parse_source("fn main() -> i32 { let y = nosuch; return 0; }").unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("unresolved name 'nosuch'"), "{e}");
    }

    // --- M2 second step: `?` ---

    #[test]
    fn emits_try_operator() {
        let sla = emit(
            "fn halve(x: i32) -> Result<i32, i32> { if x == 0 { return Err(1); } else { return Ok(x / 2); } }\nfn use_it(x: i32) -> Result<i32, i32> { let y = halve(x)?; return Ok(y + 1); }\nfn main() -> i32 { return 0; }",
        );
        assert!(sla.contains("match halve(x) {"), "{sla}");
        assert!(sla.contains("Ok(v) => { v },"), "{sla}");
        assert!(sla.contains("Err(e) => { return Err(e); },"), "{sla}");
        assert!(sla.contains("let y = match halve(x)"), "{sla}");
    }

    #[test]
    fn rejects_try_in_non_result_fn() {
        let f = parse_source(
            "fn halve(x: i32) -> Result<i32, i32> { return Ok(x); }\nfn use_it(x: i32) -> i32 { let y = halve(x)?; return y; }\nfn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("`?` requires the enclosing function to return Result"), "{e}");
    }

    #[test]
    fn rejects_try_cross_error_type() {
        let f = parse_source(
            "fn a(x: i32) -> Result<i32, i32> { return Ok(x); }\nfn b(x: i32) -> Result<i32, bool> { let y = a(x)?; return Ok(y); }\nfn main() -> i32 { return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("cross-error-type `?`"), "{e}");
    }

    #[test]
    fn rejects_try_in_main() {
        let f = parse_source(
            "fn halve(x: i32) -> Result<i32, i32> { return Ok(x); }\nfn main() -> i32 { let y = halve(4)?; return 0; }",
        )
        .unwrap();
        let e = emit_sla(&f).unwrap_err();
        assert!(e.to_string().contains("`?` in main"), "{e}");
    }

    // --- M2 second step: modules ---

    #[test]
    fn emits_cross_module_call_mangled() {
        let sla = emit_krate(&[
            (
                &[],
                "mod helper;\nfn main() -> i32 { let y = helper::double(21); println!(\"y={}\", y); return 0; }",
            ),
            (&["helper"], "pub fn double(n: i32) -> i32 { return n * 2; }"),
        ]);
        assert!(sla.contains("fn helper__double(n: i32) -> i32"), "{sla}");
        assert!(sla.contains("let y = helper__double(21);"), "{sla}");
    }

    #[test]
    fn emits_use_alias_and_crate_path() {
        let sla = emit_krate(&[
            (
                &[],
                "mod helper;\nuse helper::double as dbl;\nuse crate::helper::triple;\nfn main() -> i32 { let a = dbl(2); let b = triple(3); return a + b; }",
            ),
            (
                &["helper"],
                "pub fn double(n: i32) -> i32 { return n * 2; }\npub fn triple(n: i32) -> i32 { return n * 3; }",
            ),
        ]);
        assert!(sla.contains("let a = helper__double(2);"), "{sla}");
        assert!(sla.contains("let b = helper__triple(3);"), "{sla}");
    }

    #[test]
    fn emits_cross_module_struct_and_enum_match() {
        let sla = emit_krate(&[
            (
                &[],
                "mod shapes;\nfn main() -> i32 { let p = shapes::Point { x: 3, y: 4 }; let s = shapes::Shape::Circle(5); let a = match s { shapes::Shape::Circle(r) => r, shapes::Shape::Dot => 0, }; println!(\"a={} x={}\", a, p.x); return 0; }",
            ),
            (
                &["shapes"],
                "pub struct Point { x: i32, y: i32 }\npub enum Shape { Circle(i32), Dot }",
            ),
        ]);
        assert!(sla.contains("struct shapes__Point {"), "{sla}");
        assert!(sla.contains("enum shapes__Shape {"), "{sla}");
        assert!(sla.contains("shapes__Point { x: 3, y: 4 }"), "{sla}");
        assert!(sla.contains("shapes__Shape::Circle(5)"), "{sla}");
        assert!(sla.contains("shapes__Shape::Circle(r) => { r },"), "{sla}");
        // Types must be emitted before the fns that use them: SLA
        // needs an enum declared before its variant constructors.
        assert!(
            sla.find("struct shapes__Point").unwrap() < sla.find("fn main").unwrap(),
            "{sla}"
        );
        assert!(
            sla.find("enum shapes__Shape").unwrap() < sla.find("fn main").unwrap(),
            "{sla}"
        );
    }

    #[test]
    fn rejects_private_cross_module_call() {
        let k = krate(&[
            (
                &[],
                "mod helper;\nfn main() -> i32 { return helper::secret(1); }",
            ),
            (&["helper"], "fn secret(n: i32) -> i32 { return n; }"),
        ]);
        let e = emit_sla_crate(&k).unwrap_err();
        assert!(e.to_string().contains("is private to module"), "{e}");
    }

    #[test]
    fn rejects_private_module_access() {
        // `inner` is a private module of the root; module `outer`
        // names it via `crate::inner::x` — the `mod` declaration is
        // private to the root, so the access is loud.
        let k = krate(&[
            (
                &[],
                "mod inner;\nmod outer;\nfn main() -> i32 { return outer::f(); }",
            ),
            (&["inner"], "pub fn x() -> i32 { return 1; }"),
            (
                &["outer"],
                "use crate::inner::x;\npub fn f() -> i32 { return x(); }",
            ),
        ]);
        let e = emit_sla_crate(&k).unwrap_err();
        assert!(e.to_string().contains("is private to the crate root"), "{e}");
    }

    #[test]
    fn rejects_main_outside_root() {
        let k = krate(&[
            (&[], "mod helper;\nfn main() -> i32 { return 0; }"),
            (&["helper"], "pub fn main() -> i32 { return 0; }"),
        ]);
        let e = emit_sla_crate(&k).unwrap_err();
        assert!(e.to_string().contains("must be in the crate root"), "{e}");
    }

    // --- M2 second step: package import root ---

    #[test]
    fn emits_package_import() {
        let mut k = krate(&[(
            &[],
            "use greet::hello::greet_answer;\nfn main() -> i32 { let a = greet_answer(); println!(\"a={}\", a); return 0; }",
        )]);
        k.packages.push(Package {
            name: "greet".to_string(),
            root: PathBuf::from("/nonexistent"),
        });
        k.pkg_symbols.insert(
            ("greet".to_string(), vec!["hello".to_string()]),
            vec![crate::driver::SlaFnSig {
                name: "greet_answer".to_string(),
                params: Some(vec![]),
            }],
        );
        let sla = emit_sla_crate(&k).unwrap();
        assert!(sla.contains("@import \"greet/hello.sla\""), "{sla}");
        assert!(sla.contains("let a = greet_answer();"), "{sla}");
    }

    #[test]
    fn rejects_unknown_package_item() {
        let mut k = krate(&[(
            &[],
            "use greet::hello::nope;\nfn main() -> i32 { return 0; }",
        )]);
        k.packages.push(Package {
            name: "greet".to_string(),
            root: PathBuf::from("/nonexistent"),
        });
        k.pkg_symbols.insert(
            ("greet".to_string(), vec!["hello".to_string()]),
            vec![crate::driver::SlaFnSig {
                name: "greet_answer".to_string(),
                params: Some(vec![]),
            }],
        );
        let e = emit_sla_crate(&k).unwrap_err();
        assert!(e.to_string().contains("has no item 'nope'"), "{e}");
    }

    // --- S07 fix: string == / != lowers to a content comparison ---

    fn emit_err(src: &str) -> String {
        emit_sla(&parse_source(src).unwrap()).unwrap_err().to_string()
    }

    #[test]
    fn str_eq_raw_raw() {
        let sla = emit(
            "fn main() -> i32 { let a = \"abc\"; let b = \"abc\"; if a == b { println!(\"eq\"); } else { println!(\"ne\"); } return 0; }",
        );
        assert!(sla.contains("str_eq(a, b)"), "{sla}");
        assert!(!sla.contains("(a == b)"), "{sla}");
        // No Str value anywhere, so no str.sla import.
        assert!(!sla.contains("@import \"sla_std/str.sla\""), "{sla}");
    }

    #[test]
    fn str_ne_raw_raw() {
        let sla = emit(
            "fn main() -> i32 { let a = \"abc\"; let b = \"abd\"; if a != b { println!(\"ne\"); } else { println!(\"eq\"); } return 0; }",
        );
        assert!(sla.contains("(!str_eq(a, b))"), "{sla}");
    }

    #[test]
    fn str_eq_literals() {
        let sla = emit(
            "fn main() -> i32 { if \"abc\" == \"abc\" { println!(\"eq\"); } return 0; }",
        );
        assert!(sla.contains("str_eq(\"abc\", \"abc\")"), "{sla}");
    }

    #[test]
    fn str_eq_format_result() {
        let sla = emit(
            "fn main() -> i32 { let m = format!(\"hi\"); if m == \"hi\" { println!(\"eq\"); } return 0; }",
        );
        assert!(sla.contains("str_eq(m, \"hi\")"), "{sla}");
    }

    #[test]
    fn str_eq_let_chain() {
        let sla = emit(
            "fn main() -> i32 { let a = \"abc\"; let b = a; if b == \"abc\" { println!(\"eq\"); } return 0; }",
        );
        assert!(sla.contains("str_eq(b, \"abc\")"), "{sla}");
    }

    #[test]
    fn str_equal_str_str() {
        let sla = emit(
            "fn eq2(s: String, t: String) -> i32 { if s == t { return 1; } return 0; }\nfn main() -> i32 { return 0; }",
        );
        assert!(sla.contains("str_equal(s, t)"), "{sla}");
        assert!(sla.contains("@import \"sla_std/str.sla\""), "{sla}");
        assert!(!sla.contains("str_eq("), "{sla}");
    }

    #[test]
    fn str_ne_str_str() {
        let sla = emit(
            "fn eq2(s: String, t: String) -> i32 { if s != t { return 1; } return 0; }\nfn main() -> i32 { return 0; }",
        );
        assert!(sla.contains("(!str_equal(s, t))"), "{sla}");
    }

    #[test]
    fn str_equal_fn_return() {
        let sla = emit(
            "fn g() -> String { return format!(\"x\"); }\nfn h() -> String { return format!(\"y\"); }\nfn main() -> i32 { if g() == h() { println!(\"eq\"); } return 0; }",
        );
        assert!(sla.contains("str_equal(g(), h())"), "{sla}");
    }

    #[test]
    fn str_eq_mixed_rejects() {
        let e = emit_err(
            "fn f(s: String) -> i32 { if s == \"abc\" { return 1; } return 0; }\nfn main() -> i32 { return 0; }",
        );
        assert!(e.contains("mixed String/Str operands"), "{e}");
    }

    #[test]
    fn str_eq_str_int_rejects() {
        let e = emit_err(
            "fn main() -> i32 { let a = \"abc\"; if a == 1 { println!(\"x\"); } return 0; }",
        );
        assert!(e.contains("mismatched types: expected `&str`, found `integer literal` (rustc E0308)"), "{e}");
    }

    #[test]
    fn str_eq_int_untouched() {
        let sla = emit(
            "fn main() -> i32 { let x = 0; if x == 0 { println!(\"z\"); } return 0; }",
        );
        assert!(sla.contains("if (x == 0) {"), "{sla}");
        assert!(!sla.contains("str_eq"), "{sla}");
        assert!(!sla.contains("str_equal"), "{sla}");
    }

    // --- S05 fix: call-site String->Str view coercion (muse 34483) ---

    #[test]
    fn str_view_fmt_bound_local() {
        // Cluster 3 (muse 43969): this program passes a String value
        // where `&str` is expected; rustc rejects it with E0308, so
        // rsa rejects it too. The S05 call-site view coercion was a
        // defect for invalid Rust (it still applies to `&String`
        // args and literals).
        let e = emit_err(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let m = format!(\"hi\"); let r = greet(m); println!(\"r={}\", r); return 0; }",
        );
        assert!(
            e.contains("mismatched types: expected `&str`, found `String` (rustc E0308)"),
            "{e}"
        );
    }

    #[test]
    fn str_view_fmt_direct_hoists_once() {
        // Cluster 3 (muse 43969): this program passes a String value
        // where `&str` is expected; rustc rejects it with E0308, so
        // rsa rejects it too. The S05 call-site view coercion was a
        // defect for invalid Rust (it still applies to `&String`
        // args and literals).
        let e = emit_err(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let r = greet(format!(\"hi\")); println!(\"r={}\", r); return 0; }",
        );
        assert!(
            e.contains("mismatched types: expected `&str`, found `String` (rustc E0308)"),
            "{e}"
        );
    }

    #[test]
    fn str_view_literal_direct() {
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let r = greet(\"hi\"); println!(\"r={}\", r); return 0; }",
        );
        assert!(
            sla.contains("greet(Str { ptr: STR_PTR(\"hi\") as u64, len: STR_LEN(\"hi\") })"),
            "{sla}"
        );
    }

    #[test]
    fn str_view_literal_bound() {
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let s = \"hi\"; let r = greet(s); println!(\"r={}\", r); return 0; }",
        );
        assert!(
            sla.contains("greet(Str { ptr: STR_PTR(s) as u64, len: STR_LEN(s) })"),
            "{sla}"
        );
    }

    #[test]
    fn str_view_annotated_let() {
        // Cluster 3 (muse 43969): this program passes a String value
        // where `&str` is expected; rustc rejects it with E0308, so
        // rsa rejects it too. The S05 call-site view coercion was a
        // defect for invalid Rust (it still applies to `&String`
        // args and literals).
        let e = emit_err(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let s: String = format!(\"hi\"); let r = greet(s); println!(\"r={}\", r); return 0; }",
        );
        assert!(
            e.contains("mismatched types: expected `&str`, found `String` (rustc E0308)"),
            "{e}"
        );
    }

    #[test]
    fn str_view_annotated_let_literal() {
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let s: &str = \"hi\"; let r = greet(s); println!(\"r={}\", r); return 0; }",
        );
        assert!(
            sla.contains("let s: Str = Str { ptr: STR_PTR(\"hi\") as u64, len: STR_LEN(\"hi\") };"),
            "{sla}"
        );
        assert!(sla.contains("greet(s)"), "{sla}");
    }

    #[test]
    fn str_view_return() {
        // Cluster 3 (muse 43969): this program passes a String value
        // where `&str` is expected; rustc rejects it with E0308, so
        // rsa rejects it too. The S05 call-site view coercion was a
        // defect for invalid Rust (it still applies to `&String`
        // args and literals).
        let e = emit_err(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn make() -> String { return format!(\"hi\"); }\nfn main() -> i32 { let r = greet(make()); println!(\"r={}\", r); return 0; }",
        );
        assert!(
            e.contains("mismatched types: expected `&str`, found `String` (rustc E0308)"),
            "{e}"
        );
    }

    #[test]
    fn str_view_return_param_copies() {
        // Returning a Str parameter also copies: the returned value
        // must own its bytes (a view of a caller buffer is not owned).
        let sla = emit(
            "fn id2(s: String) -> String { return s; }\nfn main() -> i32 { return 0; }",
        );
        assert!(sla.contains("return str_from_bytes(s.ptr, s.len);"), "{sla}");
    }

    #[test]
    fn str_view_return_call_hoists_once() {
        // A Str-returning call in return position is hoisted, then its
        // result is copied exactly once.
        let sla = emit(
            "fn get() -> String { return format!(\"x\"); }\nfn make() -> String { return get(); }\nfn main() -> i32 { return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = get();"), "{sla}");
        assert!(
            sla.contains("return str_from_bytes(__s05_view_0.ptr, __s05_view_0.len);"),
            "{sla}"
        );
        assert!(!sla.contains("str_from_bytes(get().ptr"), "{sla}");
    }

    #[test]
    fn str_view_no_coercion_for_int_param() {
        let sla = emit(
            "fn double(n: i32) -> i32 { return n * 2; }\nfn main() -> i32 { let m = format!(\"hi\"); println!(\"{}\", m); let r = double(21); println!(\"r={}\", r); return 0; }",
        );
        assert!(sla.contains("double(21)"), "{sla}");
        assert!(!sla.contains("STR_PTR"), "{sla}");
    }

    #[test]
    fn str_view_borrow_still_m4() {
        // M4: `&m` of a raw String is the Str view (s05f), not a
        // borrow -- it lowers to the view now that borrow lowering
        // has landed (the pre-M4 `lower_expr` rejected every `&`).
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let m = format!(\"hi\"); let r = greet(&m); println!(\"r={}\", r); return 0; }",
        );
        assert!(sla.contains("STR_PTR(STRING_BUF_AS_STR(m))"), "{sla}");
        // But borrowing a Str value itself (`&s` where `s` is
        // already a String / `&str`) still lands after M4.
        let e = emit_err(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let m = format!(\"hi\"); let s: &str = &m; let r = greet(&s); println!(\"r={}\", r); return 0; }",
        );
        assert!(e.contains("borrowing a Str value"), "{e}");
    }

    // --- D-IMPL-4-F1: views of an interpolated format! result take the
    // buffer form (muse 42898). A direct STR_LEN would read the buffer
    // capacity (52 for "{}{}" + 2 args), not the content length. ---

    #[test]
    fn f1_view_interpolated_format_uses_buf_form() {
        // The minim shape: an interpolated format! result bound to an
        // annotated String. The Str view must go through
        // STRING_BUF_AS_STR.
        let sla = emit(
            "fn main() -> i32 { let a = \"a\"; let s: String = format!(\"{}{}\", a, \"b\"); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"{}{}\", a, \"b\");"), "{sla}");
        assert!(
            sla.contains("let s: Str = Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) };"),
            "{sla}"
        );
        assert!(!sla.contains("STR_LEN(__s05_view_0)"), "{sla}");
    }

    #[test]
    fn f1_view_borrow_interpolated_format_uses_buf_form() {
        // The &str shape: borrowing an interpolated format! result.
        // L5 (muse 42972): the `&t` init is a needs_str_temp value, so
        // H2 binds the buf-form view to a temp first and v takes the
        // temp; the view itself still goes through STRING_BUF_AS_STR.
        let sla = emit(
            "fn main() -> i32 { let t = format!(\"{}{}\", \"a\", \"b\"); let v: &str = &t; println!(\"{}\", v); return 0; }",
        );
        assert!(
            sla.contains("let __s05_view_0 = Str { ptr: STR_PTR(STRING_BUF_AS_STR(t)) as u64, len: STR_LEN(STRING_BUF_AS_STR(t)) };"),
            "{sla}"
        );
        assert!(sla.contains("let v: Str = __s05_view_0;"), "{sla}");
        assert!(!sla.contains("STR_LEN(t)"), "{sla}");
    }

    #[test]
    fn f1_contains_interpolated_format_uses_buf_form() {
        // N03 same-mechanism probe: receiver and needle are both
        // interpolated format! results, so both (ptr, len) pairs must
        // take the buffer form.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"{}{}\", \"a\", \"b\"); let n = format!(\"{}\", \"b\"); if s.contains(&n) { println!(\"yes\"); } else { println!(\"no\"); } return 0; }",
        );
        assert!(
            sla.contains("sla_string_index_of(STR_PTR(STRING_BUF_AS_STR(s)), STR_LEN(STRING_BUF_AS_STR(s)), STR_PTR(STRING_BUF_AS_STR(n)), STR_LEN(STRING_BUF_AS_STR(n)), 0)"),
            "{sla}"
        );
    }

    #[test]
    fn f1_return_interpolated_format_copies_buf_form() {
        // Return-site copy of an interpolated format! result.
        let sla = emit(
            "fn make() -> String { return format!(\"{}{}\", \"a\", \"b\"); }\nfn main() -> i32 { let s = make(); println!(\"{}\", s); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"{}{}\", \"a\", \"b\");"), "{sla}");
        assert!(
            sla.contains("return str_from_bytes(STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, STR_LEN(STRING_BUF_AS_STR(__s05_view_0)));"),
            "{sla}"
        );
    }

    #[test]
    fn f1_chars_interpolated_format_uses_buf_form() {
        // `.chars()` on an interpolated format! result iterates the
        // view; the view must carry the true length.
        let sla = emit(
            "fn main() -> i32 { let s = format!(\"{}{}\", \"a\", \"b\"); for c in s.chars() { println!(\"{}\", c); } return 0; }",
        );
        assert!(sla.contains("STR_PTR(STRING_BUF_AS_STR(s))"), "{sla}");
        assert!(!sla.contains("STR_LEN(s)"), "{sla}");
    }

    #[test]
    fn q48_assign_with_borrow_in_value() {
        // Probe q48 (2026-12-05, sla 084709d) PASSED: a shared temp
        // borrow of the assign target, consumed computing the
        // assigned value, lowers (the borrow ends before the
        // assign). An `&mut` temp of the target stays rejected.
        let sla = emit(
            "fn f(a: &i32) -> i32 { return *a + 1; }\nfn main() -> i32 { let mut x = 41; x = f(&x); println!(\"{}\", x); return 0; }",
        );
        assert!(sla.contains("f(&x)"), "{sla}");
        let e = emit_err(
            "fn bump(a: &mut i32) -> i32 { *a = 42; return 0; }\nfn main() -> i32 { let mut x = 41; x = bump(&mut x); println!(\"{}\", x); return 0; }",
        );
        assert!(
            e.contains("cannot borrow `x` in the same statement that assigns to it"),
            "{e}"
        );
    }

    #[test]
    fn rebind_after_use_no_release() {
        // m4_borrow_rebind (v40b at the .sla layer): a rebind after
        // use lowers to a DIRECT rebind -- no `!r;` before it (the
        // release consumes the binding and the rebind becomes a
        // UseAfterMove), and no spurious release after it (the new
        // generation's last use is the final println).
        let sla = emit(
            "fn main() -> i32 { let x = 1; let y = 2; let mut r = &x; println!(\"a={}\", *r); r = &y; println!(\"b={}\", *r); return 0; }",
        );
        // The rebind is direct and nothing releases `r` between its
        // two uses: the region from the first println to the second
        // must be exactly the rebind (a trailing `!r;` after the
        // last use, before `return`, is fine).
        let a = sla.find("println(\"{}\", format(\"a={}\", *r));").expect("first print");
        let b = sla.find("println(\"{}\", format(\"b={}\", *r));").expect("second print");
        let between = &sla[a..b];
        assert!(between.contains("r = &y;"), "{sla}");
        assert!(!between.contains("!r;"), "{sla}");
    }

    #[test]
    fn str_view_while_cond_still_loud() {
        // A coercion needed inside a per-iteration `while` condition
        // cannot hoist (it would evaluate once instead of per
        // iteration), so lowering rejects loudly instead of guessing.
        let e = emit_err(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let n = 0; while greet(format!(\"hi\")) == 0 { return 0; } return 0; }",
        );
        assert!(e.contains("mismatched types: expected `&str`, found `String` (rustc E0308)"), "{e}");
    }

    // --- S06 fix: String->Str view/copy in struct fields, enum
    // variant payloads, external-fn params, Result/Option payloads
    // (muse 35183) ---

    #[test]
    fn str_slots_struct_field_view_fmt() {
        let sla = emit(
            "struct Msg { s: String, n: i32 }\nfn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let m = Msg { s: format!(\"hi\"), n: 3 }; let r = greet(&m.s); println!(\"r={}\", r); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("Msg { s: Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) }, n: 3 }"),
            "{sla}"
        );
        assert!(sla.contains("@import \"sa_std/string.sa\""), "{sla}");
    }

    #[test]
    fn str_slots_struct_field_view_lit() {
        let e = emit_err(
            "struct Msg { s: String, n: i32 }\nfn main() -> i32 { let m = Msg { s: \"hi\", n: 3 }; return 0; }",
        );
        assert!(e.contains("field `Msg.s`") &&
            e.contains("mismatched types: expected `String`, found `&str` (rustc E0308)"), "{e}");
    }

    #[test]
    fn legal_string_field_still_needs_borrow_for_str_parameter() {
        let e = emit_err(
            "struct Msg { s: String, n: i32 }\nfn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let m = Msg { s: String::from(\"hi\"), n: 3 }; return greet(m.s); }",
        );
        assert!(e.contains("mismatched types: expected `&str`, found `String` (rustc E0308)"), "{e}");
    }

    #[test]
    fn str_slots_struct_field_return_copies() {
        // A struct literal returned from the fn takes the owned copy
        // for its string fields: a view of the frame-local buffer
        // would dangle (S05 section 4.1, same rule as a direct
        // String return).
        let sla = emit(
            "struct Msg { s: String, n: i32 }\nfn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn make() -> Msg { return Msg { s: format!(\"hi\"), n: 1 }; }\nfn main() -> i32 { let m = make(); let r = greet(&m.s); println!(\"r={}\", r); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("return Msg { s: str_from_bytes(STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, STR_LEN(STRING_BUF_AS_STR(__s05_view_0))), n: 1 };"),
            "{sla}"
        );
    }

    #[test]
    fn str_slots_variant_payload_view_fmt() {
        let sla = emit(
            "enum E { S(String), N(i32) }\nfn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let e = E::S(format!(\"hi\")); let r = match e { E::S(s) => greet(&s), E::N(n) => n, }; println!(\"r={}\", r); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("E::S(Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) })"),
            "{sla}"
        );
    }

    #[test]
    fn str_slots_variant_payload_return_copies() {
        let sla = emit(
            "enum E { S(String), N(i32) }\nfn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn make() -> E { return E::S(format!(\"hi\")); }\nfn main() -> i32 { let e = make(); let r = match e { E::S(s) => greet(&s), E::N(n) => n, }; println!(\"r={}\", r); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("return E::S(str_from_bytes(STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, STR_LEN(STRING_BUF_AS_STR(__s05_view_0))));"),
            "{sla}"
        );
    }

    #[test]
    fn str_slots_ok_return_copies() {
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn make() -> Result<String, i32> { return Ok(format!(\"hi\")); }\nfn main() -> i32 { let r = match make() { Ok(s) => greet(&s), Err(e) => e, }; println!(\"r={}\", r); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("return Ok(str_from_bytes(STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, STR_LEN(STRING_BUF_AS_STR(__s05_view_0))));"),
            "{sla}"
        );
    }

    #[test]
    fn str_slots_ok_let_views() {
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let r: Result<String, i32> = Ok(format!(\"hi\")); let v = match r { Ok(s) => greet(&s), Err(e) => e, }; println!(\"v={}\", v); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("let r: Result<Str, i32> = Ok(Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) });"),
            "{sla}"
        );
    }

    #[test]
    fn str_slots_ok_arg_views() {
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn take(r: Result<String, i32>) -> i32 { return match r { Ok(s) => greet(&s), Err(e) => e, }; }\nfn main() -> i32 { let v = take(Ok(format!(\"hi\"))); println!(\"v={}\", v); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("take(Ok(Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) }))"),
            "{sla}"
        );
    }

    #[test]
    fn str_slots_some_let_views() {
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn main() -> i32 { let o: Option<String> = Some(format!(\"hi\")); let v = match o { Some(s) => greet(&s), None => 0 - 1, }; println!(\"v={}\", v); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("let o: Option<Str> = Some(Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) });"),
            "{sla}"
        );
    }

    #[test]
    fn str_slots_err_return_copies() {
        let sla = emit(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn make() -> Result<i32, String> { return Err(format!(\"hi\")); }\nfn main() -> i32 { let v = match make() { Ok(n) => n, Err(s) => greet(&s), }; println!(\"v={}\", v); return 0; }",
        );
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("return Err(str_from_bytes(STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, STR_LEN(STRING_BUF_AS_STR(__s05_view_0))));"),
            "{sla}"
        );
    }

    #[test]
    fn str_slots_external_fn_param() {
        // An imported fn's Str parameter coerces at the call site,
        // from the parameter types the driver scanned from its .sla.
        let mut pkg_symbols = HashMap::new();
        pkg_symbols.insert(
            ("s06pkg".to_string(), vec!["greeter".to_string()]),
            vec![crate::driver::SlaFnSig {
                name: "ext_greet".to_string(),
                params: Some(vec!["String".to_string()]),
            }],
        );
        let krate = Crate {
            modules: vec![LoadedModule {
                path: Vec::new(),
                items: parse_source(
                    "use s06pkg::greeter::ext_greet;\nfn main() -> i32 { let r = ext_greet(format!(\"hi\")); println!(\"r={}\", r); return 0; }",
                )
                .unwrap()
                .items,
                file_path: PathBuf::new(),
                dir: PathBuf::new(),
            }],
            packages: vec![Package {
                name: "s06pkg".to_string(),
                root: PathBuf::new(),
            }],
            pkg_symbols,
        };
        let sla = emit_sla_crate(&krate).unwrap();
        assert!(sla.contains("let __s05_view_0 = format(\"hi\");"), "{sla}");
        assert!(
            sla.contains("ext_greet(Str { ptr: STR_PTR(STRING_BUF_AS_STR(__s05_view_0)) as u64, len: STR_LEN(STRING_BUF_AS_STR(__s05_view_0)) })"),
            "{sla}"
        );
        assert!(sla.contains("@import \"s06pkg/greeter.sla\""), "{sla}");
    }

    #[test]
    fn str_slots_ok_in_while_cond_still_loud() {
        // A coercion needed inside a per-iteration `while` condition
        // cannot hoist, so lowering rejects loudly instead of guessing
        // (same rule as S05's while-cond case).
        let e = emit_err(
            "fn greet(s: &str) -> i32 { println!(\"{}\", s); return 0; }\nfn take(r: Result<String, i32>) -> i32 { return match r { Ok(s) => greet(s), Err(e) => e, }; }\nfn main() -> i32 { let n = 0; while take(Ok(format!(\"hi\"))) == 0 { return 0; } return 0; }",
        );
        assert!(e.contains("mismatched types: expected `&str`, found `String` (rustc E0308)"), "{e}");
    }
}
