//! Annotation (attribute) classification and erasure (muse 35453, ruling A
//! from 34651): bookkeeping-class annotations are erased. Load-bearing
//! ones need an explicit frontend representation; otherwise reject.
//!
//! Two layers, mirroring M4's P07/P08 frontend checks:
//!   1. The parser collects attributes into the AST (items only).
//!      `parse_source` runs `erase_annotations` before returning, so a
//!      parse only succeeds once every attribute is classified:
//!      bookkeeping is dropped, supported semantics are retained, and
//!      unsupported forms name the attribute and its position.
//!   2. The lowering entry (`lower::emit_sla_crate`) runs
//!      `assert_no_attrs_items` over every loaded module: the backstop.
//!      It must never fire for parser-produced files (they are already
//!      erased); it exists so a future code path that builds a `File`
//!      without erasing cannot silently lower attribute residue.
//!
//! Scope/visibility backstop: no attribute in the erasable whitelist can
//! change scope or visibility (lint levels, docs, `must_use`,
//! `deprecated`, `rustfmt::skip`). `derive` is NOT erasable: it
//! generates code (trait impls). A single builtin `Default` on a
//! supported named struct becomes semantic metadata for the frontend;
//! all other derives are rejected. Visibility comes
//! only from `pub` tokens (`parse_vis`); the erase pass never touches
//! `vis`, and the unit tests assert a `pub` item keeps its visibility
//! after erasure. Everything scope-affecting (`cfg`, `cfg_attr`,
//! `macro_use`, `path`, `no_implicit_prelude`, ...) is rejected.
//!
//! General classification is by attribute class. Only the item walk
//! may record the narrow `Default` struct form. Attributes on struct
//! fields, enum variants, fn parameters and statements are classified
//! at the parse site (same `classify` function) instead
//! of riding in the AST. Position checking is a known simplification,
//! recorded in the segment REPORT.md.

use crate::ast::{Expr, File, Item};
use crate::error::{RsaError, RsaResult};
use crate::lexer::Tok;

/// One `#[...]` (outer) or `#![...]` (inner) attribute, as parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attr {
    /// Dotted path, e.g. `allow`, `derive`, `rustfmt::skip`, `doc`.
    pub path: String,
    /// Raw inner text of `(...)` or the literal after `=`, if any.
    pub args: Option<String>,
    /// True when the attribute used the `= literal` form.
    pub args_eq: bool,
    pub line: usize,
    pub col: usize,
    /// True for `#![...]` (inner attribute).
    pub inner: bool,
}

impl Attr {
    /// Render back to source form for error messages.
    pub fn render(&self) -> String {
        let bang = if self.inner { "!" } else { "" };
        match &self.args {
            None => format!("#{}[{}]", bang, self.path),
            Some(a) if self.args_eq => format!("#{}[{} = {}]", bang, self.path, a),
            Some(a) => format!("#{}[{}({})]", bang, self.path, a),
        }
    }
}

/// Render one token back to source text (for attribute argument capture).
pub fn render_token(tok: &Tok) -> String {
    match tok {
        Tok::Ident(s) | Tok::IntLit(s) | Tok::FloatLit(s) => s.clone(),
        Tok::StrLit(s) => format!("\"{s}\""),
        Tok::CharLit(s) => format!("'{s}'"),
        Tok::Lifetime(s) => s.clone(),
        Tok::Punct(s) => s.clone(),
        Tok::Eof => String::new(),
    }
}

fn reject(attr: &Attr, why: &str) -> RsaError {
    RsaError::new(
        attr.line,
        attr.col,
        format!(
            "attribute '{}' is rejected in rust2asm v1: {}",
            attr.render(),
            why
        ),
    )
}

/// Classify one attribute: Ok(()) means bookkeeping, erase it; Err is a
/// loud rejection naming the attribute and why it is load-bearing.
pub fn classify(attr: &Attr) -> RsaResult<()> {
    match attr.path.as_str() {
        // Lint levels: diagnostics only, no codegen effect.
        "allow" | "warn" | "deny" | "forbid" => Ok(()),
        // Documentation: `#[doc]`, `#[doc = "..."]`, `#[doc(hidden)]`.
        "doc" => Ok(()),
        // Unused-result warning only.
        "must_use" => Ok(()),
        // Deprecation warning only.
        "deprecated" => Ok(()),
        // Formatting hint only.
        "rustfmt::skip" => Ok(()),
        "derive" => classify_derive(attr),
        // Conditional inclusion: erasing would silently include cfg-gated
        // code (dual cfg-gated definitions would collide). rust2asm has
        // no cfg evaluator; needs a muse ruling before any erasure.
        "cfg" | "cfg_attr" => Err(reject(
            attr,
            "conditional inclusion needs a cfg evaluator; erasing it would silently include cfg-gated code",
        )),
        "repr" => Err(reject(attr, "'repr' changes memory layout; layout is load-bearing")),
        "no_mangle" | "export_name" | "link_name" | "link_section" | "link_ordinal" | "link"
        | "used" | "no_link" => Err(reject(attr, "linkage/ABI attribute; load-bearing")),
        // Codegen hints only (muse 35611 re-rule of annotation-erase
        // REPORT.md section 9.2): `#[inline]` / `#[cold]` (incl.
        // `#[inline(...)]`) change no program behaviour, only codegen
        // hints; erased as bookkeeping. Previously load-bearing per the
        // annotation-erase task's example list.
        "inline" | "cold" => Ok(()),
        "test" | "bench" | "ignore" | "should_panic" => Err(reject(
            attr,
            "test-harness role; rust2asm has no test harness",
        )),
        "path" => Err(reject(attr, "'path' changes which file a module loads from")),
        "macro_use" | "macro_export" => {
            Err(reject(attr, "macro system; rust2asm supports no macros"))
        }
        "no_implicit_prelude" => {
            Err(reject(attr, "changes name-resolution scope"))
        }
        "global_allocator" | "panic_handler" | "alloc_error_handler" | "lang" => {
            Err(reject(attr, "runtime hook; load-bearing"))
        }
        "no_std" | "no_core" | "no_main" | "crate_type" => {
            Err(reject(attr, "crate-model attribute; load-bearing"))
        }
        "target_feature" | "naked" | "track_caller" => Err(reject(
            attr,
            "codegen/calling-convention attribute; load-bearing",
        )),
        "non_exhaustive" => Err(reject(
            attr,
            "changes exhaustiveness checking across crates; load-bearing",
        )),
        "feature" => Err(reject(attr, "nightly feature gate; rust2asm is stable-only")),
        "coverage" | "may_dangle" | "allocator" | "no_builtins" | "unwind" | "fundamental"
        | "on_unimplemented" => Err(reject(
            attr,
            "compiler-internal or nightly-only attribute; load-bearing",
        )),
        _ if attr.path.starts_with("rustc_") => Err(reject(
            attr,
            "rustc-internal attribute; load-bearing",
        )),
        _ => Err(reject(
            attr,
            "unknown attribute (not in the erasable whitelist; when in doubt, reject -- report to muse for a ruling)",
        )),
    }
}

fn classify_derive(attr: &Attr) -> RsaResult<()> {
    // Outside the supported struct case, do not erase a derive:
    // silently dropping its generated trait implementation is wrong.
    Err(reject(
        attr,
        "derive generates code (trait impls) that rust2asm v1 does not emit; erasing it would silently drop semantics",
    ))
}

fn is_default_derive(attr: &Attr) -> bool {
    attr.path == "derive"
        && !attr.inner
        && !attr.args_eq
        && attr.args.as_deref().is_some_and(|args| {
            let args = args.trim();
            args.strip_suffix(',').unwrap_or(args).trim() == "Default"
        })
}

/// Defaults for the directly spelled scalar field types of this slice.
/// The namespace check in lowering must still prove these are primitives.
pub(crate) fn scalar_default_expr(ty: &str) -> Option<Expr> {
    match ty {
        "bool" => Some(Expr::Bool(false)),
        "i32" | "i64" | "u32" => Some(Expr::Int("0".into())),
        _ => None,
    }
}

/// Erase pass (layer 1): walk every item (recursing into inline mods),
/// classify each attribute as bookkeeping, supported semantics, or an
/// error. `vis` is never touched: this cannot change scope or visibility.
pub fn erase_annotations(file: &mut File) -> RsaResult<()> {
    erase_items(&mut file.items)
}

fn erase_items(items: &mut [Item]) -> RsaResult<()> {
    for item in items.iter_mut() {
        if let Item::Struct {
            fields, tuple, derive_default, attrs, ..
        } = item
        {
            for attr in attrs.iter() {
                if !is_default_derive(attr) {
                    classify(attr)?;
                    continue;
                }
                if *derive_default {
                    return Err(reject(attr, "conflicting `Default` derives (rustc E0119)"));
                }
                if *tuple || fields.is_empty() {
                    return Err(reject(attr, "`Default` needs a nonempty named struct in this subset"));
                }
                if let Some((field, ty)) = fields.iter().find(|(_, ty)| scalar_default_expr(ty).is_none()) {
                    return Err(reject(attr, &format!(
                        "`Default` field '{field}' has type '{ty}'; this subset needs directly spelled `bool`, `i32`, `i64`, or `u32`"
                    )));
                }
                *derive_default = true;
            }
            attrs.clear();
        } else {
            let attrs = item_attrs_mut(item);
            for a in attrs.iter() {
                classify(a)?;
            }
            attrs.clear();
        }
        if let Item::Mod {
            inline: Some(inner),
            ..
        } = item
        {
            erase_items(inner)?;
        }
    }
    Ok(())
}

/// Backstop (layer 2): refuse to lower if any attribute residue survived
/// into the AST. Parser-produced files are already erased, so this must
/// never fire for them; it guards future code paths that build a `File`
/// without erasing.
pub fn assert_no_attrs_file(file: &File) -> RsaResult<()> {
    assert_no_attrs_items(&file.items)
}

pub fn assert_no_attrs_items(items: &[Item]) -> RsaResult<()> {
    for item in items {
        if let Some(a) = item_attrs(item).first() {
            return Err(RsaError::lower(format!(
                "internal error: attribute residue {} reached lowering (erase pass missed it); refusing to lower",
                a.render()
            )));
        }
        if let Item::Mod {
            inline: Some(inner),
            ..
        } = item
        {
            assert_no_attrs_items(inner)?;
        }
    }
    Ok(())
}

fn item_attrs(item: &Item) -> &Vec<Attr> {
    match item {
        Item::Fn(f) => &f.attrs,
        Item::Use { attrs, .. } => attrs,
        Item::Mod { attrs, .. } => attrs,
        Item::Struct { attrs, .. } => attrs,
        Item::Enum { attrs, .. } => attrs,
        Item::TypeAlias { attrs, .. } => attrs,
        Item::Static { attrs, .. } => attrs,
        Item::Const { attrs, .. } => attrs,
        Item::Impl { attrs, .. } => attrs,
    }
}

fn item_attrs_mut(item: &mut Item) -> &mut Vec<Attr> {
    match item {
        Item::Fn(f) => &mut f.attrs,
        Item::Use { attrs, .. } => attrs,
        Item::Mod { attrs, .. } => attrs,
        Item::Struct { attrs, .. } => attrs,
        Item::Enum { attrs, .. } => attrs,
        Item::TypeAlias { attrs, .. } => attrs,
        Item::Static { attrs, .. } => attrs,
        Item::Const { attrs, .. } => attrs,
        Item::Impl { attrs, .. } => attrs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::{FnItem, Vis};
    use crate::parser::parse_source;

    fn raw_attr(path: &str) -> Attr {
        Attr {
            path: path.to_string(),
            args: None,
            args_eq: false,
            line: 1,
            col: 1,
            inner: false,
        }
    }

    #[test]
    fn erasure_leaves_no_trace_in_ast() {
        let with = parse_source(
            "#[allow(dead_code)] pub struct S { a: i32 } \
             #[allow(dead_code)] fn helper() -> i32 { return 1; } \
             fn main() { return; }",
        )
        .unwrap();
        let without = parse_source(
            "pub struct S { a: i32 } fn helper() -> i32 { return 1; } fn main() { return; }",
        )
        .unwrap();
        assert_eq!(with, without);
    }

    #[test]
    fn vis_survives_erasure() {
        let f = parse_source(
            "#[allow(dead_code)] pub fn helper() -> i32 { return 1; } fn main() { return; }",
        )
        .unwrap();
        match &f.items[0] {
            Item::Fn(fun) => assert_eq!(fun.vis, Vis::Pub),
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn rejects_load_bearing() {
        for src in [
            "#[repr(C)] struct S { a: i32 } fn main() { return; }",
            "#[cfg(test)] fn f() {} fn main() { return; }",
            "#[cfg_attr(test, allow(dead_code))] fn f() {} fn main() { return; }",
            "#[no_mangle] fn f() {} fn main() { return; }",
            "#[link(name = \"m\")] fn f() {} fn main() { return; }",
            "#[test] fn f() {} fn main() { return; }",
            "#[frobnicate] fn f() {} fn main() { return; }",
            "#[derive(Serialize)] struct S { a: i32 } fn main() { return; }",
            "#[derive(Debug)] struct S { a: i32 } fn main() { return; }",
            "#[derive(Debug, Clone)] struct S { a: i32 } fn main() { return; }",
            "#[derive()] struct S { a: i32 } fn main() { return; }",
            "#[non_exhaustive] struct S { a: i32 } fn main() { return; }",
            "#[track_caller] fn f() {} fn main() { return; }",
            "#[macro_use] mod inner { pub fn x() -> i32 { return 1; } } fn main() { return; }",
            "#[path = \"other.rsa\"] mod foo; fn main() { return; }",
            "#![feature(x)] fn main() { return; }",
            "#![no_implicit_prelude] fn main() { return; }",
        ] {
            let e = parse_source(src).unwrap_err();
            assert!(e.to_string().contains("attribute"), "{src}: {e}");
        }
    }

    #[test]
    fn inline_and_cold_erased() {
        // muse 35611 re-rule: codegen hints are bookkeeping, erased.
        for src in [
            "#[inline] fn f() {} fn main() { return; }",
            "#[cold] fn f() {} fn main() { return; }",
            "#[inline(always)] fn f() {} fn main() { return; }",
        ] {
            parse_source(src).unwrap();
        }
        let with = parse_source(
            "#[inline] fn helper() -> i32 { return 1; } #[cold] fn slow() -> i32 { return 2; } fn main() { return; }",
        )
        .unwrap();
        let without = parse_source(
            "fn helper() -> i32 { return 1; } fn slow() -> i32 { return 2; } fn main() { return; }",
        )
        .unwrap();
        assert_eq!(with, without);
    }

    #[test]
    fn backstop_assert_fires_on_residue() {
        let f = File {
            items: vec![Item::Fn(FnItem {
                name: "main".to_string(),
                vis: Vis::Private,
                attrs: vec![raw_attr("repr")],
                generics: vec![],
                params: vec![],
                ret: None,
                body: vec![],
                has_implicit_tail: false,
                has_unit_call_tail: false,
                closed_dead_tail: false,
                has_qualified_println: false,
                has_qualified_format: false,
                has_tuple_projection_lookalike: false,
            })],
        };
        let e = assert_no_attrs_file(&f).unwrap_err();
        assert!(e.to_string().contains("attribute residue"), "{e}");
    }

    #[test]
    fn inner_allow_erased_and_doc_comments_parse() {
        parse_source("#![allow(dead_code)] fn main() { return; }").unwrap();
        parse_source("//! file docs\n/// doc on main\nfn main() { return; }").unwrap();
    }
}
