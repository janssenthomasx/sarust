//! Cluster-3 type check (muse 43869, clxvii).
//!
//! Rejects what rustc rejects and rust2asm used to silently accept
//! (Hark retest A5 x7 + A7 x2, 9 probes):
//! * E0308 mismatched types — binary operands of different integer
//!   types, a call argument / `let` initializer / `return` value /
//!   assignment or struct field whose type differs from the declared one, `String`
//!   passed where `&str` is expected (no auto-borrow of an owned
//!   value; `&String` coerces to `&str`, and `&mut T` coerces to
//!   `&T`);
//! * E0277 — indexing a `Vec<T>` / array with a non-`usize` index
//!   (integer literals adapt; a `usize`-typed index is rejected
//!   downstream by lowering, which has no SLA mapping for `usize`);
//! * E0600 — unary `-` on an unsigned integer (including a negated
//!   literal against an unsigned expected type);
//! * literal out of range — an integer literal (plain, negated, or
//!   constant-folded from two literals) that does not fit its
//!   expected integer type;
//! * E0616 — a struct field read from outside the struct's defining
//!   module (all fields are private in the subset: the parser has no
//!   `pub` field syntax);
//! * E0106 — a fn returning `&T` whose signature does not pin the
//!   lifetime: zero or two-or-more `&` parameters.
//!
//! How it works: a scoped lexical walk over the hoisted body (same
//! shape as `check_mutability`), with a small local type inference:
//! annotations win, then initializers; integer literals are
//! polymorphic (they adapt to any integer type and are range-checked
//! against the type they unify with); anything unresolvable is
//! `Unknown` and never errors — a missed rejection is the
//! pre-existing behaviour, a false rejection would break valid code.
//!
//! Registered v1 gaps (documented, not silent accepts of the 9):
//! * `String + String` is allowed: the S03 positive lowers it
//!   verbatim as an SLA-side extension, so `+` with a `String`
//!   operand is not checked; `&str + &str` is likewise not checked;
//! * indexing a `String` is not checked (the N01 negative lowers it
//!   verbatim to measure the SLA side);
//! * `if` / `match` / block values whose arms disagree are Unknown,
//!   so a mismatch through them is missed; a literal inside a
//!   compound expression is only range-checked when it unifies with
//!   a concrete integer type (e.g. the other binary operand);
//! * `format!` / `println!` value arguments have no expected type,
//!   so a bare out-of-range literal there is not flagged;
//! * method-argument types are only checked for `push` (element),
//!   `push_str` (`&str`), `remove` / `get` (`usize`),
//!   `unwrap_or` (payload), `String::from` (`&str`); `split` /
//!   `contains` / `starts_with` / `ends_with` take `Pattern` and are
//!   not checked;
//! * `as` casts are not checked (numeric casts are always allowed
//!   in rustc; `String as i32`-style errors are E0606, out of scope);
//! * the E0106 check only looks at a top-level `&` / `&mut` return
//!   type (`Option<&T>` returns are not checked);
//! * a `Range` value never unifies against an annotation (it is
//!   opaque here); a range whose bounds are both literals is
//!   range-checked against the default `i32`.
//!
//! Cluster 4 (muse 44191, clxvii): exhaustiveness / return paths /
//! const-eval (Hark retest A6 x3, 3 probes):
//! * E0004 — a `match` on a known enum (`Option` / `Result` / a user
//!   enum) that leaves a variant uncovered and has no `_` arm;
//! * E0317 — a fn whose body ends in an `if` without `else` while its
//!   return type is not `()`; any other fall off the end is E0308.
//!   Supported scalar tails normalize to checked `return`; diverging
//!   tails such as `loop {}` or all-returning if/match also cover the end;
//! * unconditional-panic — `/` / `%` whose divisor is a constant
//!   zero: a literal `0`, a folded literal (`1 - 1`), or a local
//!   `let`-bound to a constant zero (including through a copy
//!   `let e = d` or an annotated `let d: i32 = 0`). Zero knowledge is
//!   flow-joined at branches (AND-join: a local is known-zero after
//!   a conditional only if it is zero on every path through it);
//!   an assignment or a `&mut` borrow clears it. A right operand
//!   skipped by a literal `false &&` or `true ||` is still type-checked,
//!   but cannot trigger the runtime panic lint.
//!
//! Registered v1 gaps (cluster 4, documented, not silent accepts of
//! the 3): zero is not tracked through a `Deref` assignment
//! (`*r = 0`), through a call return, or through a `const` item
//! (the AST carries no const value). Exhaustiveness covers `Option`,
//! `Result` and user enums, plus the bounded i32 match that requires a
//! final wildcard. Other literal/Boolean coverage is not inferred.

pub(crate) mod arithmetic;

use crate::ast::{
    has_i32_match_patterns, scalar_block_binding_source, scalar_block_parts, scalar_if_init_parts, scalar_match_init_parts,
    scalar_pair_read, scalar_statement_scope_stmts,
    stmt_list_exits_fn,
    tail_bare_if, tuple_field_name,
    AssignTarget, Expr, FnItem, IfLetKind, MatchArm, Pattern, ScalarIfInit, Stmt, SCALAR_LITERAL_ARRAY_READ,
};
use crate::error::{RsaError, RsaResult};
use crate::lower::{expand_alias_ty, norm_ty, ordinary_unit_tail_call_path, split_generic, Cx, FixedScalarLocal, LocalItemCall};
use std::collections::{HashMap, HashSet};

/// Types the checker distinguishes. `Unknown` = unresolvable: never
/// an error (see the module docs).
#[derive(Debug, Clone, PartialEq, Eq)]
enum Ty {
    Unknown,
    /// Unsuffixed integer literal (possibly negated or folded from
    /// two literals): adapts to any integer type; range-checked
    /// against the type it unifies with. `value` is None when the
    /// magnitude does not fit in an `i128` (then no range claim).
    IntLit { value: Option<i128> },
    Int(&'static str),
    F64,
    Bool,
    Char,
    /// Bare `str` (only ever inside `&str`).
    Str,
    String,
    Unit,
    Ref { mutable: bool, inner: Box<Ty> },
    Vec(Box<Ty>),
    Option(Box<Ty>),
    Result(Box<Ty>, Box<Ty>),
    Tuple(Vec<Ty>),
    /// `[T; N]` or `[T]`.
    Array(Box<Ty>),
    /// A `split()` iterator (opaque: only `next` / `collect` are
    /// typed through it).
    Iter,
    /// An `a..b` range (opaque).
    Range,
    /// A named struct / enum / type parameter. `def_mod` is the
    /// defining module when the name resolves to a struct (for the
    /// E0616 check); None otherwise.
    Named { name: String, def_mod: Option<Vec<String>> },
}

fn ty_display(t: &Ty) -> String {
    match t {
        Ty::Unknown => "_".to_string(),
        Ty::IntLit { .. } => "integer literal".to_string(),
        Ty::Int(n) => n.to_string(),
        Ty::F64 => "f64".to_string(),
        Ty::Bool => "bool".to_string(),
        Ty::Char => "char".to_string(),
        Ty::Str => "str".to_string(),
        Ty::String => "String".to_string(),
        Ty::Unit => "()".to_string(),
        Ty::Ref { mutable, inner } => {
            if *mutable {
                format!("&mut {}", ty_display(inner))
            } else {
                format!("&{}", ty_display(inner))
            }
        }
        Ty::Vec(e) => format!("Vec<{}>", ty_display(e)),
        Ty::Option(e) => format!("Option<{}>", ty_display(e)),
        Ty::Result(a, b) => format!("Result<{}, {}>", ty_display(a), ty_display(b)),
        Ty::Tuple(es) => {
            let parts: Vec<String> = es.iter().map(ty_display).collect();
            format!("({})", parts.join(", "))
        }
        Ty::Array(e) => format!("[{}]", ty_display(e)),
        Ty::Iter => "<split iterator>".to_string(),
        Ty::Range => "<range>".to_string(),
        Ty::Named { name, .. } => name.clone(),
    }
}

/// (min, max) of an integer type, assuming 64-bit `isize` / `usize`.
fn int_range(t: &str) -> Option<(i128, i128)> {
    match t {
        "i8" => Some((-128, 127)),
        "i16" => Some((-32_768, 32_767)),
        "i32" => Some((i32::MIN as i128, i32::MAX as i128)),
        "i64" | "isize" => Some((i64::MIN as i128, i64::MAX as i128)),
        "u8" => Some((0, 255)),
        "u16" => Some((0, 65_535)),
        "u32" => Some((0, u32::MAX as i128)),
        "u64" | "usize" => Some((0, u64::MAX as i128)),
        _ => None,
    }
}

fn is_unsigned_name(t: &str) -> bool {
    matches!(t, "u8" | "u16" | "u32" | "u64" | "usize")
}

/// Parse an integer-literal spelling (underscores, `0x` / `0o` /
/// `0b` radix, `i32` / `u64` / ... suffix) into (suffix, value).
/// `value` is None when the magnitude does not fit in an `i128`.
fn parse_int_lit(s: &str) -> (Option<&'static str>, Option<i128>) {
    let t = s.replace('_', "");
    let mut rest = t.as_str();
    let mut suffix = None;
    for suf in [
        "isize", "usize", "i32", "i64", "i16", "i8", "u32", "u64", "u16", "u8",
    ] {
        if let Some(r) = rest.strip_suffix(suf) {
            // A suffix only counts when something numeric remains
            // (`1u32` yes; a bare `u32` identifier never reaches here
            // as an `Expr::Int`, but stay careful anyway).
            if !r.is_empty() && r.chars().next().map(|c| c.is_ascii_digit()).unwrap_or(false) {
                suffix = Some(suf);
                rest = r;
                break;
            }
        }
    }
    let (radix, digits) = if let Some(d) = rest.strip_prefix("0x") {
        (16, d)
    } else if let Some(d) = rest.strip_prefix("0o") {
        (8, d)
    } else if let Some(d) = rest.strip_prefix("0b") {
        (2, d)
    } else {
        (10, rest)
    };
    if digits.is_empty() || !digits.chars().all(|c| c.is_digit(radix)) {
        return (suffix, None);
    }
    let mag = u128::from_str_radix(digits, radix).ok();
    (suffix, mag.and_then(|m| i128::try_from(m).ok()))
}

fn scalar_int_literal(expr: &Expr) -> Option<(&str, bool)> {
    match expr {
        Expr::Int(s) => Some((s, false)),
        Expr::Unary(op, inner) if op == "-" => match inner.as_ref() {
            Expr::Int(s) => Some((s, true)),
            _ => None,
        },
        _ => None,
    }
}

/// Preserve Rust spelling rules when the comparison or arm emits a
/// canonical target integer. In particular, separators in the digits
/// must not turn an invalid source suffix into a valid one.
pub(crate) fn scalar_int_literal_value(expr: &Expr) -> Option<i128> {
    let (text, negative) = scalar_int_literal(expr)?;
    let (radix, digits) = if let Some(rest) = text.strip_prefix("0x") {
        (16, rest)
    } else if let Some(rest) = text.strip_prefix("0o") {
        (8, rest)
    } else if let Some(rest) = text.strip_prefix("0b") {
        (2, rest)
    } else {
        (10, text)
    };
    let end = digits.find(|c: char| c != '_' && !c.is_digit(radix)).unwrap_or(digits.len());
    let (digits, suffix) = digits.split_at(end);
    if !matches!(suffix, "" | "i32" | "i64" | "u32") {
        return None;
    }
    let magnitude = i128::from_str_radix(&digits.replace('_', ""), radix).ok()?;
    Some(if negative { -magnitude } else { magnitude })
}

/// Split a `(A, B, ...)` tuple type into its elements (same shape as
/// the helper in moveck.rs, which is module-private).
fn split_tuple_ty(norm: &str) -> Option<Vec<String>> {
    if !norm.starts_with('(') || !norm.ends_with(')') {
        return None;
    }
    let inner = &norm[1..norm.len() - 1];
    if inner.is_empty() {
        return Some(Vec::new());
    }
    let mut out = Vec::new();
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
            ',' if depth == 0 => out.push(std::mem::take(&mut cur)),
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() || out.is_empty() {
        out.push(cur);
    }
    Some(out)
}

/// Parse a type string (alias-expanded, in `ctx_mod`) into a `Ty`.
/// Strip a leading bare `mut` binding modifier from a type string
/// (`mut i32` -> `i32`). `&mut T` is unaffected (it does not start
/// with `mut`), and a type name merely starting with `mut` is left
/// alone (no whitespace follows it).
fn strip_bare_mut(ty: &str) -> &str {
    let t = ty.trim_start();
    match t.strip_prefix("mut") {
        Some(rest) if rest.starts_with(char::is_whitespace) => rest.trim_start(),
        _ => ty,
    }
}

fn parse_ty_str(ty: &str, ctx_mod: &[String], cx: &Cx) -> Ty {
    // A bare `mut` binding modifier (`mut x: i32` in a signature
    // string) is not part of the type: strip it before alias
    // expansion, which normalizes whitespace away (`mut i32` would
    // otherwise become the phantom named type `muti32`, and `&mut T`
    // would lose its `&` to the fallthrough below).
    let ty = strip_bare_mut(ty);
    let t = expand_alias_ty(ty, ctx_mod, cx);
    let n = norm_ty(&t);
    // A cyclic (or >32-deep) alias never settles: leave it Unknown
    // so lowering's own "type expansion is too deep" diagnostic
    // fires (rustc E0391) instead of a misleading E0308 here.
    if cx.type_alias(ctx_mod, &n).is_some() {
        return Ty::Unknown;
    }
    match n.as_str() {
        "i8" | "i16" | "i32" | "i64" | "u8" | "u16" | "u32" | "u64" | "usize" | "isize" => {
            let name: &'static str = match n.as_str() {
                "i8" => "i8",
                "i16" => "i16",
                "i32" => "i32",
                "i64" => "i64",
                "u8" => "u8",
                "u16" => "u16",
                "u32" => "u32",
                "u64" => "u64",
                "usize" => "usize",
                _ => "isize",
            };
            Ty::Int(name)
        }
        "f64" if cx.is_source_f64(ctx_mod) => Ty::F64,
        "bool" => Ty::Bool,
        "char" => Ty::Char,
        "()" => Ty::Unit,
        "String" => Ty::String,
        "str" => Ty::Str,
        "_" => Ty::Unknown,
        _ => {
            // `n` is whitespace-free (norm_ty), so `&mut T` has no
            // space after `mut` here.
            if let Some(rest) = n.strip_prefix("&mut") {
                return Ty::Ref {
                    mutable: true,
                    inner: Box::new(parse_ty_str(rest, ctx_mod, cx)),
                };
            }
            if let Some(rest) = n.strip_prefix('&') {
                return Ty::Ref {
                    mutable: false,
                    inner: Box::new(parse_ty_str(rest, ctx_mod, cx)),
                };
            }
            if let Some((base, args)) = split_generic(&n) {
                match (base.as_str(), args.len()) {
                    ("Vec", 1) => {
                        return Ty::Vec(Box::new(parse_ty_str(&args[0], ctx_mod, cx)))
                    }
                    ("Option", 1) => {
                        return Ty::Option(Box::new(parse_ty_str(&args[0], ctx_mod, cx)))
                    }
                    ("Result", 2) => {
                        return Ty::Result(
                            Box::new(parse_ty_str(&args[0], ctx_mod, cx)),
                            Box::new(parse_ty_str(&args[1], ctx_mod, cx)),
                        )
                    }
                    _ => {}
                }
            }
            if let Some(elems) = split_tuple_ty(&n) {
                return Ty::Tuple(
                    elems
                        .iter()
                        .map(|e| parse_ty_str(e, ctx_mod, cx))
                        .collect(),
                );
            }
            if n.starts_with('[') && n.ends_with(']') {
                let inner = &n[1..n.len() - 1];
                let elem = inner.split(';').next().unwrap_or(inner);
                return Ty::Array(Box::new(parse_ty_str(elem.trim(), ctx_mod, cx)));
            }
            let def_mod = cx.struct_def_module(ctx_mod, &n);
            Ty::Named {
                name: n,
                def_mod,
            }
        }
    }
}

/// Strip one borrow layer (`&T` / `&mut T` -> `T`).
fn strip_ref(t: &Ty) -> &Ty {
    match t {
        Ty::Ref { inner, .. } => inner.as_ref(),
        _ => t,
    }
}

fn e0308(expected: &Ty, actual: &Ty) -> String {
    format!(
        "mismatched types: expected `{}`, found `{}` (rustc E0308)",
        ty_display(expected),
        ty_display(actual)
    )
}

/// Can `actual` reach `expected` by zero or more deref steps?
/// Used only for the inner types of two references (`&A` vs `&B`):
/// rustc's deref coercion (`&String` -> `&str`, `&&str` -> `&str`).
/// Terminates: every recursive step strips one `Ref` layer.
fn deref_coerces(actual: &Ty, expected: &Ty) -> bool {
    if check_compat(actual, expected).is_ok() {
        return true;
    }
    match actual {
        Ty::Ref { inner, .. } => deref_coerces(inner, expected),
        _ => false,
    }
}

/// Is `actual` acceptable where `expected` is required? `Err(msg)`
/// carries the full diagnostic (E0308, E0600 for a negated literal
/// against an unsigned type, or literal-out-of-range).
fn check_compat(actual: &Ty, expected: &Ty) -> Result<(), String> {
    if matches!(actual, Ty::Unknown) || matches!(expected, Ty::Unknown) {
        return Ok(());
    }
    // A `Range` value is opaque here (see the module docs).
    if matches!(actual, Ty::Range) || matches!(expected, Ty::Range) {
        return Ok(());
    }
    // Two integer literals unify with each other (their range is
    // checked where they meet a concrete type).
    if matches!(actual, Ty::IntLit { .. }) && matches!(expected, Ty::IntLit { .. }) {
        return Ok(());
    }
    if let Ty::IntLit { value } = actual {
        if let Ty::Int(t) = expected {
            if let Some(v) = value {
                if is_unsigned_name(t) && *v < 0 {
                    return Err(format!(
                        "cannot apply unary operator `-` to type `{t}` (rustc E0600)"
                    ));
                }
                if let Some((lo, hi)) = int_range(t) {
                    if *v < lo || *v > hi {
                        return Err(format!("literal out of range for `{t}`"));
                    }
                }
            }
            return Ok(());
        }
        return Err(e0308(expected, actual));
    }
    if let Ty::IntLit { value } = expected {
        // `expected` is never a literal in practice (it always comes
        // from a declared type); mirror the rule for symmetry.
        let _ = value;
        return Ok(());
    }
    match (actual, expected) {
        (Ty::Int(a), Ty::Int(b)) => {
            if a == b {
                Ok(())
            } else {
                Err(e0308(expected, actual))
            }
        }
        (Ty::F64, Ty::F64) | (Ty::Bool, Ty::Bool)
        | (Ty::Char, Ty::Char) | (Ty::Unit, Ty::Unit) => Ok(()),
        (Ty::Str, Ty::Str) => Ok(()),
        // Deref coercion: `String` counts as `str` under a borrow.
        (Ty::String, Ty::Str) => Ok(()),
        (Ty::String, Ty::String) => Ok(()),
        (Ty::Ref { mutable: am, inner: a }, Ty::Ref { mutable: em, inner: e }) => {
            if !am && *em {
                return Err(e0308(expected, actual));
            }
            // Deref coercion on the inner types: `&String` reaches
            // `&str`, `&&str` reaches `&str` (one deref step per
            // layer). A reference never coerces to a non-reference
            // type, so this stays inside the (Ref, Ref) arm.
            if deref_coerces(a, e) {
                Ok(())
            } else {
                Err(e0308(expected, actual))
            }
        }
        (Ty::Vec(a), Ty::Vec(b))
        | (Ty::Option(a), Ty::Option(b))
        | (Ty::Array(a), Ty::Array(b)) => check_compat(a, b),
        (Ty::Result(a1, a2), Ty::Result(b1, b2)) => {
            check_compat(a1, b1)?;
            check_compat(a2, b2)
        }
        (Ty::Tuple(as_), Ty::Tuple(bs)) => {
            if as_.len() != bs.len() {
                return Err(e0308(expected, actual));
            }
            for (a, b) in as_.iter().zip(bs.iter()) {
                check_compat(a, b)?;
            }
            Ok(())
        }
        (Ty::Named { name: a, .. }, Ty::Named { name: b, .. }) => {
            if a == b {
                Ok(())
            } else {
                Err(e0308(expected, actual))
            }
        }
        (Ty::Iter, Ty::Iter) => Ok(()),
        _ => Err(e0308(expected, actual)),
    }
}

struct LocalType {
    ty: Ty,
    mutable: bool,
    // A parameter or binding introduced with a value. The match-arm
    // slice deliberately does not infer definite initialization.
    initialized: bool,
    inclusive_index: bool,
    unit_enum: Option<(Vec<String>, String)>,
    /// An immutable local with an exact written prelude Option<i32>
    /// annotation and a checked direct Some/None initializer.
    scalar_option_i32: bool,
}

pub(crate) struct TyCk<'a> {
    // Keep the mutability of the exact lexical binding. Only the
    // direct scalar match-assignment slice requires this extra proof.
    scopes: Vec<HashMap<String, LocalType>>,
    /// Cluster 4: locals currently known to hold the integer 0, per
    /// scope (parallel to `scopes`): `true` means known-zero, `false`
    /// means known-not-zero (a shadowed or reassigned binding).
    /// Absent means unknown. Never an error on its own — it only
    /// feeds the `/` / `%` const-zero check.
    zero: Vec<HashMap<String, bool>>,
    /// The enclosing expression is provably skipped by a literal left
    /// operand. Only the dynamic panic lint uses this fact; type, move,
    /// borrow and target arithmetic checks do not rely on it.
    in_skipped_short_rhs: bool,
    cur: &'a [String],
    cx: &'a Cx,
    ret_ty: Ty,
    declared_ret: Option<String>,
    local_item_call: Option<&'a LocalItemCall>,
    fixed_scalar_local: Option<&'a FixedScalarLocal>,
    f64_locals: Option<&'a crate::finite_f64::Locals>,
    ordered_named_locals: Option<&'a HashSet<String>>,
}

impl<'a> TyCk<'a> {
    pub(crate) fn new(f: &FnItem, cur: &'a [String], cx: &'a Cx) -> Self {
        let mut ck = TyCk {
            scopes: vec![HashMap::new()],
            zero: vec![HashMap::new()],
            in_skipped_short_rhs: false,
            cur,
            cx,
            ret_ty: f
                .ret
                .as_ref()
                .map(|r| parse_ty_str(r, cur, cx))
                .unwrap_or(Ty::Unit),
            declared_ret: f.ret.clone(),
            local_item_call: cx.local_item_call(cur, &f.name),
            fixed_scalar_local: cx.fixed_scalar_local(cur, &f.name),
            f64_locals: cx.f64_locals(cur, &f.name),
            ordered_named_locals: cx.ordered_named_locals(cur, &f.name),
        };
        for p in &f.params {
            let ty = parse_ty_str(&p.ty, cur, cx);
            let unit_enum = if !p.mutable && matches!(&ty, Ty::Named { .. }) {
                cx.source_unit_enum(cur, &norm_ty(&p.ty)).ok().map(|item| item.identity)
            } else {
                None
            };
            ck.declare_binding(p.name.clone(), ty, p.mutable, true);
            ck.set_unit_enum(&p.name, unit_enum);
        }
        ck
    }

    fn declare(&mut self, name: String, ty: Ty) {
        self.declare_binding(name, ty, false, true);
    }

    fn declare_binding(&mut self, name: String, ty: Ty, mutable: bool, initialized: bool) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, LocalType {
                ty, mutable, initialized, inclusive_index: false, unit_enum: None, scalar_option_i32: false,
            });
        }
    }

    fn set_unit_enum(&mut self, name: &str, unit_enum: Option<(Vec<String>, String)>) {
        if let Some(local) = self.scopes.last_mut().and_then(|scope| scope.get_mut(name)) {
            local.unit_enum = unit_enum;
        }
    }

    fn unit_enum_initializer(
        &self,
        value: &Expr,
        annotation: Option<&str>,
    ) -> Option<(Vec<String>, String)> {
        let Expr::Path(path) = value else {
            return None;
        };
        let (ty, variant) = path.rsplit_once("::")?;
        let source = self.cx.source_unit_enum(self.cur, ty).ok()?;
        if !source.variants().any(|v| v == variant) {
            return None;
        }
        if let Some(annotation) = annotation {
            let declared = self.cx.source_unit_enum(self.cur, &norm_ty(annotation)).ok()?;
            if declared.identity != source.identity {
                return None;
            }
        }
        Some(source.identity)
    }

    fn scalar_option_i32_initializer(&self, annotation: Option<&str>, init: &Expr) -> bool {
        if !annotation.is_some_and(|ty| ty.split_whitespace().eq(["Option", "<", "i32", ">"]))
            || !self.cx.is_source_scalar_option(self.cur)
        {
            return false;
        }
        // Recognize source constructors, not just inferred Option<T>
        // strings. A value binding with the same spelling must not be
        // treated as a prelude constructor by this check.
        match init {
            Expr::Path(p) if p == "None" => self.binding(p).is_none(),
            Expr::Call { func, args, ty_args } if ty_args.is_empty()
                && matches!(func.as_ref(), Expr::Path(p) if p == "Some" && self.binding(p).is_none()) =>
            {
                let [payload] = args.as_slice() else {
                    return false;
                };
                self.scalar_block_operand(payload).is_ok_and(|actual| {
                    self.check_scalar_operand(payload, &actual, &Ty::Int("i32")).is_ok()
                })
            }
            _ => false,
        }
    }

    fn binding(&self, name: &str) -> Option<&LocalType> {
        self.scopes.iter().rev().find_map(|s| s.get(name))
    }

    fn lookup(&self, name: &str) -> Ty {
        self.binding(name).map_or(Ty::Unknown, |local| local.ty.clone())
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        self.zero.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
        self.zero.pop();
    }

    /// Is `name` a local currently known to hold the integer 0?
    /// The innermost scope that mentions the name decides (so a
    /// shadowing `let d = 1;` hides an outer zero `d`).
    fn is_zero_local(&self, name: &str) -> bool {
        self.zero
            .iter()
            .rev()
            .find_map(|m| m.get(name).copied())
            .unwrap_or(false)
    }

    /// Record whether the local `name` currently holds the integer
    /// 0, in the scope that declares it (parallel to `scopes`).
    /// Cluster 4: const-zero tracking for `/` / `%`.
    fn set_zero(&mut self, name: &str, is_zero: bool) {
        let idx = self
            .scopes
            .iter()
            .rposition(|s| s.contains_key(name))
            .unwrap_or_else(|| self.scopes.len().saturating_sub(1));
        if let Some(m) = self.zero.get_mut(idx) {
            m.insert(name.to_string(), is_zero);
        }
    }

    /// Is `e` a constant zero: a literal `0`, a unary `-` of one, a
    /// cast of one, a local known to hold 0, or an expression whose
    /// inferred type is a folded `IntLit` 0 (`1 - 1`)? Anything else
    /// is not known-zero — never an error.
    fn is_const_zero(&self, e: &Expr) -> bool {
        match e {
            Expr::Int(s) => parse_int_lit(s).1 == Some(0),
            Expr::Unary(op, x) if op == "-" => self.is_const_zero(x),
            Expr::Cast(inner, _) => self.is_const_zero(inner),
            Expr::Path(n) => self.is_zero_local(n),
            _ => matches!(self.infer(e), Ty::IntLit { value: Some(0) }),
        }
    }

    fn err(&self, msg: String) -> RsaError {
        RsaError::lower(msg)
    }

    /// Payload types of an enum variant, if the type is a known enum
    /// (`Option` / `Result` are builtins).
    fn variant_payload(&self, ty: &Ty, variant: &str) -> Option<Vec<Ty>> {
        let t = strip_ref(ty).clone();
        let (base, args) = match &t {
            Ty::Option(a) => ("Option".to_string(), vec![(**a).clone()]),
            Ty::Result(a, b) => (
                "Result".to_string(),
                vec![(**a).clone(), (**b).clone()],
            ),
            Ty::Named { name, .. } => {
                let (b, a) = split_generic(name)
                    .map(|(b, a)| (b, a))
                    .unwrap_or((name.clone(), Vec::new()));
                (
                    b,
                    a.iter()
                        .map(|s| parse_ty_str(s, self.cur, self.cx))
                        .collect(),
                )
            }
            _ => return None,
        };
        match (base.as_str(), variant) {
            ("Option", "Some") if args.len() == 1 => Some(vec![args[0].clone()]),
            ("Option", "None") => Some(Vec::new()),
            ("Result", "Ok") if args.len() == 2 => Some(vec![args[0].clone()]),
            ("Result", "Err") if args.len() == 2 => Some(vec![args[1].clone()]),
            _ => {
                self.cx
                    .enum_variants(self.cur, &base)
                    .and_then(|vs| {
                        vs.into_iter()
                            .find(|(n, _)| n == variant)
                            .map(|(_, p)| {
                                p.iter()
                                    .map(|s| parse_ty_str(s, self.cur, self.cx))
                                    .collect()
                            })
                    })
            }
        }
    }

    /// Field type of a (possibly tuple-)struct type. `__tuple_N` is
    /// the synthetic i-th tuple-struct field name (ast.rs).
    fn field_ty(&self, ty: &Ty, name: &str) -> Ty {
        let t = strip_ref(ty).clone();
        match &t {
            Ty::Tuple(es) => {
                if let Ok(i) = name.parse::<usize>() {
                    es.get(i).cloned().unwrap_or(Ty::Unknown)
                } else {
                    Ty::Unknown
                }
            }
            Ty::Named { name: owner, def_mod } => {
                let context = def_mod.as_deref().unwrap_or(self.cur);
                self.struct_member_type(owner, name, context, false)
            }
            _ => Ty::Unknown,
        }
    }

    fn struct_member_type(
        &self,
        owner: &str,
        member: &str,
        context: &[String],
        canonical: bool,
    ) -> Ty {
        let Some(decl) = self.cx.source_struct(context, owner) else {
            return Ty::Unknown;
        };
        let normalized = member.parse::<usize>().ok().map(tuple_field_name);
        let wanted = normalized.as_deref().unwrap_or(member);
        let Some((_, raw)) = decl.fields().find(|(name, _)| *name == wanted) else {
            return Ty::Unknown;
        };
        let ty = parse_ty_str(raw, &decl.module, self.cx);
        if canonical {
            self.canonical_field_type(ty, &decl.module)
        } else {
            // Preserve ordinary field-read types in the existing checker.
            // Only the field compatibility rule uses canonical identities.
            ty
        }
    }

    fn source_struct_fields(
        &self,
        name: &str,
        from: &[String],
    ) -> Option<(bool, Vec<(String, Ty)>)> {
        let decl = self.cx.source_struct(from, name)?;
        let fields = decl
            .fields()
            .map(|(field, ty)| {
                let parsed = parse_ty_str(ty, &decl.module, self.cx);
                (field.to_string(), self.canonical_field_type(parsed, &decl.module))
            })
            .collect();
        Some((decl.tuple, fields))
    }

    /// Assigning a field compares type identity, not relative spellings:
    /// a value inferred as `Tag` inside `model` and an outer annotation
    /// `model::Tag` are the same, whereas `a::Tag` and `b::Tag` are not.
    /// If the declaration is unresolved, keep the previous nominal type
    /// rather than letting a proven scalar mismatch become Unknown.
    fn canonical_field_type(&self, ty: Ty, context: &[String]) -> Ty {
        match ty {
            Ty::Named { name, def_mod } => {
                let module = def_mod.as_deref().unwrap_or(context);
                let Some((defining_module, declared_name)) =
                    self.cx.source_type_identity(module, &name)
                else {
                    return Ty::Named { name, def_mod };
                };
                let mut segments = vec!["crate".to_string()];
                segments.extend(defining_module);
                segments.push(declared_name);
                Ty::Named {
                    name: segments.join("::"),
                    def_mod: None,
                }
            }
            Ty::Ref { inner, mutable } => Ty::Ref {
                inner: Box::new(self.canonical_field_type(*inner, context)),
                mutable,
            },
            Ty::Option(inner) => Ty::Option(Box::new(self.canonical_field_type(*inner, context))),
            Ty::Array(inner) => Ty::Array(Box::new(self.canonical_field_type(*inner, context))),
            Ty::Vec(inner) => Ty::Vec(Box::new(self.canonical_field_type(*inner, context))),
            Ty::Result(ok, err) => Ty::Result(
                Box::new(self.canonical_field_type(*ok, context)),
                Box::new(self.canonical_field_type(*err, context)),
            ),
            Ty::Tuple(types) => Ty::Tuple(types.into_iter().map(|ty| {
                self.canonical_field_type(ty, context)
            }).collect()),
            other => other,
        }
    }

    fn check_field_value(
        &self,
        owner: &str,
        member: &str,
        value: &Expr,
        expected: &Ty,
    ) -> RsaResult<()> {
        let actual = self.canonical_field_type(self.infer(value), self.cur);
        let member = member.strip_prefix("__tuple_").unwrap_or(member);
        check_compat(&actual, expected).map_err(|detail| {
            self.err(format!("field `{owner}.{member}`: {detail}"))
        })
    }

    /// Element type of `Vec<T>` / `[T; N]` (through a borrow).
    fn elem_ty(&self, ty: &Ty) -> Ty {
        let t = strip_ref(ty).clone();
        match t {
            Ty::Vec(e) | Ty::Array(e) => (*e).clone(),
            _ => Ty::Unknown,
        }
    }

    /// Infer the type of an expression. `Unknown` means unresolvable
    /// — callers never error on it.
    fn infer(&self, e: &Expr) -> Ty {
        match e {
            Expr::Int(s) => {
                let (suffix, value) = parse_int_lit(s);
                match suffix {
                    Some(t) => Ty::Int(t),
                    None => Ty::IntLit { value },
                }
            }
            Expr::Str(_) => Ty::Ref {
                mutable: false,
                inner: Box::new(Ty::Str),
            },
            Expr::Char(_) => Ty::Char,
            Expr::Bool(_) => Ty::Bool,
            Expr::Path(n) => {
                let t = self.lookup(n);
                if !matches!(t, Ty::Unknown) {
                    return t;
                }
                // Cluster 4: a bare unit-variant path (`E::A`) - the
                // value's type is the enum (same rule as moveck's
                // constructor-call typing). Without this, `let e =
                // E::A;` leaves `e` Unknown and the E0004 check
                // cannot see the scrutinee type.
                match n.rsplit_once("::") {
                    Some((ty, _)) if self.cx.is_struct_or_enum(self.cur, ty) => {
                        Ty::Named {
                            def_mod: self.cx.struct_def_module(self.cur, ty),
                            name: norm_ty(ty),
                        }
                    }
                    _ => Ty::Unknown,
                }
            }
            Expr::Field { recv, name } => {
                let rt = self.infer(recv);
                if let Some(index) = self.fixed_scalar_local.and_then(|local| local.tuple_field(recv, name)) {
                    if let Ty::Tuple(types) = &rt {
                        return types.get(index).cloned().unwrap_or(Ty::Unknown);
                    }
                }
                self.field_ty(&rt, name)
            }
            Expr::Index { recv, .. } => {
                let rt = self.infer(recv);
                self.elem_ty(&rt)
            }
            Expr::Ref { mutable, inner } => Ty::Ref {
                mutable: *mutable,
                inner: Box::new(self.infer(inner)),
            },
            Expr::Deref(inner) => match self.infer(inner) {
                Ty::Ref { inner: t, .. } => (*t).clone(),
                _ => Ty::Unknown,
            },
            Expr::Unary(op, x) => {
                let it = self.infer(x);
                match op.as_str() {
                    "-" => match it {
                        Ty::IntLit { value } => Ty::IntLit {
                            value: value.map(|v| -v),
                        },
                        Ty::Int(t) => Ty::Int(t),
                        _ => it,
                    },
                    "!" => match it {
                        Ty::Bool => Ty::Bool,
                        Ty::Int(t) => Ty::Int(t),
                        Ty::IntLit { .. } => Ty::IntLit { value: None },
                        _ => Ty::Unknown,
                    },
                    _ => it,
                }
            }
            Expr::Binary(op, l, r) => {
                let lt = self.infer(l);
                let rt = self.infer(r);
                match op.as_str() {
                    "==" | "!=" | "<" | ">" | "<=" | ">=" | "&&" | "||" => Ty::Bool,
                    "+" => {
                        if matches!(strip_ref(&lt), Ty::String) {
                            return Ty::String;
                        }
                        self.arith_ty(op, &lt, &rt)
                    }
                    "-" | "*" | "/" | "%" => self.arith_ty(op, &lt, &rt),
                    // Rust's shift count may have a different integer
                    // type; only the left/value operand sets the result.
                    "<<" | ">>" => match lt {
                        Ty::Int(t) => Ty::Int(t),
                        Ty::IntLit { .. } => Ty::IntLit { value: None },
                        _ => Ty::Unknown,
                    },
                    "&" | "|" | "^" => {
                        if matches!(lt, Ty::Bool) && matches!(rt, Ty::Bool) {
                            Ty::Bool
                        } else {
                            self.arith_ty(op, &lt, &rt)
                        }
                    }
                    _ => Ty::Unknown,
                }
            }
            Expr::Range(_, _) => Ty::Range,
            Expr::Cast(_, ty) => parse_ty_str(ty, self.cur, self.cx),
            Expr::Block(stmts) => self.block_value_ty(stmts),
            Expr::If { then, els, .. } => {
                let t = self.block_value_ty(then);
                let e = match els {
                    Some(e) => self.infer(e),
                    None => return Ty::Unknown,
                };
                if t == e {
                    t
                } else {
                    Ty::Unknown
                }
            }
            Expr::Loop(_) | Expr::While { .. } | Expr::For { .. } => Ty::Unit,
            Expr::Match { arms, .. } => {
                let mut ty: Option<Ty> = None;
                for arm in arms {
                    let at = match &arm.tail {
                        Some(t) => self.infer(t),
                        None => self.block_value_ty(&arm.stmts),
                    };
                    match &ty {
                        None => ty = Some(at),
                        Some(prev) if *prev == at => {}
                        Some(_) => return Ty::Unknown,
                    }
                }
                ty.unwrap_or(Ty::Unknown)
            }
            Expr::StructLit { name, .. } => Ty::Named {
                def_mod: self.cx.struct_def_module(self.cur, name),
                name: norm_ty(name),
            },
            Expr::BuiltinPrint { name, args } => {
                if crate::ast::is_format_builtin(name) {
                    Ty::String
                } else if name == SCALAR_LITERAL_ARRAY_READ {
                    Ty::Int("i32")
                } else if crate::finite_f64::source_spelling(e).is_some() {
                    Ty::F64
                } else if name == crate::ast::SCOPED_BOOL {
                    match args.as_slice() {
                        [Expr::Block(stmts)] => self.block_value_ty(stmts),
                        _ => Ty::Unknown,
                    }
                } else {
                    Ty::Unit
                }
            }
            Expr::Try(inner) => match self.infer(inner) {
                Ty::Option(t) => (*t).clone(),
                Ty::Result(t, _) => (*t).clone(),
                _ => Ty::Unknown,
            },
            Expr::Tuple(es) if es.is_empty() => Ty::Unit,
            Expr::Tuple(es) => Ty::Tuple(es.iter().map(|x| self.infer(x)).collect()),
            Expr::Array(es) => match es.first() {
                Some(x) => Ty::Array(Box::new(self.infer(x))),
                None => Ty::Unknown,
            },
            Expr::Call { func, args, .. } => self.infer_call(func, args),
            Expr::MethodCall { recv, name, args } => self.infer_method(recv, name, args),
        }
    }

    /// Result type of an arithmetic / bitwise op on two operand
    /// types: the concrete side wins; two literals fold when
    /// computable (so `let x: i32 = 3000000000 + 1;` is caught at
    /// the `let` site).
    fn arith_ty(&self, op: &str, lt: &Ty, rt: &Ty) -> Ty {
        match (lt, rt) {
            (Ty::Int(t), _) => Ty::Int(*t),
            (_, Ty::Int(t)) => Ty::Int(*t),
            (Ty::IntLit { value: lv }, Ty::IntLit { value: rv }) => Ty::IntLit {
                value: match (lv, rv) {
                    (Some(a), Some(b)) => match op {
                        "+" => a.checked_add(*b),
                        "-" => a.checked_sub(*b),
                        "*" => a.checked_mul(*b),
                        "/" => {
                            if *b != 0 {
                                a.checked_div(*b)
                            } else {
                                None
                            }
                        }
                        "%" => {
                            if *b != 0 {
                                a.checked_rem(*b)
                            } else {
                                None
                            }
                        }
                        "&" => Some(a & b),
                        "|" => Some(a | b),
                        "^" => Some(a ^ b),
                        _ => None,
                    },
                    _ => None,
                },
            },
            _ => Ty::Unknown,
        }
    }

    fn block_value_ty(&self, stmts: &[Stmt]) -> Ty {
        match stmts.last() {
            Some(Stmt::Expr(e)) => self.infer(e),
            Some(_) => Ty::Unit,
            None => Ty::Unit,
        }
    }

    fn infer_call(&self, func: &Expr, args: &[Expr]) -> Ty {
        let Expr::Path(p) = func else {
            return Ty::Unknown;
        };
        match p.as_str() {
            "Some" => match args.first() {
                Some(a) => Ty::Option(Box::new(self.infer(a))),
                None => Ty::Unknown,
            },
            "None" => Ty::Option(Box::new(Ty::Unknown)),
            "Ok" => match args.first() {
                Some(a) => Ty::Result(Box::new(self.infer(a)), Box::new(Ty::Unknown)),
                None => Ty::Unknown,
            },
            "Err" => match args.first() {
                Some(a) => Ty::Result(Box::new(Ty::Unknown), Box::new(self.infer(a))),
                None => Ty::Unknown,
            },
            _ => {
                // The callee's module resolves the return type: a
                // bare `S` returned by `m::mk()` is `m`'s `S`.
                let callee_mod = self
                    .cx
                    .item_module(self.cur, p)
                    .unwrap_or_else(|| self.cur.to_vec());
                if let Some((_, ret)) = self.cx.fn_sig(self.cur, p) {
                    return ret
                        .map(|r| parse_ty_str(&r, &callee_mod, self.cx))
                        .unwrap_or(Ty::Unit);
                }
                if self.cx.is_struct_or_enum(self.cur, p) {
                    return Ty::Named {
                        def_mod: self.cx.struct_def_module(self.cur, p),
                        name: norm_ty(p),
                    };
                }
                if let Some((ty, _)) = p.rsplit_once("::") {
                    if self.cx.is_struct_or_enum(self.cur, ty) {
                        return Ty::Named {
                            def_mod: self.cx.struct_def_module(self.cur, ty),
                            name: norm_ty(ty),
                        };
                    }
                }
                let segs: Vec<&str> = p.split("::").collect();
                if segs.len() == 2 {
                    match (segs[0], segs[1]) {
                        ("String", "from") | ("String", "new") => return Ty::String,
                        ("Vec", "new") => return Ty::Vec(Box::new(Ty::Unknown)),
                        _ => {}
                    }
                }
                Ty::Unknown
            }
        }
    }

    fn infer_method(&self, recv: &Expr, name: &str, args: &[Expr]) -> Ty {
        match name {
            "split" => Ty::Iter,
            "collect" => {
                let rt = self.infer(recv);
                if matches!(rt, Ty::Iter) {
                    Ty::Vec(Box::new(Ty::Ref {
                        mutable: false,
                        inner: Box::new(Ty::Str),
                    }))
                } else {
                    Ty::Unknown
                }
            }
            "next" => {
                let rt = self.infer(recv);
                if matches!(rt, Ty::Iter) {
                    Ty::Option(Box::new(Ty::Ref {
                        mutable: false,
                        inner: Box::new(Ty::Str),
                    }))
                } else {
                    Ty::Unknown
                }
            }
            "unwrap_or" | "unwrap" => {
                let rt = self.infer(recv);
                match rt {
                    Ty::Option(t) => (*t).clone(),
                    Ty::Result(t, _) => (*t).clone(),
                    _ => Ty::Unknown,
                }
            }
            // `len()` is `usize` in rustc (moveck's `Env::infer`
            // says `i32`; that is fine for a Copy analysis, but
            // this checker must see the real type for sa_len_as_i32).
            "len" => Ty::Int("usize"),
            "count" => Ty::Int("usize"),
            "is_empty" | "contains" | "starts_with" | "ends_with" => Ty::Bool,
            "trim" => Ty::Ref {
                mutable: false,
                inner: Box::new(Ty::Str),
            },
            "to_string" => Ty::String,
            "clone" => self.infer(recv),
            "push" | "push_str" | "remove" => Ty::Unit,
            "pop" => match self.elem_ty(&self.infer(recv)) {
                Ty::Unknown => Ty::Unknown,
                t => Ty::Option(Box::new(t)),
            },
            "get" => match self.elem_ty(&self.infer(recv)) {
                Ty::Unknown => Ty::Unknown,
                t => Ty::Option(Box::new(t)),
            },
            _ => {
                let _ = args;
                Ty::Unknown
            }
        }
    }

    /// The `E0106` signature check: a fn returning a top-level `&` /
    /// `&mut` type must have exactly one `&` parameter (lifetime
    /// elision). Lifetimes are rejected by the parser, so a bare `&`
    /// in the return type with 0 or 2+ `&` parameters is E0106.
    fn check_signature(&self, f: &FnItem) -> RsaResult<()> {
        let Some(ret) = &f.ret else {
            return Ok(());
        };
        let rn = norm_ty(ret);
        let returns_borrow = rn.starts_with('&');
        if !returns_borrow {
            return Ok(());
        }
        let n_borrowed = f
            .params
            .iter()
            .filter(|p| norm_ty(&p.ty).starts_with('&'))
            .count();
        if n_borrowed != 1 {
            return Err(self.err(format!(
                "missing lifetime specifier: this function's return type contains a borrowed value, but the signature does not say which parameter it is borrowed from (rustc E0106)"
            )));
        }
        Ok(())
    }

    /// Cluster 4: a fn whose return type is not `()` must not fall
    /// off the end of its body (rustc E0308), and a trailing `if`
    /// without `else` is the specific E0317 case. The parser already
    /// normalized supported scalar function tails to `return` (explicit
    /// `return` and diverging `loop` / `if` / `match` also count).
    fn check_fn_tail(&self, f: &FnItem) -> RsaResult<()> {
        if matches!(self.ret_ty, Ty::Unit | Ty::Unknown) {
            return Ok(());
        }
        if stmt_list_exits_fn(&f.body) {
            return Ok(());
        }
        match f.body.last() {
            Some(Stmt::Expr(e)) if tail_bare_if(e) => Err(self.err(
                "`if` may be missing an `else` clause (rustc E0317)".to_string(),
            )),
            _ => Err(self.err(format!(
                "mismatched types: expected `{}`, found `()` (rustc E0308)",
                ty_display(&self.ret_ty)
            ))),
        }
    }

    fn check_unit_call_tail(&self, f: &FnItem) -> RsaResult<()> {
        if !f.has_unit_call_tail {
            return Ok(());
        }
        let Some(Stmt::Return(Some(Expr::Call { func, ty_args, args }))) = f.body.last() else {
            return Err(self.err("invalid internal unit call tail".into()));
        };
        let Expr::Path(path) = func.as_ref() else {
            return Err(self.err("a unit call tail needs a direct function path".into()));
        };
        // The last statement is in the function's own lexical scope.
        // A same-spelled value binding there wins over a function item.
        if let Some(local) = (!path.contains("::")).then(|| self.binding(path)).flatten() {
            if args.is_empty() || matches!(local.ty, Ty::Int(_) | Ty::IntLit { .. } | Ty::Bool | Ty::Char | Ty::Unit) {
                return Err(self.err(format!(
                    "expected a function, found local binding `{path}` (rustc E0618)"
                )));
            }
            return Err(self.err(format!("unit call tail `{path}` must name a source function item, not a local callable")));
        }
        if args.is_empty() {
            if !ty_args.is_empty() || !self.cx.is_unit_tail_callee(self.cur, path) {
                return Err(self.err(format!(
                    "unit call tail `{path}` needs a known zero-argument unit function in this crate"
                )));
            }
            return Ok(());
        }
        let Some(params) = self.cx.scalar_unit_tail_parameters(self.cur, path) else {
            return Err(self.err(format!(
                "unit call tail `{path}` needs a known non-generic unit function with primitive scalar parameters in this crate"
            )));
        };
        if params.len() != args.len() {
            let plural = if params.len() == 1 { "" } else { "s" };
            return Err(self.err(format!(
                "unit call tail `{path}` expects {} argument{plural}, found {} (rustc E0061)",
                params.len(), args.len()
            )));
        }
        if !ty_args.is_empty() || args.len() > 2 || !matches!(self.ret_ty, Ty::Unit) {
            return Err(self.err("invalid checked scalar unit call tail".into()));
        }
        for (arg, param) in args.iter().zip(params) {
            // The declaration has proved an exact primitive in its own
            // module. Do not assume a caller alias with the same text
            // says anything about the source signature.
            let expected = match param.as_str() {
                "bool" => Ty::Bool,
                "i32" => Ty::Int("i32"),
                "i64" => Ty::Int("i64"),
                "u32" => Ty::Int("u32"),
                _ => return Err(self.err("checked unit tail lost its source scalar parameter".into())),
            };
            if let Expr::Call { func, .. } = arg {
                if !matches!(func.as_ref(), Expr::Path(p) if ordinary_unit_tail_call_path(p)) {
                    return Err(self.err("scalar unit call tail arguments need ordinary scalar function items".into()));
                }
            }
            self.check_scalar_block_value(arg, &expected)?;
        }
        Ok(())
    }

    fn check_local_item_call(&self, f: &FnItem) -> RsaResult<()> {
        let Some(call) = self.local_item_call else {
            return Ok(());
        };
        let args = call.checked_args(&f.body)?;
        let arity = call.arity();
        if args.len() != arity {
            let plural = if arity == 1 { "" } else { "s" };
            return Err(self.err(format!(
                "local function item call expects {arity} argument{plural}, found {} (rustc E0061)",
                args.len()
            )));
        }
        // All other visitors saw the original let and call above.
        // Check exactly the proven scalar parameters in this source
        // scope; don't infer a callable value for any other local.
        for arg in args {
            let ty = self.scalar_block_operand(arg)?;
            self.check_scalar_operand(arg, &ty, &Ty::Int("i32"))?;
        }
        Ok(())
    }

    /// Cluster 4: `match` exhaustiveness (rustc E0004). Only runs
    /// when the scrutinee type is a known enum (`Option` / `Result`
    /// builtins, or a user enum in the crate); any other type
    /// (including `Unknown`) is not a claim. A `_` arm covers all.
    fn check_exhaustive(&self, st: &Ty, arms: &[MatchArm]) -> RsaResult<()> {
        let expected: Vec<String> = match strip_ref(st) {
            Ty::Option(_) => vec!["Some".to_string(), "None".to_string()],
            Ty::Result(_, _) => vec!["Ok".to_string(), "Err".to_string()],
            Ty::Named { name, .. } => {
                let base = split_generic(name)
                    .map(|(b, _)| b)
                    .unwrap_or_else(|| name.clone());
                let Some(vs) = self.cx.enum_variants(self.cur, &base) else {
                    return Ok(());
                };
                vs.into_iter().map(|(n, _)| n).collect()
            }
            _ => return Ok(()),
        };
        let mut covered: Vec<String> = Vec::new();
        for arm in arms {
            match &arm.pattern {
                Pattern::Wildcard => return Ok(()),
                Pattern::I32Literal(_) => {}
                Pattern::Variant { path, .. } => {
                    covered.push(path.rsplit("::").next().unwrap_or(path).to_string());
                }
            }
        }
        for v in &expected {
            if !covered.iter().any(|c| c == v) {
                return Err(self.err(format!(
                    "non-exhaustive patterns: `{v}` not covered (rustc E0004)"
                )));
            }
        }
        Ok(())
    }

    fn check_i32_match(
        &self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        value_match: bool,
    ) -> RsaResult<()> {
        let unsupported = || self.err(
            "integer match requires a proven i32 local or literal scrutinee".into(),
        );
        if !self.cx.is_source_scalar(self.cur, "i32") {
            return Err(unsupported());
        }
        let scoped_value = value_match && arms.iter().any(|arm| {
            arm.tail.as_ref().is_some_and(|tail| scalar_block_parts(tail).is_some())
        });
        let ty = match scrutinee {
            Expr::Path(path) if !path.contains("::") => {
                if scoped_value && !self.binding(path).is_some_and(|local| local.initialized) {
                    return Err(self.err("scalar match block needs an initialized i32 local scrutinee".into()));
                }
                match self.lookup(path) {
                    ty @ Ty::Int("i32") => ty,
                    _ => return Err(unsupported()),
                }
            }
            Expr::Int(_) => self.infer(scrutinee),
            Expr::Unary(op, inner) if op == "-" && matches!(inner.as_ref(), Expr::Int(_)) => {
                self.infer(scrutinee)
            }
            _ => return Err(unsupported()),
        };
        if !matches!(ty, Ty::Int("i32") | Ty::IntLit { value: Some(_) }) {
            return Err(unsupported());
        }
        if scalar_int_literal(scrutinee).is_some() && scalar_int_literal_value(scrutinee).is_none() {
            return Err(self.err("invalid i32 match scrutinee literal".into()));
        }
        check_compat(&ty, &Ty::Int("i32")).map_err(|m| self.err(m))?;

        let mut seen = HashSet::new();
        let mut fallback = false;
        for (index, arm) in arms.iter().enumerate() {
            if value_match {
                if !arm.stmts.is_empty() || arm.tail.is_none() {
                    return Err(self.err(
                        "in a scalar match initializer, each arm must contain one value without a semicolon".into(),
                    ));
                }
            } else if arm.tail.is_some() {
                return Err(self.err(
                    "integer match statement arms must be blocks without tail values".into(),
                ));
            }
            match &arm.pattern {
                Pattern::I32Literal(value) => {
                    if !seen.insert(*value) {
                        return Err(self.err(format!(
                            "duplicate integer match pattern `{value}` is outside this subset"
                        )));
                    }
                }
                Pattern::Wildcard if index + 1 == arms.len() => fallback = true,
                Pattern::Wildcard => {
                    return Err(self.err("integer match wildcard must be last".into()));
                }
                Pattern::Variant { .. } => {
                    return Err(self.err("integer match can only mix i32 literals with one wildcard".into()));
                }
            }
        }
        if !fallback {
            return Err(self.err(
                "non-exhaustive integer match: missing final '_' (rustc E0004)".into(),
            ));
        }
        Ok(())
    }

    /// Check one expression against an expected type, for `let` /
    /// argument / return / assignment positions.
    fn check_against(&self, e: &Expr, expected: &Ty) -> RsaResult<()> {
        let actual = self.infer(e);
        check_compat(&actual, expected).map_err(|m| self.err(m))
    }

    fn scalar_initializer_atom(&self, expr: &Expr, kind: &str) -> RsaResult<Ty> {
        let unsupported = || self.err(format!(
            "scalar {kind} initializer needs a literal, a proven scalar local, or a known zero-argument scalar function"
        ));
        let ty = match expr {
            Expr::Bool(_) | Expr::Int(_) => self.infer(expr),
            Expr::Unary(op, item) if op == "-" && matches!(item.as_ref(), Expr::Int(_)) => {
                self.infer(expr)
            }
            Expr::Path(path) if !path.contains("::") => {
                // Do not guess an integer width from a local still
                // represented by an unconstrained integer literal.
                let local = self.lookup(path);
                let name = match &local {
                    Ty::Bool => "bool",
                    Ty::Int(ty) => ty,
                    _ => return Err(unsupported()),
                };
                if !self.cx.is_source_scalar(self.cur, name) {
                    return Err(unsupported());
                }
                local
            }
            Expr::Call { func, args, ty_args } if args.is_empty() && ty_args.is_empty() => {
                let Expr::Path(path) = func.as_ref() else {
                    return Err(unsupported());
                };
                if !path.contains("::") && self.scopes.iter().any(|scope| scope.contains_key(path)) {
                    return Err(self.err(format!(
                        "expected a function, found local binding `{path}` (rustc E0618)"
                    )));
                }
                let callee = self.cx.resolve_scalar_callee(self.cur, path);
                match callee.as_ref().map(|(_, ty)| ty.as_str()) {
                    Some("bool") => Ty::Bool,
                    Some("i32") => Ty::Int("i32"),
                    Some("i64") => Ty::Int("i64"),
                    Some("u32") => Ty::Int("u32"),
                    _ => return Err(unsupported()),
                }
            }
            _ => return Err(unsupported()),
        };
        if matches!(ty, Ty::Bool | Ty::Int("i32" | "i64" | "u32") | Ty::IntLit { value: Some(_) }) {
            Ok(ty)
        } else {
            Err(unsupported())
        }
    }

    fn scalar_if_operand(&self, expr: &Expr) -> RsaResult<Ty> {
        if scalar_int_literal(expr).is_some() && scalar_int_literal_value(expr).is_none() {
            return Err(self.err("invalid scalar if integer literal".into()));
        }
        self.scalar_initializer_atom(expr, "if")
    }

    fn check_scalar_operand(
        &self,
        expr: &Expr,
        actual: &Ty,
        expected: &Ty,
    ) -> RsaResult<()> {
        // Checking the numeric value is not enough: written `-0`
        // still applies unary minus, which is invalid for Rust u32.
        if matches!((actual, expected), (Ty::IntLit { .. }, Ty::Int("u32")))
            && scalar_int_literal(expr).is_some_and(|(_, negative)| negative)
        {
            return Err(self.err(
                "cannot apply unary operator `-` to type `u32` (rustc E0600)".into(),
            ));
        }
        check_compat(actual, expected).map_err(|m| self.err(m))
    }

    fn check_scalar_comparison(
        &self, left: &Expr, right: &Expr, l: &Ty, r: &Ty,
    ) -> RsaResult<()> {
        if matches!(l, Ty::IntLit { .. }) && matches!(r, Ty::IntLit { .. }) {
            self.check_scalar_operand(left, l, &Ty::Int("i32"))?;
            self.check_scalar_operand(right, r, &Ty::Int("i32"))?;
        }
        if matches!(l, Ty::IntLit { .. }) {
            self.check_scalar_operand(left, l, r)
        } else {
            self.check_scalar_operand(right, r, l)
        }
    }

    fn check_scalar_if_condition(&self, cond: &Expr) -> RsaResult<()> {
        if let Expr::Binary(op, left, right) = cond {
            if !matches!(op.as_str(), "==" | "!=" | "<" | ">" | "<=" | ">=") {
                return Err(self.err(
                    "scalar if condition needs a Boolean atom or a scalar comparison".into(),
                ));
            }
            let l = self.scalar_if_operand(left)?;
            let r = self.scalar_if_operand(right)?;
            self.check_scalar_comparison(left, right, &l, &r)
        } else {
            let ty = self.scalar_if_operand(cond)?;
            self.check_scalar_operand(cond, &ty, &Ty::Bool)
        }
    }

    fn scalar_block_operand(&self, expr: &Expr) -> RsaResult<Ty> {
        if let Expr::Path(name) = expr {
            if !self.binding(name).is_some_and(|local| local.initialized) {
                return Err(self.err(format!(
                    "`{name}` is not a proven initialized scalar local"
                )));
            }
        }
        if scalar_int_literal(expr).is_some() {
            let value = scalar_int_literal_value(expr)
                .ok_or_else(|| self.err("invalid scalar block integer literal".into()))?;
            if value < -(i64::MAX as i128) || value > i64::MAX as i128 {
                return Err(self.err("scalar block literal exceeds the target's signed literal magnitude".into()));
            }
        }
        self.scalar_initializer_atom(expr, "block")
    }

    fn check_scalar_block_value(&self, expr: &Expr, expected: &Ty) -> RsaResult<()> {
        if let Expr::Binary(op, l, r) = expr {
            // The source shape allows only pure atoms in operands.
            if matches!(l.as_ref(), Expr::Call { .. }) || matches!(r.as_ref(), Expr::Call { .. }) {
                return Err(self.err("scalar block binary operands must be pure scalar atoms".into()));
            }
            let left = self.scalar_block_operand(l)?;
            let right = self.scalar_block_operand(r)?;
            match op.as_str() {
                "+" => {
                    let Ty::Int(name) = expected else {
                        return Err(self.err("scalar block addition needs an integer result type".into()));
                    };
                    self.check_scalar_operand(l, &left, expected)?;
                    self.check_scalar_operand(r, &right, expected)?;
                    if let (Some(lhs), Some(rhs), Some((lo, hi))) =
                        (scalar_int_literal_value(l), scalar_int_literal_value(r), int_range(name))
                    {
                        if lhs.checked_add(rhs).is_none_or(|sum| sum < lo || sum > hi) {
                            return Err(self.err("scalar block literal addition would overflow".into()));
                        }
                    }
                    self.check_against(expr, expected)
                }
                "==" | "!=" | "<" | ">" | "<=" | ">=" => {
                    check_compat(&Ty::Bool, expected).map_err(|m| self.err(m))?;
                    if matches!((&left, &right), (Ty::Bool, Ty::Bool)) && !matches!(op.as_str(), "==" | "!=") {
                        return Err(self.err("scalar block comparisons of bool support `==` or `!=`".into()));
                    }
                    self.check_scalar_comparison(l, r, &left, &right)
                }
                _ => Err(self.err("unsupported scalar block operation".into())),
            }
        } else {
            let ty = self.scalar_block_operand(expr)?;
            self.check_scalar_operand(expr, &ty, expected)
        }
    }

    fn check_scalar_block_binding(&mut self, stmt: &Stmt) -> RsaResult<()> {
        let Stmt::Let { name, mutable: false, ty: Some(ty), init: Some(value) } = stmt else {
            return Err(self.err("invalid checked scalar block binding".into()));
        };
        let source = scalar_block_binding_source(name)
            .ok_or_else(|| self.err("missing checked scalar block binding name".into()))?;
        if !self.cx.is_scalar_block_binding(self.cur, source) {
            return Err(self.err(format!(
                "scalar block binding `{source}` conflicts with a source item"
            )));
        }
        let inner = parse_ty_str(ty, self.cur, self.cx);
        if !self.cx.is_source_scalar(self.cur, ty)
            || !matches!(inner, Ty::Bool | Ty::Int("i32" | "i64" | "u32"))
        {
            return Err(self.err(format!(
                "scalar block local type `{ty}` is not an unshadowed source primitive"
            )));
        }
        self.check_scalar_block_value(value, &inner)?;
        // Normal Let type checking and registration in this
        // lexical scope, after validation of the right side.
        self.walk_stmts(std::slice::from_ref(stmt))
    }

    fn check_scalar_pair_binding(
        &mut self, name: &str, declared: &str, expected: &Ty, mutable: bool, value: &Expr,
    ) -> RsaResult<()> {
        if mutable || self.binding(name).is_some() {
            return Err(self.err(format!("tuple binding `{name}` must be a fresh local")));
        }
        if !self.cx.is_scalar_pair_binding(self.cur, name) {
            return Err(self.err(format!("tuple binding `{name}` conflicts with a source item or target name")));
        }
        if !self.cx.is_source_scalar(self.cur, declared) {
            return Err(self.err(format!("tuple binding type `{declared}` is not an unshadowed source primitive")));
        }
        self.walk_expr(value)?;
        self.check_scalar_block_value(value, expected)
    }

    fn check_scalar_statement_scope(&mut self, stmts: &[Stmt]) -> RsaResult<()> {
        self.push_scope();
        let result = (|| {
            for stmt in stmts {
                match stmt {
                    Stmt::Let { .. } => self.check_scalar_block_binding(stmt)?,
                    Stmt::Expr(e @ Expr::BuiltinPrint { name, .. }) if name == "println" => {
                        self.walk_expr(e)?;
                    }
                    _ => return Err(self.err("invalid checked scalar statement block".into())),
                }
            }
            Ok(())
        })();
        self.pop_scope();
        result
    }

    fn check_scalar_block(
        &mut self,
        declared: &str,
        expected: &Ty,
        setup: &[Stmt],
        tail: &Expr,
    ) -> RsaResult<()> {
        if !self.cx.is_source_scalar(self.cur, declared)
            || !matches!(expected, Ty::Bool | Ty::Int("i32" | "i64" | "u32"))
        {
            return Err(self.err(format!(
                "scalar block result type `{declared}` is not an unshadowed source primitive"
            )));
        }
        self.push_scope();
        let result = (|| {
            for stmt in setup {
                self.check_scalar_block_binding(stmt)?;
            }
            self.walk_expr(tail)?;
            self.check_scalar_block_value(tail, expected)
        })();
        self.pop_scope();
        result
    }

    fn check_scalar_if_value(
        &mut self, declared: &str, expected: &Ty, value: &Expr,
    ) -> RsaResult<()> {
        if let Some((setup, tail)) = scalar_block_parts(value) {
            self.check_scalar_block(declared, expected, setup, tail)
        } else {
            let ty = self.scalar_if_operand(value)?;
            self.check_scalar_operand(value, &ty, expected)
        }
    }

    fn check_scalar_if_init(
        &mut self,
        declared: &str,
        expected: &Ty,
        parts: ScalarIfInit<'_>,
    ) -> RsaResult<()> {
        if !self.cx.is_source_scalar(self.cur, declared)
            || !matches!(expected, Ty::Bool | Ty::Int("i32" | "i64" | "u32"))
        {
            return Err(self.err(format!(
                "scalar if initializer type `{declared}` is not an unshadowed source primitive"
            )));
        }
        for (cond, value) in parts.branches {
            self.check_scalar_if_condition(cond)?;
            self.check_scalar_if_value(declared, expected, value)?;
        }
        self.check_scalar_if_value(declared, expected, parts.fallback)
    }

    fn check_scalar_match_init(
        &mut self,
        declared: &str,
        expected: &Ty,
        arms: &[MatchArm],
    ) -> RsaResult<()> {
        if !self.cx.is_source_scalar(self.cur, declared)
            || !matches!(expected, Ty::Bool | Ty::Int("i32" | "i64" | "u32"))
        {
            return Err(self.err(format!(
                "scalar match initializer type `{declared}` is not an unshadowed source primitive"
            )));
        }
        for arm in arms {
            let value = arm.tail.as_ref()
                .ok_or_else(|| self.err("missing scalar match arm value".into()))?;
            if let Some((setup, tail)) = scalar_block_parts(value) {
                self.check_scalar_block(declared, expected, setup, tail)?;
                continue;
            }
            let actual = self.scalar_initializer_atom(value, "match")?;
            if scalar_int_literal(value).is_some() && scalar_int_literal_value(value).is_none() {
                return Err(self.err("invalid scalar match arm integer literal".into()));
            }
            self.check_scalar_operand(value, &actual, expected)?;
        }
        Ok(())
    }

    fn is_match_assignment_scalar(&self, ty: &Ty) -> bool {
        match ty {
            Ty::Bool => self.cx.is_source_scalar(self.cur, "bool"),
            Ty::Int(name @ ("i32" | "i64" | "u32")) => self.cx.is_source_scalar(self.cur, name),
            _ => false,
        }
    }

    fn match_assignment_atom(&self, expr: &Expr) -> RsaResult<Ty> {
        match expr {
            Expr::Path(name) if name != "_" && !name.contains("::") => {
                if let Some(local) = self.binding(name) {
                    if local.initialized && self.is_match_assignment_scalar(&local.ty) {
                        return Ok(local.ty.clone());
                    }
                }
                return Err(self.err(format!("`{name}` is not a proven scalar local with an initial value in this match arm")));
            }
            Expr::Bool(_) => return Ok(Ty::Bool),
            _ => {}
        }
        if scalar_int_literal(expr).is_some() {
            let n = scalar_int_literal_value(expr)
                .ok_or_else(|| self.err("invalid integer match assignment literal".into()))?;
            if n < -(i64::MAX as i128) || n > i64::MAX as i128 {
                return Err(self.err(
                    "integer match assignment literal exceeds the target's signed literal magnitude".into(),
                ));
            }
            let ty = self.infer(expr);
            if matches!(ty, Ty::IntLit { value: Some(_) }) || self.is_match_assignment_scalar(&ty) {
                return Ok(ty);
            }
        }
        Err(self.err("integer match arm assignments need pure scalar operands (literals or proven locals)".into()))
    }

    fn check_match_assignment(&self, target: &AssignTarget, value: &Expr) -> RsaResult<()> {
        let AssignTarget::Path(name) = target else {
            return Err(self.err("integer match arm assignments need a bare local target".into()));
        };
        let local = self.binding(name)
            .filter(|local| local.initialized && self.is_match_assignment_scalar(&local.ty))
            .ok_or_else(|| self.err(format!(
                "assignment target `{name}` is not a proven scalar local with an initial value"
            )))?;
        let expected = &local.ty;
        if !local.mutable {
            return Err(self.err(format!("cannot assign to immutable local `{name}` (rustc E0384)")));
        }
        if let Expr::Binary(op, left, right) = value {
            let l = self.match_assignment_atom(left)?;
            let r = self.match_assignment_atom(right)?;
            match op.as_str() {
                "+" if matches!(expected, Ty::Int(_)) => {
                    self.check_scalar_operand(left, &l, expected)?;
                    self.check_scalar_operand(right, &r, expected)
                }
                "==" | "!=" | "<" | ">" | "<=" | ">=" => {
                    check_compat(&Ty::Bool, expected).map_err(|m| self.err(m))?;
                    if matches!((&l, &r), (Ty::Bool, Ty::Bool)) && !matches!(op.as_str(), "==" | "!=") {
                        return Err(self.err("integer match arm assignment comparisons of bool support `==` or `!=`".into()));
                    }
                    self.check_scalar_comparison(left, right, &l, &r)
                }
                _ => Err(self.err("integer match arm assignments need a scalar atom, addition or comparison".into())),
            }
        } else {
            let ty = self.match_assignment_atom(value)?;
            self.check_scalar_operand(value, &ty, expected)
        }
    }

    /// `let` with no annotation whose initializer is an integer
    /// literal: rustc defaults it to `i32`, so range-check it.
    fn check_unannotated_lit(&self, e: &Expr) -> RsaResult<()> {
        if let Ty::IntLit { .. } = self.infer(e) {
            check_compat(&self.infer(e), &Ty::Int("i32")).map_err(|m| self.err(m))?;
        }
        Ok(())
    }

    /// Element type of a `for` iterable expression.
    fn for_var_ty(&self, iter: &Expr) -> Ty {
        match iter {
            Expr::Range(l, r) => {
                let lt = self.infer(l);
                let rt = self.infer(r);
                match (&lt, &rt) {
                    (Ty::Int(t), _) => Ty::Int(*t),
                    (_, Ty::Int(t)) => Ty::Int(*t),
                    (Ty::IntLit { .. }, _) | (_, Ty::IntLit { .. }) => Ty::Int("i32"),
                    _ => Ty::Unknown,
                }
            }
            _ => match self.infer(iter) {
                Ty::Vec(t) | Ty::Array(t) => (*t).clone(),
                Ty::Iter => Ty::Ref {
                    mutable: false,
                    inner: Box::new(Ty::Str),
                },
                _ => Ty::Unknown,
            },
        }
    }

    fn check_for_iterable(&self, iter: &Expr) -> RsaResult<()> {
        if let Expr::Range(start, end) = iter {
            let start_ty = self.infer(start);
            let end_ty = self.infer(end);
            // In the existing integer range slice the two bounds must
            // unify. A literal can adapt; a concrete width cannot.
            if let (Ty::Int(_) | Ty::IntLit { .. }, Ty::Int(_) | Ty::IntLit { .. }) =
                (&start_ty, &end_ty)
            {
                let (actual, expected) = if matches!(start_ty, Ty::IntLit { .. }) {
                    (&start_ty, &end_ty)
                } else {
                    (&end_ty, &start_ty)
                };
                check_compat(actual, expected).map_err(|m| self.err(m))?;
            }
        } else {
            let ty = self.infer(iter);
            // A path is not evidence of a Vec. Reject only types that
            // definitely cannot implement IntoIterator in Rust here;
            // leave other types and the established subset to lowering.
            if matches!(ty, Ty::Int(_) | Ty::IntLit { .. } | Ty::Bool | Ty::Char | Ty::Unit) {
                return Err(self.err(format!(
                    "`{}` is not an iterator (rustc E0277)",
                    ty_display(&ty)
                )));
            }
        }
        Ok(())
    }

    fn check_inclusive_for(&mut self, var: &str, iter: &Expr) -> RsaResult<()> {
        let Expr::Range(start, end) = iter else {
            return Err(self.err("inclusive for range needs exactly two bounds".into()));
        };
        if var != "_" && !self.cx.is_scalar_block_binding(self.cur, var) {
            return Err(self.err(format!("inclusive for binding `{var}` conflicts with a source item")));
        }
        for bound in [start, end] {
            // The generic literal walk checks a suffixed magnitude
            // before its unary minus. In this exact source shape Rust
            // spells i32::MIN with one extra unit of magnitude.
            let signed_min = matches!(self.infer(bound), Ty::Int("i32"))
                && scalar_int_literal_value(bound) == Some(i128::from(i32::MIN));
            if !signed_min {
                self.walk_expr(bound)?;
            }
        }
        let endpoint_ty = |expr: &Expr| match expr {
            Expr::Path(name) if name != "_" && !name.contains("::") => self.binding(name)
                .filter(|local| local.initialized)
                .map(|local| local.ty.clone())
                .ok_or_else(|| self.err(format!(
                    "`{name}` is not a proven initialized inclusive for endpoint"
                ))),
            Expr::Call { .. } => self.scalar_initializer_atom(expr, "inclusive for"),
            Expr::Bool(_) => Ok(Ty::Bool),
            _ if scalar_int_literal(expr).is_some() => Ok(self.infer(expr)),
            _ => Err(self.err(
                "inclusive for endpoint needs an i32 literal, initialized local, or known zero-argument function".into()
            )),
        };
        let lo = endpoint_ty(start)?;
        let hi = endpoint_ty(end)?;
        let (actual, expected) = if matches!(lo, Ty::IntLit { .. }) {
            (&lo, &hi)
        } else {
            (&hi, &lo)
        };
        check_compat(actual, expected).map_err(|m| self.err(m))?;
        if matches!((&lo, &hi), (Ty::Bool, Ty::Bool)) {
            return Err(self.err(
                "boolean endpoints do not implement the step operation (rustc E0277)".into()
            ));
        }
        if !self.cx.is_source_scalar(self.cur, "i32")
            || ![&lo, &hi].iter().all(|t| matches!(t, Ty::Int("i32") | Ty::IntLit { .. }))
        {
            return Err(self.err("inclusive for range currently supports only i32 endpoints".into()));
        }
        for (expr, ty) in [(start, lo), (end, hi)] {
            if scalar_int_literal(expr).is_some() {
                let n = scalar_int_literal_value(expr)
                    .ok_or_else(|| self.err("invalid inclusive for integer literal".into()))?;
                // Explicitly suffixed bounds also need the numeric check.
                i32::try_from(n).map_err(|_| self.err("literal out of range for `i32`".into()))?;
            } else if !matches!(ty, Ty::Int("i32")) {
                // An unconstrained local is not a contextual literal,
                // and we do not infer its width from the loop.
                return Err(self.err("inclusive for endpoint needs a proven i32 type".into()));
            }
        }
        Ok(())
    }

    fn walk_stmts(&mut self, stmts: &[Stmt]) -> RsaResult<()> {
        self.walk_stmt_list(stmts, false)
    }

    fn walk_stmt_list(&mut self, stmts: &[Stmt], integer_statement_arm: bool) -> RsaResult<()> {
        for s in stmts {
            match s {
                Stmt::Let {
                    name,
                    ty,
                    init,
                    mutable,
                } => {
                    // The initializer refers to the outer binding of
                    // the same name (shadowing), so it is walked
                    // before the new binding is declared.
                    if let Some(local) = self.fixed_scalar_local.filter(|local| &local.name == name) {
                        // Independently prove all source elements in
                        // the declaration scope before introducing the
                        // aggregate binding or compiler storage.
                        let elements = local.initialized_elements(*mutable, ty.as_deref(), init.as_ref())?;
                        for element in elements {
                            self.check_scalar_block_value(element, &Ty::Int("i32"))?;
                        }
                    }
                    if let Some(e) = init {
                        if matches!(e, Expr::Field { recv, name }
                            if self.fixed_scalar_local.and_then(|local| local.tuple_field(recv, name)).is_some())
                            && (!crate::parser::ordinary_scalar_binding(name) || self.binding(name).is_some()
                                || !self.cx.is_scalar_pair_binding(self.cur, name))
                        {
                            return Err(self.err(format!("fixed local tuple read result `{name}` needs a fresh local")));
                        }
                        if matches!(e, Expr::BuiltinPrint { name, .. } if name == SCALAR_LITERAL_ARRAY_READ)
                            && (self.binding(name).is_some() || !self.cx.is_scalar_pair_binding(self.cur, name))
                        {
                            // The result's source binding is not one
                            // of the hygienic internal element locals.
                            // Do not widen the target's lexical shadow
                            // rules just to emit this new initializer.
                            return Err(self.err(format!("direct array read result `{name}` needs a fresh local")));
                        }
                        let scalar_block = scalar_block_parts(e);
                        let pair_read = scalar_pair_read(e);
                        if scalar_block.is_none() && pair_read.is_none() {
                            self.walk_expr(e)?;
                        }
                        if self.ordered_named_locals.is_some_and(|names| names.contains(name)) {
                            // The complete original literal passed the
                            // ordinary nominal/field checks. Staging
                            // additionally needs actual contextual i32
                            // evaluation, never the general Unknown fallback.
                            let fields = self.cx.reversed_i32_named_fields(self.cur, ty.as_deref(), e)
                                .ok_or_else(|| self.err("ordered struct local lost its source fields".into()))?;
                            for (_, value) in fields {
                                self.check_scalar_block_value(value, &Ty::Int("i32")).map_err(|error| {
                                    self.err(format!("ordered struct fields need checked i32 values: {}", error.message))
                                })?;
                            }
                        }
                        let unit_enum = if *mutable { None } else {
                            self.unit_enum_initializer(e, ty.as_deref())
                        };
                        let scalar_option_i32 = !*mutable
                            && self.scalar_option_i32_initializer(ty.as_deref(), e);
                        match ty {
                            Some(t) => {
                                let ann = parse_ty_str(t, self.cur, self.cx);
                                if let Some((setup, tail)) = scalar_block {
                                    self.check_scalar_block(t, &ann, setup, tail)?;
                                } else if let Some(value) = pair_read {
                                    self.check_scalar_pair_binding(name, t, &ann, *mutable, value)?;
                                } else if let Some(parts) = scalar_if_init_parts(e) {
                                    self.check_scalar_if_init(t, &ann, parts)?;
                                } else if let Some((_, arms)) = scalar_match_init_parts(e) {
                                    self.check_scalar_match_init(t, &ann, arms)?;
                                } else {
                                    self.check_against(e, &ann)?;
                                }
                                self.declare_binding(name.clone(), ann, *mutable, true);
                            }
                            None => {
                                if scalar_block.is_some() {
                                    return Err(self.err("scalar block needs a result type annotation".into()));
                                }
                                if pair_read.is_some() {
                                    return Err(self.err("tuple binding needs an explicit scalar type".into()));
                                }
                                self.check_unannotated_lit(e)?;
                                self.declare_binding(name.clone(), self.infer(e), *mutable, true);
                            }
                        }
                        self.set_unit_enum(name, unit_enum);
                        if let Some(local) = self.scopes.last_mut().and_then(|scope| scope.get_mut(name)) {
                            local.scalar_option_i32 = scalar_option_i32;
                        }
                        // Cluster 4: record whether this binding
                        // holds the constant zero (for `/` / `%`).
                        // The initializer refers to the OUTER binding
                        // of the same name, so this runs after
                        // `declare` but reads the outer fact: the
                        // zero maps do not gain the new binding
                        // until this call.
                        let z = self.is_const_zero(e);
                        self.set_zero(name, z);
                    } else if let Some(t) = ty {
                        self.declare_binding(name.clone(), parse_ty_str(t, self.cur, self.cx), *mutable, false);
                        self.set_zero(name, false);
                    } else {
                        self.declare_binding(name.clone(), Ty::Unknown, *mutable, false);
                        self.set_zero(name, false);
                    }
                }
                Stmt::Return(e) => {
                    if let Some(e) = e {
                        let ret = self.ret_ty.clone();
                        if let Some((setup, tail)) = scalar_block_parts(e) {
                            // The contextual source result, not a
                            // mapped SLA scalar or inferred block
                            // type, governs this lexical block.
                            let Some(declared) = self.declared_ret.clone() else {
                                return Err(self.err("scalar function tail block needs a declared primitive return type".into()));
                            };
                            self.check_scalar_block(&declared, &ret, setup, tail)?;
                        } else {
                            self.walk_expr(e)?;
                            self.check_against(e, &ret)?;
                        }
                    } else if !matches!(self.ret_ty, Ty::Unit) {
                        return Err(self.err(format!(
                            "mismatched types: expected `{}`, found `()` (rustc E0308)",
                            ty_display(&self.ret_ty)
                        )));
                    }
                }
                Stmt::Expr(e) => {
                    if let Some(stmts) = scalar_statement_scope_stmts(e) {
                        self.check_scalar_statement_scope(stmts)?;
                    } else {
                        self.walk_expr(e)?;
                    }
                }
                Stmt::Assign { target, value } => {
                    if integer_statement_arm {
                        self.check_match_assignment(target, value)?;
                    }
                    self.walk_expr(value)?;
                    self.walk_target(target)?;
                    if let AssignTarget::Path(n) = target {
                        if self.binding(n).is_some_and(|binding| binding.inclusive_index) {
                            return Err(self.err(format!(
                                "cannot assign to immutable inclusive for binding `{n}` (rustc E0384)"
                            )));
                        }
                        // Cluster 4: the assigned value decides the
                        // new zero fact (`d = 0` re-arms it,
                        // `d = 2` clears it). This runs after the
                        // value walk, so a `10 / d` inside the value
                        // still sees the old fact.
                        let z = self.is_const_zero(value);
                        self.set_zero(n, z);
                    }
                    if let AssignTarget::Field { recv, name } = target {
                        let owner = self.infer(recv);
                        if let Ty::Named { name: owner, def_mod } = strip_ref(&owner) {
                            let context = def_mod.as_deref().unwrap_or(self.cur);
                            let expected = self.struct_member_type(owner, name, context, true);
                            self.check_field_value(owner, name, value, &expected)?;
                        } else {
                            self.check_against(value, &self.target_ty(target))?;
                        }
                    } else {
                        self.check_against(value, &self.target_ty(target))?;
                    }
                }
                Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
            }
        }
        Ok(())
    }

    fn target_ty(&self, t: &AssignTarget) -> Ty {
        match t {
            AssignTarget::Path(n) => self.lookup(n),
            AssignTarget::Field { recv, name } => {
                let rt = self.infer(recv);
                self.field_ty(&rt, name)
            }
            AssignTarget::Index { recv, .. } => {
                let rt = self.infer(recv);
                self.elem_ty(&rt)
            }
            AssignTarget::Deref(inner) => match self.infer(inner) {
                Ty::Ref { inner: t, .. } => (*t).clone(),
                _ => Ty::Unknown,
            },
        }
    }

    fn walk_target(&mut self, t: &AssignTarget) -> RsaResult<()> {
        match t {
            AssignTarget::Path(name) => {
                // The name-use walker counts reads, not bare write
                // targets. Protect certified names even in earlier,
                // nested or unexecuted statements.
                if let Some(local) = self.fixed_scalar_local.filter(|local| local.forbids_write(name)) {
                    return Err(self.err(format!(
                        "{} or protected storage `{name}` may not be assigned", local.kind_description()
                    )));
                }
                if self.f64_locals.is_some_and(|locals| locals.value(name).is_some()) {
                    return Err(self.err(format!("checked f64 local '{name}' may not be assigned")));
                }
                if self.local_item_call.is_some_and(|call| call.forbids_write(name)) {
                    return Err(self.err(format!("local function item call does not permit assignment to `{name}`")));
                }
                Ok(())
            }
            AssignTarget::Field { recv, .. } => self.walk_expr(recv),
            AssignTarget::Index { recv, idx } => {
                self.walk_expr(recv)?;
                self.walk_expr(idx)
            }
            AssignTarget::Deref(inner) => self.walk_expr(inner),
        }
    }

    /// Check call arguments against a callee's parameter types
    /// (parsed in the callee's module). Arity mismatches are left
    /// to lowering (E0061 is out of scope).
    fn check_call_args(&self, args: &[Expr], params: &[Ty]) -> RsaResult<()> {
        for (arg, param) in args.iter().zip(params.iter()) {
            self.check_against(arg, param)?;
        }
        Ok(())
    }

    /// Check the arguments of a plain call `p(...)`.
    fn check_call(&self, p: &str, args: &[Expr]) -> RsaResult<()> {
        match p {
            "Some" | "None" | "Ok" | "Err" => return Ok(()),
            "String::from" => {
                if let Some(a) = args.first() {
                    // `From<T> for T`: a `String` argument is the
                    // identity conversion (rustc accepts
                    // `String::from(s)` for `s: String`, cluster 3);
                    // anything else must be `&str`.
                    if matches!(self.infer(a), Ty::String) {
                        return Ok(());
                    }
                    return self.check_against(
                        a,
                        &Ty::Ref {
                            mutable: false,
                            inner: Box::new(Ty::Str),
                        },
                    );
                }
                return Ok(());
            }
            "String::new" | "Vec::new" => return Ok(()),
            _ => {}
        }
        if let Some((true, fields)) = self.source_struct_fields(p, self.cur) {
            // Leave constructor arity to the existing shape diagnostic.
            if args.len() == fields.len() {
                for (arg, (field, expected)) in args.iter().zip(&fields) {
                    self.check_field_value(p, field, arg, expected)?;
                }
            }
            return Ok(());
        }
        // Enum-variant constructor (`Shape::Circle(r)`): the payload
        // types are the parameter types.
        if let Some((ty, variant)) = p.rsplit_once("::") {
            if self.cx.is_struct_or_enum(self.cur, ty) {
                let base = norm_ty(ty);
                if let Some(vs) = self.cx.enum_variants(self.cur, &base) {
                    if let Some((_, payload)) = vs.into_iter().find(|(n, _)| n == variant) {
                        let params: Vec<Ty> = payload
                            .iter()
                            .map(|s| parse_ty_str(s, self.cur, self.cx))
                            .collect();
                        return self.check_call_args(args, &params);
                    }
                }
            }
        }
        if let Some((params, _)) = self.cx.fn_sig(self.cur, p) {
            let callee_mod = self
                .cx
                .item_module(self.cur, p)
                .unwrap_or_else(|| self.cur.to_vec());
            let params: Vec<Ty> = params
                .iter()
                .map(|s| parse_ty_str(s, &callee_mod, self.cx))
                .collect();
            return self.check_call_args(args, &params);
        }
        Ok(())
    }

    fn check_method_args(&self, recv: &Expr, name: &str, args: &[Expr]) -> RsaResult<()> {
        match name {
            "push" => {
                if let Some(a) = args.first() {
                    let elem = self.elem_ty(&self.infer(recv));
                    if !matches!(elem, Ty::Unknown) {
                        return self.check_against(a, &elem);
                    }
                }
            }
            "push_str" => {
                if let Some(a) = args.first() {
                    return self.check_against(
                        a,
                        &Ty::Ref {
                            mutable: false,
                            inner: Box::new(Ty::Str),
                        },
                    );
                }
            }
            "remove" | "get" => {
                if let Some(a) = args.first() {
                    return self.check_against(a, &Ty::Int("usize"));
                }
            }
            "unwrap_or" => {
                if let Some(a) = args.first() {
                    let payload = match self.infer(recv) {
                        Ty::Option(t) => (*t).clone(),
                        Ty::Result(t, _) => (*t).clone(),
                        _ => Ty::Unknown,
                    };
                    if !matches!(payload, Ty::Unknown) {
                        return self.check_against(a, &payload);
                    }
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn check_binary(&self, op: &str, l: &Expr, r: &Expr) -> RsaResult<()> {
        let lt = self.infer(l);
        let rt = self.infer(r);
        match op {
            "&&" | "||" => {
                check_compat(&lt, &Ty::Bool).map_err(|m| self.err(m))?;
                check_compat(&rt, &Ty::Bool).map_err(|m| self.err(m))?;
                Ok(())
            }
            "==" | "!=" | "<" | ">" | "<=" | ">=" => {
                // `String == &str` (either order) is legal.
                let str_mix = matches!(
                    (&lt, &rt),
                    (Ty::String, Ty::Ref { inner, .. })
                        | (Ty::Ref { inner, .. }, Ty::String)
                        if matches!(inner.as_ref(), Ty::Str)
                );
                if str_mix {
                    return Ok(());
                }
                if matches!(lt, Ty::IntLit { .. }) {
                    check_compat(&lt, &rt).map_err(|m| self.err(m))
                } else if matches!(rt, Ty::IntLit { .. }) {
                    check_compat(&rt, &lt).map_err(|m| self.err(m))
                } else {
                    check_compat(&lt, &rt).map_err(|m| self.err(m))
                }
            }
            "+" | "-" | "*" | "/" | "%" => {
                // S03: `String + String` lowers verbatim as an
                // SLA-side extension; `&str + &str` is likewise not
                // checked here.
                if op == "+" {
                    let lstr = matches!(strip_ref(&lt), Ty::String | Ty::Str);
                    let rstr = matches!(strip_ref(&rt), Ty::String | Ty::Str);
                    if lstr || rstr {
                        return Ok(());
                    }
                }
                self.check_int_operands(&lt, &rt)?;
                // Cluster 4: a constant-zero divisor is
                // unconditional-panic in rustc (deny by default) —
                // `10 / 0`, `10 / d` with `let d = 0`, `10 / (1 - 1)`.
                // The type check runs first so a mistyped division
                // still reports E0308, as rustc does.
                if !self.in_skipped_short_rhs && (op == "/" || op == "%") && self.is_const_zero(r) {
                    let what = if op == "/" {
                        "attempt to divide by zero"
                    } else {
                        "attempt to calculate the remainder with a divisor of zero"
                    };
                    return Err(self.err(format!(
                        "{what} (rustc: this operation will panic at runtime)"
                    )));
                }
                Ok(())
            }
            "<<" | ">>" => {
                for t in [&lt, &rt] {
                    if !matches!(t, Ty::Unknown | Ty::Int(_) | Ty::IntLit { .. }) {
                        return Err(self.err(format!(
                            "mismatched types: expected an integer type, found `{}` (rustc E0308)",
                            ty_display(t)
                        )));
                    }
                }
                Ok(())
            }
            "&" | "|" | "^" => {
                if matches!(lt, Ty::Bool) && matches!(rt, Ty::Bool) {
                    return Ok(());
                }
                self.check_int_operands(&lt, &rt)
            }
            _ => Ok(()),
        }
    }

    /// Both operands must be integer types (literals adapt, and are
    /// range-checked against the concrete side). Non-integer sides
    /// are E0308.
    fn check_int_operands(&self, lt: &Ty, rt: &Ty) -> RsaResult<()> {
        let intish = |t: &Ty| matches!(t, Ty::Unknown | Ty::Int(_) | Ty::IntLit { .. });
        if !intish(lt) || !intish(rt) {
            let bad = if !intish(lt) { lt } else { rt };
            return Err(self.err(format!(
                "mismatched types: expected an integer type, found `{}` (rustc E0308)",
                ty_display(bad)
            )));
        }
        if matches!(lt, Ty::IntLit { .. }) {
            check_compat(lt, rt).map_err(|m| self.err(m))?;
        } else if matches!(rt, Ty::IntLit { .. }) {
            check_compat(rt, lt).map_err(|m| self.err(m))?;
        } else if let (Ty::Int(a), Ty::Int(b)) = (lt, rt) {
            if a != b {
                return Err(self.err(e0308(rt, lt)));
            }
        }
        Ok(())
    }

    fn check_index(&self, recv: &Expr, idx: &Expr) -> RsaResult<()> {
        let rt = strip_ref(&self.infer(recv)).clone();
        if !matches!(rt, Ty::Vec(_) | Ty::Array(_)) {
            // A `String` receiver is the N01 negative (lowers
            // verbatim); anything else is not a typecheck claim.
            return Ok(());
        }
        let it = self.infer(idx);
        match &it {
            Ty::Unknown => Ok(()),
            Ty::IntLit { .. } => {
                check_compat(&it, &Ty::Int("usize")).map_err(|m| self.err(m))
            }
            Ty::Int("usize") => Ok(()),
            _ => Err(self.err(format!(
                "the type `{}` cannot be indexed by `{}` (rustc E0277)",
                ty_display(&rt),
                ty_display(&it)
            ))),
        }
    }

    fn with_skipped_short_rhs(
        &mut self, check: impl FnOnce(&mut Self) -> RsaResult<()>,
    ) -> RsaResult<()> {
        let before = self.zero.clone();
        let nested = std::mem::replace(&mut self.in_skipped_short_rhs, true);
        let result = check(self);
        self.in_skipped_short_rhs = nested;
        // Analysis of an unexecuted operand cannot change facts at the
        // join, but its ordinary source type errors must still propagate.
        self.zero = before;
        result
    }

    fn check_lazy_block_lhs(&self, e: &Expr) -> RsaResult<()> {
        self.check_against(e, &Ty::Bool)?;
        match e {
            Expr::Bool(_) | Expr::Path(_) | Expr::Call { .. } => {
                let ty = self.scalar_block_operand(e)?;
                self.check_scalar_operand(e, &ty, &Ty::Bool)
            }
            Expr::Unary(op, x) if op == "!" => self.check_lazy_block_lhs(x),
            Expr::Binary(op, l, r) if matches!(op.as_str(), "&&" | "||") => {
                // A nested checked RHS was already validated by the
                // ordinary left-expression walk. Do not repeat it.
                if scalar_block_parts(r).is_some() {
                    return Ok(());
                }
                self.check_lazy_block_lhs(l)?;
                self.check_lazy_block_lhs(r)
            }
            Expr::Binary(op, ..) if matches!(op.as_str(), "==" | "!=" | "<" | ">" | "<=" | ">=") => {
                self.check_scalar_block_value(e, &Ty::Bool)
            }
            _ => Err(self.err("Boolean RHS block needs a checked scalar left operand".into())),
        }
    }

    /// E0616: a field read on a struct defined in another module.
    /// `cur` is the accessing fn's module; a struct's private
    /// fields are visible in its defining module and descendants.
    fn check_field_vis(&self, recv: &Expr, name: &str) -> RsaResult<()> {
        let rt = strip_ref(&self.infer(recv)).clone();
        let Ty::Named {
            name: struct_name,
            def_mod,
        } = &rt
        else {
            return Ok(());
        };
        let Some(def) = def_mod else {
            return Ok(());
        };
        // Tuple-struct synthetic fields live with the struct; the
        // same visibility rule applies.
        if self.cur.len() < def.len() || self.cur[..def.len()] != def[..] {
            return Err(self.err(format!(
                "field `{name}` of struct `{struct_name}` is private (rustc E0616)"
            )));
        }
        Ok(())
    }

    fn check_unit_if_let(&self, scrutinee: &Expr, arms: &[MatchArm]) -> RsaResult<()> {
        let [matched, otherwise] = arms else {
            return Err(self.err("invalid if-let arm structure".into()));
        };
        let Pattern::Variant { path, bindings } = &matched.pattern else {
            return Err(self.err("invalid if-let variant pattern".into()));
        };
        if !bindings.is_empty() || !matches!(otherwise.pattern, Pattern::Wildcard)
            || matched.tail.is_some() || otherwise.tail.is_some()
        {
            return Err(self.err("if let needs a unit pattern and statement arms".into()));
        }
        let Some((ty, variant)) = path.rsplit_once("::") else {
            return Err(self.err("if let needs a qualified unit variant".into()));
        };
        let source = self.cx.source_unit_enum(self.cur, ty)?;
        if !source.variants().any(|v| v == variant) {
            return Err(self.err(format!("enum `{ty}` has no unit variant `{variant}` (rustc E0599)")));
        }
        let unproved = || self.err(
            "if let needs an initialized immutable local with a proven unit enum".into()
        );
        let Expr::Path(name) = scrutinee else {
            return Err(unproved());
        };
        let actual = self.binding(name).and_then(|local| local.unit_enum.as_ref()).ok_or_else(unproved)?;
        if *actual != source.identity {
            let qualified = |(module, name): &(Vec<String>, String)| {
                if module.is_empty() { name.clone() } else { format!("{}::{name}", module.join("::")) }
            };
            return Err(self.err(format!(
                "if let expected enum `{}`, found pattern of `{}` (rustc E0308)",
                qualified(actual), qualified(&source.identity),
            )));
        }
        Ok(())
    }

    fn check_scalar_option_if_let(&self, scrutinee: &Expr, arms: &[MatchArm]) -> RsaResult<()> {
        if !self.cx.is_source_scalar_option(self.cur)
            || ["Some", "None"].iter().any(|p| self.binding(p).is_some())
        {
            return Err(self.err(concat!(
                "if let needs either a qualified unit variant or the unshadowed prelude Option<i32> ",
                "and Some/None constructors"
            ).into()));
        }
        let Expr::Path(name) = scrutinee else {
            return Err(self.err("scalar Option if let needs a bare local".into()));
        };
        if !self.binding(name).is_some_and(|local| local.scalar_option_i32)
            || !self.cx.is_scalar_pair_binding(self.cur, name)
        {
            return Err(self.err(concat!(
                "scalar Option if let needs an explicitly typed immutable local ",
                "initialized by prelude Some(i32) or None"
            ).into()));
        }
        let [matched, fallback] = arms else {
            return Err(self.err("invalid scalar Option if let arms".into()));
        };
        let variant = |arm: &MatchArm| match (&arm.pattern, &arm.tail) {
            (Pattern::Variant { path, bindings }, None) if path == "Some" && bindings.len() == 1 => Some(true),
            (Pattern::Variant { path, bindings }, None) if path == "None" && bindings.is_empty() => Some(false),
            _ => None,
        };
        if !matches!((variant(matched), variant(fallback)), (Some(true), Some(false)) | (Some(false), Some(true))) {
            return Err(self.err("invalid scalar Option if let variants".into()));
        }
        for arm in arms {
            if let Pattern::Variant { bindings, .. } = &arm.pattern {
                for fresh in bindings {
                    let source = scalar_block_binding_source(fresh)
                        .ok_or_else(|| self.err("invalid hygienic Option binding".into()))?;
                    if source != "_" && !self.cx.is_scalar_pair_binding(self.cur, source) {
                        return Err(self.err(format!("Option binding `{source}` conflicts with a source item")));
                    }
                }
            }
        }
        Ok(())
    }

    fn check_scalar_option_arm(&mut self, stmts: &[Stmt]) -> RsaResult<()> {
        for stmt in stmts {
            match stmt {
                Stmt::Let { .. } => self.check_scalar_block_binding(stmt)?,
                Stmt::Expr(print @ Expr::BuiltinPrint { name, args }) if name == "println" => {
                    // The formatter proved plain ordered positional
                    // holes before rewriting. Inspect the retained
                    // source operands with the real arm's lexical scope.
                    let [Expr::Str(_), Expr::BuiltinPrint { name, args: fields }] = args.as_slice()
                        else { return Err(self.err("invalid checked Option println!".into())); };
                    let [Expr::Str(_), operands @ ..] = fields.as_slice()
                        else { return Err(self.err("invalid checked Option println! format".into())); };
                    if name != "format" {
                        return Err(self.err("invalid checked Option println! format".into()));
                    }
                    for operand in operands {
                        if !matches!(operand, Expr::Str(_)) {
                            let actual = self.scalar_block_operand(operand)?;
                            if matches!(actual, Ty::IntLit { .. }) {
                                self.check_scalar_operand(operand, &actual, &Ty::Int("i32"))?;
                            }
                        }
                    }
                    self.walk_expr(print)?;
                }
                _ => return Err(self.err("invalid checked scalar Option if let statement".into())),
            }
        }
        Ok(())
    }

    fn walk_match(
        &mut self,
        scrutinee: &Expr,
        arms: &[MatchArm],
        value_match: bool,
    ) -> RsaResult<()> {
        self.walk_expr(scrutinee)?;
        let if_let = arms.first().and_then(|arm| arm.if_let);
        match if_let {
            Some(IfLetKind::UnitEnum) => self.check_unit_if_let(scrutinee, arms)?,
            Some(IfLetKind::ScalarOption) => self.check_scalar_option_if_let(scrutinee, arms)?,
            None => {}
        }
        let st = self.infer(scrutinee);
        let integer_match = has_i32_match_patterns(arms);
        // Cluster 4: each arm starts from the same zero
        // facts, and only facts true at the end of EVERY
        // arm survive (exactly one arm runs).
        let before = self.zero.clone();
        let mut merged: Option<Vec<HashMap<String, bool>>> = None;
        for arm in arms {
            self.zero = before.clone();
            self.push_scope();
            if let Pattern::Variant { path, bindings } = &arm.pattern {
                let variant = path.rsplit("::").next().unwrap_or(path);
                if let Some(payload) = self.variant_payload(&st, variant) {
                    for (b, t) in bindings.iter().zip(payload.iter()) {
                        if b != "_" {
                            self.declare(b.clone(), t.clone());
                        }
                    }
                    // A binding with no payload type is
                    // Unknown (declared so later uses do not
                    // trip on a missing name).
                    for b in bindings.iter().skip(payload.len()) {
                        if b != "_" {
                            self.declare(b.clone(), Ty::Unknown);
                        }
                    }
                } else {
                    for b in bindings {
                        if b != "_" {
                            self.declare(b.clone(), Ty::Unknown);
                        }
                    }
                }
            }
            if if_let == Some(IfLetKind::ScalarOption) {
                self.check_scalar_option_arm(&arm.stmts)?;
            } else {
                self.walk_stmt_list(&arm.stmts, integer_match && !value_match)?;
            }
            if let Some(t) = &arm.tail {
                self.walk_expr(t)?;
            }
            self.pop_scope();
            merged = Some(match merged {
                Some(m) => join_zero(&m, &self.zero),
                None => self.zero.clone(),
            });
        }
        if let Some(m) = merged {
            self.zero = m;
        }
        if integer_match {
            self.check_i32_match(scrutinee, arms, value_match)
        } else {
            self.check_exhaustive(&st, arms)
        }
    }

    fn walk_expr(&mut self, e: &Expr) -> RsaResult<()> {
        if let Some((scrutinee, arms)) = scalar_match_init_parts(e) {
            return self.walk_match(scrutinee, arms, true);
        }
        match e {
            Expr::Int(s) => {
                // A suffixed literal is ill-typed by itself when it
                // does not fit its suffix type (`3000000000i32`).
                let (suffix, value) = parse_int_lit(s);
                if let Some(t) = suffix {
                    if let Some(v) = value {
                        if let Some((lo, hi)) = int_range(t) {
                            if v < lo || v > hi {
                                return Err(self.err(format!(
                                    "literal out of range for `{t}`"
                                )));
                            }
                        }
                    }
                }
                Ok(())
            }
            Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => Ok(()),
            Expr::Call { func, args, .. } => {
                self.walk_expr(func)?;
                for a in args {
                    self.walk_expr(a)?;
                }
                if let Expr::Path(p) = func.as_ref() {
                    self.check_call(p, args)?;
                }
                Ok(())
            }
            Expr::MethodCall { recv, name, args } => {
                self.walk_expr(recv)?;
                for a in args {
                    self.walk_expr(a)?;
                }
                self.check_method_args(recv, name, args)
            }
            Expr::Field { recv, name } => {
                self.walk_expr(recv)?;
                if self.fixed_scalar_local.and_then(|local| local.tuple_field(recv, name)).is_some()
                    && !matches!(self.infer(e), Ty::Int("i32"))
                {
                    return Err(self.err("checked fixed local tuple field needs a source i32 binding".into()));
                }
                self.check_field_vis(recv, name)
            }
            Expr::Index { recv, idx } => {
                self.walk_expr(recv)?;
                self.walk_expr(idx)?;
                self.check_index(recv, idx)
            }
            Expr::Ref { mutable, inner } => {
                // Cluster 4: a `&mut` borrow hands the binding out
                // — its value may change, so any zero knowledge
                // about it ends here.
                if *mutable {
                    if let Expr::Path(n) = inner.as_ref() {
                        self.set_zero(n, false);
                    }
                }
                self.walk_expr(inner)
            }
            Expr::Deref(inner) | Expr::Cast(inner, _) | Expr::Try(inner) => {
                self.walk_expr(inner)
            }
            Expr::Unary(op, inner) => {
                self.walk_expr(inner)?;
                let it = self.infer(inner);
                match op.as_str() {
                    "-" => match &it {
                        Ty::Unknown | Ty::IntLit { .. } => Ok(()),
                        Ty::Int(t) if !is_unsigned_name(t) => Ok(()),
                        _ => Err(self.err(format!(
                            "cannot apply unary operator `-` to type `{}` (rustc E0600)",
                            ty_display(&it)
                        ))),
                    },
                    "!" => match &it {
                        Ty::Bool | Ty::Int(_) | Ty::IntLit { .. } | Ty::Unknown => Ok(()),
                        _ => Err(self.err(format!(
                            "cannot apply unary operator `!` to type `{}` (rustc E0600)",
                            ty_display(&it)
                        ))),
                    },
                    _ => Ok(()),
                }
            }
            Expr::Binary(op, l, r) => {
                self.walk_expr(l)?;
                let skipped = matches!(
                    (op.as_str(), l.as_ref()),
                    ("&&", Expr::Bool(false)) | ("||", Expr::Bool(true))
                );
                if matches!(op.as_str(), "&&" | "||") {
                    if let Some((setup, tail)) = scalar_block_parts(r) {
                        self.check_lazy_block_lhs(l)?;
                        let check = |ck: &mut Self| ck.check_scalar_block("bool", &Ty::Bool, setup, tail);
                        return if skipped { self.with_skipped_short_rhs(check) } else { check(self) };
                    }
                }
                if skipped {
                    self.with_skipped_short_rhs(|ck| ck.walk_expr(r))?;
                } else {
                    self.walk_expr(r)?;
                }
                self.check_binary(op, l, r)
            }
            Expr::Range(l, r) => {
                self.walk_expr(l)?;
                self.walk_expr(r)?;
                // Both-literal bounds default to `i32`.
                let lt = self.infer(l);
                let rt = self.infer(r);
                if matches!(lt, Ty::IntLit { .. }) && matches!(rt, Ty::IntLit { .. }) {
                    check_compat(&lt, &Ty::Int("i32")).map_err(|m| self.err(m))?;
                    check_compat(&rt, &Ty::Int("i32")).map_err(|m| self.err(m))?;
                }
                Ok(())
            }
            Expr::Block(stmts) => {
                self.push_scope();
                let r = self.walk_stmts(stmts);
                self.pop_scope();
                r
            }
            Expr::If { cond, then, els } => {
                self.walk_expr(cond)?;
                let ct = self.infer(cond);
                check_compat(&ct, &Ty::Bool).map_err(|m| self.err(m))?;
                // Cluster 4: zero knowledge is AND-joined across
                // the branches — a local is known-zero after the
                // `if` only if it is zero on every path through it
                // (the `else`-less case also includes the path that
                // skips the `then` block; the `else` case joins the
                // two branch ends only).
                let before = self.zero.clone();
                self.push_scope();
                let r = self.walk_stmts(then);
                self.pop_scope();
                r?;
                let then_end = self.zero.clone();
                let merged = match els {
                    Some(e) => {
                        self.zero = before.clone();
                        self.walk_expr(e)?;
                        join_zero(&then_end, &self.zero)
                    }
                    None => join_zero(&before, &then_end),
                };
                self.zero = merged;
                Ok(())
            }
            Expr::Loop(body) => {
                // Cluster 4: the body may run any number of times
                // and break out early, so only zero facts true both
                // before the loop and at the end of its body survive.
                let before = self.zero.clone();
                self.push_scope();
                let r = self.walk_stmts(body);
                self.pop_scope();
                r?;
                self.zero = join_zero(&before, &self.zero);
                Ok(())
            }
            Expr::While { cond, body } => {
                self.walk_expr(cond)?;
                let ct = self.infer(cond);
                check_compat(&ct, &Ty::Bool).map_err(|m| self.err(m))?;
                // Cluster 4: the body may run zero times — see the
                // `loop` arm.
                let before = self.zero.clone();
                self.push_scope();
                let r = self.walk_stmts(body);
                self.pop_scope();
                r?;
                self.zero = join_zero(&before, &self.zero);
                Ok(())
            }
            Expr::For { var, iter, inclusive, body } => {
                let vt = if *inclusive {
                    self.check_inclusive_for(var, iter)?;
                    Ty::Int("i32")
                } else {
                    self.walk_expr(iter)?;
                    self.check_for_iterable(iter)?;
                    self.for_var_ty(iter)
                };
                // Cluster 4: the body may run zero times — see the
                // `loop` arm.
                let before = self.zero.clone();
                self.push_scope();
                self.declare(var.clone(), vt);
                if *inclusive {
                    if let Some(binding) = self.scopes.last_mut().and_then(|s| s.get_mut(var)) {
                        binding.inclusive_index = true;
                    }
                }
                let r = self.walk_stmts(body);
                self.pop_scope();
                r?;
                self.zero = join_zero(&before, &self.zero);
                Ok(())
            }
            Expr::Match { scrutinee, arms } => self.walk_match(scrutinee, arms, false),
            Expr::StructLit { name, fields } => {
                let declarations = self.source_struct_fields(name, self.cur);
                for (field, value) in fields {
                    self.walk_expr(value)?;
                    if let Some((_, declared)) = &declarations {
                        if let Some((_, expected)) = declared.iter().find(|(n, _)| n == field) {
                            self.check_field_value(name, field, value, expected)?;
                        }
                    }
                }
                Ok(())
            }
            Expr::BuiltinPrint { name, args } if name == SCALAR_LITERAL_ARRAY_READ => {
                let [block] = args.as_slice() else {
                    return Err(self.err("invalid checked literal array read".into()));
                };
                let Some((setup, tail)) = scalar_block_parts(block) else {
                    return Err(self.err("literal array read lost its checked element block".into()));
                };
                self.check_scalar_block("i32", &Ty::Int("i32"), setup, tail).map_err(|error| {
                    self.err(format!("direct array reads need checked i32 elements: {}", error.message))
                })
            }
            Expr::BuiltinPrint { args, .. } => {
                for a in args {
                    self.walk_expr(a)?;
                }
                Ok(())
            }
            Expr::Tuple(es) | Expr::Array(es) => {
                for x in es {
                    self.walk_expr(x)?;
                }
                Ok(())
            }
        }
    }
}

/// Cluster 3: type check (rustc E0308 / E0277 / E0600 / literal
/// out of range / E0616 / E0106) for one function. Called from
/// `moveck::check_fn` after `check_mutability` and before the
/// borrow/move dataflow check, on the hoisted body.
/// Cluster 4 (muse 44191): also the E0004 exhaustiveness check, the
/// E0317 / E0308 missing-return check, and the unconditional-panic
/// const-zero division check (see the module docs).
pub(crate) fn check_types(f: &FnItem, cur: &[String], cx: &Cx) -> RsaResult<()> {
    let mut ck = TyCk::new(f, cur, cx);
    ck.check_signature(f)?;
    ck.walk_stmts(&f.body)?;
    ck.check_unit_call_tail(f)?;
    ck.check_local_item_call(f)?;
    // Cluster 4: the fn must not fall off the end when its return
    // type is not `()` (E0317 for a trailing `if` without `else`,
    // E0308 otherwise).
    ck.check_fn_tail(f)
}

/// Cluster 4: AND-join of zero knowledge across branches — a local
/// is known-zero after a conditional only if it is zero at the end
/// of every path through it. Names absent from a side count as
/// not-zero. Both sides have the same scope depth (push/pop are
/// balanced inside a branch).
fn join_zero(
    a: &[HashMap<String, bool>],
    b: &[HashMap<String, bool>],
) -> Vec<HashMap<String, bool>> {
    a.iter()
        .zip(b.iter())
        .map(|(ma, mb)| {
            let mut m = HashMap::new();
            for (k, va) in ma {
                if *va && mb.get(k).copied().unwrap_or(false) {
                    m.insert(k.clone(), true);
                }
            }
            m
        })
        .collect()
}

// ---------- unit tests ----------

#[cfg(test)]
mod tests {
    /// Lowering error message for a source that must be rejected.
    fn check_err(src: &str) -> String {
        match crate::emit_sla(src) {
            Ok(sla) => panic!("expected a lowering error, got SLA:\n{sla}\nfor source:\n{src}"),
            Err(e) => e.to_string(),
        }
    }

    fn expect_code(src: &str, code: &str) {
        let msg = check_err(src);
        assert!(
            msg.contains(code),
            "expected {code} in error, got: {msg}\nfor source:\n{src}"
        );
    }

    fn expect_ok(src: &str) {
        if let Err(e) = crate::emit_sla(src) {
            panic!("expected lowering to succeed, got error: {e}\nfor source:\n{src}");
        }
    }

    // A5: the 7 probe sources verbatim (Hark retest A5).
    #[test]
    fn t_type_i32_i64() {
        expect_code(
            "fn main() -> i32 { let a: i32 = 1; let b: i64 = 2; let c = a + b; println!(\"{}\", c); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_type_arg() {
        expect_code(
            "fn f(a: i64) -> i64 { return a; } fn main() -> i32 { let x: i32 = 5; println!(\"{}\", f(x)); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_index_i32() {
        expect_code(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(5); let i: i32 = 0; println!(\"{}\", v[i]); return 0; }",
            "E0277",
        );
    }

    #[test]
    fn t_len_as_i32() {
        expect_code(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(5); let n: i32 = v.len(); println!(\"{}\", n); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_string_to_str_param() {
        expect_code(
            "fn g(s: &str) -> i32 { println!(\"{}\", s); return 0; } fn main() -> i32 { let s = String::from(\"x\"); g(s); println!(\"{}\", s); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_neg_unsigned() {
        expect_code(
            "fn main() -> i32 { let b: u32 = -1; println!(\"{}\", b); return 0; }",
            "E0600",
        );
    }

    #[test]
    fn t_lit_overflow() {
        expect_code(
            "fn main() -> i32 { let x: i32 = 3000000000; println!(\"{}\", x); return 0; }",
            "literal out of range for `i32`",
        );
    }

    // A7: the 2 probe sources verbatim (Hark retest A7).
    #[test]
    fn t_private_field() {
        expect_code(
            "mod m { pub struct S { a: i32 } pub fn mk() -> S { return S { a: 4 }; } } fn main() -> i32 { let s = m::mk(); println!(\"{}\", s.a); return 0; }",
            "E0616",
        );
    }

    #[test]
    fn t_return_ref_two_params() {
        expect_code(
            "fn pick(a: &i32, b: &i32) -> &i32 { return a; } fn main() -> i32 { let x = 1; let y = 2; println!(\"{}\", *pick(&x, &y)); return 0; }",
            "E0106",
        );
    }

    // Same-class extensions of the 9 probes.
    #[test]
    fn t_return_ref_no_param() {
        expect_code(
            "fn pick() -> &i32 { let x = 1; return &x; } fn main() -> i32 { return 0; }",
            "E0106",
        );
    }

    #[test]
    fn t_let_annot_mismatch() {
        expect_code(
            "fn main() -> i32 { let x: i32 = 5; let y: i64 = x; println!(\"{}\", y); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_push_elem_mismatch() {
        expect_code(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(\"x\"); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_push_str_owned_string() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"a\"); let t = String::from(\"b\"); s.push_str(t); println!(\"{}\", s); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_remove_i32() {
        expect_code(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(5); let i: i32 = 0; v.remove(i); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_return_mismatch() {
        expect_code(
            "fn f() -> i64 { let x: i32 = 5; return x; } fn main() -> i32 { println!(\"{}\", f()); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_assign_mismatch() {
        expect_code(
            "fn main() -> i32 { let mut x: i32 = 0; let y: i64 = 5; x = y; println!(\"{}\", x); return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_cond_int() {
        expect_code("fn main() -> i32 { if 1 { println!(\"x\"); } return 0; }", "E0308");
    }

    #[test]
    fn t_cmp_mixed_int_bool() {
        expect_code(
            "fn main() -> i32 { let x: i32 = 1; if x == true { println!(\"x\"); } return 0; }",
            "E0308",
        );
    }

    #[test]
    fn t_neg_unsigned_var() {
        expect_code(
            "fn main() -> i32 { let b: u32 = 1; let c = -b; println!(\"{}\", c); return 0; }",
            "E0600",
        );
    }

    #[test]
    fn t_lit_overflow_folded() {
        expect_code(
            "fn main() -> i32 { let x: i32 = 3000000000 + 1; println!(\"{}\", x); return 0; }",
            "literal out of range for `i32`",
        );
    }

    #[test]
    fn t_lit_overflow_unannotated() {
        expect_code(
            "fn main() -> i32 { let x = 3000000000; println!(\"{}\", x); return 0; }",
            "literal out of range for `i32`",
        );
    }

    #[test]
    fn t_string_from_owned() {
        // rustc ACCEPTS `String::from(s)` for `s: String` (the
        // identity `From<String>` impl), so no E0308 here. The chain
        // restricts `String::from()` to `&str` args and rejects a
        // bare String loudly; that rejection is pinned by
        // `rejects_string_from_bare_string` in lower.rs, and this
        // test pins the same message from the typeck side.
        expect_code(
            "fn main() -> i32 { let s = String::from(\"x\"); let t = String::from(s); println!(\"{}\", t); return 0; }",
            "takes a `&str`",
        );
    }

    // Controls: the same shapes, legal — must keep lowering.
    #[test]
    fn t_add_same_i32() {
        expect_ok(
            "fn main() -> i32 { let a: i32 = 1; let b: i32 = 2; let c = a + b; println!(\"{}\", c); return 0; }",
        );
    }

    #[test]
    fn t_add_i64() {
        expect_ok(
            "fn main() -> i32 { let a: i64 = 1; let b: i64 = 2; let c = a + b; println!(\"{}\", c); return 0; }",
        );
    }

    #[test]
    fn t_index_lit() {
        expect_ok(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(5); println!(\"{}\", v[0]); return 0; }",
        );
    }

    #[test]
    fn t_len_infer() {
        expect_ok(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(5); let n = v.len(); println!(\"{}\", n); return 0; }",
        );
    }

    #[test]
    fn t_len_as_i32_cast() {
        expect_ok(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(5); let n: i32 = v.len() as i32; println!(\"{}\", n); return 0; }",
        );
    }

    #[test]
    fn t_str_borrow_param() {
        expect_ok(
            "fn g(s: &str) -> i32 { println!(\"{}\", s); return 0; } fn main() -> i32 { let s = String::from(\"x\"); g(&s); println!(\"{}\", s); return 0; }",
        );
    }

    #[test]
    fn t_arg_i64() {
        expect_ok(
            "fn f(a: i64) -> i64 { return a; } fn main() -> i32 { let x: i64 = 5; println!(\"{}\", f(x)); return 0; }",
        );
    }

    #[test]
    fn t_neg_i32() {
        expect_ok("fn main() -> i32 { let b: i32 = -1; println!(\"{}\", b); return 0; }");
    }

    #[test]
    fn t_lit_in_range_i64() {
        expect_ok(
            "fn main() -> i32 { let x: i64 = 3000000000; println!(\"{}\", x); return 0; }",
        );
    }

    #[test]
    fn t_pick_one_ref() {
        expect_ok(
            "fn pick(a: &i32) -> &i32 { return a; } fn main() -> i32 { let x = 1; println!(\"{}\", *pick(&x)); return 0; }",
        );
    }

    #[test]
    fn t_same_mod_field() {
        expect_ok(
            "pub struct S { a: i32 } fn mk() -> S { return S { a: 4 }; } fn main() -> i32 { let s = mk(); println!(\"{}\", s.a); return 0; }",
        );
    }

    #[test]
    fn t_pub_fn_field() {
        expect_ok(
            "mod m { pub struct S { a: i32 } pub fn mk() -> S { return S { a: 4 }; } pub fn show(s: S) -> i32 { println!(\"{}\", s.a); return 0; } } fn main() -> i32 { let s = m::mk(); m::show(s); return 0; }",
        );
    }

    #[test]
    fn t_range_for_usize() {
        expect_ok(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); for i in 0..v.len() { println!(\"{}\", v[i]); } return 0; }",
        );
    }

    #[test]
    fn t_string_eq_str() {
        expect_ok(
            "fn main() -> i32 { let s = String::from(\"x\"); if s == \"x\" { println!(\"eq\"); } return 0; }",
        );
    }

    #[test]
    fn t_string_plus_string_allowed() {
        // S03: `String + String` lowers verbatim as an SLA-side
        // extension; the checker deliberately does not flag it.
        expect_ok(
            "fn main() -> i32 { let a = format!(\"foo\"); let b = format!(\"bar\"); let c = a + b; println!(\"{}\", c); return 0; }",
        );
    }

    #[test]
    fn t_string_index_allowed() {
        // N01: String indexing lowers verbatim to measure the SLA
        // side; the checker deliberately does not flag it.
        expect_ok(
            "fn main() -> i32 { let s = format!(\"hello\"); println!(\"{}\", s[0]); return 0; }",
        );
    }

    #[test]
    fn t_int_lit_adapts() {
        expect_ok(
            "fn f(a: i64) -> i64 { return a; } fn main() -> i32 { println!(\"{}\", f(5)); return 0; }",
        );
    }

    #[test]
    fn t_shadow_lit_adapts() {
        expect_ok(
            "fn main() -> i32 { let x = 5; let y: i64 = x; println!(\"{}\", y); return 0; }",
        );
    }

    // Cluster 4 (muse 44191): A6 exhaustiveness / missing return /
    // const-zero division. Reject sources mirror the Hark probes and
    // the /tmp/c4probe rustc verdicts; accept sources are the
    // cluster4 corpus controls (no println: assignment arms only).
    #[test]
    fn t_match_nonexh_option() {
        expect_code(
            "fn main() -> i32 { let o: Option<i32> = None; match o { Some(v) => { return v; } } return 0; }",
            "E0004",
        );
    }

    #[test]
    fn t_match_nonexh_result() {
        expect_code(
            "fn main() -> i32 { let r: Result<i32, i32> = Ok(1); match r { Ok(v) => { return v; } } return 0; }",
            "E0004",
        );
    }

    #[test]
    fn t_match_nonexh_enum() {
        expect_code(
            "enum E { A, B } fn main() -> i32 { let e = E::A; match e { E::A => { return 1; } } return 0; }",
            "E0004",
        );
    }

    #[test]
    fn t_missing_return() {
        expect_code(
            "fn f(x: i32) -> i32 { if x > 0 { return 1; } } fn main() -> i32 { return f(0); }",
            "E0317",
        );
    }

    #[test]
    fn t_missing_return_empty() {
        expect_code(
            "fn f() -> i32 { } fn main() -> i32 { return f(); }",
            "E0308",
        );
    }

    #[test]
    fn t_missing_return_tail_unit() {
        expect_code(
            "fn f() -> i32 { let x = 1; } fn main() -> i32 { return f(); }",
            "E0308",
        );
    }

    #[test]
    fn t_missing_return_while() {
        expect_code(
            "fn f() -> i32 { while true { return 1; } } fn main() -> i32 { return f(); }",
            "E0308",
        );
    }

    #[test]
    fn t_missing_return_break_loop() {
        expect_code(
            "fn f() -> i32 { loop { break; } } fn main() -> i32 { return f(); }",
            "E0308",
        );
    }

    #[test]
    fn t_div_zero_let() {
        expect_code(
            "fn main() -> i32 { let d = 0; let x = 10 / d; return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_div_zero_literal() {
        expect_code(
            "fn main() -> i32 { let x = 10 / 0; return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_mod_zero() {
        expect_code(
            "fn main() -> i32 { let d = 0; let x = 10 % d; return x; }",
            "remainder",
        );
    }

    #[test]
    fn t_div_zero_annot() {
        expect_code(
            "fn main() -> i32 { let d: i32 = 0; let x = 10 / d; return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_div_zero_compound() {
        expect_code(
            "fn main() -> i32 { let mut x = 10; x /= 0; return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_div_zero_copy() {
        expect_code(
            "fn main() -> i32 { let d = 0; let e = d; let x = 10 / e; return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_div_zero_folded() {
        expect_code(
            "fn main() -> i32 { let x = 10 / (1 - 1); return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_div_zero_shadow_outer() {
        expect_code(
            "fn main() -> i32 { let d = 0; if true { let d = 1; } let x = 10 / d; return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_div_zero_reassign_zero() {
        expect_code(
            "fn main() -> i32 { let mut d = 1; d = 0; let x = 10 / d; return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_div_zero_branch_both() {
        expect_code(
            "fn main() -> i32 { let mut d = 1; if d > 0 { d = 0; } else { d = 0; } let x = 10 / d; return x; }",
            "divide by zero",
        );
    }

    #[test]
    fn t_match_option_exh() {
        expect_ok(
            "fn main() -> i32 { let o: Option<i32> = Some(3); match o { Some(v) => { return v; }, None => { return 0; } } return 0; }",
        );
    }

    #[test]
    fn t_match_option_wild() {
        expect_ok(
            "fn main() -> i32 { let o: Option<i32> = Some(3); match o { Some(v) => { return v; }, _ => { return 0; } } return 0; }",
        );
    }

    #[test]
    fn t_match_result_exh() {
        expect_ok(
            "fn main() -> i32 { let r: Result<i32, i32> = Err(7); match r { Ok(v) => { return v; }, Err(e) => { return e; } } return 0; }",
        );
    }

    #[test]
    fn t_match_enum_exh() {
        expect_ok(
            "enum E { A, B } fn main() -> i32 { let e = E::B; match e { E::A => { return 1; }, E::B => { return 2; } } return 0; }",
        );
    }

    #[test]
    fn t_return_if_else() {
        expect_ok(
            "fn f(x: i32) -> i32 { if x > 0 { return 1; } else { return 2; } } fn main() -> i32 { return f(0); }",
        );
    }

    #[test]
    fn t_return_after_if() {
        expect_ok(
            "fn f(x: i32) -> i32 { if x > 0 { return 1; } return 2; } fn main() -> i32 { return f(0); }",
        );
    }

    #[test]
    fn t_return_loop_never() {
        expect_ok(
            "fn f() -> i32 { loop { } } fn main() -> i32 { return 0; }",
        );
    }

    #[test]
    fn t_return_nested_if() {
        expect_ok(
            "fn f(x: i32) -> i32 { if x > 0 { if x > 10 { return 1; } else { return 2; } } else { return 3; } } fn main() -> i32 { return f(5); }",
        );
    }

    #[test]
    fn t_div_const_nonzero() {
        expect_ok(
            "fn main() -> i32 { let d = 2; let x = 10 / d; return x; }",
        );
    }

    #[test]
    fn t_div_var() {
        expect_ok(
            "fn div(a: i32, b: i32) -> i32 { return a / b; } fn main() -> i32 { return div(10, 2); }",
        );
    }

    #[test]
    fn t_div_zero_reassigned() {
        expect_ok(
            "fn main() -> i32 { let mut d = 0; d = 2; let x = 10 / d; return x; }",
        );
    }

    #[test]
    fn t_div_zero_refmut() {
        expect_ok(
            "fn set(x: &mut i32) { *x = 5; } fn main() -> i32 { let mut d = 0; set(&mut d); let y = 10 / d; return y; }",
        );
    }

    #[test]
    fn t_div_zero_branch_may() {
        // The branch may not run, so `d` is not known-zero after it.
        expect_ok(
            "fn main() -> i32 { let mut d = 1; if d > 0 { d = 0; } let x = 10 / d; return x; }",
        );
    }

    #[test]
    fn t_div_zero_shadow_inner() {
        // The inner `d` shadows the outer zero `d` inside the block.
        expect_ok(
            "fn main() -> i32 { let d = 0; if true { let d = 1; let x = 10 / d; } return 0; }",
        );
    }

    #[test]
    fn t_fn_unit_falloff() {
        expect_ok(
            "fn g() { let x = 1; } fn main() -> i32 { g(); return 3; }",
        );
    }

    #[test]
    fn t_mod_const_nonzero() {
        expect_ok(
            "fn main() -> i32 { let x = 10 % 3; return x; }",
        );
    }
}
