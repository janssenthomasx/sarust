//! Minimal AST for the .rsa subset.
//!
//! M0: items, fn bodies, expressions. Types are kept as strings for now;
//! M2 replaces them with a real type AST.
//! M2 first slice: struct named fields, enum unit/tuple variants,
//! struct literals, `match` with enum-pattern arms (parsed for real;
//! guards and literal patterns are loud rejections, later M2 work).
//! M2 second step: `?` operator, multi-file module trees (`mod` /
//! `use` / `pub` / `pub(crate)`, muse 32581) and the package-name
//! import root (muse 32603).
//! M3 first slice: `Vec<T>`, `Vec::new()`, whitelisted Vec methods
//! (push/pop/remove/len), read-only `v[i]`, `a..b` ranges as `for`
//! iterables, `for x in v` (desugared to an index loop).
//!
//! Annotation erasure (muse 35453): items carry their collected `#[...]`
//! attributes in `attrs`; the erase pass (`attr::erase_annotations`)
//! classifies and consumes them before lowering, and the lowering entry
//! asserts none remain. Supported load-bearing semantics have explicit
//! AST metadata rather than being erased as bookkeeping.

use crate::attr::Attr;

/// Internal BuiltinPrint form: one Block argument whose last statement is
/// the resulting format expression. The parser cannot produce this name.
/// Keeping the bindings in a block lets the existing scope, type and
/// ownership passes see their initializers and uses in source order.
pub(crate) const ORDERED_FORMAT: &str = "__rsa_ordered_format";
/// Same internal block shape for a short-circuit RHS whose string-view
/// coercions require locals. They must be initialized only on that edge.
pub(crate) const SCOPED_BOOL: &str = "__rsa_scoped_bool";
/// Statement-level print! with a single already-desugared String value.
pub(crate) const PRINT_FORMATTED: &str = "__rsa_print_formatted";
/// Source-only spelling of a scalar-valued if in a typed let initializer.
/// It wraps an ordinary If so the existing visitors see its branches. An
/// ordinary statement-if or a discarded branch cannot forge this marker.
pub(crate) const TYPED_SCALAR_IF: &str = "__rsa_typed_scalar_if";
/// A source scalar block at a checked scalar result (binding, branch,
/// arm or function tail), with ordinary scoped statements and a final
/// expression under a private marker.
pub(crate) const TYPED_SCALAR_BLOCK: &str = "__rsa_typed_scalar_block";
pub(crate) const SCALAR_BLOCK_LOCAL_PREFIX: &str = "__rsa_scalar_block_";
/// A direct unit statement scope containing ordinary lexical statements.
/// It has no value-producing tail and is not a general block expression.
pub(crate) const SCALAR_STATEMENT_SCOPE: &str = "__rsa_scalar_statement_scope";
/// Read one checked scalar temporary into a binding from a source
/// pair pattern. No tuple is created in the target.
pub(crate) const SCALAR_PAIR_READ: &str = "__rsa_scalar_pair_read";
/// A direct, literal two-element i32 array read at a fixed in-bounds index.
/// The one argument is a checked scalar block, not an aggregate value.
pub(crate) const SCALAR_LITERAL_ARRAY_READ: &str = "__rsa_scalar_literal_array_read";

pub(crate) fn scalar_pair_read(expr: &Expr) -> Option<&Expr> {
    let Expr::BuiltinPrint { name, args } = expr else {
        return None;
    };
    let [value @ Expr::Path(_)] = args.as_slice() else {
        return None;
    };
    (name == SCALAR_PAIR_READ).then_some(value)
}

pub(crate) fn scalar_statement_scope_stmts(expr: &Expr) -> Option<&[Stmt]> {
    let Expr::BuiltinPrint { name, args } = expr else {
        return None;
    };
    let [Expr::Block(stmts)] = args.as_slice() else {
        return None;
    };
    (name == SCALAR_STATEMENT_SCOPE).then_some(stmts.as_slice())
}

/// Diagnostic/source spelling retained only for generated binders
/// under the scalar block marker.
pub(crate) fn scalar_block_binding_source(name: &str) -> Option<&str> {
    let (number, source) = name.strip_prefix(SCALAR_BLOCK_LOCAL_PREFIX)?.split_once('_')?;
    (!number.is_empty() && number.bytes().all(|c| c.is_ascii_digit())).then_some(source)
}


pub(crate) fn scalar_block_parts(expr: &Expr) -> Option<(&[Stmt], &Expr)> {
    let Expr::BuiltinPrint { name, args } = expr else {
        return None;
    };
    let [Expr::Block(stmts)] = args.as_slice() else {
        return None;
    };
    let (Stmt::Expr(tail), setup) = stmts.split_last()? else {
        return None;
    };
    (name == TYPED_SCALAR_BLOCK).then_some((setup, tail))
}

/// A checked integer Match used directly to initialize a typed scalar let.
/// Keeping the real Match and arm tails preserves the source visitors.
pub(crate) const TYPED_I32_MATCH: &str = "__rsa_typed_i32_match";

pub(crate) fn scalar_match_init_parts(expr: &Expr) -> Option<(&Expr, &[MatchArm])> {
    let Expr::BuiltinPrint { name, args } = expr else {
        return None;
    };
    let [Expr::Match { scrutinee, arms }] = args.as_slice() else {
        return None;
    };
    (name == TYPED_I32_MATCH).then_some((scrutinee.as_ref(), arms.as_slice()))
}

pub(crate) fn scalar_initializer_type(ty: &str) -> bool {
    matches!(ty, "bool" | "i32" | "i64" | "u32")
}

pub(crate) struct ScalarIfInit<'a> {
    pub branches: Vec<(&'a Expr, &'a Expr)>,
    pub fallback: &'a Expr,
}

pub(crate) fn scalar_if_init_parts(expr: &Expr) -> Option<ScalarIfInit<'_>> {
    let Expr::BuiltinPrint { name, args } = expr else {
        return None;
    };
    if name != TYPED_SCALAR_IF {
        return None;
    }
    let [first] = args.as_slice() else {
        return None;
    };
    let mut branch = first;
    let mut branches = Vec::new();
    loop {
        let Expr::If { cond, then, els: Some(els) } = branch else {
            return None;
        };
        let [Stmt::Expr(value)] = then.as_slice() else {
            return None;
        };
        branches.push((cond.as_ref(), value));
        match els.as_ref() {
            Expr::If { .. } => branch = els.as_ref(),
            Expr::Block(otherwise) => {
                let [Stmt::Expr(fallback)] = otherwise.as_slice() else {
                    return None;
                };
                return Some(ScalarIfInit { branches, fallback });
            }
            _ => return None,
        }
    }
}

pub(crate) fn is_format_builtin(name: &str) -> bool {
    matches!(name, "format" | ORDERED_FORMAT)
}

/// Item visibility (muse 32581: `pub` / `pub(crate)` are native Rust
/// forms). Default is private. `pub(crate)` and `pub` are both
/// visible inside the crate; only `pub` is meant to cross a package
/// boundary (the SLA side has no visibility, so that half is
/// documented in driver.rs, not enforced here).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Vis {
    #[default]
    Private,
    PubCrate,
    Pub,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct File {
    pub items: Vec<Item>,
}

/// Desugar batch (muse 35798): synthetic field name for the i-th
/// tuple-struct field. Compiler-reserved prefix (same family as
/// `__m4_cell_N`); user code must not spell it.
pub fn tuple_field_name(i: usize) -> String {
    format!("__tuple_{i}")
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Item {
    Fn(FnItem),
    Use {
        path: String,
        /// `use a::b as c;` — None means the alias is the last segment.
        alias: Option<String>,
        vis: Vis,
        /// Collected `#[...]` attributes (muse 35453); erased before lowering.
        attrs: Vec<Attr>,
    },
    /// `mod foo;` (file module, `inline` is None; the driver loads
    /// `foo.rsa` / `foo/mod.rsa`) or `mod foo { ... }` (inline).
    Mod {
        name: String,
        vis: Vis,
        inline: Option<Vec<Item>>,
        /// Collected `#[...]` attributes (muse 35453); erased before lowering.
        attrs: Vec<Attr>,
    },
    Struct {
        name: String,
        /// (field name, type string). Empty for unit structs (lowering
        /// rejects those loudly). For a tuple struct (`tuple` true) the
        /// parser fills the synthetic `__tuple_N` names.
        fields: Vec<(String, String)>,
        /// Desugar batch (muse 35798): true when the parser read a
        /// parenthesized type list; `fields` are then the synthetic
        /// `__tuple_0`, `__tuple_1`, ... names.
        tuple: bool,
        /// A supported `#[derive(Default)]` request, not a bookkeeping
        /// attribute. Validate its source types before desugaring calls.
        derive_default: bool,
        vis: Vis,
        /// Collected `#[...]` attributes (muse 35453); erased before lowering.
        attrs: Vec<Attr>,
    },
    Enum {
        name: String,
        variants: Vec<EnumVariant>,
        vis: Vis,
        /// Collected `#[...]` attributes (muse 35453); erased before lowering.
        attrs: Vec<Attr>,
    },
    /// D11 Step 2 (muse 41011/41012): `type Name = Target;` — a
    /// same-module type alias, expanded by `map_ty`. Generic aliases
    /// (`type V<T> = ...`) are rejected by the parser (Step 3).
    TypeAlias {
        name: String,
        /// Target type string, as parsed (whitespace-normalized by `map_ty`).
        target: String,
        vis: Vis,
        /// Collected `#[...]` attributes (muse 35453); erased before lowering.
        attrs: Vec<Attr>,
    },
    Static {
        name: String,
        mutable: bool,
        vis: Vis,
        /// Collected `#[...]` attributes (muse 35453); erased before lowering.
        attrs: Vec<Attr>,
    },
    Const {
        name: String,
        vis: Vis,
        /// Collected `#[...]` attributes (muse 35453); erased before lowering.
        attrs: Vec<Attr>,
    },
    /// Inherent `impl Type { ... }` (body skipped in M0). Trait impls
    /// (`impl X for Y`) are rejected by the parser, not represented here.
    Impl {
        ty: String,
        vis: Vis,
        /// Collected `#[...]` attributes (muse 35453); erased before lowering.
        attrs: Vec<Attr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumVariant {
    pub name: String,
    /// Payload type strings. An empty tuple variant has no fields
    /// either, but is not a Rust unit variant.
    pub payload: Vec<String>,
    pub(crate) tuple: bool,
}

/// A fn parameter (M4: `mut` parameters land with the M4 borrow
/// face; the P03 parser gap — `fn take(mut v: Vec<i32>)` — is closed
/// here. `mutable` is the declared `mut` before the name; `&self` /
/// `&mut self` keep their existing type strings and are never mutable
/// bindings in this sense).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub ty: String,
    pub mutable: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnItem {
    pub name: String,
    pub vis: Vis,
    /// Collected `#[...]` attributes (muse 35453); erased before lowering.
    pub attrs: Vec<Attr>,
    pub generics: Vec<GenericParam>,
    pub params: Vec<Param>,
    pub ret: Option<String>,
    pub body: Vec<Stmt>,
    /// A tail was normalized to a return and needs its declared source
    /// type verified as scalar at crate name resolution.
    pub has_implicit_tail: bool,
    /// A direct call used as a syntactic unit-function tail must resolve
    /// to a source unit function, not a target numeric or external ABI.
    pub(crate) has_unit_call_tail: bool,
    /// Source-only proof of a closed literal suffix after a top-level
    /// bare return. Never removes statements from the checked tree.
    pub(crate) closed_dead_tail: bool,
    /// The builtin print AST stores only the final macro path segment.
    /// Checked fixed local arrays must not enable a qualified lookalike.
    pub(crate) has_qualified_println: bool,
    /// The direct format! literal proof must not admit a macro path
    /// whose prefix the builtin expression does not retain.
    pub(crate) has_qualified_format: bool,
    /// Legacy field desugaring erases the difference between `.1`,
    /// `.01` and a named `.__tuple_1`. A closed tuple proof must
    /// reject those alternate source spellings before using the AST.
    pub(crate) has_tuple_projection_lookalike: bool,
}

pub(crate) fn source_unit_return(ret: Option<&str>) -> bool {
    ret.map_or(true, |ty| ty.chars().filter(|c| !c.is_whitespace()).eq("()".chars()))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenericParam {
    pub name: String,
    pub bounds: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stmt {
    Let {
        name: String,
        mutable: bool,
        ty: Option<String>,
        init: Option<Expr>,
    },
    Return(Option<Expr>),
    Expr(Expr),
    /// M4: assignment statements (`x = v`, `p.a = v`, `v[i] = v`,
    /// `*r = v`). The P07/P08 mutability checks live in the lowering
    /// borrow pass, not here.
    Assign {
        target: AssignTarget,
        value: Expr,
    },
    /// M4: `break;` / `continue;` (value-carrying `break v` is a loud
    /// rejection in the parser; the lowering checks loop depth).
    Break,
    Continue,
    /// M4 (B desugar): explicit SLA borrow release (`!name;`), emitted
    /// by the borrow pass after a borrow binding's last use. Never
    /// written by hand in `.rsa` (the parser has no such statement).
    Release(String),
}

/// An assignment target (M4). `Deref` is `*r = v` (write through a
/// borrow binding); the borrow pass decides whether the binding is
/// `&mut` (allowed) or `&` (P08 loud rejection).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AssignTarget {
    Path(String),
    Field {
        recv: Box<Expr>,
        name: String,
    },
    Index {
        recv: Box<Expr>,
        idx: Box<Expr>,
    },
    Deref(Box<Expr>),
}

/// A match-arm pattern in the enum or bounded i32 slice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Pattern {
    Wildcard,
    /// A single signed decimal literal in the i32 match slice.
    I32Literal(i32),
    Variant {
        /// `Some`, `None`, `Shape::Circle`, ...
        path: String,
        /// Bindings, each a name or `_`. Empty means no payload.
        bindings: Vec<String>,
    },
}

pub(crate) fn has_i32_match_patterns(arms: &[MatchArm]) -> bool {
    arms.iter().any(|arm| matches!(arm.pattern, Pattern::I32Literal(_)))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IfLetKind {
    UnitEnum,
    ScalarOption,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchArm {
    pub pattern: Pattern,
    /// Source provenance of the first arm of a bounded if-let
    /// statement. The normal Match visitors still see both arms.
    pub(crate) if_let: Option<IfLetKind>,
    /// Statements of a `{ ... }` arm body (empty for a single-expr arm).
    pub stmts: Vec<Stmt>,
    /// Optional tail expression of a `{ ... }` arm body, or the whole
    /// single-expression arm body (`Some(v) => v,`).
    pub tail: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Int(String),
    Str(String),
    Char(String),
    Bool(bool),
    Path(String),
    Call {
        func: Box<Expr>,
        /// D11 Step 3 (muse 41060): turbofish type arguments
        /// (`f::<T, ...>(...)`). Empty for a plain call. The
        /// monomorphization pass rewrites every turbofish call to a
        /// plain call of the monomorphized fn before lowering, so
        /// lowering never sees a non-empty `ty_args`.
        ty_args: Vec<String>,
        args: Vec<Expr>,
    },
    MethodCall {
        recv: Box<Expr>,
        name: String,
        args: Vec<Expr>,
    },
    Field {
        recv: Box<Expr>,
        name: String,
    },
    Index {
        recv: Box<Expr>,
        idx: Box<Expr>,
    },
    Ref {
        mutable: bool,
        inner: Box<Expr>,
    },
    Deref(Box<Expr>),
    Unary(String, Box<Expr>),
    Binary(String, Box<Expr>, Box<Expr>),
    /// Two bounds of a direct `for` range. The usual spelling is
    /// half-open `a..b`; `For::inclusive` records a written `a..=b`.
    /// A range is not a value in the supported subset.
    Range(Box<Expr>, Box<Expr>),
    Cast(Box<Expr>, String),
    Block(Vec<Stmt>),
    If {
        cond: Box<Expr>,
        then: Vec<Stmt>,
        els: Option<Box<Expr>>,
    },
    Loop(Vec<Stmt>),
    While {
        cond: Box<Expr>,
        body: Vec<Stmt>,
    },
    For {
        var: String,
        iter: Box<Expr>,
        /// Only true for a direct two-bound range in the source header.
        inclusive: bool,
        body: Vec<Stmt>,
    },
    Match {
        scrutinee: Box<Expr>,
        arms: Vec<MatchArm>,
    },
    /// Struct literal: `Point { x: 1, y: 2 }` (shorthand `Point { x }`
    /// means `x: x`). Field names are checked against the declaration
    /// at lowering time.
    StructLit {
        name: String,
        fields: Vec<(String, Expr)>,
    },
    /// print!/println!/eprintln!/format! — builtin syntax forms per muse
    /// 32350(a), lowered by hand to rsa_std calls. Not macro support.
    BuiltinPrint {
        name: String,
        args: Vec<Expr>,
    },
    /// `expr?` — M2 second step. Lowering expands it to a match with
    /// an early `return Err(e)` (PLAN.md §2); only same-error-type
    /// passthrough, cross-type conversion is loudly rejected.
    Try(Box<Expr>),
    Tuple(Vec<Expr>),
    Array(Vec<Expr>),
}

/// Structural return/divergence check shared by scalar-tail normalization
/// and source return checking. One definitely exiting statement suffices.
pub(crate) fn stmt_list_exits_fn(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_exits_fn)
}

fn stmt_exits_fn(s: &Stmt) -> bool {
    match s {
        Stmt::Return(_) => true,
        Stmt::Expr(e) => expr_exits_fn(e),
        _ => false,
    }
}

/// Does this expression definitely exit the function or diverge?
pub(crate) fn expr_exits_fn(e: &Expr) -> bool {
    match e {
        Expr::Loop(body) => !stmt_list_has_break(body),
        Expr::If { then, els, .. } => match els {
            Some(e) => stmt_list_exits_fn(then) && expr_exits_fn(e),
            None => false,
        },
        Expr::Block(stmts) => stmt_list_exits_fn(stmts),
        Expr::Match { arms, .. } => {
            !arms.is_empty()
                && arms.iter().all(|a| {
                    stmt_list_exits_fn(&a.stmts)
                        || a.tail.as_ref().is_some_and(expr_exits_fn)
                })
        }
        _ => false,
    }
}

/// Does this statement list contain a `break` that would
/// exit the innermost loop (i.e. a `loop { ... }` containing one can
/// fall through)? A `break` inside a nested loop exits that loop,
/// not the outer one, so nested loops are not descended into.
fn stmt_list_has_break(stmts: &[Stmt]) -> bool {
    stmts.iter().any(stmt_has_break)
}

fn stmt_has_break(s: &Stmt) -> bool {
    match s {
        Stmt::Break => true,
        Stmt::Expr(e) => expr_has_break(e),
        _ => false,
    }
}

fn expr_has_break(e: &Expr) -> bool {
    match e {
        Expr::Block(stmts) => stmt_list_has_break(stmts),
        Expr::If { then, els, .. } => {
            stmt_list_has_break(then)
                || els.as_ref().is_some_and(|e| expr_has_break(e))
        }
        Expr::Match { arms, .. } => arms.iter().any(|a| {
            stmt_list_has_break(&a.stmts)
                || a.tail.as_ref().is_some_and(|t| expr_has_break(t))
        }),
        Expr::Loop(_) | Expr::While { .. } | Expr::For { .. } => false,
        _ => false,
    }
}

/// Cluster 4: is this expression (drilling through `else if`
/// chains and blocks) an `if` without `else`? That is the E0317
/// tail shape; any other tail shape falls off as E0308.
pub(crate) fn tail_bare_if(e: &Expr) -> bool {
    match e {
        Expr::If { els: None, .. } => true,
        Expr::If { els: Some(e), .. } => tail_bare_if(e),
        Expr::Block(stmts) => match stmts.last() {
            Some(Stmt::Expr(t)) => tail_bare_if(t),
            _ => false,
        },
        _ => false,
    }
}
