//! Cluster-1 borrow/move check (muse 43632, clxvii).
//!
//! Path-sensitive dataflow over the dseg CFG, run per function in
//! `lower_fn` after `hoist_str_views` and before `desugar_borrows`.
//! It rejects what rustc rejects and rust2asm used to silently accept
//! (Hark retest A1/A2/A3, 14 probes):
//!
//! * use of a moved value (rustc E0382) — a place used after it (or an
//!   ancestor of it, or a part of it) was moved on some path: a by-value
//!   call argument, `let t = s;`, a field move, a move in one branch
//!   (the join is may-moved) or in a loop body (the back edge is
//!   may-moved);
//! * move while borrowed (rustc E0505) — a by-value move of a place a
//!   live borrow still holds: a named `&` / `&mut` binding, a split
//!   iterator, a `collect()`ed `Vec<&str>`, a `next()`-derived `&str`,
//!   or a `for`-loop split iterator;
//! * assignment to a borrowed place (rustc E0506);
//! * a mutating method call (`push` / `pop` / `remove` / `push_str`)
//!   on a place a live split / collect / derived / for borrow still
//!   holds (rustc E0502). A plain `&` binding's push conflict stays
//!   the existing borrow pass's (DEF-RSA-PUSH-WHILE-SHARED-LIVE), so
//!   this check never reports it — it only adds the holder kinds the
//!   pass does not know.
//!
//! How it works, per function:
//!
//! 1. Types: locals are inferred in source order (annotations first,
//!    then the initializer; struct fields, fn signatures and enum
//!    payloads come from `Cx`). Only the Copy/move distinction
//!    matters: `i32` / `bool` / `&T` are Copy; `String` / `Vec<T>` /
//!    structs / enums are move (a struct is move unless the subset
//!    ever learns `derive(Copy)` — it has none). An unresolvable type
//!    is treated as Copy: a missed move is the pre-existing behaviour,
//!    a false rejection would break valid code.
//! 2. Holders: every binding that holds a borrow of a place — `let r
//!    = &s`, `let it = s.split(..)`, `let v = s.split(..).collect()`,
//!    `let a = it.next().unwrap_or(..)`, `let t = s.trim()`, a `for`
//!    loop over `s.split(..)` — plus borrow bindings copied by value
//!    (`let r2 = r;`). A holder's target is the (effective) place it
//!    borrows; moving, assigning or mutating that place while the
//!    holder is live is the violation.
//! 3. Liveness: for each holder generation, two graph reachability
//!    runs on the CFG (forward from just after the creation, backward
//!    from its uses), both stopping at rebinds of the same name, so a
//!    holder is live exactly where rustc's NLL would keep it: dead
//!    after its last use, dead on paths that rebind it, live across
//!    joins and loop back-edges when a use is reachable.
//! 4. Moved state: a forward may-analysis over the CFG blocks (join =
//!    union, iterate to a fixpoint). A use of a place errors when the
//!    place, an ancestor of it, or a part of it is in the moved set
//!    (the last case is a partially-moved value). Assignment to a
//!    place clears the moved set for that place and everything under
//!    it (re-initialization); assigning to a part of a moved value
//!    errors.
//! 5. Temporaries: a `&s` in call-argument position lives while the
//!    call is evaluated (rustc P1: `f(&s, s)` is E0505 — the temp is
//!    an argument of the same call, so it is live during the next
//!    argument), then dies when the call returns (rustc q48: `x =
//!    f(&x)` lowers — the temp is an argument of `f`, dead by the
//!    time the assignment writes `x`). So each consuming expression
//!    (a call, a method call, a binary, a print, ...) drops the temps
//!    created during its own evaluation when it completes, and the
//!    check carries a per-statement temp-borrow set in evaluation
//!    order. Temps created while evaluating a condition / iterator
//!    end before the controlled bodies (rustc P2), so each head is
//!    stepped with a fresh temp set — except a `match` scrutinee's
//!    surviving temps, which live through the arms (the match is on
//!    the scrutinee).
//! 6. Statement-position control flow (`if` / `while` / `for` /
//!    `match` as statements) is split by the CFG already, so the
//!    checker steps only the head there and lets the block fixpoint
//!    do the joins. Value-position control flow is stepped inline
//!    with explicit joins / fixpoints. A match arm's tail and a
//!    non-block `else` value are checked against the head state and
//!    their moves propagate on the head->join edge only when the arm
//!    has no statements; a tail after arm statements is a registered
//!    v1 gap (neither checked nor propagated).
//!
//! Registered v1 gaps (documented, not silent accepts of the 14):
//! * call-result borrows (`let r = f(&s);`) are not tracked as
//!   holders — D10 owns them and the `desugar_borrows` precheck
//!   rejects most shapes;
//! * borrows nested inside composite values (`let t = (&s, 1);`) are
//!   not tracked as holders;
//! * moving out of an index place (`let x = v[0];` with a move-type
//!   element, rustc E0508) is not rejected — the index place is
//!   marked moved instead, so a second use still errors;
//! * a match-arm tail after arm statements is not checked and its
//!   moves do not propagate (see 6).
//!
//! Cluster 2 — mutability (muse 43632 follow-up, clxvii): a mutating
//! method call (`push` / `pop` / `remove` / `push_str` / `next`, all
//! `&mut self`) on a place whose binding is not declared `mut` and
//! is not a `&mut` borrow is rustc E0596 — the Hark retest A4 items
//! (3 probes). This is a lexical check (`check_mutability`, a scoped
//! walk over the hoisted body, no dataflow): mutability is a property
//! of the binding declaration, so a scope stack (params, then one
//! scope per block / arm / loop body) resolves every use to its
//! declaration, and shadowing / branch-then-join shapes come out
//! right without a merge rule. A binding's borrow kind comes from
//! its annotation (alias-expanded) or, unannotated, from the shape
//! of its initializer (`&mut` / `&`, a copied binding, a known
//! constructor / method result); anything unresolvable is Unknown
//! and allowed — a missed rejection is the pre-existing behaviour,
//! a false rejection would break valid code. `__s05_view_` temps
//! are compiler-introduced temporaries, not user bindings, and are
//! exempt. The check runs first in `check_fn`, so the first error
//! matches rustc's source order.
//!
//! Registered v1 gaps (documented, not silent accepts of the 3):
//! * a binding whose type is only known through a call result, a
//!   deref, a field / index read, or a value-position `if` / `match`
//!   / block is Unknown, so a mutating call on it is allowed;
//! * `for`-loop variables and `match`-arm bindings are Unknown (the
//!   element / payload type is not tracked here), so a mutating call
//!   on one is allowed — rustc would reject the immutable case.
//!   (An alias to a `&mut` type is expanded for annotations and
//!   params; only an unannotated `let` relies on the initializer's
//!   shape.)
//!
//! Cluster 3 — type check (muse 43869, clxvii): the checks live in
//! `typeck.rs` and run from `check_fn` after `check_mutability`:
//! mismatched types (rustc E0308), indexing by a non-`usize` type
//! (E0277), unary `-` on an unsigned type (E0600), integer literals
//! out of range, private-field reads across modules (E0616), and
//! missing lifetime specifiers on `&`-returning fns (E0106). The
//! checker shares this file's conventions: annotations win, integer
//! literals are polymorphic, anything unresolvable is allowed.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::ast::{AssignTarget, Expr, FnItem, Pattern, Stmt};
use crate::dseg::{BlockId, Cfg, EdgeKind, ListId};
use crate::error::{RsaError, RsaResult};
use crate::lower::{expand_alias_ty, expr_uses_name, norm_ty, split_generic, stmt_uses_name, Cx};

/// Synthetic marker type for a `s.split(..)` iterator value. Never a
/// real user type; only the holder machinery reads it.
const ITER_TY: &str = "__split_iter__";
/// Synthetic marker type for an `a..b` range value (only ever a `for`
/// iterable here).
const RANGE_TY: &str = "__range__";

// ---------- places ----------

/// One segment of a place: a field access or an index.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
enum Seg {
    Field(String),
    Index,
}

/// A place: root local + field/index segments. Same overlap rule as
/// `Place` in lower.rs and `UsePlace` in dseg.rs: two places overlap
/// iff one path is a prefix of the other; index segments always
/// overlap, so `v[0]` and `v[1]` are the same place.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct Place {
    root: String,
    segs: Vec<Seg>,
}

impl Place {
    fn root(name: &str) -> Place {
        Place {
            root: name.to_string(),
            segs: Vec::new(),
        }
    }

    /// Is `self` a prefix of `other` (equal counts)?
    fn is_prefix_of(&self, other: &Place) -> bool {
        if self.root != other.root {
            return false;
        }
        if self.segs.len() > other.segs.len() {
            return false;
        }
        self.segs[..] == other.segs[..self.segs.len()]
    }

    fn overlaps(&self, other: &Place) -> bool {
        self.is_prefix_of(other) || other.is_prefix_of(self)
    }

    fn display(&self) -> String {
        let mut s = self.root.clone();
        for seg in &self.segs {
            match seg {
                Seg::Field(f) => {
                    s.push('.');
                    s.push_str(f);
                }
                Seg::Index => s.push_str("[..]"),
            }
        }
        s
    }
}

// ---------- type helpers ----------

/// Split `&T` / `&mut T` into (mutable?, inner). None for a non-borrow.
fn strip_borrow(norm: &str) -> Option<(bool, &str)> {
    if let Some(rest) = norm.strip_prefix("&mut ") {
        Some((true, rest))
    } else if let Some(rest) = norm.strip_prefix('&') {
        Some((false, rest))
    } else {
        None
    }
}

/// Split a `(A, B, ...)` tuple type into its elements. None when the
/// shape is not a parenthesized tuple.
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

/// Is this (normalized) type Copy — i.e. using a value of it by value
/// never moves? `&T` is Copy, `&mut T` is not; ints / bool / char /
/// unit are Copy; `String` / `Vec<T>` are move; `Option` / `Result` /
/// tuples / arrays are Copy iff all parts are; a named struct/enum
/// known to `Cx` is move (the subset has no `derive(Copy)`); an
/// unknown named type is Copy (unresolvable = no move claim — a
/// missed move is the pre-existing behaviour, a false rejection
/// would break valid code).
fn ty_is_copy(ty: &str, cx: &Cx, cur: &[String]) -> bool {
    let t = norm_ty(ty);
    if let Some((mutable, _)) = strip_borrow(&t) {
        return !mutable;
    }
    match t.as_str() {
        "i32" | "i64" | "i8" | "i16" | "u32" | "u64" | "u8" | "u16" | "usize" | "isize"
        | "bool" | "char" | "()" | ITER_TY | RANGE_TY => true,
        "String" => false,
        _ => {
            if let Some((base, args)) = split_generic(&t) {
                match base.as_str() {
                    "Vec" => false,
                    "Option" | "Result" => args.iter().all(|a| ty_is_copy(a, cx, cur)),
                    _ => !cx.is_struct_or_enum(cur, &base),
                }
            } else if let Some(elems) = split_tuple_ty(&t) {
                elems.iter().all(|e| ty_is_copy(e, cx, cur))
            } else if t.starts_with('[') && t.ends_with(']') {
                let inner = &t[1..t.len() - 1];
                let elem = inner.split(';').next().unwrap_or(inner);
                ty_is_copy(elem.trim(), cx, cur)
            } else {
                !cx.is_struct_or_enum(cur, &t)
            }
        }
    }
}

fn ty_is_borrow(ty: &str) -> bool {
    norm_ty(ty).starts_with('&')
}

// ---------- type environment + inference ----------

/// Type environment: the crate tables (via `Cx`) plus this function's
/// local types, inferred in source order by the analysis walk.
struct Env<'a> {
    cx: &'a Cx,
    cur: &'a [String],
    locals: HashMap<String, String>,
}

impl<'a> Env<'a> {
    fn local_ty(&self, name: &str) -> Option<String> {
        self.locals.get(name).cloned()
    }

    /// Type of a place: the root local's type, then field / index
    /// descent (through a borrow, field access auto-derefs).
    fn place_ty(&self, p: &Place) -> Option<String> {
        let mut ty = self.local_ty(&p.root)?;
        for seg in &p.segs {
            if let Some((_, inner)) = strip_borrow(&norm_ty(&ty)) {
                ty = inner.to_string();
            }
            match seg {
                Seg::Field(name) => {
                    ty = self.field_ty(&ty, name)?;
                }
                Seg::Index => {
                    ty = self.elem_ty(&ty)?;
                }
            }
        }
        Some(ty)
    }

    /// Field type of a (possibly tuple-)struct type. `__tuple_N` is
    /// the synthetic i-th tuple-struct field name (ast.rs).
    fn field_ty(&self, ty: &str, name: &str) -> Option<String> {
        let t = expand_alias_ty(ty, self.cur, self.cx);
        if let Some(fields) = self.cx.struct_fields(self.cur, &t) {
            return fields
                .into_iter()
                .find(|(n, _)| n == name)
                .map(|(_, ft)| ft);
        }
        None
    }

    /// Element type of `Vec<T>` (through a borrow).
    fn elem_ty(&self, ty: &str) -> Option<String> {
        let t = expand_alias_ty(ty, self.cur, self.cx);
        let t = strip_borrow(&t).map(|(_, i)| i.to_string()).unwrap_or(t);
        let (base, args) = split_generic(&t)?;
        if base == "Vec" && args.len() == 1 {
            Some(args[0].clone())
        } else {
            None
        }
    }

    /// Payload types of an enum variant, if the type is a known enum
    /// (`Option` / `Result` are builtins).
    fn variant_payload(&self, ty: &str, variant: &str) -> Option<Vec<String>> {
        let t = expand_alias_ty(ty, self.cur, self.cx);
        let (base, args) = split_generic(&t).unwrap_or((t.clone(), Vec::new()));
        match (base.as_str(), variant) {
            ("Option", "Some") if args.len() == 1 => Some(vec![args[0].clone()]),
            ("Option", "None") => Some(Vec::new()),
            ("Result", "Ok") if args.len() == 2 => Some(vec![args[0].clone()]),
            ("Result", "Err") if args.len() == 2 => Some(vec![args[1].clone()]),
            _ => self
                .cx
                .enum_variants(self.cur, &base)
                .and_then(|vs| vs.into_iter().find(|(n, _)| n == variant).map(|(_, p)| p)),
        }
    }

    /// Infer the (normalized) type of an expression. None means
    /// unresolvable — callers treat that as Copy (no move claim).
    fn infer(&self, e: &Expr) -> Option<String> {
        match e {
            Expr::Int(_) => Some("i32".to_string()),
            Expr::Str(_) => Some("&str".to_string()),
            Expr::Char(_) => Some("char".to_string()),
            Expr::Bool(_) => Some("bool".to_string()),
            Expr::Path(n) => self.local_ty(n),
            Expr::Field { recv, name } => {
                let rt = self.infer(recv)?;
                let rt = strip_borrow(&norm_ty(&rt))
                    .map(|(_, i)| i.to_string())
                    .unwrap_or(rt);
                self.field_ty(&rt, name)
            }
            Expr::Index { recv, .. } => {
                let rt = self.infer(recv)?;
                self.elem_ty(&rt)
            }
            Expr::Ref { mutable, inner } => {
                let it = self.infer(inner)?;
                Some(if *mutable {
                    format!("&mut {it}")
                } else {
                    format!("&{it}")
                })
            }
            Expr::Deref(inner) => {
                let it = self.infer(inner)?;
                let norm = norm_ty(&it);
                let (_, inner_ty) = strip_borrow(&norm)?;
                Some(inner_ty.to_string())
            }
            Expr::Unary(_, x) => self.infer(x),
            Expr::Binary(op, l, r) => {
                if op == "+" {
                    let lt = self.infer(l)?;
                    if norm_ty(&lt) == "String" {
                        return Some("String".to_string());
                    }
                    return Some(lt);
                }
                match op.as_str() {
                    "==" | "!=" | "<" | ">" | "<=" | ">=" | "&&" | "||" => {
                        Some("bool".to_string())
                    }
                    _ => self.infer(l).or_else(|| self.infer(r)),
                }
            }
            Expr::Range(_, _) => Some(RANGE_TY.to_string()),
            Expr::Cast(_, ty) => Some(norm_ty(ty)),
            Expr::Block(stmts) => block_value_ty(stmts, self),
            Expr::If { then, els, .. } => {
                let t = block_value_ty(then, self)?;
                let e = match els {
                    Some(e) => self.infer(e)?,
                    None => return None,
                };
                if norm_ty(&t) == norm_ty(&e) {
                    Some(t)
                } else {
                    None
                }
            }
            Expr::Loop(_) | Expr::While { .. } | Expr::For { .. } => Some("()".to_string()),
            Expr::Match { arms, .. } => {
                let mut ty: Option<String> = None;
                for arm in arms {
                    let at = match &arm.tail {
                        Some(t) => self.infer(t)?,
                        None => block_value_ty(&arm.stmts, self)?,
                    };
                    match &ty {
                        None => ty = Some(at),
                        Some(prev) if norm_ty(prev) == norm_ty(&at) => {}
                        Some(_) => return None,
                    }
                }
                ty
            }
            Expr::StructLit { name, .. } => Some(norm_ty(name)),
            Expr::BuiltinPrint { name, .. } => {
                if name == "format" {
                    Some("String".to_string())
                } else {
                    Some("()".to_string())
                }
            }
            Expr::Try(inner) => {
                let it = self.infer(inner)?;
                let (base, args) = split_generic(&norm_ty(&it))?;
                match (base.as_str(), args.len()) {
                    ("Option", 1) | ("Result", 2) => Some(args[0].clone()),
                    _ => None,
                }
            }
            Expr::Tuple(es) => {
                let mut parts = Vec::new();
                for x in es {
                    parts.push(self.infer(x)?);
                }
                Some(format!("({})", parts.join(", ")))
            }
            Expr::Array(es) => {
                let elem = es.first().and_then(|x| self.infer(x))?;
                Some(format!("[{}; {}]", elem, es.len()))
            }
            Expr::Call { func, args, .. } => self.infer_call(func, args),
            Expr::MethodCall { recv, name, args } => self.infer_method(recv, name, args),
        }
    }

    fn infer_call(&self, func: &Expr, args: &[Expr]) -> Option<String> {
        let Expr::Path(p) = func else {
            return None;
        };
        match p.as_str() {
            "Some" => {
                let t = args.first().and_then(|a| self.infer(a))?;
                Some(format!("Option<{t}>"))
            }
            "None" => Some("Option<_>".to_string()),
            "Ok" => {
                let t = args.first().and_then(|a| self.infer(a))?;
                Some(format!("Result<{t}, _>"))
            }
            "Err" => {
                let t = args.first().and_then(|a| self.infer(a))?;
                Some(format!("Result<_, {t}>"))
            }
            _ => {
                if let Some((_, ret)) = self.cx.fn_sig(self.cur, p) {
                    return ret.map(|r| norm_ty(&r));
                }
                // A struct / enum-constructor call: the value's type
                // is the type's name (`Mixed(1, 2)` is a `Mixed`;
                // `Shape::Circle(r)` is a `Shape`).
                if self.cx.is_struct_or_enum(self.cur, p) {
                    return Some(norm_ty(p));
                }
                if let Some((ty, _)) = p.rsplit_once("::") {
                    if self.cx.is_struct_or_enum(self.cur, ty) {
                        return Some(norm_ty(ty));
                    }
                }
                // `String::from` / `String::new` / `Vec::new` and
                // other `Type::assoc` shapes.
                let segs: Vec<&str> = p.split("::").collect();
                if segs.len() == 2 {
                    match (segs[0], segs[1]) {
                        ("String", "from") | ("String", "new") => {
                            return Some("String".to_string())
                        }
                        ("Vec", "new") => return Some("Vec<_>".to_string()),
                        _ => {}
                    }
                }
                None
            }
        }
    }

    fn infer_method(&self, recv: &Expr, name: &str, args: &[Expr]) -> Option<String> {
        match name {
            "split" => Some(ITER_TY.to_string()),
            "collect" => {
                let rt = self.infer(recv)?;
                if norm_ty(&rt) == ITER_TY {
                    Some("Vec<&str>".to_string())
                } else {
                    None
                }
            }
            "next" => {
                let rt = self.infer(recv)?;
                if norm_ty(&rt) == ITER_TY {
                    Some("Option<&str>".to_string())
                } else {
                    None
                }
            }
            "unwrap_or" | "unwrap" => {
                let rt = self.infer(recv)?;
                let (base, rargs) = split_generic(&norm_ty(&rt))?;
                match (base.as_str(), rargs.len()) {
                    ("Option", 1) | ("Result", 2) => Some(rargs[0].clone()),
                    _ => None,
                }
            }
            "len" => Some("i32".to_string()),
            "is_empty" | "contains" | "starts_with" | "ends_with" => {
                Some("bool".to_string())
            }
            "trim" => Some("&str".to_string()),
            "push" | "push_str" | "remove" => {
                let _ = args;
                Some("()".to_string())
            }
            "pop" => {
                let rt = self.infer(recv)?;
                let (_, inner) = strip_borrow(&norm_ty(&rt))
                    .map(|(m, i)| (m, i.to_string()))
                    .unwrap_or((false, rt));
                let (base, margs) = split_generic(&inner)?;
                if base == "Vec" && margs.len() == 1 {
                    Some(format!("Option<{}>", margs[0]))
                } else {
                    None
                }
            }
            _ => None,
        }
    }
}

/// Value type of a statement list: the type of a trailing `Stmt::Expr`
/// (a block tail), `()` otherwise. None when it cannot be told.
fn block_value_ty(stmts: &[Stmt], env: &Env) -> Option<String> {
    match stmts.last() {
        Some(Stmt::Expr(e)) => env.infer(e),
        Some(_) => Some("()".to_string()),
        None => Some("()".to_string()),
    }
}

// ---------- holders ----------

/// What kind of borrow a holder holds. `Direct` is a plain `&` /
/// `&mut` binding; the other kinds are the ones the existing borrow
/// pass does not register (its push check only knows `Direct` and
/// `Iter` bindings).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HolderKind {
    Direct,
    Iter,
    Collect,
    Derived,
    For,
}

/// One borrow holder: a binding (or a `for` loop) that holds a borrow
/// of `target` while it lives.
#[derive(Debug, Clone)]
struct Holder {
    name: String,
    target: Place,
    mutable: bool,
    kind: HolderKind,
    /// Statement that creates it (the `for` head for `For`).
    creation: (BlockId, usize),
    /// The `for` body's list id (For holders only), recorded at walk
    /// time from the original AST: the CFG's blocks hold cloned
    /// statements, so a body pointer read back from a block would not
    /// match `list_ptrs`.
    body_list: Option<ListId>,
    /// The holder this borrow reborrows (`let s = &mut *r` records
    /// `r`'s holder index), if any. A write through a reborrow
    /// suspends the source borrow while the chain lives (D-core
    /// r_a2); `Checker::reborrow_write_exempts` walks this chain.
    reborrow_of: Option<usize>,
    /// Points (block, next-statement index) where it is live.
    live: HashSet<(BlockId, usize)>,
}

impl Holder {
    fn describe(&self) -> String {
        match self.kind {
            HolderKind::Direct => format!(
                "{} borrow '{}' of '{}'",
                if self.mutable { "mutable" } else { "shared" },
                self.name,
                self.target.display()
            ),
            HolderKind::Iter => format!(
                "split iterator '{}' of '{}'",
                self.name,
                self.target.display()
            ),
            HolderKind::Collect => format!(
                "collected views '{}' of '{}'",
                self.name,
                self.target.display()
            ),
            HolderKind::Derived => format!(
                "derived borrow '{}' of '{}'",
                self.name,
                self.target.display()
            ),
            HolderKind::For => format!("split iterator of '{}' in the for loop", self.target.display()),
        }
    }
}

/// A statement-local temporary borrow (`&s` in call-argument
/// position): live for the rest of its statement.
#[derive(Debug, Clone)]
struct TempBorrow {
    target: Place,
    mutable: bool,
    /// The receiver's own borrow of a method call: exempt from that
    /// call's own E0502 check (a method may mutate through its own
    /// receiver borrow).
    is_receiver: bool,
}

/// Resolve an expression to the place it denotes, substituting a
/// borrow holder's target when descending through a field / index /
/// deref (mirrors `effective_place` in lower.rs). A bare `Path` of a
/// holder denotes the binding itself, not its target. None when the
/// expression is not a place.
fn resolve_place(e: &Expr, holders: &HashMap<String, usize>, all: &[Holder]) -> Option<Place> {
    match e {
        Expr::Path(n) => Some(Place::root(n)),
        Expr::Field { recv, name } => {
            let mut p = resolve_place(recv, holders, all)?;
            p = subst_holder_root(p, holders, all)?;
            p.segs.push(Seg::Field(name.clone()));
            Some(p)
        }
        Expr::Index { recv, .. } => {
            let mut p = resolve_place(recv, holders, all)?;
            p = subst_holder_root(p, holders, all)?;
            p.segs.push(Seg::Index);
            Some(p)
        }
        Expr::Deref(inner) => {
            let p = resolve_place(inner, holders, all)?;
            subst_holder_root(p, holders, all)
        }
        _ => None,
    }
}

/// If a place's root is a borrow holder, replace it with the holder's
/// target (keeping the segments). Otherwise the place unchanged.
fn subst_holder_root(
    p: Place,
    holders: &HashMap<String, usize>,
    all: &[Holder],
) -> Option<Place> {
    match holders.get(&p.root) {
        Some(&i) => {
            let mut t = all[i].target.clone();
            t.segs.extend(p.segs);
            Some(t)
        }
        None => Some(p),
    }
}

/// The split-iterator target an expression draws its borrow through,
/// if any: `s.split(..)` itself, a `collect()` / `next()` /
/// `unwrap_or()` chain rooted at one, an iterator binding, or a
/// `trim()` of a place.
fn iter_target_of(
    e: &Expr,
    holders: &HashMap<String, usize>,
    all: &[Holder],
) -> Option<Place> {
    match e {
        Expr::MethodCall { recv, name, .. } => match name.as_str() {
            "split" | "trim" => resolve_place(recv, holders, all),
            "collect" | "next" | "unwrap_or" | "unwrap" => iter_target_of(recv, holders, all),
            _ => None,
        },
        Expr::Path(n) => match holders.get(n) {
            Some(&i) if all[i].kind == HolderKind::Iter => Some(all[i].target.clone()),
            _ => None,
        },
        _ => None,
    }
}

// ---------- analysis: CFG + locals + holders + liveness ----------

/// A program point: (block, next-statement index). `i == len` is the
/// block exit point.
type Point = (BlockId, usize);

/// Per-function analysis input for the checker.
struct Analysis<'a> {
    cfg: Cfg,
    env: Env<'a>,
    holders: Vec<Holder>,
    /// (block, stmt) -> extra move set that reaches the block over
    /// that edge: match-arm tails of empty-stmts arms and non-block
    /// `else` values (their moves execute on the head->join edge).
    edge_moves: HashMap<(BlockId, BlockId), BTreeSet<Place>>,
    /// Predecessors per block (from the CFG).
    preds: Vec<Vec<BlockId>>,
}

impl<'a> Analysis<'a> {
    fn build(f: &'a FnItem, _mangled: &'a str, cur: &'a [String], cx: &'a Cx) -> Analysis<'a> {
        let cfg = Cfg::build(&f.body);
        let mut an = Analysis {
            cfg,
            env: Env {
                cx,
                cur,
                locals: HashMap::new(),
            },
            holders: Vec::new(),
            edge_moves: HashMap::new(),
            preds: Vec::new(),
        };
        // Params first (their types are declared).
        for p in &f.params {
            an.env
                .locals
                .insert(p.name.clone(), norm_ty(&expand_alias_ty(&p.ty, cur, cx)));
        }
        // Predecessors per block (from the CFG). Needed by the
        // liveness reachability below, so it is computed before it.
        let n = an.cfg.blocks.len();
        let mut preds = vec![Vec::new(); n];
        for b in &an.cfg.blocks {
            for (s, _) in &b.succs {
                preds[s.0].push(b.id);
            }
        }
        an.preds = preds;
        // Source-order walk: locals + holders together.
        let top_loc = (an.cfg.entry, 0);
        an.walk_list(&f.body, top_loc);
        // Liveness per holder generation (For holders: body points).
        an.compute_liveness();
        // Edge moves for empty-arm tails / non-block else values.
        an.edge_moves = an.compute_edge_moves();
        an
    }

    /// Location of a statement in a list: the CFG's own record, or
    /// the enclosing statement's location for value-position lists
    /// the CFG never split.
    fn stmt_loc(&self, list: &[Stmt], idx: usize, enclosing: Point) -> Point {
        if let Some(&list_id) = self.cfg.list_ptrs.get(&list.as_ptr()) {
            if let Some(&loc) = self.cfg.stmt_loc.get(&(list_id, idx)) {
                return loc;
            }
        }
        enclosing
    }

    /// Source-order walk of one statement list: infer local types and
    /// register holders. `enclosing` is the location of the statement
    /// that owns this list (the top list's is the entry point).
    fn walk_list(&mut self, stmts: &[Stmt], enclosing: Point) {
        for (idx, s) in stmts.iter().enumerate() {
            let loc = self.stmt_loc(stmts, idx, enclosing);
            self.walk_stmt(s, loc);
        }
    }

    fn walk_stmt(&mut self, s: &Stmt, loc: Point) {
        match s {
            Stmt::Let {
                name,
                ty,
                init,
                ..
            } => {
                let mut inferred: Option<String> = None;
                if let Some(t) = ty {
                    inferred = Some(norm_ty(&expand_alias_ty(t, self.env.cur, self.env.cx)));
                }
                if let Some(init) = init {
                    if inferred.is_none() {
                        inferred = self.env.infer(init);
                    }
                    self.register_holder(name, init, loc);
                    self.walk_expr(init, loc);
                }
                if let Some(t) = inferred {
                    // First binding wins: match arms / loop vars may
                    // bind the same name with different types in
                    // different arms; the checker looks the name up
                    // without arm context.
                    self.env.locals.entry(name.clone()).or_insert(t);
                }
            }
            Stmt::Assign { target, value } => {
                if let AssignTarget::Path(n) = target {
                    if let Expr::Ref { .. } = value {
                        self.register_holder(n, value, loc);
                    } else if !self.env.locals.contains_key(n) {
                        if let Some(t) = self.env.infer(value) {
                            self.env.locals.insert(n.clone(), t);
                        }
                    }
                }
                self.walk_expr(value, loc);
                match target {
                    AssignTarget::Field { recv, .. } | AssignTarget::Index { recv, .. } => {
                        self.walk_expr(recv, loc)
                    }
                    AssignTarget::Deref(inner) => self.walk_expr(inner, loc),
                    AssignTarget::Path(_) => {}
                }
            }
            Stmt::Return(e) => {
                if let Some(e) = e {
                    self.walk_expr(e, loc);
                }
            }
            Stmt::Expr(e) => self.walk_expr(e, loc),
            Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        }
    }

    /// Register a holder created by `let name = init` / `name = init`.
    fn register_holder(&mut self, name: &str, init: &Expr, loc: Point) {
        let by_name: HashMap<String, usize> = self
            .holders
            .iter()
            .enumerate()
            .map(|(i, h)| (h.name.clone(), i))
            .collect();
        match init {
            Expr::Ref { mutable, inner } => {
                if let Some(target) = resolve_place(inner, &by_name, &self.holders) {
                    // A `&mut *r` / `&*r` reborrows holder `r`: record
                    // the source so a write through this holder can
                    // exempt it (D-core r_a2).
                    let reborrow_of = match inner.as_ref() {
                        Expr::Deref(d) => match d.as_ref() {
                            Expr::Path(n) => by_name.get(n).copied(),
                            _ => None,
                        },
                        _ => None,
                    };
                    self.holders.push(Holder {
                        name: name.to_string(),
                        target,
                        mutable: *mutable,
                        kind: HolderKind::Direct,
                        creation: loc,
                        body_list: None,
                        reborrow_of,
                        live: HashSet::new(),
                    });
                }
            }
            Expr::MethodCall { name: m, .. } if m == "split" => {
                if let Some(target) = iter_target_of(init, &by_name, &self.holders) {
                    self.holders.push(Holder {
                        name: name.to_string(),
                        target,
                        mutable: false,
                        kind: HolderKind::Iter,
                        creation: loc,
                        body_list: None,
                        reborrow_of: None,
                        live: HashSet::new(),
                    });
                }
            }
            Expr::MethodCall { name: m, .. } if m == "collect" => {
                if let Some(target) = iter_target_of(init, &by_name, &self.holders) {
                    self.holders.push(Holder {
                        name: name.to_string(),
                        target,
                        mutable: false,
                        kind: HolderKind::Collect,
                        creation: loc,
                        body_list: None,
                        reborrow_of: None,
                        live: HashSet::new(),
                    });
                }
            }
            Expr::MethodCall { .. } => {
                // `next()` / `unwrap_or()` / `unwrap()` / `trim()`
                // chains rooted at a split iterator: a derived `&str`.
                if let Some(target) = iter_target_of(init, &by_name, &self.holders) {
                    self.holders.push(Holder {
                        name: name.to_string(),
                        target,
                        mutable: false,
                        kind: HolderKind::Derived,
                        creation: loc,
                        body_list: None,
                        reborrow_of: None,
                        live: HashSet::new(),
                    });
                }
            }
            Expr::Path(n) => {
                // Copying a borrow binding transfers the borrow.
                if let Some(&i) = by_name.get(n) {
                    let (target, mutable) = (self.holders[i].target.clone(), self.holders[i].mutable);
                    self.holders.push(Holder {
                        name: name.to_string(),
                        target,
                        mutable,
                        kind: self.holders[i].kind,
                        creation: loc,
                        body_list: None,
                        reborrow_of: self.holders[i].reborrow_of,
                        live: HashSet::new(),
                    });
                }
            }
            _ => {}
        }
    }

    fn walk_expr(&mut self, e: &Expr, loc: Point) {
        match e {
            Expr::Block(stmts) => self.walk_list(stmts, loc),
            Expr::If { cond, then, els } => {
                self.walk_expr(cond, loc);
                self.walk_list(then, loc);
                if let Some(e) = els {
                    self.walk_expr(e, loc);
                }
            }
            Expr::Loop(body) => self.walk_list(body, loc),
            Expr::While { cond, body } => {
                self.walk_expr(cond, loc);
                self.walk_list(body, loc);
            }
            Expr::For { var, iter, body } => {
                self.walk_expr(iter, loc);
                // The loop var's type comes from the iterable.
                if let Some(it) = self.env.infer(iter) {
                    let vt = for_var_ty(&it, self.env.cx, self.env.cur);
                    if let Some(vt) = vt {
                        self.env.locals.entry(var.clone()).or_insert(vt);
                    }
                }
                // A `for` over a split iterator registers the loop
                // itself as a holder of the source (live in the body).
                let by_name: HashMap<String, usize> = self
                    .holders
                    .iter()
                    .enumerate()
                    .map(|(i, h)| (h.name.clone(), i))
                    .collect();
                if let Some(target) = iter_target_of(iter, &by_name, &self.holders) {
                    self.holders.push(Holder {
                        name: format!("<for@{}:{}>", loc.0.0, loc.1),
                        target,
                        mutable: false,
                        kind: HolderKind::For,
                        creation: loc,
                        body_list: self.cfg.list_ptrs.get(&body.as_ptr()).copied(),
                        reborrow_of: None,
                        live: HashSet::new(),
                    });
                }
                self.walk_list(body, loc);
            }
            Expr::Match { scrutinee, arms } => {
                self.walk_expr(scrutinee, loc);
                let st = self.env.infer(scrutinee);
                for arm in arms {
                    if let Pattern::Variant { path, bindings } = &arm.pattern {
                        let variant = path.rsplit("::").next().unwrap_or(path);
                        if let Some(st) = &st {
                            if let Some(payload) = self.env.variant_payload(st, variant) {
                                for (i, b) in bindings.iter().enumerate() {
                                    if b != "_" {
                                        if let Some(pt) = payload.get(i) {
                                            self.env
                                                .locals
                                                .entry(b.clone())
                                                .or_insert(pt.clone());
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.walk_list(&arm.stmts, loc);
                    if let Some(t) = &arm.tail {
                        self.walk_expr(t, loc);
                    }
                }
            }
            Expr::Call { func, args, .. } => {
                self.walk_expr(func, loc);
                for a in args {
                    self.walk_expr(a, loc);
                }
            }
            Expr::MethodCall { recv, args, .. } => {
                self.walk_expr(recv, loc);
                for a in args {
                    self.walk_expr(a, loc);
                }
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => self.walk_expr(recv, loc),
            Expr::Index { recv, idx } => {
                self.walk_expr(recv, loc);
                self.walk_expr(idx, loc);
            }
            Expr::Ref { inner, .. } => self.walk_expr(inner, loc),
            Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => self.walk_expr(x, loc),
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.walk_expr(l, loc);
                self.walk_expr(r, loc);
            }
            Expr::StructLit { fields, .. } => {
                for (_, v) in fields {
                    self.walk_expr(v, loc);
                }
            }
            Expr::BuiltinPrint { args, .. } => {
                for a in args {
                    self.walk_expr(a, loc);
                }
            }
            Expr::Tuple(xs) | Expr::Array(xs) => {
                for x in xs {
                    self.walk_expr(x, loc);
                }
            }
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => {}
        }
    }

    /// Successors of a point in the point graph (see `live_points`).
    fn point_succs(&self, p: Point) -> Vec<Point> {
        let (b, i) = p;
        let n = self.cfg.blocks[b.0].stmts.len();
        if i < n {
            vec![(b, i + 1)]
        } else {
            self.cfg.blocks[b.0]
                .succs
                .iter()
                .map(|(s, _)| (*s, 0))
                .collect()
        }
    }

    /// Predecessors of a point in the point graph.
    fn point_preds(&self, p: Point) -> Vec<Point> {
        let (b, i) = p;
        if i > 0 {
            vec![(b, i - 1)]
        } else {
            self.preds[b.0]
                .iter()
                .map(|&pb| (pb, self.cfg.blocks[pb.0].stmts.len()))
                .collect()
        }
    }

    /// Does statement `s` use `name` at its own point? A
    /// statement-position `if` / `while` / `for` / `match` counts only
    /// its head part (condition / iterator / scrutinee): the bodies
    /// are separate CFG blocks with their own points, and counting the
    /// head for a body use would carry the use around the back edge to
    /// the previous iteration's statements (a borrow created in the
    /// body would look live at a push later in the same body). A
    /// `loop` has no head use. Value-position control flow is not
    /// split, so its enclosing statement still counts whole.
    fn stmt_head_uses_name(s: &Stmt, name: &str) -> bool {
        match s {
            Stmt::Expr(e) => match e {
                Expr::If { cond, .. } => expr_uses_name(cond, name),
                Expr::While { cond, .. } => expr_uses_name(cond, name),
                Expr::For { iter, .. } => expr_uses_name(iter, name),
                Expr::Match { scrutinee, .. } => expr_uses_name(scrutinee, name),
                Expr::Loop(_) => false,
                _ => stmt_uses_name(s, name),
            },
            _ => stmt_uses_name(s, name),
        }
    }

    /// Use points of a holder name: (block, stmt) where the statement
    /// uses the name at its own point (see `stmt_head_uses_name`).
    fn use_points(&self, name: &str) -> Vec<Point> {
        let mut out = Vec::new();
        for b in &self.cfg.blocks {
            for (i, s) in b.stmts.iter().enumerate() {
                if Self::stmt_head_uses_name(s, name) {
                    out.push((b.id, i));
                }
            }
        }
        out
    }

    /// Creation points of a holder name (other generations are
    /// blockers for this one).
    fn creation_points(&self, name: &str) -> Vec<Point> {
        self.holders
            .iter()
            .filter(|h| h.name == name)
            .map(|h| h.creation)
            .collect()
    }

    fn compute_liveness(&mut self) {
        let names: Vec<String> = {
            let mut ns: Vec<String> = self.holders.iter().map(|h| h.name.clone()).collect();
            ns.sort();
            ns.dedup();
            ns
        };
        // For-loop holders first: their live set is the body subtree.
        for hi in 0..self.holders.len() {
            if self.holders[hi].kind == HolderKind::For {
                let loc = self.holders[hi].creation;
                let body_list = self.holders[hi].body_list;
                self.holders[hi].live = self.for_body_points(loc, body_list);
            }
        }
        for name in &names {
            let uses = self.use_points(name);
            let creations = self.creation_points(name);
            let gens: Vec<usize> = self
                .holders
                .iter()
                .enumerate()
                .filter(|(_, h)| &h.name == name && h.kind != HolderKind::For)
                .map(|(i, _)| i)
                .collect();
            for gi in gens {
                let creation = self.holders[gi].creation;
                let blockers: HashSet<Point> = creations
                    .iter()
                    .copied()
                    .filter(|&c| c != creation)
                    .collect();
                // Forward from just after the creation: defined set.
                let start = self.after_point(creation);
                let defined = self.reach_forward(start, &blockers);
                // Uses of this generation: reachable without blockers.
                let gen_uses: Vec<Point> = uses
                    .iter()
                    .copied()
                    .filter(|&u| u != creation && defined.contains(&u))
                    .collect();
                // Backward from the uses: live set. The walk also
                // stops at this generation's own creation: a use
                // reached only by passing backward through it belongs
                // to the next iteration's re-creation of the same name
                // (a borrow created in a loop body, used, then pushed
                // in the same body is dead at the push — the D5
                // in-body release; the next iteration re-borrows).
                // Without the stop, the back edge carries the use
                // around to the previous iteration's push and the
                // borrow looks live there.
                let mut back_blockers = blockers.clone();
                back_blockers.insert(creation);
                let live_back = self.reach_backward(&gen_uses, &back_blockers);
                let live: HashSet<Point> = defined.intersection(&live_back).copied().collect();
                self.holders[gi].live = live;
            }
        }
    }

    /// The point just after a statement: the next index in its block,
    /// or the block exit point.
    fn after_point(&self, p: Point) -> Point {
        (p.0, p.1 + 1)
    }

    /// Forward reachability from `start`, never stepping into a
    /// blocker point.
    fn reach_forward(&self, start: Point, blockers: &HashSet<Point>) -> HashSet<Point> {
        let mut seen = HashSet::new();
        if blockers.contains(&start) {
            return seen;
        }
        let mut q = VecDeque::new();
        seen.insert(start);
        q.push_back(start);
        while let Some(p) = q.pop_front() {
            for s in self.point_succs(p) {
                if blockers.contains(&s) || !seen.insert(s) {
                    continue;
                }
                q.push_back(s);
            }
        }
        seen
    }

    /// Backward reachability from `uses`, never stepping through a
    /// blocker point.
    fn reach_backward(&self, uses: &[Point], blockers: &HashSet<Point>) -> HashSet<Point> {
        let mut seen = HashSet::new();
        let mut q = VecDeque::new();
        for &u in uses {
            if blockers.contains(&u) {
                continue;
            }
            if seen.insert(u) {
                q.push_back(u);
            }
        }
        while let Some(p) = q.pop_front() {
            for s in self.point_preds(p) {
                if blockers.contains(&s) || !seen.insert(s) {
                    continue;
                }
                q.push_back(s);
            }
        }
        seen
    }

    /// Points inside a `for` body: every statement whose (list, idx)
    /// walks up the owner chain to the body's list, plus the `for`
    /// statement itself. Falls back to just the `for` statement when
    /// the body list was never split (value-position `for`).
    fn for_body_points(&self, for_loc: Point, body_list: Option<ListId>) -> HashSet<Point> {
        let mut out = HashSet::new();
        out.insert(for_loc);
        let Some(body_list) = body_list else {
            return out;
        };
        for b in &self.cfg.blocks {
            for i in 0..b.stmts.len() {
                let Some(&(list, _)) = self.cfg.block_loc.get(&(b.id, i)) else {
                    continue;
                };
                let mut cur = list;
                let mut found = cur == body_list;
                while !found {
                    match self.cfg.list_owner.get(&cur) {
                        Some(&(owner, _)) => {
                            cur = owner;
                            found = cur == body_list;
                        }
                        None => break,
                    }
                }
                if found {
                    out.insert((b.id, i));
                }
            }
        }
        out
    }

    /// Edge moves for match-arm tails (empty-stmts arms) and
    /// non-block `else` values: their moves execute on the head->join
    /// edge. Computed by a dry run of the tail / else value against an
    /// empty moved set.
    fn compute_edge_moves(&self) -> HashMap<(BlockId, BlockId), BTreeSet<Place>> {
        let mut edge_moves: HashMap<(BlockId, BlockId), BTreeSet<Place>> = HashMap::new();
        let ck = Checker::new(self);
        for b in 0..self.cfg.blocks.len() {
            let stmts = self.cfg.blocks[b].stmts.clone();
            for (i, stmt) in stmts.iter().enumerate() {
                let Stmt::Expr(e) = stmt else { continue };
                match e {
                    Expr::Match { arms, .. } => {
                        let arm_succs: Vec<BlockId> = self.cfg.blocks[b]
                            .succs
                            .iter()
                            .filter(|(_, k)| *k == crate::dseg::EdgeKind::MatchArm)
                            .map(|(s, _)| *s)
                            .collect();
                        for (ai, arm) in arms.iter().enumerate() {
                            if !arm.stmts.is_empty() {
                                continue;
                            }
                            let Some(tail) = &arm.tail else { continue };
                            let Some(&join) = arm_succs.get(ai) else { continue };
                            let mut scratch = BTreeSet::new();
                            let mut slot: Option<RsaError> = None;
                            let mut flow = LoopFlow::default();
                            ck.step_expr(
                                tail,
                                &mut scratch,
                                None,
                                (BlockId(b), i),
                                &mut Vec::new(),
                                &mut flow,
                                &mut slot,
                            );
                            edge_moves
                                .entry((BlockId(b), join))
                                .or_default()
                                .extend(scratch);
                        }
                    }
                    Expr::If { els, .. } => {
                        let Some(els) = els else { continue };
                        if matches!(els.as_ref(), Expr::Block(_)) {
                            continue;
                        }
                        // A non-block else value executes on the
                        // head->join edge (the second Branch succ).
                        let Some((join, _)) = self.cfg.blocks[b]
                            .succs
                            .iter()
                            .filter(|(_, k)| *k == crate::dseg::EdgeKind::Branch)
                            .nth(1)
                            .map(|(s, _)| (*s, ()))
                        else {
                            continue;
                        };
                        let mut scratch = BTreeSet::new();
                        let mut slot: Option<RsaError> = None;
                        let mut flow = LoopFlow::default();
                        ck.step_expr(
                            els,
                            &mut scratch,
                            None,
                            (BlockId(b), i),
                            &mut Vec::new(),
                            &mut flow,
                            &mut slot,
                        );
                        edge_moves
                            .entry((BlockId(b), join))
                            .or_default()
                            .extend(scratch);
                    }
                    _ => {}
                }
            }
        }
        edge_moves
    }
}

/// Loop-var type from an iterable's type: `Vec<T>` -> `T`, a range ->
/// `i32`, a split iterator -> `&str`, a borrow of one of those -> the
/// same element type.
fn for_var_ty(iter_ty: &str, cx: &Cx, cur: &[String]) -> Option<String> {
    let t = norm_ty(iter_ty);
    if t == ITER_TY {
        return Some("&str".to_string());
    }
    if t == RANGE_TY {
        return Some("i32".to_string());
    }
    let t = strip_borrow(&t).map(|(_, i)| i.to_string()).unwrap_or(t);
    if t == RANGE_TY {
        return Some("i32".to_string());
    }
    let (base, args) = split_generic(&t)?;
    if base == "Vec" && args.len() == 1 {
        Some(args[0].clone())
    } else {
        let _ = (cx, cur);
        None
    }
}

// ---------- checker: the moved-state dataflow ----------

/// Break / continue states collected while stepping a statement list
/// inside a value-position loop (the loop's own fixpoint consumes
/// them). A `break` / `continue` at block level is a CFG edge
/// instead, so the block transfer discards its `LoopFlow`.
#[derive(Debug, Default)]
struct LoopFlow {
    breaks: Vec<BTreeSet<Place>>,
    continues: Vec<BTreeSet<Place>>,
}

/// How a place is used: by value (possibly with an expected type for
/// borrow coercion) or as a borrow (no move).
enum UseMode<'b> {
    Value { expected: Option<&'b str> },
    Borrow,
}

/// Expected-type marker meaning "this value is used as a borrow, not
/// a move" (println! / format! arguments, `&str` method arguments,
/// unknown-callee call arguments). `use_place` only reads
/// `ty_is_borrow` of it, so any borrow spelling works.
const BORROW_EXPECTED: &str = "&str";

/// Mutating methods (mirrors `MUTATING_METHODS` in lower.rs): they
/// borrow their receiver mutably.
const MUTATING_METHODS: &[&str] = &["push", "pop", "remove", "push_str"];

/// Is a method's i-th argument taken by value? `push` / `insert`'s
/// element, `unwrap_or`'s default and `get`'s index are; every other
/// argument of the known methods is a borrow (`&str` / `char`), and
/// unknown methods default to borrow (conservative: a missed move is
/// the pre-existing behaviour, a false rejection would break valid
/// code).
fn method_arg_is_value(name: &str, i: usize) -> bool {
    matches!((name, i), ("push", 0) | ("insert", 1) | ("unwrap_or", 0) | ("get", 0))
}

/// Is this expression a place (a root, field, index or deref chain)?
fn place_denoting(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Path(_) | Expr::Field { .. } | Expr::Index { .. } | Expr::Deref(_)
    )
}

/// The checker: the moved-state dataflow over one function's CFG.
pub(crate) struct Checker<'a> {
    an: &'a Analysis<'a>,
}

impl<'a> Checker<'a> {
    pub(crate) fn new(an: &'a Analysis<'a>) -> Self {
        Self { an }
    }

    /// name -> holder index (holders are few; rebuilt per call).
    fn by_name(&self) -> HashMap<String, usize> {
        self.an
            .holders
            .iter()
            .enumerate()
            .map(|(i, h)| (h.name.clone(), i))
            .collect()
    }

    fn resolve(&self, e: &Expr) -> Option<Place> {
        let by_name = self.by_name();
        resolve_place(e, &by_name, &self.an.holders)
    }

    /// An assignment target as a place, plus the holder the write
    /// goes through, if the target's root is a borrow holder (`*m =
    /// v` writes through `m` itself, so `m` is not a conflict for
    /// the E0506 check).
    fn assign_target_place(&self, t: &AssignTarget) -> (Option<Place>, Option<usize>) {
        let by_name = self.by_name();
        let writer = match t {
            AssignTarget::Path(n) => by_name.get(n).copied(),
            AssignTarget::Field { recv, .. }
            | AssignTarget::Index { recv, .. }
            | AssignTarget::Deref(recv) => {
                let mut e = recv.as_ref();
                loop {
                    match e {
                        Expr::Path(n) => break by_name.get(n).copied(),
                        Expr::Field { recv, .. }
                        | Expr::Index { recv, .. }
                        | Expr::Deref(recv) => e = recv.as_ref(),
                        _ => break None,
                    }
                }
            }
        };
        let place: Option<Place> = (|| {
            match t {
                AssignTarget::Path(n) => Some(Place::root(n)),
                AssignTarget::Field { recv, name } => {
                    let mut p = resolve_place(recv, &by_name, &self.an.holders)?;
                    p = subst_holder_root(p, &by_name, &self.an.holders)?;
                    p.segs.push(Seg::Field(name.clone()));
                    Some(p)
                }
                AssignTarget::Index { recv, .. } => {
                    let mut p = resolve_place(recv, &by_name, &self.an.holders)?;
                    p = subst_holder_root(p, &by_name, &self.an.holders)?;
                    p.segs.push(Seg::Index);
                    Some(p)
                }
                AssignTarget::Deref(inner) => {
                    let p = resolve_place(inner, &by_name, &self.an.holders)?;
                    subst_holder_root(p, &by_name, &self.an.holders)
                }
            }
        })();
        (place, writer)
    }

    /// Holders live at this point (their `live` set contains it).
    fn holders_live_at(&self, loc: Point) -> Vec<usize> {
        self.an
            .holders
            .iter()
            .enumerate()
            .filter(|(_, h)| h.live.contains(&loc))
            .map(|(i, _)| i)
            .collect()
    }

    /// First live borrow (a holder of one of `kinds`, or a statement
    /// temp) overlapping `p` at this point, as a description for the
    /// error message. `exclude` skips one holder by index — the
    /// borrow a write goes through (`*m = v` writes through `m`
    /// itself, so `m` is not a conflict). None when nothing live
    /// overlaps.
    fn live_overlap(
        &self,
        p: &Place,
        loc: Point,
        temps: &[TempBorrow],
        kinds: &[HolderKind],
        exclude: Option<usize>,
    ) -> Option<String> {
        for gi in self.holders_live_at(loc) {
            if Some(gi) == exclude {
                continue;
            }
            let h = &self.an.holders[gi];
            if kinds.contains(&h.kind) && h.target.overlaps(p) {
                return Some(h.describe());
            }
        }
        for t in temps {
            if t.target.overlaps(p) {
                return Some(format!(
                    "temporary {} borrow of '{}'{}",
                    if t.mutable { "mutable" } else { "shared" },
                    t.target.display(),
                    if t.is_receiver { " (method receiver)" } else { "" }
                ));
            }
        }
        None
    }

    fn is_moved(&self, p: &Place, state: &BTreeSet<Place>) -> bool {
        state.iter().any(|m| m.overlaps(p))
    }

    /// Use a place. Borrow mode only checks moved-ness; value mode
    /// also moves it (unless it is Copy, or the expected type is a
    /// borrow — `let x: &str = s;` borrows, it does not move).
    fn use_place(
        &self,
        p: &Place,
        state: &mut BTreeSet<Place>,
        mode: UseMode<'_>,
        loc: Point,
        temps: &[TempBorrow],
        err: &mut Option<RsaError>,
    ) {
        if err.is_some() {
            return;
        }
        if self.is_moved(p, state) {
            *err = Some(RsaError::lower(format!(
                "use of moved value: '{}' (rustc E0382)",
                p.display()
            )));
            return;
        }
        let UseMode::Value { expected } = mode else {
            return;
        };
        if let Some(exp) = expected {
            if ty_is_borrow(exp) {
                return;
            }
        }
        let is_copy = match self.an.env.place_ty(p) {
            Some(t) => ty_is_copy(&t, self.an.env.cx, self.an.env.cur),
            None => true,
        };
        if is_copy {
            return;
        }
        // E0505: a live borrow still holds this place.
        if let Some(desc) = self.live_overlap(
            p,
            loc,
            temps,
            &[
                HolderKind::Direct,
                HolderKind::Iter,
                HolderKind::Collect,
                HolderKind::Derived,
                HolderKind::For,
            ],
            None,
        ) {
            *err = Some(RsaError::lower(format!(
                "cannot move out of '{}' because it is borrowed (rustc E0505): {} is still live",
                p.display(),
                desc
            )));
            return;
        }
        state.insert(p.clone());
    }

    /// The reborrow chain from holder `w` up to its root: `w` first,
    /// then each `reborrow_of` source. Bounded: a corrupted chain
    /// cannot loop forever.
    fn reborrow_chain_from(&self, w: usize) -> Vec<usize> {
        let mut chain = vec![w];
        let mut cur = w;
        for _ in 0..self.an.holders.len() {
            match self.an.holders[cur].reborrow_of {
                Some(next) => {
                    if chain.contains(&next) {
                        break;
                    }
                    chain.push(next);
                    cur = next;
                }
                None => break,
            }
        }
        chain
    }

    /// D-core (r_a2) / D-IMPL-2 (muse 41268): does a write through
    /// reborrow `w` at `loc` exempt the borrow `b` on `w`'s reborrow
    /// chain? Yes iff `b`'s next use at or after this statement comes
    /// strictly after the last use of every chain member from `w`
    /// down to `b`'s child — i.e. at every remaining use of `b`, no
    /// chain member is still live, so `b` is only used again once the
    /// whole reborrow chain is dead. The write itself counts as a use
    /// of `w`, so a write-through that IS `w`'s last use still
    /// exempts. (List indices in lower.rs become CFG points here:
    /// "at or after" is forward reachability from `loc`, "last use"
    /// is liveness at the use point.)
    fn reborrow_write_exempts(&self, w: usize, b: usize, loc: Point) -> bool {
        let chain = self.reborrow_chain_from(w);
        let Some(pos) = chain.iter().position(|&i| i == b) else {
            return false;
        };
        // Chain members from `w` down to `b`'s child (excluding `b`).
        let members = &chain[..pos];
        // `b`'s next uses: use points of this generation at or after
        // `loc` (forward-reachable, and live — a use past a rebind
        // belongs to the next generation, not this one).
        let fwd = self.an.reach_forward(loc, &HashSet::new());
        let bname = self.an.holders[b].name.clone();
        let next_uses: Vec<Point> = self
            .an
            .use_points(&bname)
            .into_iter()
            .filter(|&u| self.an.holders[b].live.contains(&u) && fwd.contains(&u))
            .collect();
        if next_uses.is_empty() {
            return false;
        }
        next_uses.iter().all(|&u| {
            members
                .iter()
                .all(|&m| !self.an.holders[m].live.contains(&u))
        })
    }

    /// Is this point inside a nested statement list (its list has an
    /// owner — a loop / branch / match arm or a bare inner block)?
    /// The borrow pass's `check_nested` rejects writes in nested
    /// lists with "inside a loop / branch ... live across it"
    /// whenever a live borrow overlaps, while a write in the
    /// top-level list gets the plain "still live" wording. Only the
    /// top list has no owner. A control-flow head's own point also
    /// counts: arm tails and non-block else values are stepped with
    /// the head's point, and they sit in nested lists.
    fn point_in_nested_list(&self, loc: Point) -> bool {
        // A check at a control-flow head's own point is always for
        // something nested inside it (an arm tail, a non-block else
        // value, a value-position arm): the head statement is stepped
        // with its own point while its arms are separate blocks, so a
        // write reported here sits in a nested list. (A head statement
        // is never itself an assignment, so this cannot misfire for a
        // top-level write.)
        if let Some(Stmt::Expr(
            Expr::If { .. }
            | Expr::While { .. }
            | Expr::For { .. }
            | Expr::Loop(_)
            | Expr::Match { .. },
        )) = self.an.cfg.blocks[loc.0.0].stmts.get(loc.1)
        {
            return true;
        }
        let Some(&(list, _)) = self.an.cfg.block_loc.get(&loc) else {
            return false;
        };
        self.an.cfg.list_owner.contains_key(&list)
    }

    /// Assignment to a borrowed place (rustc E0506). All holder kinds
    /// count, plus the statement's temps (`s = f(&s);` is E0506: the
    /// temp lives until the end of the statement, past the write).
    /// The existing borrow pass does not check assignments at all.
    /// The message mirrors the borrow pass's `check_assign` wording
    /// (backticked names): a write inside a loop / branch whose
    /// borrow is used after it says "live across it"; a write through
    /// a reborrow names the chain when the source is the conflict.
    /// `write_chain` is the reborrow chain the write goes through
    /// (empty for a bare rebind); `exclude` is the holder the write
    /// goes through, never itself a conflict.
    fn check_assign(
        &self,
        target: &Place,
        loc: Point,
        temps: &[TempBorrow],
        err: &mut Option<RsaError>,
        exclude: Option<usize>,
        write_chain: &[usize],
    ) {
        if err.is_some() {
            return;
        }
        for gi in self.holders_live_at(loc) {
            if Some(gi) == exclude {
                continue;
            }
            let h = &self.an.holders[gi];
            if !h.target.overlaps(target) {
                continue;
            }
            // D-core (r_a2): a write through a reborrow exempts a
            // borrow on its chain while the chain is suspended.
            if write_chain.contains(&gi) {
                let w = write_chain[0];
                if self.reborrow_write_exempts(w, gi, loc) {
                    continue;
                }
            }
            // "Live across it" when the write sits in a nested list
            // (see `point_in_nested_list`) and the borrow is used
            // inside or after it — the borrow pass's nested-write
            // wording, not a top-level conflict.
            let across = self.point_in_nested_list(loc);
            // Name the reborrow chain when the conflict sits on it
            // (the chain from the written-through reborrow down to
            // the conflicting source, inclusive).
            let chain_note = match write_chain.iter().position(|&i| i == gi) {
                Some(pos) => format!(
                    "; the write goes through reborrow chain `{}`",
                    write_chain[..=pos]
                        .iter()
                        .map(|&i| self.an.holders[i].name.as_str())
                        .collect::<Vec<_>>()
                        .join(" -> ")
                ),
                None => String::new(),
            };
            if across {
                *err = Some(RsaError::lower(format!(
                    "cannot write `{}` inside a loop / branch while borrow `{}` is live across it (rustc E0506): {} is still live{}",
                    target.display(),
                    h.name,
                    h.describe(),
                    chain_note
                )));
            } else {
                *err = Some(RsaError::lower(format!(
                    "cannot assign to `{}` while borrow `{}` is still live (rustc E0506): {} is still live{}",
                    target.display(),
                    h.name,
                    h.describe(),
                    chain_note
                )));
            }
            return;
        }
        // Statement temps: no reborrow chain, no exemption. The old
        // wording is kept here (no test names a temp in the new
        // format, and the temp has no binding name to backtick).
        for t in temps {
            if t.target.overlaps(target) {
                *err = Some(RsaError::lower(format!(
                    "cannot assign to '{}' because it is borrowed (rustc E0506): temporary {} borrow of '{}'{} is still live",
                    target.display(),
                    if t.mutable { "mutable" } else { "shared" },
                    t.target.display(),
                    if t.is_receiver { " (method receiver)" } else { "" }
                )));
                return;
            }
        }
    }

    /// The holder a `&mut` creation reborrows, if its inner expression
    /// is a deref (possibly through fields / indices) of a borrow
    /// binding (mirrors `reborrow_source` in lower.rs): a reborrow
    /// does not conflict with its own source borrow.
    fn reborrow_source_holder(&self, inner: &Expr) -> Option<usize> {
        let mut e = inner;
        loop {
            match e {
                Expr::Deref(d) => match d.as_ref() {
                    Expr::Path(n) => return self.by_name().get(n).copied(),
                    _ => return None,
                },
                Expr::Field { recv, .. } | Expr::Index { recv, .. } => e = recv.as_ref(),
                _ => return None,
            }
        }
    }

    /// A `&mut` borrow is created (a `let m = &mut s;` / `m = &mut s;`
    /// holder init) while a borrow still holds the place (rustc
    /// E0502). All holder kinds count — `Direct` included: the borrow
    /// pass rejects two live `&mut` aliases / `&` + `&mut` here, and
    /// this check runs first, so a later error must not shadow it
    /// (neg_two_live_mut / neg_shared_and_mut). The reborrow source
    /// is exempt (a reborrow does not conflict with its own source).
    /// The message mirrors the borrow pass's wording (backticked
    /// names). `Iter` conflicts stay the borrow pass's G3
    /// registration's (it registers split iterators as shared borrows
    /// there, not as `&mut` creations).
    fn check_borrow_creation(
        &self,
        target: &Place,
        loc: Point,
        temps: &[TempBorrow],
        err: &mut Option<RsaError>,
        exclude: Option<usize>,
    ) {
        if err.is_some() {
            return;
        }
        for gi in self.holders_live_at(loc) {
            if Some(gi) == exclude {
                continue;
            }
            let h = &self.an.holders[gi];
            if !matches!(
                h.kind,
                HolderKind::Direct
                    | HolderKind::Collect
                    | HolderKind::Derived
                    | HolderKind::For
            ) {
                continue;
            }
            if !h.target.overlaps(target) {
                continue;
            }
            *err = Some(RsaError::lower(format!(
                "cannot borrow `{}` while borrow `{}` is still live (rustc E0502): {} is still live",
                target.display(),
                h.name,
                h.describe()
            )));
            return;
        }
        // Statement temps: no reborrow source, no exemption. The old
        // wording is kept here (a temp has no binding name to
        // backtick).
        for t in temps {
            if t.target.overlaps(target) {
                *err = Some(RsaError::lower(format!(
                    "cannot borrow '{}' as mutable because it is also borrowed as immutable (rustc E0502): temporary {} borrow of '{}'{} is still live",
                    target.display(),
                    if t.mutable { "mutable" } else { "shared" },
                    t.target.display(),
                    if t.is_receiver { " (method receiver)" } else { "" }
                )));
                return;
            }
        }
    }

    /// A mutating method call (`push` / `pop` / `remove` /
    /// `push_str`) on a place a live split / collect / derived / for
    /// borrow still holds (rustc E0502). `Iter` conflicts stay the
    /// existing borrow pass's G3 registration's. A plain `&` binding's
    /// push conflict is the borrow pass's too
    /// (DEF-RSA-PUSH-WHILE-SHARED-LIVE) — but this check runs first,
    /// and a later use of the borrow would otherwise shadow it with a
    /// generic E0505 (the match-arm tail use in
    /// `rejects_push_before_match_tail_use`), so it is reported here
    /// in the borrow pass's own words. Liveness here is the same NLL
    /// test as its D6 relaxation (dead at the call on every path);
    /// when the borrow is dead this check stays silent and the borrow
    /// pass still runs afterwards.
    fn check_mutating(
        &self,
        target: &Place,
        method: &str,
        loc: Point,
        temps: &[TempBorrow],
        err: &mut Option<RsaError>,
    ) {
        if err.is_some() {
            return;
        }
        for gi in self.holders_live_at(loc) {
            let h = &self.an.holders[gi];
            if h.kind == HolderKind::Direct && !h.mutable && h.target.overlaps(target) {
                *err = Some(RsaError::lower(format!(
                    "cannot call mutating method `{method}` on `{}` while shared borrow `{}` is still in scope (DEF-RSA-PUSH-WHILE-SHARED-LIVE: a shared borrow of the container is live across a push / pop / remove)",
                    target.display(),
                    h.name
                )));
                return;
            }
        }
        if let Some(desc) = self.live_overlap(
            target,
            loc,
            temps,
            &[HolderKind::Collect, HolderKind::Derived, HolderKind::For],
            None,
        ) {
            *err = Some(RsaError::lower(format!(
                "cannot borrow '{}' as mutable because it is also borrowed as immutable (rustc E0502): {} is still live",
                target.display(),
                desc
            )));
        }
    }

    /// Step a place-denoting expression as a borrow use (the place
    /// itself is borrowed, not moved): its index sub-expressions as
    /// value uses, the place itself as a borrow. A non-place expr is
    /// stepped as a value. Only the outermost place is checked: a
    /// field access `w.n` borrows `w.n`, not the whole `w`, so a
    /// different field of `w` being moved is no conflict (partial
    /// moves are legal); the full-place check covers the base being
    /// moved.
    fn step_place_use(
        &self,
        e: &Expr,
        state: &mut BTreeSet<Place>,
        loc: Point,
        temps: &mut Vec<TempBorrow>,
        flow: &mut LoopFlow,
        err: &mut Option<RsaError>,
    ) -> bool {
        match e {
            Expr::Path(n) => {
                let p = Place::root(n);
                self.use_place(&p, state, UseMode::Borrow, loc, temps, err);
                true
            }
            Expr::Field { recv, .. } | Expr::Deref(recv) => {
                self.step_place_indices(recv, state, loc, temps, flow, err);
                if let Some(p) = self.resolve(e) {
                    self.use_place(&p, state, UseMode::Borrow, loc, temps, err);
                }
                true
            }
            Expr::Index { recv, idx } => {
                self.step_place_indices(recv, state, loc, temps, flow, err);
                self.step_expr(idx, state, None, loc, temps, flow, err);
                if let Some(p) = self.resolve(e) {
                    self.use_place(&p, state, UseMode::Borrow, loc, temps, err);
                }
                true
            }
            _ => self.step_expr(e, state, None, loc, temps, flow, err),
        }
    }

    /// Step only the index sub-expressions of a place chain (no
    /// moved/borrow checks on the places themselves — the caller
    /// checks the outermost place).
    fn step_place_indices(
        &self,
        e: &Expr,
        state: &mut BTreeSet<Place>,
        loc: Point,
        temps: &mut Vec<TempBorrow>,
        flow: &mut LoopFlow,
        err: &mut Option<RsaError>,
    ) {
        match e {
            Expr::Field { recv, .. } | Expr::Deref(recv) => {
                self.step_place_indices(recv, state, loc, temps, flow, err);
            }
            Expr::Index { recv, idx } => {
                self.step_place_indices(recv, state, loc, temps, flow, err);
                self.step_expr(idx, state, None, loc, temps, flow, err);
            }
            _ => {}
        }
    }

    /// Step an expression. Returns whether it falls through (an
    /// expression that never completes — a diverging loop — returns
    /// false). `expected` is the type the value is used as, when
    /// known: a borrow type makes a top-level place use a borrow,
    /// not a move.
    #[allow(clippy::too_many_arguments)]
    fn step_expr(
        &self,
        e: &Expr,
        state: &mut BTreeSet<Place>,
        expected: Option<&str>,
        loc: Point,
        temps: &mut Vec<TempBorrow>,
        flow: &mut LoopFlow,
        err: &mut Option<RsaError>,
    ) -> bool {
        if err.is_some() {
            return false;
        }
        match e {
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) => true,
            Expr::Path(n) => {
                let p = Place::root(n);
                self.use_place(
                    &p,
                    state,
                    UseMode::Value { expected },
                    loc,
                    temps,
                    err,
                );
                true
            }
            Expr::Field { recv, .. } => {
                self.step_place_indices(recv, state, loc, temps, flow, err);
                if let Some(p) = self.resolve(e) {
                    self.use_place(
                        &p,
                        state,
                        UseMode::Value { expected },
                        loc,
                        temps,
                        err,
                    );
                }
                true
            }
            Expr::Index { recv, idx } => {
                self.step_place_indices(recv, state, loc, temps, flow, err);
                self.step_expr(idx, state, None, loc, temps, flow, err);
                if let Some(p) = self.resolve(e) {
                    self.use_place(
                        &p,
                        state,
                        UseMode::Value { expected },
                        loc,
                        temps,
                        err,
                    );
                }
                true
            }
            Expr::Deref(inner) => {
                self.step_place_indices(inner, state, loc, temps, flow, err);
                if let Some(p) = self.resolve(e) {
                    self.use_place(
                        &p,
                        state,
                        UseMode::Value { expected },
                        loc,
                        temps,
                        err,
                    );
                }
                true
            }
            Expr::Ref { mutable, inner } => {
                // The inner is a place (borrowed) or a value expr.
                if place_denoting(inner) {
                    self.step_place_use(inner, state, loc, temps, flow, err);
                } else {
                    self.step_expr(inner, state, None, loc, temps, flow, err);
                }
                // A temp borrow for the rest of the statement (a
                // holder init is special-cased in step_stmt and never
                // reaches here).
                if let Some(p) = self.resolve(inner) {
                    temps.push(TempBorrow {
                        target: p,
                        mutable: *mutable,
                        is_receiver: false,
                    });
                }
                true
            }
            Expr::Unary(_, x) => {
                let snap = temps.len();
                self.step_expr(x, state, None, loc, temps, flow, err);
                temps.truncate(snap);
                true
            }
            Expr::Binary(op, l, r) => {
                let snap = temps.len();
                if op == "+" {
                    // `a + b`: the lhs is by value, the rhs borrowed
                    // (`String + &str`).
                    self.step_expr(l, state, None, loc, temps, flow, err);
                    self.step_expr(r, state, Some(BORROW_EXPECTED), loc, temps, flow, err);
                } else {
                    self.step_expr(l, state, Some(BORROW_EXPECTED), loc, temps, flow, err);
                    self.step_expr(r, state, Some(BORROW_EXPECTED), loc, temps, flow, err);
                }
                temps.truncate(snap);
                true
            }
            Expr::Range(l, r) => {
                let snap = temps.len();
                self.step_expr(l, state, None, loc, temps, flow, err);
                self.step_expr(r, state, None, loc, temps, flow, err);
                temps.truncate(snap);
                true
            }
            Expr::Cast(x, _) => {
                let snap = temps.len();
                self.step_expr(x, state, None, loc, temps, flow, err);
                temps.truncate(snap);
                true
            }
            Expr::Try(inner) => {
                let snap = temps.len();
                self.step_expr(inner, state, None, loc, temps, flow, err);
                temps.truncate(snap);
                true
            }
            Expr::Tuple(xs) | Expr::Array(xs) => {
                let snap = temps.len();
                for x in xs {
                    self.step_expr(x, state, None, loc, temps, flow, err);
                }
                temps.truncate(snap);
                true
            }
            Expr::StructLit { name, fields } => {
                let snap = temps.len();
                let flds = self
                    .an
                    .env
                    .cx
                    .struct_fields(self.an.env.cur, name)
                    .unwrap_or_default();
                for (fname, fe) in fields {
                    let exp = flds
                        .iter()
                        .find(|(n, _)| n == fname)
                        .map(|(_, t)| t.as_str());
                    self.step_expr(fe, state, exp, loc, temps, flow, err);
                }
                temps.truncate(snap);
                true
            }
            Expr::BuiltinPrint { args, .. } => {
                // print! / println! / eprintln! / format!: the args
                // are formatted by reference — borrowed, never moved.
                let snap = temps.len();
                for a in args {
                    self.step_expr(a, state, Some(BORROW_EXPECTED), loc, temps, flow, err);
                }
                temps.truncate(snap);
                true
            }
            Expr::Call { func, args, .. } => {
                let snap = temps.len();
                self.step_place_use(func, state, loc, temps, flow, err);
                let sig = match func.as_ref() {
                    Expr::Path(p) => self.an.env.cx.fn_sig(self.an.env.cur, p),
                    _ => None,
                };
                // Enum constructors take their payload by value.
                let is_ctor = matches!(func.as_ref(), Expr::Path(p) if p == "Some" || p == "Ok" || p == "Err");
                for (i, a) in args.iter().enumerate() {
                    let exp: Option<&str> = if is_ctor {
                        None
                    } else {
                        match &sig {
                            Some((params, _)) => {
                                params.get(i).map(|s| s.as_str())
                            }
                            // Unknown callee: borrow (conservative).
                            None => Some(BORROW_EXPECTED),
                        }
                    };
                    self.step_expr(a, state, exp, loc, temps, flow, err);
                }
                temps.truncate(snap);
                true
            }
            Expr::MethodCall { recv, name, args } => {
                let snap = temps.len();
                self.step_place_use(recv, state, loc, temps, flow, err);
                let recv_place = self.resolve(recv);
                let is_mutating = MUTATING_METHODS.contains(&name.as_str());
                // The receiver is borrowed for the call (mutably for
                // a mutating method); live during the argument
                // evaluation (`s.push_str(&s)` is E0502).
                let recv_temp_idx = recv_place.as_ref().map(|rp| {
                    temps.push(TempBorrow {
                        target: rp.clone(),
                        mutable: is_mutating,
                        is_receiver: true,
                    });
                    temps.len() - 1
                });
                for (i, a) in args.iter().enumerate() {
                    let exp: Option<&str> = if method_arg_is_value(name, i) {
                        None
                    } else {
                        Some(BORROW_EXPECTED)
                    };
                    self.step_expr(a, state, exp, loc, temps, flow, err);
                }
                // The receiver borrow ends with the call.
                if let Some(idx) = recv_temp_idx {
                    temps.remove(idx);
                }
                // A mutating method borrows the receiver mutably.
                if is_mutating {
                    if let Some(rp) = &recv_place {
                        self.check_mutating(rp, name.as_str(), loc, temps, err);
                    }
                }
                temps.truncate(snap);
                true
            }
            Expr::Block(stmts) => {
                let outer: Vec<TempBorrow> = temps.to_vec();
                self.step_list(stmts, state, loc, &outer, expected, flow, err)
            }
            Expr::If { cond, then, els } => {
                let snap = temps.len();
                self.step_expr(cond, state, None, loc, temps, flow, err);
                let head_temps: Vec<TempBorrow> = temps[snap..].to_vec();
                let outer: Vec<TempBorrow> = temps[..snap].to_vec();
                let mut then_state = state.clone();
                let mut then_flow = LoopFlow::default();
                let then_ft = self.step_list(
                    then,
                    &mut then_state,
                    loc,
                    &outer,
                    expected,
                    &mut then_flow,
                    err,
                );
                flow.breaks.extend(then_flow.breaks);
                flow.continues.extend(then_flow.continues);
                let mut else_state = state.clone();
                let mut else_ft = true;
                match els {
                    Some(e) => match e.as_ref() {
                        Expr::Block(bstmts) => {
                            let mut else_flow = LoopFlow::default();
                            else_ft = self.step_list(
                                bstmts,
                                &mut else_state,
                                loc,
                                &outer,
                                expected,
                                &mut else_flow,
                                err,
                            );
                            flow.breaks.extend(else_flow.breaks);
                            flow.continues.extend(else_flow.continues);
                        }
                        _ => {
                            let mut etemps: Vec<TempBorrow> = outer.clone();
                            else_ft = self.step_expr(
                                e,
                                &mut else_state,
                                expected,
                                loc,
                                &mut etemps,
                                flow,
                                err,
                            );
                        }
                    },
                    None => {}
                }
                // Join: only arms that fall through reach the join.
                let mut joined = BTreeSet::new();
                if then_ft {
                    joined.extend(then_state.iter().cloned());
                }
                if else_ft {
                    joined.extend(else_state.iter().cloned());
                }
                if then_ft || else_ft {
                    *state = joined;
                }
                // The head temps live for the rest of the enclosing
                // statement; the arms' temps die with the arms.
                temps.truncate(snap);
                temps.extend(head_temps);
                then_ft || else_ft
            }
            Expr::While { cond, body } => {
                let snap = temps.len();
                let mut head = state.clone();
                let mut breaks: BTreeSet<Place> = BTreeSet::new();
                let mut first_cond_temps: Option<Vec<TempBorrow>> = None;
                let mut iters = 0usize;
                loop {
                    iters += 1;
                    if iters > 1000 {
                        break;
                    }
                    let mut next = head.clone();
                    // The condition is re-evaluated each iteration.
                    let mut ct: Vec<TempBorrow> = temps[..snap].to_vec();
                    self.step_expr(
                        cond,
                        &mut next,
                        None,
                        loc,
                        &mut ct,
                        &mut LoopFlow::default(),
                        err,
                    );
                    if first_cond_temps.is_none() {
                        first_cond_temps = Some(ct[snap..].to_vec());
                    }
                    let outer: Vec<TempBorrow> = temps[..snap].to_vec();
                    let mut flow2 = LoopFlow::default();
                    let body_ft =
                        self.step_list(body, &mut next, loc, &outer, None, &mut flow2, err);
                    let mut joined = head.clone();
                    if body_ft {
                        joined.extend(next.iter().cloned());
                    }
                    for c in &flow2.continues {
                        joined.extend(c.iter().cloned());
                    }
                    let mut new_breaks = breaks.clone();
                    for b in &flow2.breaks {
                        new_breaks.extend(b.iter().cloned());
                    }
                    if joined == head && new_breaks == breaks {
                        head = joined;
                        breaks = new_breaks;
                        break;
                    }
                    head = joined;
                    breaks = new_breaks;
                }
                // Exit: the head state (the condition was evaluated
                // and failed) union the break states.
                let mut exit = head.clone();
                exit.extend(breaks.iter().cloned());
                *state = exit;
                temps.truncate(snap);
                if let Some(ct) = first_cond_temps {
                    temps.extend(ct);
                }
                true
            }
            Expr::Loop(body) => {
                let outer: Vec<TempBorrow> = temps.to_vec();
                let entry = state.clone();
                let (head, breaks) = self.loop_fixpoint(&entry, body, loc, &outer, err);
                if breaks.is_empty() {
                    // The loop never breaks: the code after it is
                    // unreachable; keep the head state (conservative).
                    *state = head;
                    false
                } else {
                    *state = breaks;
                    true
                }
            }
            Expr::For { iter, body, .. } => {
                // The iterator is evaluated once.
                let snap = temps.len();
                self.step_expr(iter, state, None, loc, temps, flow, err);
                let iter_temps: Vec<TempBorrow> = temps[snap..].to_vec();
                let outer: Vec<TempBorrow> = temps[..snap].to_vec();
                let entry = state.clone();
                let (head, breaks) = self.loop_fixpoint(&entry, body, loc, &outer, err);
                // Exit: the head state (zero iterations) union the
                // break states.
                let mut exit = head.clone();
                exit.extend(breaks.iter().cloned());
                *state = exit;
                temps.truncate(snap);
                temps.extend(iter_temps);
                true
            }
            Expr::Match { scrutinee, arms } => {
                let snap = temps.len();
                self.step_expr(scrutinee, state, None, loc, temps, flow, err);
                let head_temps: Vec<TempBorrow> = temps[snap..].to_vec();
                // The scrutinee's surviving temps live through the
                // arms (the match is on the scrutinee); a condition's
                // temps do not reach its bodies (rustc P2), but a
                // match scrutinee's do.
                let outer: Vec<TempBorrow> = temps.to_vec();
                let mut joined = BTreeSet::new();
                let mut any_ft = false;
                for arm in arms {
                    let mut arm_state = state.clone();
                    let mut arm_flow = LoopFlow::default();
                    let arm_ft = self.step_list(
                        &arm.stmts,
                        &mut arm_state,
                        loc,
                        &outer,
                        None,
                        &mut arm_flow,
                        err,
                    );
                    let mut tail_ft = true;
                    if let Some(tail) = &arm.tail {
                        let mut ttemps: Vec<TempBorrow> = outer.clone();
                        tail_ft = self.step_expr(
                            tail,
                            &mut arm_state,
                            expected,
                            loc,
                            &mut ttemps,
                            &mut arm_flow,
                            err,
                        );
                    }
                    flow.breaks.extend(arm_flow.breaks);
                    flow.continues.extend(arm_flow.continues);
                    if arm_ft && tail_ft {
                        any_ft = true;
                        joined.extend(arm_state.iter().cloned());
                    }
                }
                if any_ft {
                    *state = joined;
                }
                temps.truncate(snap);
                temps.extend(head_temps);
                any_ft
            }
        }
    }

    /// Fixpoint over a loop body (value position): `head` is the
    /// may-state at the loop head (entry union back-edge effects).
    /// Returns the head state and the union of the break states.
    /// (A `while`'s condition is re-evaluated each iteration, so it
    /// has its own fixpoint above and does not use this helper.)
    fn loop_fixpoint(
        &self,
        entry: &BTreeSet<Place>,
        body: &[Stmt],
        loc: Point,
        outer_temps: &[TempBorrow],
        err: &mut Option<RsaError>,
    ) -> (BTreeSet<Place>, BTreeSet<Place>) {
        let mut head = entry.clone();
        let mut breaks: BTreeSet<Place> = BTreeSet::new();
        let mut iters = 0usize;
        loop {
            iters += 1;
            if iters > 1000 {
                break;
            }
            let mut next = head.clone();
            let mut flow = LoopFlow::default();
            let body_ft = self.step_list(body, &mut next, loc, outer_temps, None, &mut flow, err);
            let mut joined = head.clone();
            if body_ft {
                joined.extend(next.iter().cloned());
            }
            for c in &flow.continues {
                joined.extend(c.iter().cloned());
            }
            let mut new_breaks = breaks.clone();
            for b in &flow.breaks {
                new_breaks.extend(b.iter().cloned());
            }
            if joined == head && new_breaks == breaks {
                head = joined;
                breaks = new_breaks;
                break;
            }
            head = joined;
            breaks = new_breaks;
        }
        (head, breaks)
    }

    /// Step a statement list (value position). `tail_expected` is the
    /// expected type of a trailing `Stmt::Expr` (the list's value).
    /// Returns whether the list falls through.
    #[allow(clippy::too_many_arguments)]
    fn step_list(
        &self,
        stmts: &[Stmt],
        state: &mut BTreeSet<Place>,
        loc: Point,
        outer_temps: &[TempBorrow],
        tail_expected: Option<&str>,
        flow: &mut LoopFlow,
        err: &mut Option<RsaError>,
    ) -> bool {
        for (i, s) in stmts.iter().enumerate() {
            let is_last = i + 1 == stmts.len();
            let tail_exp = if is_last { tail_expected } else { None };
            if !self.step_stmt(s, state, loc, outer_temps, tail_exp, flow, err, false) {
                return false;
            }
            if err.is_some() {
                return false;
            }
        }
        true
    }

    /// Step one statement. `outer_temps` are the temps live from the
    /// enclosing statement (for nested lists); the statement's own
    /// temps start from them. `tail_expected` applies when this
    /// statement is the trailing `Stmt::Expr` of a value list.
    /// `is_block_stmt` is true when the statement is a real block
    /// statement (stepped from the block loop): statement-position
    /// control flow is then head-only, the CFG splits the arms.
    /// Returns whether the statement falls through.
    #[allow(clippy::too_many_arguments)]
    fn step_stmt(
        &self,
        s: &Stmt,
        state: &mut BTreeSet<Place>,
        loc: Point,
        outer_temps: &[TempBorrow],
        tail_expected: Option<&str>,
        flow: &mut LoopFlow,
        err: &mut Option<RsaError>,
        is_block_stmt: bool,
    ) -> bool {
        if err.is_some() {
            return false;
        }
        let mut temps: Vec<TempBorrow> = outer_temps.to_vec();
        match s {
            Stmt::Let { ty, init, .. } => {
                let Some(init) = init else {
                    return true;
                };
                let expected = ty.as_deref();
                match init {
                    Expr::Ref { mutable, inner } => {
                        self.step_place_use(inner, state, loc, &mut temps, flow, err);
                        if *mutable {
                            if let Some(p) = self.resolve(inner) {
                                self.check_borrow_creation(&p, loc, &temps, err, self.reborrow_source_holder(inner));
                            }
                        }
                        true
                    }
                    _ => self.step_expr(init, state, expected, loc, &mut temps, flow, err),
                }
            }
            Stmt::Assign { target, value } => {
                // The value is evaluated first; the write follows.
                let (target_place, writer) = self.assign_target_place(target);
                let value_expected: Option<String> = target_place
                    .as_ref()
                    .and_then(|tp| self.an.env.place_ty(tp));
                let ft = match value {
                    Expr::Ref { mutable, inner } => {
                        self.step_place_use(inner, state, loc, &mut temps, flow, err);
                        if *mutable {
                            if let Some(p) = self.resolve(inner) {
                                self.check_borrow_creation(&p, loc, &temps, err, self.reborrow_source_holder(inner));
                            }
                        }
                        true
                    }
                    _ => self.step_expr(
                        value,
                        state,
                        value_expected.as_deref(),
                        loc,
                        &mut temps,
                        flow,
                        err,
                    ),
                };
                // The target's address sub-expressions (index, base).
                match target {
                    AssignTarget::Field { recv, .. } => {
                        self.step_place_use(recv, state, loc, &mut temps, flow, err);
                    }
                    AssignTarget::Index { recv, idx } => {
                        self.step_place_use(recv, state, loc, &mut temps, flow, err);
                        self.step_expr(idx, state, None, loc, &mut temps, flow, err);
                    }
                    AssignTarget::Deref(inner) => {
                        self.step_place_use(inner, state, loc, &mut temps, flow, err);
                    }
                    AssignTarget::Path(_) => {}
                }
                if let Some(tp) = target_place {
                    if err.is_none() {
                        // E0382: a strict ancestor of the target is
                        // moved (rustc P3: `let t = w; w.s = ...;`).
                        if let Some(anc) = state
                            .iter()
                            .find(|m| m.is_prefix_of(&tp) && **m != tp)
                        {
                            *err = Some(RsaError::lower(format!(
                                "cannot assign to '{}' because it is part of a moved value '{}' (rustc E0382)",
                                tp.display(),
                                anc.display()
                            )));
                        }
                    }
                    if err.is_none() {
                        // The reborrow chain the write goes through:
                        // only a deref / field / index write goes
                        // through a borrow; a bare rebind (`r = ..`)
                        // replaces the binding instead (the old
                        // pass's `written_through` is None for it
                        // too).
                        let write_chain: Vec<usize> = match target {
                            AssignTarget::Deref(_)
                            | AssignTarget::Field { .. }
                            | AssignTarget::Index { .. } => writer
                                .map(|w| self.reborrow_chain_from(w))
                                .unwrap_or_default(),
                            AssignTarget::Path(_) => Vec::new(),
                        };
                        self.check_assign(&tp, loc, &temps, err, writer, &write_chain);
                    }
                    if err.is_none() {
                        // Re-initialization: clear the target and
                        // everything under it.
                        state.retain(|m| !(m == &tp || tp.is_prefix_of(m)));
                    }
                }
                ft
            }
            Stmt::Return(e) => {
                if let Some(e) = e {
                    // Returning a value moves it (a borrow-typed
                    // place is Copy, so no expected type is needed).
                    self.step_expr(e, state, None, loc, &mut temps, flow, err);
                }
                false
            }
            Stmt::Expr(e) => {
                if is_block_stmt {
                    match e {
                        Expr::If { cond, els, .. } => {
                            // Head only: the arms are separate blocks.
                            self.step_expr(cond, state, None, loc, &mut temps, flow, err);
                            // A non-block else value is checked against
                            // the head state (its moves are on the
                            // head->join edge, see edge_moves).
                            if let Some(els) = els {
                                if !matches!(els.as_ref(), Expr::Block(_)) {
                                    let mut scratch = state.clone();
                                    let mut slot: Option<RsaError> = None;
                                    self.step_expr(
                                        els,
                                        &mut scratch,
                                        None,
                                        loc,
                                        &mut Vec::new(),
                                        &mut LoopFlow::default(),
                                        &mut slot,
                                    );
                                    if slot.is_some() {
                                        *err = slot;
                                    }
                                }
                            }
                            true
                        }
                        Expr::While { cond, .. } => {
                            self.step_expr(cond, state, None, loc, &mut temps, flow, err);
                            true
                        }
                        Expr::For { iter, .. } => {
                            self.step_expr(iter, state, None, loc, &mut temps, flow, err);
                            true
                        }
                        Expr::Loop(_) => true,
                        Expr::Match { scrutinee, arms } => {
                            self.step_expr(scrutinee, state, None, loc, &mut temps, flow, err);
                            // Empty-stmts arm tails are checked against
                            // the head state (their moves are on the
                            // head->join edge).
                            for arm in arms {
                                if !arm.stmts.is_empty() {
                                    continue;
                                }
                                if let Some(tail) = &arm.tail {
                                    let mut scratch = state.clone();
                                    let mut slot: Option<RsaError> = None;
                                    self.step_expr(
                                        tail,
                                        &mut scratch,
                                        None,
                                        loc,
                                        &mut Vec::new(),
                                        &mut LoopFlow::default(),
                                        &mut slot,
                                    );
                                    if slot.is_some() {
                                        *err = slot;
                                        break;
                                    }
                                }
                            }
                            true
                        }
                        // A block as a statement is never pushed by
                        // the CFG builder (its inner list is built
                        // separately); nothing to step here.
                        Expr::Block(_) => true,
                        _ => self.step_expr(e, state, tail_expected, loc, &mut temps, flow, err),
                    }
                } else {
                    self.step_expr(e, state, tail_expected, loc, &mut temps, flow, err)
                }
            }
            Stmt::Break => {
                flow.breaks.push(state.clone());
                false
            }
            Stmt::Continue => {
                flow.continues.push(state.clone());
                false
            }
            Stmt::Release(_) => true,
        }
    }

    /// Transfer function of one block: step its statements in order
    /// from `in_state`. Errors are discarded here (the fixpoint runs
    /// on error-free prefixes); the final pass reports them.
    fn transfer(&self, block: BlockId, in_state: &BTreeSet<Place>) -> BTreeSet<Place> {
        let mut state = in_state.clone();
        let mut slot: Option<RsaError> = None;
        for (i, stmt) in self.an.cfg.blocks[block.0].stmts.iter().enumerate() {
            let mut flow = LoopFlow::default();
            self.step_stmt(
                stmt,
                &mut state,
                (block, i),
                &[],
                None,
                &mut flow,
                &mut slot,
                true,
            );
        }
        state
    }

    /// The check: a forward may-analysis over the blocks (join =
    /// union, iterate to a fixpoint — the transfer is monotone in the
    /// in-state, so it converges), then a final pass in block order
    /// reporting the first error.
    fn check(&self) -> RsaResult<()> {
        let n = self.an.cfg.blocks.len();
        let mut in_state: Vec<BTreeSet<Place>> = vec![BTreeSet::new(); n];
        let mut out_state: Vec<BTreeSet<Place>> = vec![BTreeSet::new(); n];
        let mut iter = 0usize;
        loop {
            iter += 1;
            assert!(iter <= 10_000, "moveck: fixpoint did not converge");
            let mut changed = false;
            for b in 0..n {
                let mut new_in = BTreeSet::new();
                for &p in &self.an.preds[b] {
                    new_in.extend(out_state[p.0].iter().cloned());
                    if let Some(extra) = self.an.edge_moves.get(&(p, BlockId(b))) {
                        new_in.extend(extra.iter().cloned());
                    }
                }
                if new_in != in_state[b] {
                    in_state[b] = new_in;
                    changed = true;
                }
                let new_out = self.transfer(BlockId(b), &in_state[b]);
                if new_out != out_state[b] {
                    out_state[b] = new_out;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        // Entry-only in-states: for each block, the union of the
        // out-states of predecessors that do not arrive over a loop
        // back edge (BackEdge / Continue). The statements before a
        // loop in its head block execute once, at loop entry, and a
        // `for` iterator is evaluated once — but the head block is
        // re-entered over the back edge, so its plain in-state
        // carries moves the loop itself made and re-checking the
        // pre-loop statements against it is a false E0382 (a
        // `for x in v` after `v.push(1)`, a hoisted `__s05_view_0`
        // before `for c in s.chars()`). The final pass below checks
        // those statements against the entry state instead.
        let mut entry_in: Vec<BTreeSet<Place>> = vec![BTreeSet::new(); n];
        for b in 0..n {
            let mut s = BTreeSet::new();
            for &p in &self.an.preds[b] {
                let is_back = self.an.cfg.blocks[p.0].succs.iter().any(|(t, k)| {
                    *t == BlockId(b) && matches!(k, EdgeKind::BackEdge | EdgeKind::Continue)
                });
                if is_back {
                    continue;
                }
                s.extend(out_state[p.0].iter().cloned());
                if let Some(extra) = self.an.edge_moves.get(&(p, BlockId(b))) {
                    s.extend(extra.iter().cloned());
                }
            }
            entry_in[b] = s;
        }
        // Final pass in block order: the first error wins.
        for b in 0..n {
            let mut state = in_state[b].clone();
            let mut slot: Option<RsaError> = None;
            let stmts = &self.an.cfg.blocks[b].stmts;
            // A loop head (build_while closes its block right after
            // the loop statement, so it is always last): check the
            // statements before it against the entry state.
            let loop_at = stmts
                .iter()
                .rposition(|s| matches!(s, Stmt::Expr(Expr::For { .. } | Expr::While { .. })));
            match loop_at {
                Some(k) => {
                    let mut estate = entry_in[b].clone();
                    for (i, stmt) in stmts.iter().enumerate().take(k) {
                        let mut flow = LoopFlow::default();
                        self.step_stmt(
                            stmt,
                            &mut estate,
                            (BlockId(b), i),
                            &[],
                            None,
                            &mut flow,
                            &mut slot,
                            true,
                        );
                        if let Some(e) = slot {
                            return Err(e);
                        }
                    }
                    // The loop head itself: a `for` iterator is
                    // evaluated once (entry state); a `while`
                    // condition is re-evaluated each iteration
                    // (entry + back-edge state).
                    if matches!(stmts[k], Stmt::Expr(Expr::For { .. })) {
                        let mut flow = LoopFlow::default();
                        self.step_stmt(
                            &stmts[k],
                            &mut estate,
                            (BlockId(b), k),
                            &[],
                            None,
                            &mut flow,
                            &mut slot,
                            true,
                        );
                        if let Some(e) = slot {
                            return Err(e);
                        }
                    } else {
                        let mut wstate = state.clone();
                        wstate.extend(estate.iter().cloned());
                        let mut flow = LoopFlow::default();
                        self.step_stmt(
                            &stmts[k],
                            &mut wstate,
                            (BlockId(b), k),
                            &[],
                            None,
                            &mut flow,
                            &mut slot,
                            true,
                        );
                        if let Some(e) = slot {
                            return Err(e);
                        }
                    }
                    // No statements follow a loop head in its block;
                    // if any ever did, step them with the may-state.
                    state.extend(estate.iter().cloned());
                    for (i, stmt) in stmts.iter().enumerate().skip(k + 1) {
                        let mut flow = LoopFlow::default();
                        self.step_stmt(
                            stmt,
                            &mut state,
                            (BlockId(b), i),
                            &[],
                            None,
                            &mut flow,
                            &mut slot,
                            true,
                        );
                        if let Some(e) = slot {
                            return Err(e);
                        }
                    }
                }
                None => {
                    for (i, stmt) in stmts.iter().enumerate() {
                        let mut flow = LoopFlow::default();
                        self.step_stmt(
                            stmt,
                            &mut state,
                            (BlockId(b), i),
                            &[],
                            None,
                            &mut flow,
                            &mut slot,
                            true,
                        );
                        if let Some(e) = slot {
                            return Err(e);
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// ---------- cluster 2: mutability (rustc E0596) ----------

/// Methods that take `&mut self`: calling one on a place whose
/// binding is not declared `mut` and is not a `&mut` borrow is rustc
/// E0596. `MUTATING_METHODS` (E0502) is the same set minus `next` —
/// `next()` mutates the iterator, not the borrowed string, so it is
/// not an E0502 conflict, but it does need a mutable iterator.
const MUT_SELF_METHODS: &[&str] = &["push", "pop", "remove", "push_str", "next"];

/// What a binding holds, as far as a `&mut self` call cares: a
/// `&mut` borrow can be mutated through, a shared borrow or an owned
/// value cannot unless the binding is declared `mut`, and Unknown
/// (unresolvable shape) is allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BorrowKind {
    Mut,
    Shared,
    Owned,
    Unknown,
}

/// One binding in a scope: its declared `mut` plus its borrow kind.
#[derive(Debug, Clone, Copy)]
struct Binding {
    mutable: bool,
    kind: BorrowKind,
}

/// Borrow kind of a declared type string (annotation or param type),
/// alias-expanded. `expand_alias_ty` normalizes (strips whitespace),
/// so `&mut` is matched without a trailing space; a shared borrow
/// of a type literally named `mut...` would also match, but that
/// only ever allows a call (a missed rejection), never rejects valid
/// code — a true `&mut T` always has this prefix.
fn ty_kind(ty: &str, cur: &[String], cx: &Cx) -> BorrowKind {
    let t = expand_alias_ty(ty, cur, cx);
    if t.starts_with("&mut") {
        BorrowKind::Mut
    } else if t.starts_with('&') {
        BorrowKind::Shared
    } else {
        BorrowKind::Owned
    }
}

/// The `__s05_view_` temps `hoist_str_views` introduces stand for
/// temporary values (a `format!` result), not user bindings, so a
/// mutating call on one is never E0596.
fn is_hoist_temp(name: &str) -> bool {
    name.starts_with("__s05_view_")
}

/// The lexical mutability checker: one scope stack over the hoisted
/// body. No dataflow — mutability is a property of the declaration.
struct MutCk<'a> {
    scopes: Vec<HashMap<String, Binding>>,
    cur: &'a [String],
    cx: &'a Cx,
}

impl<'a> MutCk<'a> {
    fn new(f: &FnItem, cur: &'a [String], cx: &'a Cx) -> Self {
        let mut ck = MutCk {
            scopes: vec![HashMap::new()],
            cur,
            cx,
        };
        for p in &f.params {
            ck.declare(
                p.name.clone(),
                Binding {
                    mutable: p.mutable,
                    kind: ty_kind(&p.ty, cur, cx),
                },
            );
        }
        ck
    }

    fn declare(&mut self, name: String, b: Binding) {
        if let Some(top) = self.scopes.last_mut() {
            top.insert(name, b);
        }
    }

    fn lookup(&self, name: &str) -> Option<Binding> {
        self.scopes.iter().rev().find_map(|s| s.get(name).copied())
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// Borrow kind of a `let` from its annotation (which wins) or,
    /// unannotated, from the shape of its initializer.
    fn let_kind(&self, ty: &Option<String>, init: &Option<Expr>) -> BorrowKind {
        if let Some(t) = ty {
            return ty_kind(t, self.cur, self.cx);
        }
        match init {
            None => BorrowKind::Unknown,
            Some(e) => self.init_kind(e),
        }
    }

    /// Borrow kind of an initializer's value. Method results are
    /// classified by the method: `trim` yields `&str`, `next` /
    /// `unwrap` / `unwrap_or` are left Unknown (payload-dependent),
    /// every other known method yields an owned value; no subset
    /// method returns a `&mut` borrow.
    fn init_kind(&self, e: &Expr) -> BorrowKind {
        match e {
            Expr::Ref { mutable, .. } => {
                if *mutable {
                    BorrowKind::Mut
                } else {
                    BorrowKind::Shared
                }
            }
            Expr::Path(n) => self.lookup(n).map_or(BorrowKind::Unknown, |b| b.kind),
            Expr::MethodCall { name, .. } => match name.as_str() {
                "trim" => BorrowKind::Shared,
                "split" | "chars" | "collect" | "to_string" | "push" | "push_str" | "pop"
                | "remove" | "len" | "get" | "count" | "contains" | "clone" | "next" => {
                    BorrowKind::Owned
                }
                _ => BorrowKind::Unknown,
            },
            Expr::Call { func, .. } => match func.as_ref() {
                Expr::Path(p)
                    if matches!(
                        p.as_str(),
                        "Vec::new" | "String::new" | "String::from" | "Some" | "None" | "Ok"
                            | "Err"
                    ) =>
                {
                    BorrowKind::Owned
                }
                _ => BorrowKind::Unknown,
            },
            Expr::Int(_)
            | Expr::Str(_)
            | Expr::Char(_)
            | Expr::Bool(_)
            | Expr::Tuple(_)
            | Expr::Array(_)
            | Expr::StructLit { .. }
            | Expr::Range(..)
            | Expr::Binary(..)
            | Expr::Unary(..)
            | Expr::Cast(..)
            | Expr::BuiltinPrint { .. } => BorrowKind::Owned,
            _ => BorrowKind::Unknown,
        }
    }

    /// Is this place mutable for a `&mut self` call: its root
    /// binding is declared `mut`, or is a `&mut` borrow (possibly
    /// through field / index steps), or it is a temporary / unknown.
    fn place_mutable(&self, e: &Expr) -> bool {
        match e {
            Expr::Path(n) => {
                if is_hoist_temp(n) {
                    return true;
                }
                match self.lookup(n) {
                    None => true,
                    Some(b) => b.mutable || b.kind == BorrowKind::Mut || b.kind == BorrowKind::Unknown,
                }
            }
            Expr::Field { recv, .. } | Expr::Index { recv, .. } => self.place_mutable(recv),
            Expr::Deref(inner) => self.borrow_mutable(inner),
            _ => true,
        }
    }

    /// Is `*e` mutable: `e` is a `&mut` borrow (possibly through
    /// field / index / deref steps). A borrow-typed field is
    /// untracked, so it is allowed.
    fn borrow_mutable(&self, e: &Expr) -> bool {
        match e {
            Expr::Path(n) => self
                .lookup(n)
                .map_or(true, |b| b.kind == BorrowKind::Mut || b.kind == BorrowKind::Unknown),
            Expr::Deref(inner) => self.borrow_mutable(inner),
            _ => true,
        }
    }

    /// Root binding name of a place, if it has one.
    fn place_root(e: &Expr) -> Option<&str> {
        match e {
            Expr::Path(n) => Some(n),
            Expr::Field { recv, .. } | Expr::Index { recv, .. } => Self::place_root(recv),
            Expr::Deref(inner) => Self::place_root(inner),
            _ => None,
        }
    }

    /// Display of a place for the diagnostic (`v`, `v[0]`,
    /// `s.field`, `*r`).
    fn place_display(e: &Expr) -> String {
        match e {
            Expr::Path(n) => n.clone(),
            Expr::Field { recv, name } => format!("{}.{}", Self::place_display(recv), name),
            Expr::Index { recv, idx } => {
                let i = match idx.as_ref() {
                    Expr::Int(s) => s.clone(),
                    Expr::Path(n) => n.clone(),
                    _ => "..".to_string(),
                };
                format!("{}[{}]", Self::place_display(recv), i)
            }
            Expr::Deref(inner) => format!("*{}", Self::place_display(inner)),
            _ => "_".to_string(),
        }
    }

    fn check_method_call(&self, recv: &Expr, name: &str) -> RsaResult<()> {
        if !MUT_SELF_METHODS.contains(&name) {
            return Ok(());
        }
        if let Some(root) = Self::place_root(recv) {
            if is_hoist_temp(root) {
                return Ok(());
            }
        }
        if !self.place_mutable(recv) {
            return Err(RsaError::lower(format!(
                "cannot borrow `{}` as mutable, as it is not declared as mutable (rustc E0596)",
                Self::place_display(recv)
            )));
        }
        Ok(())
    }

    fn walk_stmts(&mut self, stmts: &[Stmt]) -> RsaResult<()> {
        for s in stmts {
            match s {
                Stmt::Let {
                    name,
                    mutable,
                    ty,
                    init,
                } => {
                    // The initializer refers to the outer binding of
                    // the same name (shadowing), so it is walked
                    // before the new binding is declared.
                    if let Some(e) = init {
                        self.walk_expr(e)?;
                    }
                    let kind = self.let_kind(ty, init);
                    self.declare(
                        name.clone(),
                        Binding {
                            mutable: *mutable,
                            kind,
                        },
                    );
                }
                Stmt::Return(e) => {
                    if let Some(e) = e {
                        self.walk_expr(e)?;
                    }
                }
                Stmt::Expr(e) => self.walk_expr(e)?,
                Stmt::Assign { target, value } => {
                    self.walk_expr(value)?;
                    self.walk_target(target)?;
                }
                Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
            }
        }
        Ok(())
    }

    fn walk_target(&mut self, t: &AssignTarget) -> RsaResult<()> {
        match t {
            AssignTarget::Path(_) => Ok(()),
            AssignTarget::Field { recv, .. } => self.walk_expr(recv),
            AssignTarget::Index { recv, idx } => {
                self.walk_expr(recv)?;
                self.walk_expr(idx)
            }
            AssignTarget::Deref(inner) => self.walk_expr(inner),
        }
    }

    fn walk_expr(&mut self, e: &Expr) -> RsaResult<()> {
        match e {
            Expr::MethodCall { recv, name, args } => {
                // Evaluation order: receiver, then the call, then
                // the arguments.
                self.walk_expr(recv)?;
                self.check_method_call(recv, name)?;
                for a in args {
                    self.walk_expr(a)?;
                }
                Ok(())
            }
            Expr::Call { func, args, .. } => {
                self.walk_expr(func)?;
                for a in args {
                    self.walk_expr(a)?;
                }
                Ok(())
            }
            Expr::Field { recv, .. } => self.walk_expr(recv),
            Expr::Index { recv, idx } => {
                self.walk_expr(recv)?;
                self.walk_expr(idx)
            }
            Expr::Ref { inner, .. }
            | Expr::Deref(inner)
            | Expr::Unary(_, inner)
            | Expr::Cast(inner, _)
            | Expr::Try(inner) => self.walk_expr(inner),
            Expr::Binary(_, l, r) | Expr::Range(l, r) => {
                self.walk_expr(l)?;
                self.walk_expr(r)
            }
            Expr::Block(stmts) => {
                self.push_scope();
                let r = self.walk_stmts(stmts);
                self.pop_scope();
                r
            }
            Expr::If { cond, then, els } => {
                self.walk_expr(cond)?;
                self.push_scope();
                let r = self.walk_stmts(then);
                self.pop_scope();
                r?;
                if let Some(e) = els {
                    self.walk_expr(e)?;
                }
                Ok(())
            }
            Expr::Loop(body) => {
                self.push_scope();
                let r = self.walk_stmts(body);
                self.pop_scope();
                r
            }
            Expr::While { cond, body } => {
                self.walk_expr(cond)?;
                self.push_scope();
                let r = self.walk_stmts(body);
                self.pop_scope();
                r
            }
            Expr::For { var, iter, body } => {
                self.walk_expr(iter)?;
                self.push_scope();
                self.declare(
                    var.clone(),
                    Binding {
                        mutable: false,
                        kind: BorrowKind::Unknown,
                    },
                );
                let r = self.walk_stmts(body);
                self.pop_scope();
                r
            }
            Expr::Match { scrutinee, arms } => {
                self.walk_expr(scrutinee)?;
                for arm in arms {
                    self.push_scope();
                    if let Pattern::Variant { bindings, .. } = &arm.pattern {
                        for b in bindings {
                            self.declare(
                                b.clone(),
                                Binding {
                                    mutable: false,
                                    kind: BorrowKind::Unknown,
                                },
                            );
                        }
                    }
                    self.walk_stmts(&arm.stmts)?;
                    if let Some(t) = &arm.tail {
                        self.walk_expr(t)?;
                    }
                    self.pop_scope();
                }
                Ok(())
            }
            Expr::StructLit { fields, .. } => {
                for (_, v) in fields {
                    self.walk_expr(v)?;
                }
                Ok(())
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
            Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => Ok(()),
        }
    }
}

/// Cluster 2: reject a `&mut self` method call on a place whose
/// binding is not declared `mut` and is not a `&mut` borrow (rustc
/// E0596). Lexical, runs before the dataflow check in `check_fn`.
fn check_mutability(f: &FnItem, cur: &[String], cx: &Cx) -> RsaResult<()> {
    let mut ck = MutCk::new(f, cur, cx);
    ck.walk_stmts(&f.body)
}

/// Check one function for borrow/move violations (rustc E0382 /
/// E0505 / E0506 / E0502). Called from `lower_fn` after
/// `hoist_str_views` and before `desugar_borrows`.
pub(crate) fn check_fn(f: &FnItem, mangled: &str, cur: &[String], cx: &Cx) -> RsaResult<()> {
    // Cluster 2 (muse 43632 follow-up, clxvii): mutability check
    // (rustc E0596) — lexical, runs before the dataflow check so the
    // first error matches rustc's source order.
    check_mutability(f, cur, cx)?;
    // Cluster 3 (muse 43869, clxvii): type check (rustc E0308 /
    // E0277 / E0600 / literal out of range / E0616 / E0106) — runs
    // after mutability so the first error matches rustc's source
    // order as closely as the lexical checks allow.
    crate::typeck::check_types(f, cur, cx)?;
    let an = Analysis::build(f, mangled, cur, cx);
    let ck = Checker::new(&an);
    ck.check()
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

    // A1: String reassign while borrowed (rustc E0506).
    #[test]
    fn a1_ref_string_then_clear() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"ab\"); let r = &s; s = String::from(\"zz\"); println!(\"{}\", r); return 0; }",
            "E0506",
        );
    }

    #[test]
    fn a1_uaf_reassign_print() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"abcdefgh\"); let r = &s; s = String::from(\"zz\"); println!(\"{}\", r); return 0; }",
            "E0506",
        );
    }

    // A2: use after move (rustc E0382).
    #[test]
    fn a2_uam_struct() {
        expect_code(
            "struct P { a: i32 } fn eat(p: P) {} fn main() -> i32 { let p = P { a: 1 }; eat(p); println!(\"{}\", p.a); return 0; }",
            "E0382",
        );
    }

    #[test]
    fn a2_uam_vec_fn() {
        expect_code(
            "fn take(v: Vec<i32>) {} fn main() -> i32 { let mut v = Vec::new(); v.push(1); take(v); v.push(2); println!(\"{}\", v[0]); return 0; }",
            "E0382",
        );
    }

    #[test]
    fn a2_moved_in_branch() {
        expect_code(
            "fn eat(s: String) {} fn main() -> i32 { let s = String::from(\"x\"); let c = true; if c { eat(s); } println!(\"{}\", s); return 0; }",
            "E0382",
        );
    }

    #[test]
    fn a2_struct_field_move_then_use() {
        expect_code(
            "struct W { s: String, n: i32 } fn main() -> i32 { let w = W { s: String::from(\"x\"), n: 1 }; let t = w.s; println!(\"{}\", w.s); return 0; }",
            "E0382",
        );
    }

    #[test]
    fn a2_uam_loop() {
        expect_code(
            "fn eat(v: Vec<i32>) {} fn main() -> i32 { let mut v = Vec::new(); v.push(1); let mut i = 0; while i < 2 { eat(v); i += 1; } return 0; }",
            "E0382",
        );
    }

    #[test]
    fn a2_tuple_mixed() {
        expect_code(
            "struct Mixed(i32, i64); fn get0(m: Mixed) -> i32 { return m.0; } fn main() -> i32 { let m = Mixed(1, 2); let x = get0(m); println!(\"{}\", m.1); return 0; }",
            "E0382",
        );
    }

    // A3: move / mutate while borrowed (rustc E0505 / E0502).
    #[test]
    fn a3_move_while_borrowed() {
        expect_code(
            "fn main() -> i32 { let s = String::from(\"x\"); let r = &s; let t = s; println!(\"{}\", r); return 0; }",
            "E0505",
        );
    }

    #[test]
    fn a3_cursor_live_move() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"a,b\"); let mut it = s.split(\",\"); let t = s; let a = it.next().unwrap_or(\"-\"); println!(\"{}\", a); return 0; }",
            "E0505",
        );
    }

    #[test]
    fn a3_cursor_passed_to_fn() {
        expect_code(
            "fn eat(s: String) {} fn main() -> i32 { let mut s = String::from(\"a,b\"); let mut it = s.split(\",\"); eat(s); let a = it.next().unwrap_or(\"-\"); println!(\"{}\", a); return 0; }",
            "E0505",
        );
    }

    #[test]
    fn a3_forloop_push() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"a,b\"); for p in s.split(\",\") { s.push_str(p); } println!(\"{}\", s); return 0; }",
            "E0502",
        );
    }

    #[test]
    fn a3_collect_then_push() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"a,b\"); let v: Vec<&str> = s.split(\",\").collect(); s.push_str(\"x\"); println!(\"{}\", v.len()); return 0; }",
            "E0502",
        );
    }

    #[test]
    fn a3_derived_then_push() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"a,b\"); let mut it = s.split(\",\"); let a = it.next().unwrap_or(\"-\"); s.push_str(\"x\"); println!(\"{}\", a); return 0; }",
            "E0502",
        );
    }

    // The G3 push-while-iterator-live case stays the existing borrow
    // pass's message (this check excludes `Iter` holders on purpose).
    #[test]
    fn g3_push_while_iter_live_stays_old_message() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"a,b\"); let mut it = s.split(\",\"); s.push_str(\"x\"); let a = it.next().unwrap_or(\"-\"); println!(\"{}\", a); return 0; }",
            "DEF-RSA-PUSH-WHILE-SHARED-LIVE",
        );
    }

    // Controls: valid programs that must still lower.
    #[test]
    fn ctl_move_then_reassign() {
        expect_ok(
            "fn main() -> i32 { let mut s = String::from(\"x\"); let t = s; s = String::from(\"y\"); println!(\"{}\", s); return 0; }",
        );
    }

    #[test]
    fn ctl_copy_reuse() {
        expect_ok(
            "fn eat(n: i32) {} fn main() -> i32 { let n = 1; eat(n); eat(n); println!(\"{}\", n); return 0; }",
        );
    }

    #[test]
    fn ctl_borrow_dead_then_move() {
        expect_ok(
            "fn main() -> i32 { let s = String::from(\"x\"); let r = &s; let t = s; println!(\"{}\", t); return 0; }",
        );
    }

    #[test]
    fn ctl_borrow_lastuse_then_assign() {
        expect_ok(
            "fn main() -> i32 { let mut s = String::from(\"x\"); let r = &s; println!(\"{}\", r); s = String::from(\"y\"); println!(\"{}\", s); return 0; }",
        );
    }

    #[test]
    fn ctl_branch_both_move_reassign() {
        expect_ok(
            "fn eat(s: String) {} fn main() -> i32 { let mut s = String::from(\"x\"); let c = true; if c { eat(s); } else { eat(s); } s = String::from(\"y\"); println!(\"{}\", s); return 0; }",
        );
    }

    #[test]
    fn ctl_field_move_other_use() {
        expect_ok(
            "struct W { s: String, n: i32 } fn main() -> i32 { let w = W { s: String::from(\"x\"), n: 1 }; let t = w.s; println!(\"{}\", w.n); return 0; }",
        );
    }

    #[test]
    fn ctl_split_next_then_push_dead() {
        expect_ok(
            "fn main() -> i32 { let mut s = String::from(\"a,b\"); let mut it = s.split(\",\"); let a = it.next().unwrap_or(\"-\"); println!(\"{}\", a); s.push_str(\"x\"); println!(\"{}\", s); return 0; }",
        );
    }

    #[test]
    fn ctl_mut_borrow_end_then_move() {
        // Cluster 9 guard (muse 44952): the `*m = String::from(..)`
        // form is now a loud lowering rejection (temporary guard until
        // the (clxvi) SLA-side fix lands), so this borrow-end-then-move
        // check uses a deref READ as the borrow's last use instead
        // (reads still lower, probe q9); the move of `s` after the
        // borrow ends is what is pinned here.
        expect_ok(
            "fn main() -> i32 { let mut s = String::from(\"x\"); let m = &mut s; println!(\"{}\", *m); let t = s; println!(\"{}\", t); return 0; }",
        );
    }

    #[test]
    fn ctl_cursor_dead_then_move() {
        expect_ok(
            "fn main() -> i32 { let mut s = String::from(\"a,b\"); let mut it = s.split(\",\"); let a = it.next().unwrap_or(\"-\"); println!(\"{}\", a); let t = s; println!(\"{}\", t); return 0; }",
        );
    }

    // Pinned rustc semantics (probed against rustc 1.75.0, 2026-12-09).
    // P1: a temp borrow in one call argument lives through the next.
    #[test]
    fn p1_temp_borrow_across_args() {
        expect_code(
            "fn f(a: &String, b: String) {} fn main() -> i32 { let s = String::from(\"x\"); f(&s, s); return 0; }",
            "E0505",
        );
    }

    // P2: a condition's temps do not extend into the branch bodies.
    #[test]
    fn p2_condition_temp_not_in_body() {
        expect_ok(
            "fn g(s: &String) -> i32 { return 0; } fn eat(s: String) {} fn main() -> i32 { let s = String::from(\"x\"); if g(&s) == 0 { eat(s); } return 0; }",
        );
    }

    // P3: assignment to a part of a moved value.
    #[test]
    fn p3_assign_part_of_moved() {
        expect_code(
            "struct W { s: String, n: i32 } fn main() -> i32 { let mut w = W { s: String::from(\"x\"), n: 1 }; let t = w; w.s = String::from(\"y\"); return 0; }",
            "E0382",
        );
    }

    // P4: may-analysis, no dead-branch elimination.
    #[test]
    fn p4_dead_branch_still_counts() {
        expect_code(
            "fn main() -> i32 { let mut s = String::from(\"x\"); let r = &s; if false { s = String::from(\"y\"); } println!(\"{}\", r); return 0; }",
            "E0506",
        );
    }

    // Cluster 2 (muse 43632 follow-up, clxvii): mutability, rustc
    // E0596. The three A4 probes verbatim from the diff harness
    // corpus, plus the four controls, plus scope / borrow shapes.

    #[test]
    fn c2_push_immut_vec() {
        expect_code(
            "fn main() -> i32 { let v: Vec<i32> = Vec::new(); v.push(1); println!(\"{}\", v.len()); return 0; }",
            "E0596",
        );
    }

    #[test]
    fn c2_split_next_immut() {
        expect_code(
            "fn main() -> i32 { let s = String::from(\"a,b\"); let it = s.split(\",\"); println!(\"{}\", it.next().unwrap_or(\"-\")); return 0; }",
            "E0596",
        );
    }

    #[test]
    fn c2_push_immut_param() {
        expect_code(
            "fn take(v: Vec<i32>) -> Vec<i32> { v.push(7); return v; } fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); let w = take(v); println!(\"len={}\", w.len()); println!(\"w0={}\", w[0]); println!(\"w1={}\", w[1]); return 0; }",
            "E0596",
        );
    }

    #[test]
    fn c2_push_shared_borrow() {
        expect_code(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); let r = &v; r.push(1); return 0; }",
            "E0596",
        );
    }

    #[test]
    fn c2_push_deref_shared() {
        expect_code(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); let r = &v; (*r).push(1); return 0; }",
            "E0596",
        );
    }

    #[test]
    fn c2_push_immut_shadow() {
        // The E0596 fires in `check_fn`, before lowering's bare-block
        // rejection — the inner immutable shadow is what is rejected.
        expect_code(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); { let v: Vec<i32> = Vec::new(); v.push(1); } return 0; }",
            "E0596",
        );
    }

    #[test]
    fn c2_push_after_join_outer_immut() {
        expect_code(
            "fn main() -> i32 { let v: Vec<i32> = Vec::new(); if true { let mut v: Vec<i32> = Vec::new(); v.push(1); } v.push(1); return 0; }",
            "E0596",
        );
    }

    #[test]
    fn c2_push_index_immut() {
        expect_code(
            "fn main() -> i32 { let v: Vec<Vec<i32>> = Vec::new(); v[0].push(1); return 0; }",
            "E0596",
        );
    }

    #[test]
    fn c2_ctl_push_mut_vec() {
        expect_ok(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); println!(\"{}\", v.len()); return 0; }",
        );
    }

    #[test]
    fn c2_ctl_push_mut_param() {
        expect_ok(
            "fn take(mut v: Vec<i32>) -> Vec<i32> { v.push(7); return v; } fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(1); let w = take(v); println!(\"len={}\", w.len()); println!(\"w0={}\", w[0]); println!(\"w1={}\", w[1]); return 0; }",
        );
    }

    #[test]
    fn c2_ctl_push_through_mut_borrow() {
        expect_ok(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); let r = &mut v; r.push(1); println!(\"{}\", v.len()); return 0; }",
        );
    }

    #[test]
    fn c2_ctl_next_mut_iter() {
        expect_ok(
            "fn main() -> i32 { let s = String::from(\"a,b\"); let mut it = s.split(\",\"); println!(\"{}\", it.next().unwrap_or(\"-\")); return 0; }",
        );
    }

    #[test]
    fn c2_ctl_push_deref_mut_borrow() {
        expect_ok(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); let r = &mut v; (*r).push(1); println!(\"{}\", v.len()); return 0; }",
        );
    }

    #[test]
    fn c2_ctl_push_mut_shadow() {
        // A bare `{ ... }` block as a statement is not in the M1
        // slice, so the shadow is placed in an `if` body instead.
        expect_ok(
            "fn main() -> i32 { let v: Vec<i32> = Vec::new(); if true { let mut v: Vec<i32> = Vec::new(); v.push(1); } return 0; }",
        );
    }

    #[test]
    fn c2_ctl_push_index_mut() {
        expect_ok(
            "fn main() -> i32 { let mut v: Vec<Vec<i32>> = Vec::new(); v.push(Vec::new()); v[0].push(1); return 0; }",
        );
    }

}
