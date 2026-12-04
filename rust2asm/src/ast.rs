//! Minimal AST for the .rsa subset.
//!
//! M0: items, fn bodies, expressions. Types are kept as strings for now;
//! M2 replaces them with a real type AST. `match` arms are skipped raw in
//! M0 and parsed for real in M2.

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct File {
    pub items: Vec<Item>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Item {
    Fn(FnItem),
    Use {
        path: String,
    },
    Struct {
        name: String,
    },
    Enum {
        name: String,
    },
    Static {
        name: String,
        mutable: bool,
    },
    Const {
        name: String,
    },
    /// Inherent `impl Type { ... }` (body skipped in M0). Trait impls
    /// (`impl X for Y`) are rejected by the parser, not represented here.
    Impl {
        ty: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnItem {
    pub name: String,
    pub generics: Vec<GenericParam>,
    pub params: Vec<(String, String)>,
    pub ret: Option<String>,
    pub body: Vec<Stmt>,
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
        body: Vec<Stmt>,
    },
    /// match scrutinee; arms are skipped raw in M0, parsed for real in M2.
    Match {
        scrutinee: Box<Expr>,
    },
    /// print!/println!/eprintln!/format! — builtin syntax forms per muse
    /// 32350(a), lowered by hand to rsa_std calls. Not macro support.
    BuiltinPrint {
        name: String,
        args: Vec<Expr>,
    },
    Tuple(Vec<Expr>),
    Array(Vec<Expr>),
}
