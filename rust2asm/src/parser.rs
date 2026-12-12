//! rust2asm parser: tokens -> AST, with loud rejection of everything
//! outside the v1 subset (PLAN.md §1). A rejection names the construct and
//! its line:col position and never silently works around it.
//!
//! M0 scope: items (`fn`/`use`/`struct`/`enum`/`const`/`static`/inherent
//! `impl`), fn bodies (`let`/`return`/expression statements), expressions
//! (literals, paths, calls, method calls, field/index, `&`/`&mut`/`*`,
//! binary ops with precedence, `as` casts, blocks, `if`/`loop`/`while`/
//! `for`/`match`, builtin `print!` forms, struct literals). M2 first
//! slice: struct named fields, enum unit/tuple variants, `match` arms
//! (enum patterns + `_`; guards and literal patterns are loud
//! rejections). Tuple/unit structs and `impl` bodies are still skipped.
//! M2 second step: `?` postfix operator; `mod` file/inline modules,
//! `use` with `as` / `pub use` / `crate::` / `self::` / `super::`
//! (muse 32581); visibility `pub` / `pub(crate)` recorded on items.
//! For headers accept `a..b` and direct `a..=b` (lowest
//! precedence, like Rust); inclusive ranges are not first-class values.
//! Index assignment is named as an M4-landing rejection.

use crate::ast::{
    expr_exits_fn, scalar_initializer_type, source_unit_return, tail_bare_if, AssignTarget,
    EnumVariant, Expr, File, FnItem, GenericParam, IfLetKind, Item, MatchArm, Param, Pattern, Stmt,
    SCALAR_BLOCK_LOCAL_PREFIX, SCALAR_LITERAL_ARRAY_READ, SCALAR_PAIR_READ, SCALAR_STATEMENT_SCOPE, TYPED_I32_MATCH,
    TYPED_SCALAR_BLOCK,
    TYPED_SCALAR_IF, Vis,
    has_i32_match_patterns,
};
use crate::error::{RsaError, RsaResult};
use crate::lexer::{lex, Tok, Token};
use std::collections::{HashMap, HashSet};

/// print!/println!/eprintln!/format! are builtin syntax forms, not macros
/// (muse 32350(a)): the frontend lowers them by hand to rsa_std calls.
const BUILTIN_PRINTS: &[&str] = &["print", "println", "eprintln", "format"];

pub fn parse_source(src: &str) -> RsaResult<File> {
    let toks = lex(src)?;
    let mut p = Parser::new(toks);
    let mut file = p.parse_file()?;
    // Annotation processing (muse 35453): drop bookkeeping metadata,
    // retain supported semantics, and reject unsupported attributes.
    crate::attr::erase_annotations(&mut file)?;
    Ok(file)
}

pub struct Parser {
    toks: Vec<Token>,
    pos: usize,
    scalar_block_names: Option<HashSet<String>>,
    next_scalar_block_local: usize,
    non_generic_function: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ExprMode {
    Value,
    Statement,
    BeforeBlock,
    ForHeader,
}

struct StatementBlock {
    stmts: Vec<Stmt>,
    has_tail: bool,
    has_unit_call_tail: bool,
    /// Statement index and first token past a direct bare return.
    first_bare_return: Option<(usize, usize)>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TailMode {
    None,
    Scalar,
    ScalarWithBlock,
    Unit,
    UnitWithStatementScope,
}

const BIN_PREC: &[(&str, u8)] = &[
    // `..` (M3): lowest precedence, like Rust — `a + 1..b` is
    // `(a + 1)..b` and `0..len(v) + 1` is `0..(len(v) + 1)`.
    ("..", 0),
    ("||", 1),
    ("&&", 2),
    ("==", 3),
    ("!=", 3),
    ("<", 4),
    ("<=", 4),
    (">", 4),
    (">=", 4),
    ("|", 5),
    ("^", 6),
    ("&", 7),
    ("<<", 8),
    (">>", 8),
    ("+", 9),
    ("-", 9),
    ("*", 10),
    ("/", 10),
    ("%", 10),
];

#[derive(Clone, Copy)]
enum AssignOp {
    Set,
    Compound(&'static str),
}

/// Compound assignment operators and the binary operator each
/// desugars to (muse 35709): `x op= rhs` -> `x = x op rhs`.
const COMPOUND_OPS: &[(&str, &str)] = &[
    ("+=", "+"),
    ("-=", "-"),
    ("*=", "*"),
    ("/=", "/"),
    ("%=", "%"),
    ("&=", "&"),
    ("|=", "|"),
    ("^=", "^"),
    ("<<=", "<<"),
    (">>=", ">>"),
];

impl Parser {
    pub fn new(toks: Vec<Token>) -> Self {
        Self {
            toks,
            pos: 0,
            scalar_block_names: None,
            next_scalar_block_local: 0,
            non_generic_function: false,
        }
    }

    fn peek(&self) -> &Token {
        &self.toks[self.pos]
    }

    fn next(&mut self) -> Token {
        let t = self.toks[self.pos].clone();
        if self.pos + 1 < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn err(&self, tok: &Token, msg: impl Into<String>) -> RsaError {
        RsaError::new(tok.line, tok.col, msg)
    }

    fn at_punct(&self, p: &str) -> bool {
        matches!(&self.peek().tok, Tok::Punct(q) if q == p)
    }

    fn eat_punct(&mut self, p: &str) -> bool {
        if self.at_punct(p) {
            self.next();
            true
        } else {
            false
        }
    }

    fn expect_punct(&mut self, p: &str) -> RsaResult<Token> {
        if self.at_punct(p) {
            Ok(self.next())
        } else {
            let t = self.peek().clone();
            Err(self.err(
                &t,
                format!("expected '{p}' but found {}", t.describe()),
            ))
        }
    }

    fn at_ident(&self, s: &str) -> bool {
        matches!(&self.peek().tok, Tok::Ident(q) if q == s)
    }

    fn eat_ident(&mut self, s: &str) -> bool {
        if self.at_ident(s) {
            self.next();
            true
        } else {
            false
        }
    }

    fn expect_ident(&mut self) -> RsaResult<(String, usize, usize)> {
        let t = self.peek().clone();
        match &t.tok {
            Tok::Ident(s) => {
                let s = s.clone();
                self.next();
                Ok((s, t.line, t.col))
            }
            _ => Err(self.err(&t, format!("expected identifier but found {}", t.describe()))),
        }
    }

    /// Skip a balanced pair, counting nesting on tokens (braces inside
    /// string literals are StrLit tokens, so they cannot confuse this).
    fn skip_balanced(&mut self, open: &str, close: &str) -> RsaResult<()> {
        self.expect_punct(open)?;
        let mut depth = 1usize;
        loop {
            let t = self.next();
            match &t.tok {
                Tok::Eof => {
                    return Err(self.err(&t, format!("unexpected end of file: unclosed '{open}'")));
                }
                Tok::Punct(p) if p == open => depth += 1,
                Tok::Punct(p) if p == close => {
                    depth -= 1;
                    if depth == 0 {
                        return Ok(());
                    }
                }
                _ => {}
            }
        }
    }

    fn skip_to_semicolon(&mut self) -> RsaResult<()> {
        let mut depth = 0usize;
        loop {
            let t = self.peek().clone();
            match &t.tok {
                Tok::Eof => {
                    return Err(self.err(&t, "unexpected end of file: expected ';'"));
                }
                Tok::Punct(p) if p == "{" || p == "(" || p == "[" => {
                    depth += 1;
                    self.next();
                }
                Tok::Punct(p) if p == "}" || p == ")" || p == "]" => {
                    if depth == 0 {
                        return Err(self.err(&t, format!("unexpected '{}'", p)));
                    }
                    depth -= 1;
                    self.next();
                }
                Tok::Punct(p) if p == ";" && depth == 0 => {
                    self.next();
                    return Ok(());
                }
                _ => {
                    self.next();
                }
            }
        }
    }

    pub fn parse_file(&mut self) -> RsaResult<File> {
        let mut items = Vec::new();
        loop {
            match self.peek().tok {
                Tok::Eof => break,
                _ => {
                    if let Some(item) = self.parse_item()? {
                        items.push(item);
                    }
                }
            }
        }
        Ok(File { items })
    }

    /// Collect consecutive `#[...]` / `#![...]` attribute groups.
    /// Item attributes ride in the AST to the erase pass (muse 35453);
    /// field/variant/param/statement attributes are classified at their
    /// call site instead, since they cannot affect scope or visibility.
    fn parse_attrs(&mut self) -> RsaResult<Vec<crate::attr::Attr>> {
        let mut attrs = Vec::new();
        while self.at_punct("#") {
            let hash = self.next();
            let inner = self.eat_punct("!");
            self.expect_punct("[")?;
            let (first, _, _) = self.expect_ident()?;
            let mut path = first;
            while self.eat_punct("::") {
                let (seg, _, _) = self.expect_ident()?;
                path.push_str("::");
                path.push_str(&seg);
            }
            let mut args = None;
            let mut args_eq = false;
            if self.eat_punct("(") {
                args = Some(self.capture_balanced_parens()?);
            } else if self.eat_punct("=") {
                let t = self.next();
                args = Some(crate::attr::render_token(&t.tok));
                args_eq = true;
            }
            self.expect_punct("]")?;
            attrs.push(crate::attr::Attr {
                path,
                args,
                args_eq,
                line: hash.line,
                col: hash.col,
                inner,
            });
        }
        Ok(attrs)
    }

    /// Capture the inside of `(...)` after `(` was consumed; returns the
    /// inner tokens rendered to text, space-joined.
    fn capture_balanced_parens(&mut self) -> RsaResult<String> {
        let mut depth = 1usize;
        let mut parts: Vec<String> = Vec::new();
        loop {
            let t = self.next();
            match &t.tok {
                Tok::Eof => {
                    return Err(self.err(
                        &t,
                        "unexpected end of file: unclosed '(' in attribute".to_string(),
                    ));
                }
                Tok::Punct(p) if p == "(" => {
                    depth += 1;
                    parts.push(p.clone());
                }
                Tok::Punct(p) if p == ")" => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    parts.push(p.clone());
                }
                _ => parts.push(crate::attr::render_token(&t.tok)),
            }
        }
        Ok(parts.join(" "))
    }

    /// Visibility prefix: none (private), `pub`, or `pub(crate)`.
    /// Any other `pub(...)` form is a loud rejection (out of v1 scope,
    /// registered for a later step, not silently treated as `pub`).
    fn parse_vis(&mut self) -> RsaResult<Vis> {
        if !self.eat_ident("pub") {
            return Ok(Vis::Private);
        }
        if self.at_punct("(") {
            self.next();
            let (scope, _, _) = self.expect_ident()?;
            self.expect_punct(")")?;
            return match scope.as_str() {
                "crate" => Ok(Vis::PubCrate),
                other => Err(self.err(
                    &self.peek().clone(),
                    format!(
                        "'pub({other})' is rejected in rust2asm v1: only 'pub' and 'pub(crate)' are supported"
                    ),
                )),
            };
        }
        Ok(Vis::Pub)
    }

    fn parse_item(&mut self) -> RsaResult<Option<Item>> {
        // Attributes come first (`#[attr] pub fn ...`); they ride in the
        // AST to the erase pass (muse 35453). A `#` after `pub` is not
        // valid Rust and falls through to the loud "unexpected item" arm.
        let attrs = self.parse_attrs()?;
        let vis = self.parse_vis()?;
        let t = self.peek().clone();
        // Macro invocation at item level: ident! ...
        if let Tok::Ident(name) = &t.tok {
            let next_is_bang = self
                .toks
                .get(self.pos + 1)
                .map(|nt| matches!(&nt.tok, Tok::Punct(p) if p == "!"))
                .unwrap_or(false);
            if next_is_bang {
                return Err(self.err(
                    &t,
                    format!("macro invocation '{name}!' is rejected: rust2asm supports no macros; use rsa_std function calls instead"),
                ));
            }
        }
        match &t.tok {
            Tok::Eof => Ok(None),
            Tok::Ident(s) => match s.as_str() {
                "fn" => {
                    self.next();
                    Ok(Some(Item::Fn(self.parse_fn(vis, attrs)?)))
                }
                "use" => {
                    self.next();
                    // `use` paths are only checked syntactically here:
                    // segments, `::`, optional `as` alias. Which roots
                    // exist (rsa_std, in-crate modules, Cargo.toml path
                    // dependencies) is resolved by the driver/lowering,
                    // so a bare parse must not reject non-rsa_std paths.
                    // Glob (`*`) and brace groups (`{a, b}`) are loud
                    // rejections in the M2 second step (registered).
                    let mut path = String::new();
                    loop {
                        if self.at_punct("*") {
                            return Err(self.err(
                                &self.peek().clone(),
                                "glob imports ('use ...::*') are rejected in the M2 second step: name each import",
                            ));
                        }
                        if self.at_punct("{") {
                            return Err(self.err(
                                &self.peek().clone(),
                                "brace-group imports ('use a::{b, c}') are rejected in the M2 second step: write one 'use' per import",
                            ));
                        }
                        let seg = self.expect_ident()?.0;
                        path.push_str(&seg);
                        if self.eat_punct("::") {
                            path.push_str("::");
                            continue;
                        }
                        break;
                    }
                    let mut alias = None;
                    if self.eat_ident("as") {
                        alias = Some(self.expect_ident()?.0);
                    }
                    self.expect_punct(";")?;
                    Ok(Some(Item::Use {
                        path,
                        alias,
                        vis,
                        attrs,
                    }))
                }
                "mod" => {
                    self.next();
                    let (name, _, _) = self.expect_ident()?;
                    if self.eat_punct(";") {
                        // File module: the driver loads `name.rsa` or
                        // `name/mod.rsa` next to the declaring file.
                        Ok(Some(Item::Mod {
                            name,
                            vis,
                            inline: None,
                            attrs,
                        }))
                    } else {
                        self.expect_punct("{")?;
                        let items = self.parse_items_until_brace()?;
                        Ok(Some(Item::Mod {
                            name,
                            vis,
                            inline: Some(items),
                            attrs,
                        }))
                    }
                }
                "struct" => {
                    self.next();
                    let (name, _, _) = self.expect_ident()?;
                    let mut fields = Vec::new();
                    let mut tuple = false;
                    if self.at_punct("{") {
                        // Named fields in the M2 first slice; an empty
                        // `{}` keeps fields empty (lowering rejects it).
                        self.next();
                        loop {
                            if self.eat_punct("}") {
                                break;
                            }
                            // Attributes on a field cannot affect scope or
                            // visibility; classify them here (muse 35453).
                            for a in self.parse_attrs()? {
                                crate::attr::classify(&a)?;
                            }
                            let (fname, _, _) = self.expect_ident()?;
                            self.expect_punct(":")?;
                            let fty = self.parse_type()?;
                            fields.push((fname, fty));
                            if self.eat_punct(",") {
                                continue;
                            }
                            self.expect_punct("}")?;
                            break;
                        }
                    } else if self.at_punct("(") {
                        // Tuple struct (desugar batch, muse 35798):
                        // parse the parenthesized type list into
                        // synthetic named fields `__tuple_0`, ...;
                        // lowering emits a normal named-field struct.
                        // A `pub` on a tuple field is not in this
                        // batch (parse_type rejects it loudly).
                        tuple = true;
                        self.next();
                        let mut i = 0usize;
                        loop {
                            if self.eat_punct(")") {
                                break;
                            }
                            let fty = self.parse_type()?;
                            fields.push((crate::ast::tuple_field_name(i), fty));
                            i += 1;
                            if self.eat_punct(",") {
                                continue;
                            }
                            self.expect_punct(")")?;
                            break;
                        }
                        self.expect_punct(";")?;
                    } else {
                        self.expect_punct(";")?;
                    }
                    Ok(Some(Item::Struct {
                        name,
                        fields,
                        tuple,
                        derive_default: false,
                        vis,
                        attrs,
                    }))
                }
                "enum" => {
                    self.next();
                    let (name, _, _) = self.expect_ident()?;
                    if name == "Option" || name == "Result" {
                        return Err(self.err(
                            &t,
                            format!(
                                "enum '{name}' is builtin in rust2asm v1 (Option/Result come from the prelude); do not redeclare it"
                            ),
                        ));
                    }
                    let mut variants = Vec::new();
                    if self.at_punct("{") {
                        self.next();
                        loop {
                            if self.eat_punct("}") {
                                break;
                            }
                            // Attributes on a variant cannot affect scope
                            // or visibility; classify them here (muse 35453).
                            for a in self.parse_attrs()? {
                                crate::attr::classify(&a)?;
                            }
                            let (vname, _, _) = self.expect_ident()?;
                            let mut payload = Vec::new();
                            let tuple = self.at_punct("(");
                            if tuple {
                                self.next();
                                while !self.at_punct(")") {
                                    payload.push(self.parse_type()?);
                                    if !self.eat_punct(",") {
                                        break;
                                    }
                                }
                                self.expect_punct(")")?;
                            } else if self.at_punct("{") {
                                return Err(self.err(
                                    &t,
                                    format!(
                                        "struct variant '{vname}' is rejected in the M2 first slice: only unit and tuple variants are supported"
                                    ),
                                ));
                            }
                            variants.push(EnumVariant {
                                name: vname,
                                payload,
                                tuple,
                            });
                            if self.eat_punct(",") {
                                continue;
                            }
                            self.expect_punct("}")?;
                            break;
                        }
                    }
                    if variants.is_empty() {
                        return Err(self.err(
                            &t,
                            format!(
                                "enum '{name}' needs at least one variant in the M2 first slice"
                            ),
                        ));
                    }
                    Ok(Some(Item::Enum {
                        name,
                        variants,
                        vis,
                        attrs,
                    }))
                }
                "const" => {
                    self.next();
                    let (name, _, _) = self.expect_ident()?;
                    self.skip_to_semicolon()?;
                    Ok(Some(Item::Const { name, vis, attrs }))
                }
                "static" => {
                    self.next();
                    if self.eat_ident("mut") {
                        return Err(self.err(
                            &t,
                            "'static mut' is rejected in rust2asm v1: no mutable globals",
                        ));
                    }
                    let (name, _, _) = self.expect_ident()?;
                    self.skip_to_semicolon()?;
                    Ok(Some(Item::Static {
                        name,
                        mutable: false,
                        vis,
                        attrs,
                    }))
                }
                "impl" => {
                    self.next();
                    if self.at_punct("<") {
                        return Err(self.err(
                            &t,
                            "generic impl blocks are rejected in rust2asm v1",
                        ));
                    }
                    let mut ty = String::new();
                    loop {
                        let (seg, _, _) = self.expect_ident()?;
                        ty.push_str(&seg);
                        if self.eat_punct("::") {
                            ty.push_str("::");
                            continue;
                        }
                        break;
                    }
                    if self.at_ident("for") {
                        return Err(self.err(
                            &t,
                            format!("trait impl 'impl {ty} for ...' is rejected in rust2asm v1: trait impls are out of the subset"),
                        ));
                    }
                    if self.at_punct("{") {
                        self.skip_balanced("{", "}")?;
                    }
                    Ok(Some(Item::Impl { ty, vis, attrs }))
                }
                "type" => {
                    self.next();
                    let (name, _, _) = self.expect_ident()?;
                    if self.at_punct("<") {
                        return Err(self.err(
                            &t,
                            "generic type aliases are not in the D11 Step 3 subset (fn monomorphization only)",
                        ));
                    }
                    self.expect_punct("=")?;
                    let target = self.parse_type()?;
                    // Cluster 11 (muse 46638): a type-alias target
                    // with a bare reference (`type R = &i32;`) is
                    // rustc E0106 (missing lifetime specifier) --
                    // elided lifetimes are not allowed in alias
                    // position. `parse_type` already rejects
                    // explicit lifetimes, so any `&` here is bare.
                    if target.contains('&') {
                        return Err(self.err(
                            &t,
                            format!(
                                "type alias '{name}' target '{target}' contains a reference without a lifetime specifier (rustc E0106: missing lifetime specifier); references in type aliases are rejected in rust2asm v1 because lifetimes are out of the subset"
                            ),
                        ));
                    }
                    self.expect_punct(";")?;
                    Ok(Some(Item::TypeAlias {
                        name,
                        target,
                        vis,
                        attrs,
                    }))
                }
                "trait" => Err(self.err(
                    &t,
                    "trait definitions are rejected in rust2asm v1: only bounded-trait name parsing on fn generics is supported",
                )),
                "async" => Err(self.err(
                    &t,
                    "'async' is rejected in rust2asm v1: no async/await",
                )),
                "unsafe" => Err(self.err(
                    &t,
                    "'unsafe' is rejected in rust2asm v1: no unsafe code",
                )),
                "extern" => Err(self.err(
                    &t,
                    "extern crate and extern blocks are rejected in rust2asm v1",
                )),
                _ => Err(self.err(
                    &t,
                    format!("unexpected item starting with {}", t.describe()),
                )),
            },
            _ => Err(self.err(&t, format!("unexpected {} at top level", t.describe()))),
        }
    }

    fn parse_fn(&mut self, vis: Vis, attrs: Vec<crate::attr::Attr>) -> RsaResult<FnItem> {
        let (name, _, _) = self.expect_ident()?;
        let mut generics = Vec::new();
        if self.eat_punct("<") {
            loop {
                let t = self.peek().clone();
                match &t.tok {
                    Tok::Lifetime(n) => {
                        return Err(self.err(
                            &t,
                            format!("explicit lifetime annotations are rejected in rust2asm v1 (found lifetime '{n}')"),
                        ));
                    }
                    Tok::Ident(n) => {
                        let name = n.clone();
                        self.next();
                        let mut bounds = Vec::new();
                        if self.eat_punct(":") {
                            loop {
                                let (b, _, _) = self.expect_ident()?;
                                bounds.push(b);
                                if self.eat_punct("+") {
                                    continue;
                                }
                                break;
                            }
                        }
                        generics.push(GenericParam { name, bounds });
                    }
                    _ => {
                        return Err(self.err(
                            &t,
                            format!("unexpected {} in generic parameter list", t.describe()),
                        ));
                    }
                }
                if self.eat_punct(",") {
                    continue;
                }
                self.expect_punct(">")?;
                break;
            }
        }
        self.expect_punct("(")?;
        let mut params = Vec::new();
        loop {
            if self.eat_punct(")") {
                break;
            }
            // Attributes on a parameter cannot affect scope or visibility;
            // classify them here (muse 35453).
            for a in self.parse_attrs()? {
                crate::attr::classify(&a)?;
            }
            if self.at_punct("&") {
                self.next();
                let is_mut = self.eat_ident("mut");
                let (n, _, _) = self.expect_ident()?;
                if n != "self" {
                    return Err(self.err(
                        &self.peek().clone(),
                        "expected 'self' after '&' in parameter list".to_string(),
                    ));
                }
                params.push(Param {
                    name: "self".to_string(),
                    ty: if is_mut {
                        "&mut self".to_string()
                    } else {
                        "&self".to_string()
                    },
                    mutable: false,
                });
            } else {
                // M4 (P03): `mut` parameters are native Rust syntax;
                // the parser used to choke on `mut v: T` with
                // `expected ':'`. `mut self` is accepted the same way.
                let is_mut = self.eat_ident("mut");
                let (n, _, _) = self.expect_ident()?;
                if n == "self" {
                    params.push(Param {
                        name: "self".to_string(),
                        ty: "Self".to_string(),
                        mutable: is_mut,
                    });
                } else {
                    self.expect_punct(":")?;
                    let ty = self.parse_type()?;
                    params.push(Param {
                        name: n,
                        ty,
                        mutable: is_mut,
                    });
                }
            }
            if self.eat_punct(",") {
                continue;
            }
            self.expect_punct(")")?;
            break;
        }
        let (ret, possible_scalar) = if self.eat_punct("->") {
            let start = self.pos;
            let ty = self.parse_type()?;
            // A bare name, `self::Name` or `crate::Name` may denote a
            // scalar alias. Only crate resolution can authorize the
            // synthesized return; longer paths are outside this slice.
            let candidate = match &self.toks[start..self.pos] {
                [Token { tok: Tok::Ident(_), .. }] => true,
                [
                    Token { tok: Tok::Ident(scope), .. },
                    Token { tok: Tok::Punct(sep), .. },
                    Token { tok: Tok::Ident(_), .. },
                ] => matches!(scope.as_str(), "self" | "crate") && sep == "::",
                _ => false,
            };
            (Some(ty), candidate)
        } else {
            (None, false)
        };
        let tail = if possible_scalar {
            // A nested value block is a separate, narrower slice
            // than the existing alias and if-branch scalar tails.
            if generics.is_empty() && name != "main"
                && ret.as_deref().is_some_and(scalar_initializer_type)
            {
                TailMode::ScalarWithBlock
            } else {
                TailMode::Scalar
            }
        } else if source_unit_return(ret.as_deref()) {
            if generics.is_empty() {
                TailMode::UnitWithStatementScope
            } else {
                TailMode::Unit
            }
        } else {
            TailMode::None
        };
        // Some checked scalar slices rely on the written primitive or
        // Option. A generic parameter can shadow it before instantiation.
        let previous = std::mem::replace(&mut self.non_generic_function, generics.is_empty());
        let body_start = self.pos;
        let block = self.parse_statement_block(tail);
        self.non_generic_function = previous;
        let block = block?;
        let closed_dead_tail = generics.is_empty()
            && block.first_bare_return.is_some_and(|(stmt, after_return)| {
                let suffix = &block.stmts[stmt + 1..];
                // The AST represents print builtins by their last path
                // segment. Do not treat a qualified lookalike as the
                // ordinary Rust macro or ignore statement attributes.
                !suffix.is_empty()
                    && suffix.iter().all(closed_literal_stmt)
                    && self.toks[after_return..self.pos].iter().all(|t| {
                        !matches!(&t.tok, Tok::Punct(p) if p == "::" || p == "#")
                    })
            });
        let has_qualified_println = self.toks[body_start..self.pos].windows(3).any(|tokens| {
            matches!(&tokens[0].tok, Tok::Punct(p) if p == "::")
                && matches!(&tokens[1].tok, Tok::Ident(p) if p == "println")
                && matches!(&tokens[2].tok, Tok::Punct(p) if p == "!")
        });
        let has_qualified_format = self.toks[body_start..self.pos].windows(3).any(|tokens| {
            matches!(&tokens[0].tok, Tok::Punct(p) if p == "::")
                && matches!(&tokens[1].tok, Tok::Ident(p) if p == "format")
                && matches!(&tokens[2].tok, Tok::Punct(p) if p == "!")
        });
        // Only the decimal tokens 0 and 1 are exact source proof
        // for the new scalar tuple projections. Keep old tuple-struct
        // names and field AST unchanged; fail closed if this function
        // contains any token pair that can impersonate those fields.
        let has_tuple_projection_lookalike = self.toks[body_start..self.pos].windows(2).any(|tokens| {
            matches!(&tokens[0].tok, Tok::Punct(p) if p == ".") && match &tokens[1].tok {
                Tok::Ident(name) => matches!(name.as_str(), "__tuple_0" | "__tuple_1"),
                Tok::IntLit(spelling) => !matches!(spelling.as_str(), "0" | "1")
                    && matches!(spelling.parse::<usize>(), Ok(0 | 1)),
                _ => false,
            }
        });
        Ok(FnItem {
            name,
            vis,
            attrs,
            generics,
            params,
            ret,
            body: block.stmts,
            has_implicit_tail: block.has_tail,
            has_unit_call_tail: block.has_unit_call_tail,
            closed_dead_tail,
            has_qualified_println,
            has_qualified_format,
            has_tuple_projection_lookalike,
        })
    }

    /// Items inside an inline `mod name { ... }`, up to the closing `}`.
    fn parse_items_until_brace(&mut self) -> RsaResult<Vec<Item>> {
        let mut items = Vec::new();
        loop {
            if self.eat_punct("}") {
                break;
            }
            let t = self.peek().clone();
            if let Tok::Eof = t.tok {
                return Err(self.err(&t, "unexpected end of file: unclosed mod".to_string()));
            }
            if let Some(item) = self.parse_item()? {
                items.push(item);
            }
        }
        Ok(items)
    }

    /// Types are kept as strings in M0 (a real type AST lands in M2).
    /// Rejects lifetimes, `dyn` and `impl Trait` while collecting tokens.
    fn parse_type(&mut self) -> RsaResult<String> {
        let mut parts: Vec<String> = Vec::new();
        let mut depth = 0usize;
        loop {
            let t = self.peek().clone();
            match &t.tok {
                Tok::Eof => break,
                // D1 (muse 33770): a type ends at any operator that cannot
                // form part of a type (`x as i64 + 1`, `b as u64 >> 1`).
                // `&`/`*` only continue a type in prefix position (`&T`,
                // `*const T`, after `->`, `mut`/`const`, `(`, `,`, `<`, `[`).
                Tok::Punct(p)
                    if depth == 0
                        && (p == ","
                            || p == ")"
                            || p == ">"
                            || p == ";"
                            || p == "="
                            || p == "{"
                            || p == "}"
                            || p == "=>"
                            || p == "+"
                            || p == "-"
                            || p == "/"
                            || p == "%"
                            || p == "^"
                            || p == "|"
                            || p == "&&"
                            || p == "||"
                            || p == "=="
                            || p == "!="
                            || p == "<="
                            || p == ">="
                            || p == "<<"
                            || p == ">>"
                            || ((p == "&" || p == "*")
                                && !matches!(
                                    parts.last().map(|s| s.as_str()),
                                    None
                                        | Some("&")
                                        | Some("*")
                                        | Some("->")
                                        | Some("mut")
                                        | Some("const")
                                        | Some("(")
                                        | Some(",")
                                        | Some("<")
                                        | Some("[")
                                ))) =>
                {
                    break
                }
                Tok::Punct(p) if p == "<" || p == "(" || p == "[" => {
                    depth += 1;
                    parts.push(p.clone());
                    self.next();
                }
                // D11 Step 3 (muse 41060): `>>` lexes as one token
                // but closes two generic levels (`Vec<Vec<i32>>`,
                // `f::<Vec<i32>>`). Take one closer here and leave a
                // synthetic `>` for the next level, so nested generics
                // parse. At depth 0 `>>` still ends the type (shift).
                Tok::Punct(p) if p == ">>" && depth > 0 => {
                    depth -= 1;
                    parts.push(">".to_string());
                    let gt = self.next();
                    self.toks.insert(
                        self.pos,
                        Token {
                            tok: Tok::Punct(">".to_string()),
                            line: gt.line,
                            col: gt.col,
                        },
                    );
                }
                Tok::Punct(p) if p == ">" || p == ")" || p == "]" => {
                    if depth == 0 {
                        break;
                    }
                    depth -= 1;
                    parts.push(p.clone());
                    self.next();
                }
                Tok::Lifetime(n) => {
                    return Err(self.err(
                        &t,
                        format!("explicit lifetime annotations are rejected in rust2asm v1 (found lifetime '{n}')"),
                    ));
                }
                Tok::Ident(s) if s == "dyn" && depth == 0 => {
                    return Err(self.err(
                        &t,
                        "'dyn' trait objects are rejected in rust2asm v1",
                    ));
                }
                Tok::Ident(s) if s == "impl" => {
                    return Err(self.err(
                        &t,
                        "'impl Trait' return types are rejected in rust2asm v1",
                    ));
                }
                // D1 (muse 33770): `as` can never be part of a type; a
                // chained cast (`x as i32 as i64`) ends the type here so
                // the next `as` is handled by the cast loop.
                Tok::Ident(s) if s == "as" && depth == 0 => break,
                Tok::Ident(s) => {
                    parts.push(s.clone());
                    self.next();
                }
                Tok::Punct(p) => {
                    parts.push(p.clone());
                    self.next();
                }
                Tok::IntLit(s) => {
                    parts.push(s.clone());
                    self.next();
                }
                Tok::StrLit(_) | Tok::CharLit(_) | Tok::FloatLit(_) => {
                    return Err(self.err(
                        &t,
                        format!("unexpected {} in type", t.describe()),
                    ));
                }
            }
        }
        if parts.is_empty() {
            return Err(self.err(&self.peek().clone(), "expected a type".to_string()));
        }
        Ok(parts.join(" "))
    }

    fn parse_block(&mut self) -> RsaResult<Vec<Stmt>> {
        self.parse_statement_block(TailMode::None).map(|block| block.stmts)
    }

    // The flag in the result distinguishes a synthesized tail return from
    // explicit returns, so an `if` with value branches cannot accidentally
    // become a function exit in statement/discard position.
    fn parse_statement_block(&mut self, tail: TailMode) -> RsaResult<StatementBlock> {
        self.expect_punct("{")?;
        let mut stmts = Vec::new();
        let mut found_tail = false;
        let mut has_unit_call_tail = false;
        let mut first_bare_return = None;
        let mut follows_direct_return = false;
        let mut follows_checked_exit = false;
        loop {
            if self.eat_punct("}") {
                break;
            }
            let t = self.peek().clone();
            if let Tok::Eof = t.tok {
                return Err(self.err(&t, "unexpected end of file: unclosed block".to_string()));
            }
            if self.at_punct(";") {
                self.next();
                continue;
            }
            if tail == TailMode::UnitWithStatementScope && !follows_direct_return
                && self.at_ident("let")
                && matches!(self.toks.get(self.pos + 1), Some(Token { tok: Tok::Punct(p), .. }) if p == "(")
            {
                stmts.extend(self.parse_scalar_pair_binding()?);
                continue;
            }
            let stmt = self.parse_stmt(
                matches!(tail, TailMode::Scalar | TailMode::ScalarWithBlock).then_some(&mut found_tail),
                matches!(tail, TailMode::Unit | TailMode::UnitWithStatementScope)
                    .then_some(&mut has_unit_call_tail),
                tail == TailMode::ScalarWithBlock,
                tail == TailMode::ScalarWithBlock && !follows_checked_exit,
                tail == TailMode::UnitWithStatementScope && !follows_direct_return,
            )?;
            if has_unit_call_tail && follows_checked_exit
                && matches!(&stmt, Stmt::Return(Some(Expr::Call { args, .. })) if !args.is_empty())
            {
                return Err(self.err(&t, "scalar unit call tail after a definite exit is outside this slice"));
            }
            follows_direct_return |= matches!(stmt, Stmt::Return(_));
            if matches!(tail, TailMode::ScalarWithBlock | TailMode::UnitWithStatementScope) {
                follows_checked_exit |= follows_direct_return
                    || matches!(&stmt, Stmt::Expr(e) if expr_exits_fn(e));
            }
            if first_bare_return.is_none() && matches!(stmt, Stmt::Return(None)) {
                first_bare_return = Some((stmts.len(), self.pos));
            }
            stmts.push(stmt);
        }
        Ok(StatementBlock {
            stmts,
            has_tail: found_tail,
            has_unit_call_tail,
            first_bare_return,
        })
    }

    fn parse_scalar_pair_binding(&mut self) -> RsaResult<Vec<Stmt>> {
        let start = self.next(); // let
        self.expect_punct("(")?;
        let pair_name = |parser: &mut Self| -> RsaResult<String> {
            let t = parser.peek().clone();
            let (name, _, _) = parser.expect_ident()?;
            if !ordinary_scalar_binding(&name) {
                return Err(parser.err(&t, "tuple binding needs an ordinary immutable local name"));
            }
            Ok(name)
        };
        let left = pair_name(self)?;
        self.expect_punct(",")?;
        let right = pair_name(self)?;
        self.eat_punct(",");
        self.expect_punct(")")?;
        if left == right {
            return Err(self.err(&start, format!("tuple binding `{left}` is bound more than once (rustc E0416)")));
        }
        if !self.eat_punct(":") || !self.eat_punct("(") {
            return Err(self.err(self.peek(), "tuple binding needs an explicit two-scalar type"));
        }
        let ty_left = self.parse_type()?;
        self.expect_punct(",")?;
        let ty_right = self.parse_type()?;
        self.eat_punct(",");
        self.expect_punct(")")?;
        if !scalar_initializer_type(&ty_left) || !scalar_initializer_type(&ty_right) {
            return Err(self.err(&start, "tuple binding needs explicit primitive scalar types"));
        }
        self.expect_punct("=")?;
        if !self.eat_punct("(") {
            return Err(self.err(self.peek(), "tuple binding needs a direct two-element tuple literal"));
        }
        let first = self.parse_expr()?;
        self.expect_punct(",")?;
        let second = self.parse_expr()?;
        self.eat_punct(",");
        if !self.eat_punct(")") {
            return Err(self.err(self.peek(), "tuple binding needs exactly two literal elements"));
        }
        self.expect_punct(";")?;

        // Evaluate both elements in the old scope, left to right,
        // before declaring either source binding. Only scalar values
        // flow through these fresh locals, not a target tuple ABI.
        let mut staged = Vec::new();
        let mut exposed = Vec::new();
        for (name, ty, value) in [(left, ty_left, first), (right, ty_right, second)] {
            let tmp = self.fresh_scalar_block_local("pair_slot");
            let checked = self.build_typed_scalar_block(Vec::new(), value, &start)?;
            staged.push(Stmt::Let {
                name: tmp.clone(),
                mutable: false,
                ty: Some(ty.clone()),
                init: Some(checked),
            });
            exposed.push(Stmt::Let {
                name,
                mutable: false,
                ty: Some(ty),
                init: Some(Expr::BuiltinPrint {
                    name: SCALAR_PAIR_READ.into(),
                    args: vec![Expr::Path(tmp)],
                }),
            });
        }
        staged.extend(exposed);
        Ok(staged)
    }

    /// An explicitly typed f64 initializer admits one bounded written
    /// decimal, not an arbitrary floating expression. Outside this
    /// exact entry point old float tokens still take the v1 diagnostic.
    fn parse_f64_local_literal(&mut self) -> RsaResult<Option<Expr>> {
        let negative = self.at_punct("-");
        let at = self.pos + usize::from(negative);
        let Some(token @ Token { tok: Tok::FloatLit(spelling), .. }) = self.toks.get(at) else {
            return Ok(None);
        };
        if !matches!(self.toks.get(at + 1), Some(Token { tok: Tok::Punct(p), .. }) if p == ";") {
            return Err(self.err(token, "checked f64 local needs one simple decimal literal, not an expression"));
        }
        let spelling = if negative { format!("-{spelling}") } else { spelling.clone() };
        crate::finite_f64::Decimal::written(&spelling).map_err(|message| self.err(token, message))?;
        self.pos = at + 1;
        Ok(Some(Expr::BuiltinPrint {
            name: crate::finite_f64::F64_LITERAL.into(),
            args: vec![Expr::Str(spelling)],
        }))
    }

    /// A jump may omit its semicolon only at the end of this block.
    /// Leave the closing brace for the caller that opened the block.
    fn eat_jump_end(&mut self) -> bool {
        self.eat_punct(";") || self.at_punct("}")
    }

    fn parse_stmt(
        &mut self,
        mut scalar_tail: Option<&mut bool>,
        unit_call_tail: Option<&mut bool>,
        allow_scalar_block_tail: bool,
        allow_explicit_scalar_return_block: bool,
        allow_scalar_statement_scope: bool,
    ) -> RsaResult<Stmt> {
        // Attributes on a statement (e.g. `#[allow(unused_variables)] let
        // x = 1;`) cannot affect scope or visibility; classify them here
        // (muse 35453).
        for a in self.parse_attrs()? {
            crate::attr::classify(&a)?;
        }
        let t = self.peek().clone();
        if let Tok::Ident(s) = &t.tok {
            match s.as_str() {
                "let" => {
                    self.next();
                    let is_mut = self.eat_ident("mut");
                    let (name, _, _) = self.expect_ident()?;
                    let mut ty = None;
                    if self.eat_punct(":") {
                        ty = Some(self.parse_type()?);
                    }
                    let mut init = None;
                    if self.eat_punct("=") {
                        let typed_scalar = ty.as_deref().is_some_and(scalar_initializer_type);
                        let f64_literal = if self.non_generic_function && !is_mut && ty.as_deref() == Some("f64") {
                            self.parse_f64_local_literal()?
                        } else {
                            None
                        };
                        let value = if let Some(literal) = f64_literal {
                            literal
                        } else if typed_scalar && self.at_ident("if") {
                            self.parse_typed_scalar_if()?
                        } else if typed_scalar && self.at_punct("{") {
                            self.parse_typed_scalar_block(
                                "scalar block initializer needs a tail value without a semicolon",
                            )?
                        } else if typed_scalar && self.at_ident("match") {
                            let value = self.parse_match(true)?;
                            if matches!(&value,
                                Expr::Match { arms, .. } if has_i32_match_patterns(arms))
                            {
                                Expr::BuiltinPrint {
                                    name: TYPED_I32_MATCH.into(),
                                    args: vec![value],
                                }
                            } else {
                                // The established enum expression path
                                // can have postfix or binary operators.
                                self.continue_after_block(value, ExprMode::Value)?
                            }
                        } else {
                            self.parse_expr()?
                        };
                        init = Some(if self.non_generic_function && !is_mut && ty.as_deref() == Some("i32")
                            && ordinary_scalar_binding(&name)
                        {
                            self.checked_literal_array_read(value, &t)?
                        } else {
                            value
                        });
                    }
                    self.expect_punct(";")?;
                    return Ok(Stmt::Let {
                        name,
                        mutable: is_mut,
                        ty,
                        init,
                    });
                }
                "return" => {
                    self.next();
                    let start = self.pos;
                    let expr = if self.at_punct(";") || self.at_punct("}") {
                        None
                    } else if allow_explicit_scalar_return_block && self.starts_final_braced_expr(true) {
                        // Use the same checked lexical value block as
                        // a scalar tail, but keep a written return
                        // explicit. No synthetic exit or dead-code pass.
                        Some(self.parse_typed_scalar_block(
                            "scalar return block needs a value without a semicolon",
                        )?)
                    } else {
                        Some(self.parse_expr()?)
                    };
                    if matches!(&expr, Some(Expr::BuiltinPrint { name, .. }) if name == "println")
                        && !self.unqualified_println(start)
                    {
                        return Err(self.err(&t, "a returned `println!` must be unqualified"));
                    }
                    if !self.eat_jump_end() {
                        return Err(self.err(self.peek(), "expected ';' after `return`"));
                    }
                    return Ok(Stmt::Return(expr));
                }
                "break" => {
                    // M4: bare `break` ends the innermost loop. A value
                    // (`break v;`) is a loop-value form and lands later.
                    self.next();
                    if !self.eat_jump_end() {
                        return Err(self.err(
                            &self.peek().clone(),
                            "`break` with a value lands after M4 in rust2asm v1: use plain `break;`".to_string(),
                        ));
                    }
                    return Ok(Stmt::Break);
                }
                "continue" => {
                    // M4: bare `continue` starts the next iteration.
                    self.next();
                    if !self.eat_jump_end() {
                        return Err(self.err(
                            &self.peek().clone(),
                            "expected ';' after `continue`".to_string(),
                        ));
                    }
                    return Ok(Stmt::Continue);
                }
                "unsafe" => {
                    return Err(self.err(
                        &t,
                        "'unsafe' is rejected in rust2asm v1: no unsafe blocks",
                    ));
                }
                "async" => {
                    return Err(self.err(
                        &t,
                        "'async' is rejected in rust2asm v1: no async/await",
                    ));
                }
                _ => {}
            }
        }
        if self.at_ident("if")
            && matches!(self.toks.get(self.pos + 1), Some(Token { tok: Tok::Ident(w), .. }) if w == "let")
        {
            let e = self.parse_if_let_stmt()?;
            self.eat_punct(";");
            return Ok(Stmt::Expr(e));
        }
        if let Some(found_tail) = scalar_tail.as_deref_mut() {
            if allow_scalar_block_tail && self.starts_final_braced_expr(false) {
                let value = self.parse_typed_scalar_block(
                    "scalar function tail block needs a value without a semicolon",
                )?;
                *found_tail = true;
                return Ok(Stmt::Return(Some(value)));
            }
        }
        let start = self.pos;
        let e = match scalar_tail.as_deref_mut() {
            Some(found_tail) if self.at_ident("if") => {
                let (e, branch_tail) = self.parse_if(true)?;
                if branch_tail {
                    if !self.at_punct("}") {
                        return Err(self.err(
                            self.peek(),
                            "an `if` with value branches is supported only as a scalar function tail (without `;`)",
                        ));
                    }
                    if !expr_exits_fn(&e) {
                        let msg = if tail_bare_if(&e) {
                            "`if` may be missing an `else` clause (rustc E0317)"
                        } else {
                            "a scalar function tail `if` needs a supported result or an explicit `return` on each reachable branch"
                        };
                        return Err(self.err(&t, msg));
                    }
                    *found_tail = true;
                    return Ok(Stmt::Expr(e));
                }
                self.continue_after_block(e, ExprMode::Statement)?
            }
            _ => self.parse_stmt_expr()?.0,
        };
        if allow_scalar_statement_scope
            && matches!(&t.tok, Tok::Punct(brace) if brace == "{")
            && matches!(&e, Expr::Block(stmts) if is_scalar_statement_scope(stmts))
        {
            // Builtin print nodes retain only the last macro path
            // segment. Do not treat a qualified source macro as an
            // ordinary println! when enabling a new scope.
            let qualified_print = self.toks[start..self.pos].windows(3).any(|tokens| {
                matches!(&tokens[0].tok, Tok::Punct(p) if p == "::")
                    && matches!(&tokens[1].tok, Tok::Ident(p) if p == "println")
                    && matches!(&tokens[2].tok, Tok::Punct(p) if p == "!")
            });
            if !qualified_print {
                let Expr::Block(stmts) = e else { unreachable!() };
                let scope = self.build_scalar_statement_scope(stmts, &t)?;
                self.eat_punct(";");
                return Ok(Stmt::Expr(scope));
            }
        }
        if self.eat_punct(";") {
            return Ok(Stmt::Expr(e));
        }
        if let Some(op) = self.assignment_op() {
            return self.parse_assignment(e, &t, op);
        }
        if expr_is_block_like(&e) {
            return Ok(Stmt::Expr(e));
        }
        if self.at_punct("}") {
            if let Some(found_tail) = scalar_tail {
                *found_tail = true;
                return Ok(Stmt::Return(Some(e)));
            }
            if let Some(unit_call_tail) = unit_call_tail {
                match &e {
                    Expr::Tuple(items) if items.is_empty() => return Ok(Stmt::Return(Some(e))),
                    Expr::BuiltinPrint { name, .. } if name == "println" => {
                        if self.unqualified_println(start) {
                            return Ok(Stmt::Return(Some(e)));
                        }
                        return Err(self.err(&t, "a returned `println!` must be unqualified"));
                    }
                    Expr::Call { func, ty_args, args }
                        if matches!(func.as_ref(), Expr::Path(_))
                            && ty_args.is_empty()
                            && (args.is_empty() || (self.non_generic_function && args.len() <= 2)) =>
                    {
                        // Mark only a direct, written call. Check the
                        // original argument shape before any generic
                        // rewriting can erase explicit type arguments.
                        let no_locals_to_rename = HashMap::new();
                        for arg in args {
                            if self.rewrite_scalar_block_value(&mut arg.clone(), &no_locals_to_rename, &t).is_err() {
                                return Err(self.err(&t, "scalar unit call tail arguments need checked scalar operands"));
                            }
                        }
                        *unit_call_tail = true;
                        return Ok(Stmt::Return(Some(e)));
                    }
                    _ => {}
                }
            }
            return Err(self.err(
                self.peek(),
                "unsupported tail expression outside a scalar function body; use explicit `return` for a function result or `;` to discard the value",
            ));
        }
        Err(self.err(self.peek(), "expected ';' after expression statement"))
    }

    // The parser's builtin AST stores only the last macro path segment.
    // Recover its spelling here, before any qualified lookalike can use
    // the unit ABI. Parentheses around the entire result are immaterial.
    fn unqualified_println(&self, start: usize) -> bool {
        let mut tokens = self.toks[start..self.pos]
            .iter()
            .skip_while(|t| matches!(&t.tok, Tok::Punct(p) if p == "("));
        matches!(tokens.next(), Some(Token { tok: Tok::Ident(p), .. }) if p == "println")
            && matches!(tokens.next(), Some(Token { tok: Tok::Punct(p), .. }) if p == "!")
    }

    fn assignment_op(&self) -> Option<AssignOp> {
        if self.at_punct("=") {
            Some(AssignOp::Set)
        } else {
            COMPOUND_OPS.iter().find(|(op, _)| self.at_punct(op))
                .map(|(_, binop)| AssignOp::Compound(binop))
        }
    }

    /// A block and a supported literal match arm use the same
    /// statement shape and compound-assignment evaluation checks.
    fn parse_assignment(&mut self, lhs: Expr, start: &Token, op: AssignOp) -> RsaResult<Stmt> {
        let operator = self.next();
        let rhs = self.parse_expr()?;
        self.expect_punct(";")?;
        let target = self.expr_to_assign_target(lhs, start)?;
        let value = match op {
            AssignOp::Set => rhs,
            AssignOp::Compound(binop) => {
                // Reuse the ordinary read-compute-write desugaring.
                // A place containing a call must not be evaluated twice.
                let read = assign_target_to_expr(&target);
                self.check_compound_target_pure(&read, &operator)?;
                Expr::Binary(binop.to_string(), Box::new(read), Box::new(rhs))
            }
        };
        Ok(Stmt::Assign { target, value })
    }

    /// Build an `AssignTarget` from the expression on the left of `=`
    /// / `op=`; anything else is named loudly.
    fn expr_to_assign_target(&self, e: Expr, t: &Token) -> RsaResult<AssignTarget> {
        match e {
            Expr::Path(name) => Ok(AssignTarget::Path(name)),
            Expr::Field { recv, name } => Ok(AssignTarget::Field { recv, name }),
            Expr::Index { recv, idx } => Ok(AssignTarget::Index { recv, idx }),
            Expr::Deref(inner) => Ok(AssignTarget::Deref(inner)),
            _ => Err(self.err(
                t,
                "cannot assign to this expression in rust2asm v1: assignment targets are a local, a field, an index, or a dereference".to_string(),
            )),
        }
    }

    /// Reject a compound-assignment target that holds a call
    /// anywhere (`v[f()] += 1`, `make_pair().a += 1`): the
    /// read-compute-write desugar would evaluate the call twice,
    /// Rust evaluates it once.
    fn check_compound_target_pure(&self, read: &Expr, tok: &Token) -> RsaResult<()> {
        if expr_has_call(read) {
            return Err(self.err(
                tok,
                "compound assignment target contains a call in rust2asm v1: the read-compute-write desugar would evaluate it twice (Rust evaluates the target once); bind the value to a `let` first".to_string(),
            ));
        }
        Ok(())
    }

    fn parse_expr(&mut self) -> RsaResult<Expr> {
        self.parse_binary(0, ExprMode::Value)
    }

    /// In a Rust `if`, `while`, or `for` header, an unparenthesized
    /// path followed by `{` ends the header; the braces start the body.
    /// Delimited subexpressions (including parentheses and call arguments)
    /// still use `parse_expr` and may contain struct literals.
    fn parse_before_block(&mut self) -> RsaResult<Expr> {
        self.parse_binary(0, ExprMode::BeforeBlock)
    }

    fn parse_for_header(&mut self) -> RsaResult<(Expr, bool)> {
        let start = self.parse_binary(0, ExprMode::ForHeader)?;
        if !self.at_punct("..=") {
            return Ok((start, false));
        }
        let dots = self.next();
        if matches!(start, Expr::Range(..)) {
            return Err(self.err(&dots, "inclusive for range needs exactly two bounds"));
        }
        let end = self.parse_binary(1, ExprMode::ForHeader)?;
        if self.at_punct("..") || self.at_punct("..=") {
            return Err(self.err(self.peek(), "inclusive for range needs exactly two bounds"));
        }
        Ok((Expr::Range(Box::new(start), Box::new(end)), true))
    }

    /// D-IMPL (P3, muse 41201): statement-level expression parse.
    /// Rust parses an expression statement that starts with a
    /// block-like expression (`if` / `while` / `loop` / `for` /
    /// `match` / block) as just that expression: a binary operator
    /// after it does NOT continue the expression, so `if c { ... }`
    /// followed by `*r = 1;` is the if-statement and then the
    /// deref-assign statement. The unrestricted `parse_expr` would
    /// swallow the `*` as multiplication (`Binary(if, r)`) and the
    /// `=` would then fail at the `if` token. Returns the
    /// expression and whether it ended on a block-like expression.
    /// Value positions (`let` init, `return`, conditions, call
    /// args) keep `parse_expr`: there `if ... * r` IS multiplication.
    fn parse_stmt_expr(&mut self) -> RsaResult<(Expr, bool)> {
        let e = self.parse_binary(0, ExprMode::Statement)?;
        let blocked = expr_is_block_like(&e);
        Ok((e, blocked))
    }

    fn parse_binary(&mut self, min_prec: u8, mode: ExprMode) -> RsaResult<Expr> {
        let lhs = self.parse_unary(mode)?;
        self.parse_binary_suffix(lhs, min_prec, mode)
    }

    fn parse_binary_suffix(&mut self, mut lhs: Expr, min_prec: u8, mode: ExprMode) -> RsaResult<Expr> {
        loop {
            // D-IMPL (P3): at statement level a block-like lhs ends
            // the expression here; the operator after it belongs to
            // the next statement. Only the six direct block-like
            // variants count (the same list as the statement-ending
            // matches in parse_stmt / parse_block_tail): a unary or
            // `?` wrapper makes the expression non-block-like, and
            // its binary operators still continue (as in Rust).
            if mode == ExprMode::Statement && expr_is_block_like(&lhs) {
                break;
            }
            if self.at_punct("..=") {
                // The dedicated loop header parser consumes this
                // lowest-precedence separator after the left expression.
                if mode == ExprMode::ForHeader {
                    break;
                }
                return Err(self.err(
                    self.peek(),
                    "inclusive range '..=' is supported only in a direct for header",
                ));
            }
            let (op, prec) = match &self.peek().tok {
                Tok::Punct(p) => match BIN_PREC.iter().find(|(o, _)| o == p) {
                    Some((o, pr)) => (o.to_string(), *pr),
                    None => break,
                },
                _ => break,
            };
            if prec < min_prec {
                break;
            }
            self.next();
            let rhs = if matches!(op.as_str(), "&&" | "||")
                && self.starts_lazy_rhs_block(prec, mode)
            {
                self.parse_typed_scalar_block("lazy Boolean RHS block needs a value without a semicolon")?
            } else {
                self.parse_binary(prec + 1, mode)?
            };
            lhs = if op == ".." {
                Expr::Range(Box::new(lhs), Box::new(rhs))
            } else {
                Expr::Binary(op, Box::new(lhs), Box::new(rhs))
            };
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, mode: ExprMode) -> RsaResult<Expr> {
        let t = self.peek().clone();
        if let Tok::Punct(p) = &t.tok {
            match p.as_str() {
                "!" => {
                    self.next();
                    let e = self.parse_unary(mode)?;
                    return Ok(Expr::Unary("!".to_string(), Box::new(e)));
                }
                "-" => {
                    self.next();
                    let e = self.parse_unary(mode)?;
                    return Ok(Expr::Unary("-".to_string(), Box::new(e)));
                }
                "*" => {
                    self.next();
                    let e = self.parse_unary(mode)?;
                    return Ok(Expr::Deref(Box::new(e)));
                }
                "&" => {
                    self.next();
                    let is_mut = self.eat_ident("mut");
                    let e = self.parse_unary(mode)?;
                    return Ok(Expr::Ref {
                        mutable: is_mut,
                        inner: Box::new(e),
                    });
                }
                _ => {}
            }
        }
        let e = self.parse_primary()?;
        self.parse_postfix_suffix(e, mode)
    }

    fn parse_postfix_suffix(&mut self, mut e: Expr, mode: ExprMode) -> RsaResult<Expr> {
        loop {
            // Struct literal `Point { x: 1, y: 2 }` directly after a
            // type path. Disambiguated by lookahead: `{` + Ident +
            // (`:` | `,` | `}`), or an empty `{}`. In a header such as
            // `while flag {}` or `for i in 0..limit {}`, the braces
            // belong to the body even though this lookahead would match.
            if let Expr::Path(name) = &e {
                if self.at_punct("{") && self.looks_like_struct_lit() {
                    if !matches!(mode, ExprMode::BeforeBlock | ExprMode::ForHeader) {
                        let name = name.clone();
                        e = self.parse_struct_lit(name)?;
                        continue;
                    }
                    // Empty braces or `{ name }` might be a normal
                    // body, not a literal. An explicit field marker is
                    // unambiguous here; report the header rule directly.
                    if matches!(
                        self.toks.get(self.pos + 2),
                        Some(Token { tok: Tok::Punct(p), .. }) if p == ":" || p == ","
                    ) {
                        return Err(self.err(
                            self.peek(),
                            "struct literals are not allowed here without parentheses",
                        ));
                    }
                }
            }
            // `?` — postfix, binds tighter than binary operators and
            // `as` (same as Rust). Lowering expands it (PLAN.md §2).
            if self.at_punct("?") {
                self.next();
                e = Expr::Try(Box::new(e));
                continue;
            }
            if self.at_punct(".") {
                self.next();
                // Desugar batch (muse 35798): tuple field access
                // `s.0` desugars to the synthetic field `s.__tuple_0`
                // (the lexer already splits `o.0.0` into `0` `.` `0`,
                // so chains work).
                if let Tok::IntLit(n) = self.peek().tok.clone() {
                    let tok = self.next();
                    let idx: usize = n.parse().map_err(|_| {
                        self.err(
                            &tok,
                            format!("tuple index '{n}' must be a plain non-negative integer"),
                        )
                    })?;
                    e = Expr::Field {
                        recv: Box::new(e),
                        name: crate::ast::tuple_field_name(idx),
                    };
                    continue;
                }
                let (name, _, _) = self.expect_ident()?;
                if name == "await" {
                    return Err(self.err(
                        &self.peek().clone(),
                        "'await' is rejected in rust2asm v1: no async/await".to_string(),
                    ));
                }
                if self.at_punct("(") {
                    self.next();
                    let mut args = Vec::new();
                    while !self.at_punct(")") {
                        args.push(self.parse_expr()?);
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                    e = Expr::MethodCall {
                        recv: Box::new(e),
                        name,
                        args,
                    };
                } else {
                    e = Expr::Field {
                        recv: Box::new(e),
                        name,
                    };
                }
                continue;
            }
            if self.at_punct("[") {
                self.next();
                let idx = self.parse_expr()?;
                self.expect_punct("]")?;
                e = Expr::Index {
                    recv: Box::new(e),
                    idx: Box::new(idx),
                };
                continue;
            }
            // D11 Step 3 (muse 41060): turbofish call
            // `f::<T, ...>(args)`. Only a bare path callee takes `::<>`
            // here; anything else (method turbofish, `Vec::<T>::new`)
            // falls through to the ordinary arms and fails loudly there.
            // A trailing comma in the type list is accepted.
            if let Expr::Path(_) = &e {
                if self.at_punct("::")
                    && matches!(
                        self.toks.get(self.pos + 1),
                        Some(Token {
                            tok: Tok::Punct(p),
                            ..
                        }) if p == "<"
                    )
                {
                    self.next(); // `::`
                    self.expect_punct("<")?;
                    let mut ty_args = Vec::new();
                    loop {
                        ty_args.push(self.parse_type()?);
                        if self.eat_punct(",") {
                            if self.at_punct(">") {
                                self.next();
                                break;
                            }
                            continue;
                        }
                        self.expect_punct(">")?;
                        break;
                    }
                    self.expect_punct("(")?;
                    let mut args = Vec::new();
                    while !self.at_punct(")") {
                        args.push(self.parse_expr()?);
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                    e = Expr::Call {
                        func: Box::new(e),
                        ty_args,
                        args,
                    };
                    continue;
                }
            }
            if self.at_punct("(") {
                self.next();
                let mut args = Vec::new();
                while !self.at_punct(")") {
                    args.push(self.parse_expr()?);
                    if !self.eat_punct(",") {
                        break;
                    }
                }
                self.expect_punct(")")?;
                e = Expr::Call {
                    func: Box::new(e),
                    ty_args: Vec::new(),
                    args,
                };
                continue;
            }
            break;
        }
        // `as` chains left-associatively (`x as i32 as i64`); D1
        // (muse 33770): parse_type stops at the next `as`, so loop here.
        while self.at_ident("as") {
            self.next();
            let ty = self.parse_type()?;
            e = Expr::Cast(Box::new(e), ty);
        }
        Ok(e)
    }

    /// Lookahead for a struct literal after a path: `{` then Ident +
    /// (`:` | `,` | `}`), or an empty `{}`.
    fn looks_like_struct_lit(&self) -> bool {
        let t1 = self.toks.get(self.pos + 1);
        let t2 = self.toks.get(self.pos + 2);
        match (t1, t2) {
            (
                Some(Token {
                    tok: Tok::Ident(_),
                    ..
                }),
                Some(Token {
                    tok: Tok::Punct(p),
                    ..
                }),
            ) if p == ":" || p == "," || p == "}" => true,
            _ => matches!(t1, Some(Token { tok: Tok::Punct(p), .. }) if p == "}"),
        }
    }

    fn parse_struct_lit(&mut self, name: String) -> RsaResult<Expr> {
        self.expect_punct("{")?;
        let mut fields = Vec::new();
        loop {
            if self.eat_punct("}") {
                break;
            }
            let (fname, _, _) = self.expect_ident()?;
            let value = if self.eat_punct(":") {
                self.parse_expr()?
            } else {
                Expr::Path(fname.clone())
            };
            fields.push((fname, value));
            if self.eat_punct(",") {
                continue;
            }
            self.expect_punct("}")?;
            break;
        }
        Ok(Expr::StructLit { name, fields })
    }

    fn parse_primary(&mut self) -> RsaResult<Expr> {
        let t = self.peek().clone();
        match &t.tok {
            Tok::IntLit(s) => {
                let s = s.clone();
                self.next();
                Ok(Expr::Int(s))
            }
            Tok::StrLit(s) => {
                let s = s.clone();
                self.next();
                Ok(Expr::Str(s))
            }
            Tok::CharLit(s) => {
                let s = s.clone();
                self.next();
                Ok(Expr::Char(s))
            }
            Tok::FloatLit(s) => Err(self.err(
                &t,
                format!("floating-point literals are rejected in rust2asm v1 (found {s})"),
            )),
            Tok::Lifetime(n) => Err(self.err(
                &t,
                format!("explicit lifetime annotations are rejected in rust2asm v1 (found lifetime '{n}')"),
            )),
            Tok::Punct(p) if p == "(" => {
                self.next();
                if self.eat_punct(")") {
                    return Ok(Expr::Tuple(vec![]));
                }
                let first = self.parse_expr()?;
                if self.eat_punct(",") {
                    let mut items = vec![first];
                    while !self.at_punct(")") {
                        items.push(self.parse_expr()?);
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                    Ok(Expr::Tuple(items))
                } else {
                    self.expect_punct(")")?;
                    Ok(first)
                }
            }
            Tok::Punct(p) if p == "[" => {
                self.next();
                let mut items = Vec::new();
                while !self.at_punct("]") {
                    items.push(self.parse_expr()?);
                    if !self.eat_punct(",") {
                        break;
                    }
                }
                self.expect_punct("]")?;
                Ok(Expr::Array(items))
            }
            Tok::Punct(p) if p == "{" => {
                let stmts = self.parse_block()?;
                Ok(Expr::Block(stmts))
            }
            Tok::Punct(p) if p == "|" => Err(self.err(
                &t,
                "closures are rejected in rust2asm v1".to_string(),
            )),
            Tok::Ident(s) => {
                let name = s.clone();
                match name.as_str() {
                    "true" => {
                        self.next();
                        Ok(Expr::Bool(true))
                    }
                    "false" => {
                        self.next();
                        Ok(Expr::Bool(false))
                    }
                    "if" => self.parse_if(false).map(|(e, _)| e),
                    "match" => self.parse_match(false),
                    "loop" => {
                        self.next();
                        let b = self.parse_block()?;
                        Ok(Expr::Loop(b))
                    }
                    "while" => {
                        self.next();
                        let cond = self.parse_before_block()?;
                        let body = self.parse_block()?;
                        Ok(Expr::While {
                            cond: Box::new(cond),
                            body,
                        })
                    }
                    "for" => {
                        self.next();
                        let (var, line, column) = self.expect_ident()?;
                        if !self.eat_ident("in") {
                            return Err(self.err(
                                &self.peek().clone(),
                                "expected 'in' after for-loop variable".to_string(),
                            ));
                        }
                        let (iter, inclusive) = self.parse_for_header()?;
                        if inclusive && var != "_" && !ordinary_scalar_binding(&var) {
                            return Err(RsaError::new(line, column,
                                "inclusive for needs an ordinary binding name or '_'"));
                        }
                        let body = self.parse_block()?;
                        Ok(Expr::For {
                            var,
                            iter: Box::new(iter),
                            inclusive,
                            body,
                        })
                    }
                    "unsafe" => Err(self.err(
                        &t,
                        "'unsafe' is rejected in rust2asm v1: no unsafe blocks",
                    )),
                    "async" => Err(self.err(
                        &t,
                        "'async' is rejected in rust2asm v1: no async/await",
                    )),
                    "await" => Err(self.err(
                        &t,
                        "'await' is rejected in rust2asm v1: no async/await",
                    )),
                    "dyn" => Err(self.err(
                        &t,
                        "'dyn' trait objects are rejected in rust2asm v1",
                    )),
                    "return" => Err(self.err(
                        &t,
                        "unexpected 'return' in expression position".to_string(),
                    )),
                    "move" => Err(self.err(
                        &t,
                        "'move' closures are rejected in rust2asm v1",
                    )),
                    _ => {
                        self.next();
                        let mut path = name.clone();
                        // D11 Step 3 (muse 41060): stop the path before
                        // `::<` so the turbofish arm in `parse_postfix`
                        // sees it; `::` + `<` is never a path separator.
                        while self.at_punct("::")
                            && !matches!(
                                self.toks.get(self.pos + 1),
                                Some(Token {
                                    tok: Tok::Punct(p),
                                    ..
                                }) if p == "<"
                            )
                        {
                            self.next();
                            let (seg, _, _) = self.expect_ident()?;
                            path.push_str("::");
                            path.push_str(&seg);
                        }
                        if self.at_punct("!") {
                            let bang = self.next();
                            let last = path.rsplit("::").next().unwrap_or(&path).to_string();
                            if BUILTIN_PRINTS.contains(&last.as_str()) {
                                self.expect_punct("(")?;
                                let mut args = Vec::new();
                                while !self.at_punct(")") {
                                    args.push(self.parse_expr()?);
                                    if !self.eat_punct(",") {
                                        break;
                                    }
                                }
                                self.expect_punct(")")?;
                                // Only direct value operands, never
                                // reference/assignment places or general
                                // indexing. A qualified macro is not
                                // automatically the prelude println!.
                                if self.non_generic_function && path == "println"
                                    && matches!(args.first(), Some(Expr::Str(_)))
                                {
                                    for arg in &mut args[1..] {
                                        let value = std::mem::replace(arg, Expr::Bool(false));
                                        *arg = self.checked_literal_array_read(value, &bang)?;
                                    }
                                }
                                return Ok(Expr::BuiltinPrint { name: last, args });
                            }
                            return Err(self.err(
                                &bang,
                                format!("macro invocation '{last}!' is rejected: rust2asm supports no macros; use rsa_std function calls instead (builtin print!/println!/eprintln!/format! forms are the only exception)"),
                            ));
                        }
                        Ok(Expr::Path(path))
                    }
                }
            }
            _ => Err(self.err(&t, format!("unexpected {}", t.describe()))),
        }
    }

    fn checked_literal_array_read(&mut self, value: Expr, start: &Token) -> RsaResult<Expr> {
        let Expr::Index { recv, idx } = &value else {
            return Ok(value);
        };
        let Expr::Array(elements) = recv.as_ref() else {
            return Ok(value);
        };
        if elements.len() != 2 {
            return Ok(value);
        }
        let index = match idx.as_ref() {
            Expr::Int(text) if text == "0" || text == "0usize" => 0,
            Expr::Int(text) if text == "1" || text == "1usize" => 1,
            _ => return Ok(value),
        };
        // Both elements always run, including the one not selected.
        // The written index is a checked usize literal, with no work of
        // its own. Stage in one scoped block at the source read, not
        // ahead of its enclosing branch or next to print rendering.
        let Expr::Index { recv, .. } = value else { unreachable!() };
        let Expr::Array(elements) = *recv else { unreachable!() };
        let names = [
            self.fresh_scalar_block_local("array_element_0"),
            self.fresh_scalar_block_local("array_element_1"),
        ];
        let selected = Expr::Path(names[index].clone());
        let setup = names.into_iter().zip(elements).map(|(name, init)| Stmt::Let {
            name,
            mutable: false,
            ty: Some("i32".into()),
            init: Some(init),
        }).collect();
        let block = self.build_typed_scalar_block(setup, selected, start)?;
        Ok(Expr::BuiltinPrint {
            name: SCALAR_LITERAL_ARRAY_READ.into(),
            args: vec![block],
        })
    }

    fn continue_after_block(&mut self, e: Expr, mode: ExprMode) -> RsaResult<Expr> {
        let e = self.parse_postfix_suffix(e, mode)?;
        self.parse_binary_suffix(e, 0, mode)
    }

    fn fresh_scalar_block_local(&mut self, source: &str) -> String {
        let taken = self.scalar_block_names.get_or_insert_with(|| {
            self.toks.iter().filter_map(|t| match &t.tok {
                Tok::Ident(name) => Some(name.clone()),
                _ => None,
            }).collect()
        });
        loop {
            let name = format!("{SCALAR_BLOCK_LOCAL_PREFIX}{}_{source}", self.next_scalar_block_local);
            self.next_scalar_block_local += 1;
            if taken.insert(name.clone()) {
                return name;
            }
        }
    }

    fn after_direct_brace(&self) -> Option<usize> {
        if !self.at_punct("{") {
            return None;
        }
        let mut depth = 0usize;
        for (offset, token) in self.toks[self.pos..].iter().enumerate() {
            match &token.tok {
                Tok::Punct(p) if p == "{" => depth += 1,
                Tok::Punct(p) if p == "}" => {
                    depth -= 1;
                    if depth == 0 {
                        // Literal contents are not punctuation tokens.
                        return Some(self.pos + offset + 1);
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// A direct brace expression at the end of the function. A written
    /// return can also have a semicolon after, but not inside, its block.
    fn starts_final_braced_expr(&self, return_semicolon: bool) -> bool {
        let Some(mut after) = self.after_direct_brace() else {
            return false;
        };
        if return_semicolon
            && matches!(self.toks.get(after), Some(Token { tok: Tok::Punct(p), .. }) if p == ";")
        {
            after += 1;
        }
        matches!(self.toks.get(after), Some(Token { tok: Tok::Punct(p), .. }) if p == "}")
    }

    fn starts_lazy_rhs_block(&self, prec: u8, mode: ExprMode) -> bool {
        if !matches!(mode, ExprMode::Value | ExprMode::BeforeBlock) {
            return false;
        }
        // Enter the checked block grammar only for the explicit scalar
        // slice. Other Rust blocks stay on their existing parse path.
        if !matches!(self.toks.get(self.pos..self.pos + 6), Some([
            Token { tok: Tok::Punct(open), .. },
            Token { tok: Tok::Ident(word), .. },
            Token { tok: Tok::Ident(_), .. },
            Token { tok: Tok::Punct(colon), .. },
            Token { tok: Tok::Ident(ty), .. },
            Token { tok: Tok::Punct(eq), .. },
        ]) if open == "{" && word == "let" && colon == ":" && eq == "=" && scalar_initializer_type(ty))
        {
            return false;
        }
        let Some(after) = self.after_direct_brace() else {
            return false;
        };
        match self.toks.get(after).map(|t| &t.tok) {
            Some(Tok::Punct(p)) if matches!(p.as_str(), ";" | ")" | "," | "]" | "}") => true,
            Some(Tok::Punct(p)) if p == "{" => mode == ExprMode::BeforeBlock,
            // Equal/lower Boolean precedence belongs to the caller. Do
            // not regroup a tighter operator or a postfix outside the
            // block (notably `a || { ... } && b`).
            Some(Tok::Punct(p)) if matches!(p.as_str(), "&&" | "||") => {
                BIN_PREC.iter().any(|(op, pr)| *op == p && *pr <= prec)
            }
            _ => false,
        }
    }

    fn parse_typed_scalar_block(&mut self, missing_tail: &str) -> RsaResult<Expr> {
        let start = self.peek().clone();
        let (body, tail) = self.parse_block_tail(false)?;
        let tail = tail.ok_or_else(|| self.err(&start, missing_tail))?;
        self.build_typed_scalar_block(body, tail, &start)
    }

    fn build_typed_scalar_block(
        &mut self, mut body: Vec<Stmt>, mut tail: Expr, start: &Token,
    ) -> RsaResult<Expr> {
        // Both source and target see real Block/Let nodes. Rename
        // the new scalar bindings only: the target's function-wide
        // local naming must not conflate them with outer variables.
        let mut scope = HashMap::new();
        for stmt in &mut body {
            self.prepare_scalar_block_binding(stmt, &mut scope, start)?;
        }
        self.rewrite_scalar_block_value(&mut tail, &scope, start)?;
        body.push(Stmt::Expr(tail));
        Ok(Expr::BuiltinPrint {
            name: TYPED_SCALAR_BLOCK.into(),
            args: vec![Expr::Block(body)],
        })
    }

    fn prepare_scalar_block_binding(
        &mut self, stmt: &mut Stmt, scope: &mut HashMap<String, String>, start: &Token,
    ) -> RsaResult<()> {
        let Stmt::Let { name, mutable: false, ty: Some(ty), init: Some(value) } = stmt else {
            return Err(self.err(start, "scalar block needs immutable explicitly typed scalar bindings"));
        };
        if !scalar_initializer_type(ty) {
            return Err(self.err(start, "scalar block needs immutable explicitly typed scalar bindings"));
        }
        if !ordinary_scalar_binding(name) {
            return Err(self.err(start, format!("scalar block needs an ordinary binding name, not `{name}`")));
        }
        // A shadowing binding is never visible to its own initializer.
        self.rewrite_scalar_block_value(value, scope, start)?;
        let fresh = self.fresh_scalar_block_local(name);
        scope.insert(std::mem::replace(name, fresh.clone()), fresh);
        Ok(())
    }

    fn build_scalar_statement_scope(&mut self, mut stmts: Vec<Stmt>, start: &Token) -> RsaResult<Expr> {
        let mut bindings = HashMap::new();
        for stmt in &mut stmts {
            match stmt {
                Stmt::Let { .. } => self.prepare_scalar_block_binding(stmt, &mut bindings, start)?,
                Stmt::Expr(Expr::BuiltinPrint { args, .. }) => {
                    // The inserted names are private. Reuse ordinary
                    // positional formatting, but do not capture an
                    // outer unproved value or a more complex operand.
                    for arg in &mut args[1..] {
                        let Expr::Path(spelling) = arg else {
                            return Err(self.err(start, "println! operands in a scalar statement block need locals declared in that block"));
                        };
                        let fresh = bindings.get(spelling).ok_or_else(|| self.err(
                            start, "println! operands in a scalar statement block need locals declared in that block",
                        ))?;
                        spelling.clone_from(fresh);
                    }
                }
                _ => return Err(self.err(start, "invalid checked scalar statement block")),
            }
        }
        Ok(Expr::BuiltinPrint {
            name: SCALAR_STATEMENT_SCOPE.into(),
            args: vec![Expr::Block(stmts)],
        })
    }

    fn rewrite_scalar_block_value(
        &self,
        expr: &mut Expr,
        scope: &HashMap<String, String>,
        start: &Token,
    ) -> RsaResult<()> {
        if let Expr::Call { func, .. } = expr {
            if let Expr::Path(name) = func.as_ref() {
                if scope.contains_key(name) {
                    return Err(self.err(start, format!(
                        "expected a function, found local binding `{name}` (rustc E0618)"
                    )));
                }
            }
        }
        let allowed = match expr {
            Expr::Binary(op, l, r) if matches!(op.as_str(), "+" | "==" | "!=" | "<" | ">" | "<=" | ">=") => {
                scalar_block_atom(l, scope, false) && scalar_block_atom(r, scope, false)
            }
            _ => scalar_block_atom(expr, scope, true),
        };
        if allowed {
            Ok(())
        } else {
            Err(self.err(start,
                "scalar block needs scalar atoms, bare no-argument calls, or a simple addition or comparison"))
        }
    }

    // This value shape is introduced only for `let name: primitive = if`.
    // Require one value per arm; `expr;` is a discarded (unit) result.
    fn parse_typed_scalar_if(&mut self) -> RsaResult<Expr> {
        let mut branches = Vec::new();
        let fallback = loop {
            self.next(); // 'if'
            let cond = self.parse_before_block()?;
            let value = self.parse_scalar_if_value()?;
            branches.push((cond, value));
            if self.eat_ident("else") {
                if self.at_ident("if") {
                    continue;
                }
                if self.at_punct("{") {
                    break self.parse_scalar_if_value()?;
                }
            }
            return Err(self.err(
                self.peek(),
                "a scalar if initializer needs an explicit `else { value }`",
            ));
        };
        // Keep ordinary nested If nodes under the one source-only
        // marker so every existing visitor sees the same branch graph.
        let mut body = Expr::Block(vec![Stmt::Expr(fallback)]);
        for (cond, value) in branches.into_iter().rev() {
            body = Expr::If {
                cond: Box::new(cond),
                then: vec![Stmt::Expr(value)],
                els: Some(Box::new(body)),
            };
        }
        Ok(Expr::BuiltinPrint {
            name: TYPED_SCALAR_IF.into(),
            args: vec![body],
        })
    }

    fn parse_scalar_if_value(&mut self) -> RsaResult<Expr> {
        let start = self.peek().clone();
        let (body, tail) = self.parse_block_tail(false)?;
        let tail = tail.ok_or_else(|| self.err(
            &start, "a scalar if arm must contain one value without a semicolon",
        ))?;
        if body.is_empty() {
            // Keep the established single-expression arm.
            Ok(tail)
        } else {
            // The builder starts a new name map on every call. No
            // arm can bind a name in a sibling or later condition.
            self.build_typed_scalar_block(body, tail, &start)
        }
    }

    fn parse_if_let_stmt(&mut self) -> RsaResult<Expr> {
        self.next(); // if
        self.next(); // let
        let start = self.peek().clone();
        let (mut path, _, _) = self.expect_ident()?;
        while self.eat_punct("::") {
            let (part, _, _) = self.expect_ident()?;
            path.push_str("::");
            path.push_str(&part);
        }
        let mut payload = None;
        let kind = if path == "Some" && self.eat_punct("(") {
            let binder = self.peek().clone();
            let (name, _, _) = self.expect_ident()?;
            if name != "_" && !ordinary_scalar_binding(&name) {
                return Err(self.err(&binder, "Some pattern needs one ordinary immutable local or `_`"));
            }
            self.eat_punct(",");
            self.expect_punct(")")?;
            payload = Some(name);
            IfLetKind::ScalarOption
        } else if path == "None" && self.at_punct("=") {
            IfLetKind::ScalarOption
        } else if path.contains("::") && self.at_punct("=") {
            IfLetKind::UnitEnum
        } else {
            return Err(self.err(&start, "if let statement needs a qualified unit variant without bindings"));
        };
        if kind == IfLetKind::ScalarOption && !self.non_generic_function {
            return Err(self.err(&start, "scalar Option if let needs a non-generic function"));
        }
        self.expect_punct("=")?;
        let scrutinee = self.parse_before_block()?;
        if !matches!(&scrutinee, Expr::Path(n) if n != "_" && !n.contains("::")) {
            return Err(self.err(self.peek(), "if let statement needs a bare enum local"));
        }
        let body_start = self.pos;
        let mut matched = self.parse_unit_if_let_arm()?;
        let mut otherwise = if self.eat_ident("else") {
            if !self.at_punct("{") {
                return Err(self.err(self.peek(), "if let statement needs a brace-delimited else block"));
            }
            self.parse_unit_if_let_arm()?
        } else {
            Vec::new()
        };
        let mut bindings = Vec::new();
        let mut fallback = Pattern::Wildcard;
        if kind == IfLetKind::ScalarOption {
            // The general wildcard expansion uses a fixed temporary
            // and knows only the variant spelling. Here the complement
            // is an explicit Option variant, with a hygienic unused
            // payload when needed. No source variable comes from it.
            let mut matched_scope = HashMap::new();
            fallback = if let Some(payload) = payload {
                let fresh = self.fresh_scalar_block_local(&payload);
                if payload != "_" {
                    matched_scope.insert(payload, fresh.clone());
                }
                bindings.push(fresh);
                Pattern::Variant { path: "None".into(), bindings: Vec::new() }
            } else {
                Pattern::Variant {
                    path: "Some".into(),
                    bindings: vec![self.fresh_scalar_block_local("_")],
                }
            };
            if self.toks[body_start..self.pos].windows(3).any(|tokens| {
                matches!(&tokens[0].tok, Tok::Punct(p) if p == "::")
                    && matches!(&tokens[1].tok, Tok::Ident(p) if p == "println")
                    && matches!(&tokens[2].tok, Tok::Punct(p) if p == "!")
            }) {
                return Err(self.err(&start, "scalar Option if let needs unqualified println!"));
            }
            self.prepare_scalar_option_arm(&mut matched, matched_scope, &start)?;
            self.prepare_scalar_option_arm(&mut otherwise, HashMap::new(), &start)?;
        }
        Ok(Expr::Match {
            scrutinee: Box::new(scrutinee),
            arms: vec![
                MatchArm {
                    pattern: Pattern::Variant { path, bindings },
                    if_let: Some(kind),
                    stmts: matched,
                    tail: None,
                },
                MatchArm {
                    pattern: fallback,
                    if_let: None,
                    stmts: otherwise,
                    tail: None,
                },
            ],
        })
    }

    fn prepare_scalar_option_arm(
        &mut self, body: &mut [Stmt], mut scope: HashMap<String, String>, start: &Token,
    ) -> RsaResult<()> {
        for stmt in body {
            match stmt {
                Stmt::Let { .. } => self.prepare_scalar_block_binding(stmt, &mut scope, start)?,
                Stmt::Expr(Expr::BuiltinPrint { name, args })
                    if name == "println" && matches!(args.first(), Some(Expr::Str(_))) =>
                {
                    for arg in &mut args[1..] {
                        if !matches!(arg, Expr::Str(_)) && !scalar_block_atom(arg, &scope, false) {
                            return Err(self.err(start, "scalar Option if let print needs scalar atoms"));
                        }
                    }
                }
                _ => return Err(self.err(start, "scalar Option if let arms need checked scalar lets or println! statements")),
            }
        }
        Ok(())
    }

    fn parse_unit_if_let_arm(&mut self) -> RsaResult<Vec<Stmt>> {
        // Keep exactly the existing enum Match arm grammar; the new
        // surface does not introduce other statement or value forms.
        let (stmts, tail) = self.parse_block_tail(false)?;
        if tail.is_some() {
            return Err(self.err(self.peek(), "if let arms need statements, not a tail value"));
        }
        Ok(stmts)
    }

    fn parse_if(&mut self, scalar_tail: bool) -> RsaResult<(Expr, bool)> {
        self.next(); // 'if'
        let cond = self.parse_before_block()?;
        let tail = if scalar_tail {
            TailMode::Scalar
        } else {
            TailMode::None
        };
        let then = self.parse_statement_block(tail)?;
        let (els, else_tail) = if self.eat_ident("else") {
            if self.at_ident("if") {
                if scalar_tail {
                    let (e, tail) = self.parse_if(true)?;
                    let e = if tail {
                        e
                    } else {
                        self.continue_after_block(e, ExprMode::Value)?
                    };
                    (Some(Box::new(e)), tail)
                } else {
                    (Some(Box::new(self.parse_expr()?)), false)
                }
            } else {
                let body = self.parse_statement_block(tail)?;
                (Some(Box::new(Expr::Block(body.stmts))), body.has_tail)
            }
        } else {
            (None, false)
        };
        Ok((
            Expr::If {
                cond: Box::new(cond),
                then: then.stmts,
                els,
            },
            then.has_tail || else_tail,
        ))
    }

    fn parse_match(&mut self, permit_integer_values: bool) -> RsaResult<Expr> {
        let mtok = self.peek().clone();
        self.next(); // 'match'
        let scrut = self.parse_expr()?;
        self.expect_punct("{")?;
        let mut arms = Vec::new();
        let mut integer_match = false;
        let mut extra_comma = None;
        loop {
            if self.eat_punct("}") {
                break;
            }
            let t = self.peek().clone();
            if let Tok::Eof = t.tok {
                return Err(self.err(&t, "unexpected end of file: unclosed match".to_string()));
            }
            if self.at_punct(",") {
                // Preserve the older enum slice's handling, but Rust
                // does not allow leading or doubled arm separators.
                extra_comma.get_or_insert(t);
                self.next();
                continue;
            }
            let pattern = self.parse_pattern()?;
            integer_match |= matches!(pattern, Pattern::I32Literal(_));
            if self.eat_ident("if") {
                return Err(self.err(
                    &t,
                    "match guards are rejected in the M2 first slice: use an if inside the arm body",
                ));
            }
            self.expect_punct("=>")?;
            let is_block_arm = self.at_punct("{");
            if integer_match && !is_block_arm && !permit_integer_values {
                return Err(self.err(
                    self.peek(),
                    "integer match statement arms must be blocks without tail values",
                ));
            }
            let (stmts, tail) = if is_block_arm {
                let (stmts, tail) = self.parse_block_tail(integer_match && !permit_integer_values)?;
                if integer_match && permit_integer_values && !stmts.is_empty() {
                    let tail = tail.ok_or_else(|| self.err(
                        &t, "in a scalar match initializer, each arm must contain one value without a semicolon",
                    ))?;
                    // The match arm returns a scoped value. Keep its
                    // lexical bindings out of the other patterns and
                    // use the same checked block as a typed if arm.
                    (Vec::new(), Some(self.build_typed_scalar_block(stmts, tail, &t)?))
                } else {
                    (stmts, tail)
                }
            } else {
                (Vec::new(), Some(self.parse_expr()?))
            };
            arms.push(MatchArm {
                pattern,
                if_let: None,
                stmts,
                tail,
            });
            if self.eat_punct(",") {
                continue;
            }
            // Rust permits omitting the last arm's comma and the
            // comma after a block arm. Keep the existing enum subset's
            // policy separate from the new integer value form.
            if (is_block_arm && integer_match)
                || (self.at_punct("}") && (is_block_arm || (permit_integer_values && integer_match)))
            {
                continue;
            }
            return Err(self.err(
                &self.peek().clone(),
                "expected ',' after match arm".to_string(),
            ));
        }
        if arms.is_empty() {
            return Err(self.err(&mtok, "match needs at least one arm".to_string()));
        }
        if integer_match {
            if let Some(t) = extra_comma {
                return Err(self.err(&t, "unexpected extra ',' between integer match arms"));
            }
        }
        Ok(Expr::Match {
            scrutinee: Box::new(scrut),
            arms,
        })
    }

    /// `_`, the existing enum variant patterns, or one i32 decimal
    /// literal. Other literals, alternatives and guards are not added.
    fn parse_pattern(&mut self) -> RsaResult<Pattern> {
        let t = self.peek().clone();
        match &t.tok {
            Tok::Ident(s) if s == "_" => {
                self.next();
                Ok(Pattern::Wildcard)
            }
            Tok::IntLit(lit) => {
                self.next();
                self.parse_i32_pattern(&t, lit, false)
            }
            Tok::Punct(p) if p == "-" => {
                self.next();
                let value = self.next();
                let Tok::IntLit(lit) = value.tok else {
                    return Err(self.err(&t, "expected a signed decimal i32 pattern after '-'"));
                };
                self.parse_i32_pattern(&t, &lit, true)
            }
            Tok::Ident(_) => {
                let mut path = String::new();
                loop {
                    let (seg, _, _) = self.expect_ident()?;
                    path.push_str(&seg);
                    if self.eat_punct("::") {
                        path.push_str("::");
                        continue;
                    }
                    break;
                }
                let mut bindings = Vec::new();
                if self.at_punct("(") {
                    self.next();
                    while !self.at_punct(")") {
                        let (b, _, _) = self.expect_ident()?;
                        bindings.push(b);
                        if !self.eat_punct(",") {
                            break;
                        }
                    }
                    self.expect_punct(")")?;
                }
                Ok(Pattern::Variant { path, bindings })
            }
            _ => Err(self.err(
                &t,
                format!(
                    "pattern {} is rejected: expected an enum variant, a decimal i32 literal or '_'",
                    t.describe()
                ),
            )),
        }
    }

    fn parse_i32_pattern(&self, t: &Token, spelling: &str, negative: bool) -> RsaResult<Pattern> {
        let digits = spelling.strip_suffix("i32").unwrap_or(spelling);
        if !digits.bytes().all(|b| b.is_ascii_digit() || b == b'_') {
            return Err(self.err(t, "integer match patterns currently need decimal i32 literals"));
        }
        let range_error = || self.err(t, "integer match pattern literal out of range for `i32`");
        let magnitude = digits.replace('_', "").parse::<i64>().map_err(|_| range_error())?;
        let value = if negative { -magnitude } else { magnitude };
        Ok(Pattern::I32Literal(i32::try_from(value).map_err(|_| range_error())?))
    }

    /// Parse `{ stmts; tail-expr? }`: like parse_block, but a final
    /// expression with no `;` before `}` is the block's tail value.
    /// Used for `match` arms and bounded initializers; plain blocks keep M0 rules.
    fn parse_block_tail(
        &mut self,
        integer_statement_arm: bool,
    ) -> RsaResult<(Vec<Stmt>, Option<Expr>)> {
        self.expect_punct("{")?;
        let mut stmts = Vec::new();
        loop {
            if self.eat_punct("}") {
                break;
            }
            let t = self.peek().clone();
            if let Tok::Eof = t.tok {
                return Err(self.err(&t, "unexpected end of file: unclosed block".to_string()));
            }
            if self.at_punct(";") {
                self.next();
                continue;
            }
            // `let` / `return` can never be a tail value.
            if self.at_ident("let") || self.at_ident("return") {
                stmts.push(self.parse_stmt(None, None, false, false, false)?);
                continue;
            }
            // Attributes on a tail expression cannot affect scope or
            // visibility; classify them here (muse 35453).
            for a in self.parse_attrs()? {
                crate::attr::classify(&a)?;
            }
            let start = self.peek().clone();
            let (e, _) = self.parse_stmt_expr()?;
            if self.eat_punct(";") {
                stmts.push(Stmt::Expr(e));
                continue;
            }
            if integer_statement_arm {
                if let Some(op) = self.assignment_op() {
                    if !matches!(&e, Expr::Path(n) if n != "_" && !n.contains("::")) {
                        return Err(self.err(&start, "integer match arm assignments need a bare local target"));
                    }
                    if !matches!(op, AssignOp::Set | AssignOp::Compound("+")) {
                        return Err(self.err(self.peek(), "integer match arm assignments support only `=` and `+=`"));
                    }
                    stmts.push(self.parse_assignment(e, &start, op)?);
                    continue;
                }
            }
            if self.at_punct("}") {
                // Tail expression: the block's value.
                self.next();
                return Ok((stmts, Some(e)));
            }
            match &e {
                Expr::Block(_)
                | Expr::If { .. }
                | Expr::Loop(_)
                | Expr::While { .. }
                | Expr::For { .. }
                | Expr::Match { .. } => {
                    stmts.push(Stmt::Expr(e));
                }
                _ => {
                    return Err(self.err(
                        &self.peek().clone(),
                        "expected ';' after expression statement".to_string(),
                    ));
                }
            }
        }
        Ok((stmts, None))
    }
}

// Keep every other bare block on its existing parser/lowering path.
fn is_scalar_statement_scope(stmts: &[Stmt]) -> bool {
    matches!(stmts.first(), Some(Stmt::Let { .. })) &&
        stmts.iter().all(|stmt| match stmt {
            Stmt::Let { mutable: false, ty: Some(ty), init: Some(_), .. } => scalar_initializer_type(ty),
            Stmt::Expr(Expr::BuiltinPrint { name, args }) => {
                name == "println" && matches!(args.first(), Some(Expr::Str(_)))
            }
            _ => false,
        })
}

// In this slice a bare name is a new local, not a reserved word,
// prelude variant pattern, or a nonstandard binding form.
pub(crate) fn ordinary_scalar_binding(name: &str) -> bool {
    name != "_"
        && name.bytes().next().is_some_and(|c| c == b'_' || c.is_ascii_lowercase())
        && !matches!(name,
            "as" | "break" | "const" | "continue" | "crate" | "else" | "enum" |
            "extern" | "false" | "fn" | "for" | "if" | "impl" | "in" | "let" |
            "loop" | "match" | "mod" | "move" | "mut" | "pub" | "ref" | "return" |
            "self" | "static" | "struct" | "super" | "trait" | "true" | "type" |
            "unsafe" | "use" | "where" | "while" | "async" | "await" | "dyn" |
            "abstract" | "become" | "box" | "do" | "final" | "gen" | "macro" |
            "override" | "priv" | "try" | "typeof" | "unsized" | "virtual" | "yield")
}

// Resolve just the names introduced by the bounded block. A
// same-spelled local callee has already been rejected in the parser;
// names from an enclosing scope are left to normal source resolution.
fn scalar_block_atom(expr: &mut Expr, scope: &HashMap<String, String>, allow_call: bool) -> bool {
    match expr {
        Expr::Int(_) | Expr::Bool(_) => true,
        Expr::Unary(op, inner) => op == "-" && matches!(inner.as_ref(), Expr::Int(_)),
        Expr::Path(name) if name != "_" && !name.contains("::") => {
            if let Some(replacement) = scope.get(name) {
                name.clone_from(replacement);
            }
            true
        }
        Expr::Call { func, args, ty_args } if allow_call && args.is_empty() && ty_args.is_empty() => {
            matches!(func.as_ref(), Expr::Path(_)) && scalar_block_atom(func, scope, false)
        }
        _ => false,
    }
}

// Bound dead-suffix emission to closed unit statements. The cutoff itself
// is always the unconditional bare return in the function's own statement
// list; we do not infer dead edges from a condition or fold expressions.
// Reject bindings, paths, external calls, and computed/format arguments so
// the subset cannot depend on a type the backend might normally verify.
fn closed_literal_stmt(stmt: &Stmt) -> bool {
    matches!(stmt, Stmt::Expr(expr) if closed_literal_expr(expr))
}

fn closed_literal_expr(expr: &Expr) -> bool {
    match expr {
        Expr::BuiltinPrint { name, args } => {
            name == "println"
                && matches!(args.as_slice(), [Expr::Str(text)]
                    if !text.chars().any(|c| c.is_control() || matches!(c, '\\' | '{' | '}')))
        }
        Expr::If { cond, then, els } => {
            matches!(cond.as_ref(), Expr::Bool(_))
                && then.iter().all(closed_literal_stmt)
                && els.as_deref().map_or(true, closed_literal_expr)
        }
        Expr::Block(stmts) => stmts.iter().all(closed_literal_stmt),
        _ => false,
    }
}

/// D-IMPL (P3, muse 41201): is `e` a block-like expression in the
/// statement sense — `if` / `while` / `loop` / `for` / `match` / block?
/// Only the six direct variants count: a unary (`!`, `-`, `*`, `&`)
/// or `?` wrapper makes the expression non-block-like, and binary
/// operators after such a wrapper still continue (as in Rust).
fn expr_is_block_like(e: &Expr) -> bool {
    matches!(
        e,
        Expr::Block(_)
            | Expr::If { .. }
            | Expr::Loop(_)
            | Expr::While { .. }
            | Expr::For { .. }
            | Expr::Match { .. }
    )
}

/// The expression that reads the place an `AssignTarget` denotes
/// (the read half of the compound-assignment desugar, muse 35709).
fn assign_target_to_expr(target: &AssignTarget) -> Expr {
    match target {
        AssignTarget::Path(name) => Expr::Path(name.clone()),
        AssignTarget::Field { recv, name } => Expr::Field {
            recv: recv.clone(),
            name: name.clone(),
        },
        AssignTarget::Index { recv, idx } => Expr::Index {
            recv: recv.clone(),
            idx: idx.clone(),
        },
        AssignTarget::Deref(inner) => Expr::Deref(inner.clone()),
    }
}

/// Does the expression hold a call anywhere (a call, method call,
/// or builtin print form)? Such expressions are not pure places:
/// evaluating them twice is observable.
fn expr_has_call(e: &Expr) -> bool {
    match e {
        // A call node itself is a call: the desugar would evaluate
        // it twice, so the target is impure no matter what is inside.
        Expr::Call { .. } | Expr::MethodCall { .. } | Expr::BuiltinPrint { .. } => true,
        Expr::Field { recv, .. } => expr_has_call(recv),
        Expr::Index { recv, idx } => expr_has_call(recv) || expr_has_call(idx),
        Expr::Ref { inner, .. } => expr_has_call(inner),
        Expr::Deref(inner) => expr_has_call(inner),
        Expr::Unary(_, x) | Expr::Try(x) | Expr::Cast(x, _) => expr_has_call(x),
        Expr::Binary(_, l, r) | Expr::Range(l, r) => expr_has_call(l) || expr_has_call(r),
        Expr::Block(stmts) => stmts.iter().any(stmt_has_call),
        Expr::If { cond, then, els } => {
            expr_has_call(cond)
                || then.iter().any(stmt_has_call)
                || els.as_ref().map(|e| expr_has_call(e)).unwrap_or(false)
        }
        Expr::Loop(body) => body.iter().any(stmt_has_call),
        Expr::While { cond, body } => expr_has_call(cond) || body.iter().any(stmt_has_call),
        Expr::For { iter, body, .. } => expr_has_call(iter) || body.iter().any(stmt_has_call),
        Expr::Match { scrutinee, arms } => {
            expr_has_call(scrutinee)
                || arms.iter().any(|a| {
                    a.stmts.iter().any(stmt_has_call)
                        || a.tail.as_ref().map(|t| expr_has_call(t)).unwrap_or(false)
                })
        }
        Expr::StructLit { fields, .. } => fields.iter().any(|(_, v)| expr_has_call(v)),
        Expr::Tuple(xs) | Expr::Array(xs) => xs.iter().any(expr_has_call),
        Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => false,
    }
}

/// Does the statement hold a call anywhere (for the purity walk)?
fn stmt_has_call(s: &Stmt) -> bool {
    match s {
        Stmt::Let { init, .. } => init.as_ref().map(expr_has_call).unwrap_or(false),
        Stmt::Return(e) => e.as_ref().map(expr_has_call).unwrap_or(false),
        Stmt::Expr(e) => expr_has_call(e),
        Stmt::Assign { target, value } => {
            expr_has_call(&assign_target_to_expr(target)) || expr_has_call(value)
        }
        Stmt::Break | Stmt::Continue | Stmt::Release(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_main_with_builtin_print() {
        let f = parse_source("fn main() { println!(\"hi\"); }").unwrap();
        assert_eq!(f.items.len(), 1);
        match &f.items[0] {
            Item::Fn(fun) => {
                assert_eq!(fun.name, "main");
                assert_eq!(fun.body.len(), 1);
                match &fun.body[0] {
                    Stmt::Expr(Expr::BuiltinPrint { name, args }) => {
                        assert_eq!(name, "println");
                        assert_eq!(args.len(), 1);
                    }
                    other => panic!("unexpected stmt: {other:?}"),
                }
            }
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn parses_let_call_and_return() {
        let src = "fn helper(x: i32) -> i32 { return x + 1; }\nfn main() { let y = helper(41); println!(\"y={}\", y); return; }";
        let f = parse_source(src).unwrap();
        assert_eq!(f.items.len(), 2);
    }

    #[test]
    fn empty_loop_bodies_are_not_struct_literals_in_headers() {
        let f = parse_source("fn f(flag: bool, limit: i32) { while flag {} for i in 0..limit {} }")
            .unwrap();
        let [Item::Fn(fun)] = f.items.as_slice() else {
            panic!("expected function");
        };
        let [Stmt::Expr(Expr::While { cond, body }), Stmt::Expr(Expr::For {
            iter, body: for_body, ..
        })] = fun.body.as_slice()
        else {
            panic!("expected while and for: {:?}", fun.body);
        };
        assert_eq!(cond.as_ref(), &Expr::Path("flag".into()));
        assert!(body.is_empty() && for_body.is_empty());
        assert!(matches!(iter.as_ref(), Expr::Range(lo, hi)
            if lo.as_ref() == &Expr::Int("0".into()) && hi.as_ref() == &Expr::Path("limit".into())));
    }

    #[test]
    fn loop_header_allows_struct_literal_in_a_delimited_argument() {
        let f = parse_source("fn f() { while active(Flag { enabled: false }) {} }").unwrap();
        let [Item::Fn(fun)] = f.items.as_slice() else {
            panic!("expected function");
        };
        let [Stmt::Expr(Expr::While { cond, body })] = fun.body.as_slice() else {
            panic!("expected while: {:?}", fun.body);
        };
        assert!(body.is_empty());
        assert!(matches!(cond.as_ref(), Expr::Call { args, .. }
            if matches!(args.as_slice(), [Expr::StructLit { name, .. }] if name == "Flag")));
    }

    #[test]
    fn rejects_vec_macro() {
        let e = parse_source("fn main() { let v = vec![1, 2]; }").unwrap_err();
        assert!(e.to_string().contains("macro invocation 'vec!'"), "{e}");
    }

    #[test]
    fn parses_try_operator() {
        let f = parse_source(
            "fn f() -> Result<i32, i32> { let x = g()?; return Ok(x); } fn main() {}",
        )
        .unwrap();
        match &f.items[0] {
            Item::Fn(fun) => match &fun.body[0] {
                Stmt::Let { init: Some(Expr::Try(inner)), .. } => {
                    assert!(matches!(inner.as_ref(), Expr::Call { .. }));
                }
                other => panic!("unexpected stmt: {other:?}"),
            },
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn parses_cast_ops_d1() {
        // D1 (muse 33770): the cast type stops at `as` (chained cast),
        // at `+` (cast then binary op) and at `>>` (cast then shift).
        let f = parse_source(
            "fn c(x: i64) -> i64 { return x as i32 as i64; } \
             fn p(x: i64) -> i64 { return x as i64 + 1; } \
             fn h(b: i64) -> i64 { return b as u64 >> 1; } fn main() {}",
        )
        .unwrap();
        assert_eq!(f.items.len(), 4);
        let body0 = |idx: usize| match &f.items[idx] {
            Item::Fn(fun) => match &fun.body[0] {
                Stmt::Return(Some(e)) => e,
                other => panic!("unexpected stmt: {other:?}"),
            },
            other => panic!("unexpected item: {other:?}"),
        };
        // `x as i32 as i64` chains left-associatively.
        match body0(0) {
            Expr::Cast(inner, ty) => {
                assert_eq!(ty.as_str(), "i64");
                match inner.as_ref() {
                    Expr::Cast(x, ty) => {
                        assert_eq!(ty.as_str(), "i32");
                        assert!(matches!(x.as_ref(), Expr::Path(_)));
                    }
                    other => panic!("unexpected inner cast: {other:?}"),
                }
            }
            other => panic!("unexpected expr: {other:?}"),
        }
        // `x as i64 + 1` is (x as i64) + 1, not a cast to type `i64 + 1`.
        match body0(1) {
            Expr::Binary(op, l, r) => {
                assert_eq!(op.as_str(), "+");
                assert!(matches!(l.as_ref(), Expr::Cast(_, _)));
                assert!(matches!(r.as_ref(), Expr::Int(_)));
            }
            other => panic!("unexpected expr: {other:?}"),
        }
        // `b as u64 >> 1` is (b as u64) >> 1.
        match body0(2) {
            Expr::Binary(op, l, r) => {
                assert_eq!(op.as_str(), ">>");
                assert!(matches!(l.as_ref(), Expr::Cast(_, _)));
                assert!(matches!(r.as_ref(), Expr::Int(_)));
            }
            other => panic!("unexpected expr: {other:?}"),
        }
    }

    #[test]
    fn parses_file_and_inline_mod() {
        let f = parse_source("mod helper; mod inner { pub fn x() -> i32 { return 1; } } fn main() {}")
            .unwrap();
        assert_eq!(f.items.len(), 3);
        match &f.items[0] {
            Item::Mod {
                name,
                inline: None,
                ..
            } => assert_eq!(name, "helper"),
            other => panic!("unexpected item: {other:?}"),
        }
        match &f.items[1] {
            Item::Mod {
                name,
                inline: Some(items),
                ..
            } => {
                assert_eq!(name, "inner");
                assert_eq!(items.len(), 1);
                match &items[0] {
                    Item::Fn(fun) => {
                        assert_eq!(fun.name, "x");
                        assert_eq!(fun.vis, Vis::Pub);
                    }
                    other => panic!("unexpected inline item: {other:?}"),
                }
            }
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn parses_use_as_and_pub_use_and_crate_path() {
        let f = parse_source(
            "pub use helper::double as dbl; use crate::inner::x; use self::y; use super::z; fn main() {}",
        )
        .unwrap();
        assert_eq!(f.items.len(), 5);
        match &f.items[0] {
            Item::Use {
                path,
                alias,
                vis,
                ..
            } => {
                assert_eq!(path, "helper::double");
                assert_eq!(alias.as_deref(), Some("dbl"));
                assert_eq!(*vis, Vis::Pub);
            }
            other => panic!("unexpected item: {other:?}"),
        }
        match &f.items[1] {
            Item::Use { path, alias, .. } => {
                assert_eq!(path, "crate::inner::x");
                assert!(alias.is_none());
            }
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn rejects_glob_use() {
        let e = parse_source("use helper::*; fn main() {}").unwrap_err();
        assert!(e.to_string().contains("glob imports"), "{e}");
    }

    #[test]
    fn rejects_brace_group_use() {
        let e = parse_source("use helper::{a, b}; fn main() {}").unwrap_err();
        assert!(e.to_string().contains("brace-group imports"), "{e}");
    }

    #[test]
    fn rejects_pub_super() {
        let e = parse_source("pub(super) fn f() {} fn main() {}").unwrap_err();
        assert!(e.to_string().contains("'pub(super)'"), "{e}");
    }

    #[test]
    fn rejects_lifetime() {
        let e = parse_source("fn f<'a>(x: &'a i32) {} fn main() {}").unwrap_err();
        assert!(e.to_string().contains("lifetime"), "{e}");
    }

    #[test]
    fn accepts_rsa_std_use() {
        let f = parse_source("use rsa_std::io::println; fn main() {}").unwrap();
        assert_eq!(f.items.len(), 2);
    }

    #[test]
    fn parses_struct_with_named_fields() {
        let f = parse_source("struct Point { x: i32, y: i32 } fn main() {}").unwrap();
        match &f.items[0] {
            Item::Struct { name, fields, .. } => {
                assert_eq!(name, "Point");
                assert_eq!(fields.len(), 2);
                assert_eq!(fields[0], ("x".to_string(), "i32".to_string()));
                assert_eq!(fields[1], ("y".to_string(), "i32".to_string()));
            }
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn parses_enum_variants() {
        let f =
            parse_source("enum Shape { Circle(i32), Square(i32), Dot } fn main() {}").unwrap();
        match &f.items[0] {
            Item::Enum { name, variants, .. } => {
                assert_eq!(name, "Shape");
                assert_eq!(variants.len(), 3);
                assert_eq!(variants[0].payload, vec!["i32".to_string()]);
                assert!(variants[2].payload.is_empty());
            }
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn parses_struct_literal_and_match() {
        let src = "struct Point { x: i32, y: i32 }\nfn main() { let p = Point { x: 7, y: 2 }; let q = match p { Point => 1, _ => 0, }; return; }";
        let f = parse_source(src).unwrap();
        assert_eq!(f.items.len(), 2);
    }

    #[test]
    fn rejects_match_guard() {
        let e = parse_source("fn main() { let q = match m { Some(v) if v > 0 => v, _ => 0, }; }")
            .unwrap_err();
        assert!(e.to_string().contains("match guards"), "{e}");
    }

    #[test]
    fn rejects_option_redeclaration() {
        let e = parse_source("enum Option { Some(i32), None } fn main() {}").unwrap_err();
        assert!(e.to_string().contains("builtin"), "{e}");
    }

    #[test]
    fn compound_assign_desugars_to_read_compute_write() {
        let f =
            parse_source("fn main() { let mut x = 1; x += 2; x -= 1; x *= 3; }").unwrap();
        match &f.items[0] {
            Item::Fn(fun) => {
                assert_eq!(fun.body.len(), 4);
                match &fun.body[1] {
                    Stmt::Assign { target, value } => {
                        assert!(matches!(target, AssignTarget::Path(n) if n == "x"));
                        match value {
                            Expr::Binary(op, l, r) => {
                                assert_eq!(op.as_str(), "+");
                                assert!(matches!(l.as_ref(), Expr::Path(n) if n == "x"));
                                assert!(matches!(r.as_ref(), Expr::Int(n) if n == "2"));
                            }
                            other => panic!("unexpected value: {other:?}"),
                        }
                    }
                    other => panic!("unexpected stmt: {other:?}"),
                }
                match &fun.body[2] {
                    Stmt::Assign {
                        value: Expr::Binary(op, _, _),
                        ..
                    } => assert_eq!(op.as_str(), "-"),
                    other => panic!("unexpected stmt: {other:?}"),
                }
                match &fun.body[3] {
                    Stmt::Assign {
                        value: Expr::Binary(op, _, _),
                        ..
                    } => assert_eq!(op.as_str(), "*"),
                    other => panic!("unexpected stmt: {other:?}"),
                }
            }
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn compound_assign_shift_desugars() {
        let f = parse_source("fn main() { let mut x = 3; x <<= 2; x >>= 1; }").unwrap();
        match &f.items[0] {
            Item::Fn(fun) => match &fun.body[1] {
                Stmt::Assign {
                    value: Expr::Binary(op, _, _),
                    ..
                } => assert_eq!(op.as_str(), "<<"),
                other => panic!("unexpected stmt: {other:?}"),
            },
            other => panic!("unexpected item: {other:?}"),
        }
    }

    #[test]
    fn compound_assign_impure_index_rejected() {
        let e = parse_source(
            "fn idx() -> i32 { return 0; } fn main() { let mut v: Vec<i32> = Vec::new(); v[idx()] += 1; }",
        )
        .unwrap_err();
        assert!(
            e.to_string().contains("compound assignment target contains a call"),
            "{e}"
        );
    }

    #[test]
    fn compound_assign_temp_field_rejected() {
        let e = parse_source(
            "struct Pair { a: i32, b: i32 } fn make_pair() -> Pair { return Pair { a: 7, b: 2 }; } fn main() { make_pair().a += 1; }",
        )
        .unwrap_err();
        assert!(
            e.to_string().contains("compound assignment target contains a call"),
            "{e}"
        );
    }

    #[test]
    fn parses_block_expr_then_deref_assign() {
        // D-IMPL (P3 / D probes rb_c): `if ... { }` followed by
        // `*r = 1;` parses as the if-statement and then the
        // deref-assign statement — the `*` is NOT multiplication
        // of the if-expression.
        let f = parse_source(
            "fn main() -> i32 { let mut x = 5; let r = &mut x; if x > 0 { println!(\"pos\"); } *r = 1; println!(\"x={}\", x); return 0; }",
        )
        .unwrap();
        let body = match &f.items[0] {
            Item::Fn(fun) => &fun.body,
            other => panic!("unexpected item: {other:?}"),
        };
        assert_eq!(body.len(), 6);
        assert!(matches!(body[2], Stmt::Expr(Expr::If { .. })));
        assert!(matches!(
            body[3],
            Stmt::Assign {
                target: AssignTarget::Deref(_),
                ..
            }
        ));
    }

    #[test]
    fn parses_block_expr_then_deref_stmt_in_match_arm() {
        // D-IMPL (P3): the same adjacency inside a match arm body
        // (parse_block_tail) — `if ... { }` followed by `*p;` is
        // the if-statement and then the deref expression statement,
        // not `if * p` multiplication; the arm tail is `4`.
        let f = parse_source(
            "fn main() -> i32 { let mut x = 1; let p = &mut x; let y = match x { _ => { if true { println!(\"a\"); } else { println!(\"b\"); } *p; 4 } }; println!(\"{}\", y); return 0; }",
        )
        .unwrap();
        let arms = match &f.items[0] {
            Item::Fn(fun) => match &fun.body[2] {
                Stmt::Let {
                    init: Some(Expr::Match { arms, .. }),
                    ..
                } => arms,
                other => panic!("unexpected stmt: {other:?}"),
            },
            other => panic!("unexpected item: {other:?}"),
        };
        assert_eq!(arms.len(), 1);
        assert_eq!(arms[0].stmts.len(), 2);
        assert!(matches!(arms[0].stmts[0], Stmt::Expr(Expr::If { .. })));
        assert!(matches!(
            arms[0].stmts[1],
            Stmt::Expr(Expr::Deref(_))
        ));
        assert!(matches!(arms[0].tail, Some(Expr::Int(ref s)) if s == "4"));
    }

    #[test]
    fn parses_if_times_in_value_position() {
        // D-IMPL (P3): value positions keep the unrestricted parse —
        // `if ... * 3` in a `let` init IS multiplication (only the
        // parse shape is asserted here; if-arms are statement blocks
        // in this subset, so the arms hold prints, not tail values).
        let f = parse_source(
            "fn main() -> i32 { let x = if true { println!(\"a\"); } else { println!(\"b\"); } * 3; println!(\"{}\", x); return 0; }",
        )
        .unwrap();
        let body = match &f.items[0] {
            Item::Fn(fun) => &fun.body,
            other => panic!("unexpected item: {other:?}"),
        };
        assert!(matches!(
            body[0],
            Stmt::Let {
                init: Some(Expr::Binary(ref op, _, _)),
                ..
            } if op.as_str() == "*"
        ));
    }
}
