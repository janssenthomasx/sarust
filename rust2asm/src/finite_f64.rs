//! Closed source slice for literal f64 locals. No f32 promotion,
//! floating arithmetic, general f64 type mapping, or float ABI changes.

use std::collections::HashSet;

use crate::ast::{source_unit_return, Expr, FnItem, Stmt};
use crate::error::{RsaError, RsaResult};
use crate::lower::{collect_locals_stmts, stmt_uses_name};

/// Compiler-only literal wrapper, never a source macro or a printed string.
/// It preserves the written spelling through the source checks. The
/// dedicated declaration emitter creates a real f64 local.
pub(crate) const F64_LITERAL: &str = "__rsa_finite_f64_literal";

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct Decimal {
    pub(crate) target: String,
    pub(crate) places: usize,
}

impl Decimal {
    pub(crate) fn written(spelling: &str) -> Result<Self, &'static str> {
        let (negative, digits) = spelling.strip_prefix('-').map_or((false, spelling), |s| (true, s));
        if digits.ends_with("f32") {
            return Err("an f64 initializer cannot take an f32 literal (rustc E0308)");
        }
        let digits = digits.strip_suffix("f64").unwrap_or(digits);
        let (whole, frac) = digits.split_once('.').ok_or("expected a plain decimal f64 literal")?;
        if whole.is_empty() || frac.is_empty()
            || !whole.bytes().chain(frac.bytes()).all(|c| c.is_ascii_digit())
        {
            return Err("expected a plain decimal f64 literal (optional f64 suffix)");
        }
        let whole: u32 = whole.parse().map_err(|_| "f64 literal magnitude must be below 1000000")?;
        if whole >= 1_000_000 {
            return Err("f64 literal magnitude must be below 1000000");
        }
        let frac = frac.trim_end_matches('0');
        let places = frac.len();
        if places > 6 {
            return Err("finite f64 display needs at most six fractional decimal places");
        }
        let fraction = if frac.is_empty() { 0 } else { frac.parse::<u32>().map_err(|_| "invalid decimal f64 fraction")? };
        if negative && whole == 0 && fraction == 0 {
            return Err("negative zero is not yet preserved by both native f64 paths");
        }
        // A decimal fraction is exactly binary only when all factors
        // of five cancel. For these magnitudes and scales the reduced
        // numerator fits in 53 bits. A decimal at this or any coarser
        // scale differs by >= 1e-6, beyond half a binary64 ULP here.
        // Thus Rust's shortest Display and the runtime's fixed
        // precision on this actual f64 produce the same digits.
        if fraction % 5u32.pow(places as u32) != 0 {
            return Err("finite f64 display currently needs an exactly representable binary fraction");
        }
        let sign = if negative { "-" } else { "" };
        let frac = if frac.is_empty() { "0" } else { frac };
        Ok(Self { target: format!("{sign}{whole}.{frac}"), places })
    }
}

pub(crate) fn source_spelling(expr: &Expr) -> Option<&str> {
    let Expr::BuiltinPrint { name, args } = expr else { return None };
    let [Expr::Str(spelling)] = args.as_slice() else { return None };
    (name == F64_LITERAL).then_some(spelling.as_str())
}

fn print_operand(expr: &Expr, formatted: bool) -> Option<&str> {
    let Expr::BuiltinPrint { name, args } = expr else { return None };
    if name != "println" {
        return None;
    }
    let args = if formatted {
        let [Expr::Str(outer), Expr::BuiltinPrint { name, args }] = args.as_slice() else { return None };
        if outer != "{}" || name != "format" {
            return None;
        }
        args
    } else {
        args
    };
    let [Expr::Str(fmt), Expr::Path(local)] = args.as_slice() else { return None };
    (fmt == "{}").then_some(local)
}

struct Local {
    name: String,
    value: Decimal,
    prints: usize,
}

/// Declared and used entirely within one checked statement list. The
/// state retained here is source proof, not a runtime handle or object.
pub(crate) struct Locals {
    values: Vec<Local>,
}

impl Locals {
    pub(crate) fn source(f: &FnItem, fname: &str, primitive_f64: bool) -> RsaResult<Option<Self>> {
        let mut values = Vec::new();
        for stmt in &f.body {
            let Stmt::Let { name, mutable, ty, init: Some(init) } = stmt else { continue };
            let Some(spelling) = source_spelling(init) else { continue };
            if !primitive_f64 {
                return Err(RsaError::lower(format!("in fn '{fname}': f64 literal locals need the unshadowed source primitive f64")));
            }
            if !f.generics.is_empty() || !source_unit_return(f.ret.as_deref()) || *mutable
                || ty.as_deref() != Some("f64") || !crate::parser::ordinary_scalar_binding(name)
            {
                return Err(RsaError::lower(format!("in fn '{fname}': f64 literals need an explicit immutable local in a non-generic unit function")));
            }
            if f.has_qualified_println {
                return Err(RsaError::lower(format!("in fn '{fname}': f64 literal locals need unqualified println!")));
            }
            if values.iter().any(|local: &Local| &local.name == name) {
                return Err(RsaError::lower(format!("in fn '{fname}': checked f64 local '{name}' needs a fresh nonconflicting binding")));
            }
            let value = Decimal::written(spelling).map_err(RsaError::lower)?;
            values.push(Local { name: name.clone(), value, prints: 0 });
        }
        if values.is_empty() {
            return Ok(None);
        }
        for local in &mut values {
            local.prints = Self::check_uses(f, fname, local, false)?;
        }
        Ok(Some(Self { values }))
    }

    pub(crate) fn names(&self) -> impl Iterator<Item = &str> {
        self.values.iter().map(|local| local.name.as_str())
    }

    pub(crate) fn value(&self, name: &str) -> Option<&Decimal> {
        self.values.iter().find(|local| local.name == name).map(|local| &local.value)
    }

    fn check_uses(f: &FnItem, fname: &str, local: &Local, formatted: bool) -> RsaResult<usize> {
        let err = |msg: &str| RsaError::lower(format!("in fn '{fname}': checked f64 local '{}' {msg}", local.name));
        let mut declarations = f.body.iter().enumerate().filter_map(|(i, stmt)| {
            let Stmt::Let { name, mutable, ty, init } = stmt else { return None };
            (name == &local.name).then_some((i, *mutable, ty.as_deref(), init.as_ref()))
        });
        let Some((index, false, Some("f64"), Some(init))) = declarations.next() else {
            return Err(err("lost its explicit immutable declaration"));
        };
        let parsed = source_spelling(init).and_then(|source| Decimal::written(source).ok());
        if parsed.as_ref() != Some(&local.value) {
            return Err(err("lost its original literal proof"));
        }
        let mut others: HashSet<_> = f.params.iter().map(|p| p.name.clone()).collect();
        collect_locals_stmts(&f.body[..index], &mut others);
        collect_locals_stmts(&f.body[index + 1..], &mut others);
        if declarations.next().is_some() || others.contains(&local.name) {
            return Err(err("needs a fresh nonconflicting binding"));
        }
        if crate::ast::stmt_list_exits_fn(&f.body[..index]) {
            return Err(err("after a definite exit is outside this slice"));
        }
        if f.body[..index].iter().any(|s| stmt_uses_name(s, &local.name)) {
            return Err(err("cannot be read before its declaration"));
        }
        let mut reads = 0;
        let suffix = &f.body[index + 1..];
        for (position, stmt) in suffix.iter().enumerate() {
            if !stmt_uses_name(stmt, &local.name) {
                continue;
            }
            match stmt {
                Stmt::Expr(expr) if print_operand(expr, formatted) == Some(local.name.as_str()) => reads += 1,
                Stmt::Return(Some(expr)) if print_operand(expr, formatted) == Some(local.name.as_str()) => {
                    if position + 1 != suffix.len() {
                        return Err(err("needs a terminal print return, without later statements"));
                    }
                    reads += 1;
                }
                _ => return Err(err("may only be used as the sole argument of plain println!(\"{}\", local)")),
            }
        }
        if reads == 0 {
            return Err(err("needs at least one plain println!(\"{}\", local)"));
        }
        Ok(reads)
    }

    pub(crate) fn check_formatted(&self, f: &FnItem, fname: &str) -> RsaResult<()> {
        for local in &self.values {
            if Self::check_uses(f, fname, local, true)? != local.prints {
                return Err(RsaError::lower(format!(
                    "in fn '{fname}': checked f64 local '{}' gained a named or changed format use", local.name
                )));
            }
        }
        Ok(())
    }

    pub(crate) fn formatted_argument<'a>(&self, expr: &'a Expr) -> Option<(&'a str, usize)> {
        let name = print_operand(expr, true)?;
        Some((name, self.value(name)?.places))
    }
}
