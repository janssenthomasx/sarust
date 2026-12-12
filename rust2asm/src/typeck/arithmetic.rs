//! Integer semantics for the supported Rust release profile (`rustc -O`).
//!
//! Use the type checker's lexical environment, not the emitter's flat local
//! census: a later shadow, an untyped reassignment, or a projection cannot
//! redefine an earlier expression's width. A concrete peer or result
//! position can constrain an unsuffixed integer. Missing proof never
//! enables an unguarded division/remainder.

use super::{parse_int_lit, parse_ty_str, Ty, TyCk};
use crate::ast::{AssignTarget, Expr, FnItem, Pattern, Stmt, TYPED_I32_MATCH, TYPED_SCALAR_BLOCK, TYPED_SCALAR_IF};
use crate::error::{RsaError, RsaResult};
use crate::lower::{int_ty_info, Cx};

type Int = &'static str;

pub(crate) fn desugar(f: &mut FnItem, fname: &str, cur: &[String], cx: &Cx) -> RsaResult<()> {
    let mut types = TyCk::new(f, cur, cx);
    Arithmetic {
        types: &mut types,
        fname,
        rune: None,
    }
    .list(&mut f.body, None)
}

struct Arithmetic<'a, 'ctx> {
    types: &'a mut TyCk<'ctx>,
    fname: &'a str,
    rune: Option<String>,
}

impl Arithmetic<'_, '_> {
    fn list(&mut self, stmts: &mut [Stmt], tail: Option<Int>) -> RsaResult<()> {
        let last = stmts.len().saturating_sub(1);
        for (i, stmt) in stmts.iter_mut().enumerate() {
            match stmt {
                Stmt::Let { name, ty, init, .. } => {
                    let annotation = ty
                        .as_ref()
                        .map(|t| parse_ty_str(t, self.types.cur, self.types.cx));
                    let binding = annotation.clone().unwrap_or_else(|| {
                        init.as_ref()
                            .map_or(Ty::Unknown, |expr| self.types.infer(expr))
                    });
                    if let Some(expr) = init {
                        self.expr(expr, annotation.as_ref().and_then(concrete))?;
                    }
                    self.types.declare(name.clone(), binding);
                }
                Stmt::Return(Some(expr)) => {
                    self.expr(expr, concrete(&self.types.ret_ty))?;
                }
                Stmt::Expr(expr) => {
                    self.expr(expr, if i == last { tail } else { None })?;
                }
                Stmt::Assign { target, value } => {
                    let target_ty = self.types.target_ty(target);
                    self.expr(value, concrete(&target_ty))?;
                    match target {
                        AssignTarget::Path(_) => {}
                        AssignTarget::Field { recv, .. } | AssignTarget::Deref(recv) => {
                            self.expr(recv, None)?;
                        }
                        AssignTarget::Index { recv, idx } => {
                            self.expr(recv, None)?;
                            self.expr(idx, Some("usize"))?;
                        }
                    }
                    // Assigning an unsuffixed literal changes the value,
                    // not the declared type of the place.
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn block(&mut self, stmts: &mut [Stmt], tail: Option<Int>) -> RsaResult<()> {
        self.types.push_scope();
        let result = self.list(stmts, tail);
        self.types.pop_scope();
        result
    }

    fn call_params(&self, callee: &Expr) -> Vec<Option<Int>> {
        let Expr::Path(path) = callee else {
            return Vec::new();
        };
        let cur = self.types.cur;
        let cx = self.types.cx;
        if let Some((true, fields)) = self.types.source_struct_fields(path, cur) {
            return fields.iter().map(|(_, ty)| concrete(ty)).collect();
        }
        let Some((params, _)) = cx.fn_sig(cur, path) else {
            return Vec::new();
        };
        let module = cx.item_module(cur, path).unwrap_or_else(|| cur.to_vec());
        params
            .iter()
            .map(|ty| concrete(&parse_ty_str(ty, &module, cx)))
            .collect()
    }

    fn expr(&mut self, expr: &mut Expr, expected: Option<Int>) -> RsaResult<()> {
        match expr {
            Expr::Binary(op, l, r) => {
                // Query the source (unrewritten) operands first. None is
                // intentional; a user type or an unresolved operand is not
                // assumed to be i32.
                let lt = self.types.infer(l);
                let rt = self.types.infer(r);
                let shift = matches!(op.as_str(), "<<" | ">>");
                let ty = if shift {
                    contextual(&lt, expected)
                } else {
                    same_type(&lt, &rt, expected)
                };
                if ty.is_none() && matches!(op.as_str(), "/" | "%" | "<<" | ">>") {
                    return Err(RsaError::lower(format!(
                        "in fn '{}': cannot prove integer width for '{op}'; add an explicit integer type",
                        self.fname
                    )));
                }
                if shift {
                    if let Some((_, bits)) = ty.and_then(int_ty_info) {
                        if let Some(count) = literal_count(r) {
                            if count < 0 || count >= i128::from(bits) {
                                return Err(RsaError::lower(format!(
                                    "in fn '{}': literal shift count {count} out of range for {bits}-bit integer",
                                    self.fname
                                )));
                            }
                        }
                    }
                }
                self.expr(l, ty)?;
                self.expr(r, if shift { concrete(&rt) } else { ty })?;
                if matches!(op.as_str(), "+" | "-" | "*" | "/" | "%" | "<<" | ">>") {
                    let Expr::Binary(op, l, r) = take(expr) else {
                        unreachable!()
                    };
                    *expr = binary(op, *l, *r, ty);
                }
            }
            Expr::Unary(op, inner) => {
                let ty = contextual(&self.types.infer(inner), expected);
                self.expr(inner, ty)?;
                if let Some((signed, bits)) = ty.and_then(int_ty_info) {
                    if op == "!" || op == "-" {
                        let Expr::Unary(op, x) = take(expr) else {
                            unreachable!()
                        };
                        *expr = if op == "!" {
                            // Two's complement: ~x = -1 - x. For unsigned
                            // widths below 64, use their all-ones value.
                            let ones = if !signed && bits < 64 {
                                int((1u64 << bits) - 1)
                            } else if !signed {
                                Expr::Cast(Box::new(negative_one()), "u64".to_string())
                            } else {
                                negative_one()
                            };
                            wrap(bin("-", ones, *x), signed, bits)
                        } else {
                            wrap(Expr::Unary(op, x), signed, bits)
                        };
                    }
                }
            }
            Expr::Cast(inner, target) => {
                // `as` is a conversion, not a constraint on the source width.
                let source = self.types.infer(inner);
                let target_type = parse_ty_str(target, self.types.cur, self.types.cx);
                self.expr(inner, None)?;
                // A .chars() item is stored as a one-rune Str for
                // printing. Leave its direct i32 projection to lower_for
                // rather than widening and shifting that Str as an int.
                if target == "i32" && matches!(inner.as_ref(), Expr::Path(name)
                    if self.rune.as_ref() == Some(name))
                {
                    return Ok(());
                }
                if matches!(
                    source,
                    Ty::Int(_) | Ty::IntLit { .. } | Ty::Char | Ty::Bool | Ty::Unknown
                ) {
                    if let Some((signed, bits)) = concrete(&target_type).and_then(int_ty_info) {
                        if bits < 64 {
                            let original = take(inner);
                            **inner = wrap(original, signed, bits);
                        }
                    }
                }
            }
            Expr::Call { func, args, .. } => {
                let params = self.call_params(func);
                self.expr(func, None)?;
                for (i, arg) in args.iter_mut().enumerate() {
                    self.expr(arg, params.get(i).copied().flatten())?;
                }
            }
            Expr::MethodCall { recv, args, .. } => {
                self.expr(recv, None)?;
                for arg in args {
                    self.expr(arg, None)?;
                }
            }
            Expr::Index { recv, idx } => {
                self.expr(recv, None)?;
                self.expr(idx, Some("usize"))?;
            }
            Expr::Range(l, r) => {
                let ty = same_type(&self.types.infer(l), &self.types.infer(r), None);
                self.expr(l, ty)?;
                self.expr(r, ty)?;
            }
            Expr::Deref(x)
            | Expr::Ref { inner: x, .. }
            | Expr::Field { recv: x, .. }
            | Expr::Try(x) => self.expr(x, None)?,
            Expr::Block(stmts) => self.block(stmts, expected)?,
            Expr::If { cond, then, els } => {
                self.expr(cond, None)?;
                self.block(then, expected)?;
                if let Some(els) = els {
                    self.expr(els, expected)?;
                }
            }
            Expr::While { cond, body } => {
                self.expr(cond, None)?;
                self.block(body, None)?;
            }
            Expr::For { var, iter, inclusive, body } => {
                let ty = if *inclusive {
                    // Source checking has proved i32 atoms. Keep
                    // signed literal spellings for exact canonical
                    // emission (including i32::MIN).
                    let Expr::Range(lo, hi) = iter.as_mut() else {
                        return Err(RsaError::lower("invalid checked inclusive for"));
                    };
                    for bound in [lo, hi] {
                        if super::scalar_int_literal(bound).is_none() {
                            self.expr(bound, Some("i32"))?;
                        }
                    }
                    Ty::Int("i32")
                } else {
                    let ty = self.types.for_var_ty(iter);
                    self.expr(iter, None)?;
                    ty
                };
                self.types.push_scope();
                self.types.declare(var.clone(), ty);
                let outer = self.rune.take();
                if !*inclusive && matches!(iter.as_ref(), Expr::MethodCall { name, args, .. }
                    if name == "chars" && args.is_empty())
                    && crate::lower::char_projection::unshadowed(body, var)
                {
                    self.rune = Some(var.clone());
                }
                let result = self.list(body, None);
                self.rune = outer;
                self.types.pop_scope();
                result?;
            }
            Expr::Loop(body) => self.block(body, None)?,
            Expr::Match { scrutinee, arms } => {
                let source = self.types.infer(scrutinee);
                self.expr(scrutinee, None)?;
                for arm in arms {
                    self.types.push_scope();
                    if let Pattern::Variant { path, bindings } = &arm.pattern {
                        let variant = path.rsplit("::").next().unwrap_or(path);
                        let payload = self
                            .types
                            .variant_payload(&source, variant)
                            .unwrap_or_default();
                        for (i, name) in bindings.iter().enumerate() {
                            self.types.declare(
                                name.clone(),
                                payload.get(i).cloned().unwrap_or(Ty::Unknown),
                            );
                        }
                    }
                    self.list(&mut arm.stmts, None)?;
                    if let Some(tail) = &mut arm.tail {
                        self.expr(tail, expected)?;
                    }
                    self.types.pop_scope();
                }
            }
            Expr::StructLit { name, fields } => {
                let (_, decl) = self
                    .types
                    .source_struct_fields(name, self.types.cur)
                    .unwrap_or_default();
                for (field, value) in fields {
                    let ty = decl
                        .iter()
                        .find(|(name, _)| name == field)
                        .and_then(|(_, expected)| concrete(expected));
                    self.expr(value, ty)?;
                }
            }
            Expr::BuiltinPrint { name, args }
                if matches!(name.as_str(), TYPED_SCALAR_IF | TYPED_I32_MATCH | TYPED_SCALAR_BLOCK) => {
                for arg in args {
                    self.expr(arg, expected)?;
                }
            }
            Expr::BuiltinPrint { args, .. } | Expr::Tuple(args) | Expr::Array(args) => {
                for arg in args {
                    self.expr(arg, None)?;
                }
            }
            _ => {}
        }
        Ok(())
    }
}

fn concrete(ty: &Ty) -> Option<Int> {
    match ty {
        Ty::Int(name) => Some(*name),
        _ => None,
    }
}

fn contextual(ty: &Ty, expected: Option<Int>) -> Option<Int> {
    match ty {
        Ty::IntLit { .. } => expected.or(Some("i32")),
        _ => concrete(ty),
    }
}

fn same_type(left: &Ty, right: &Ty, expected: Option<Int>) -> Option<Int> {
    match (left, right) {
        (Ty::Int(a), Ty::Int(b)) if a == b => Some(*a),
        (Ty::Int(a), Ty::IntLit { .. }) | (Ty::IntLit { .. }, Ty::Int(a)) => Some(*a),
        (Ty::IntLit { .. }, Ty::IntLit { .. }) => expected.or(Some("i32")),
        _ => None,
    }
}

/// Direct literals only: an initialized local can be reassigned and must
/// not be rejected as a constant shift count based on its first initializer.
fn literal_count(expr: &Expr) -> Option<i128> {
    match expr {
        Expr::Int(s) => parse_int_lit(s).1,
        Expr::Unary(op, x) if op == "-" => literal_count(x)?.checked_neg(),
        _ => None,
    }
}

fn take(expr: &mut Expr) -> Expr {
    std::mem::replace(expr, Expr::Bool(false))
}

fn int(n: u64) -> Expr {
    Expr::Int(n.to_string())
}

fn negative_one() -> Expr {
    Expr::Unary("-".to_string(), Box::new(int(1)))
}

fn bin(op: &str, l: Expr, r: Expr) -> Expr {
    Expr::Binary(op.to_string(), Box::new(l), Box::new(r))
}

fn wrap(v: Expr, signed: bool, bits: u32) -> Expr {
    if bits >= 64 {
        v
    } else if signed {
        // Both SLA implementations must shift a 64-bit value. Zig SLA
        // can retain i32 from the source operation; shifting that by 32
        // before widening produces zero instead of the desired sign bits.
        let widened = Expr::Cast(Box::new(v), "i64".to_string());
        let shift = int(u64::from(64 - bits));
        bin(">>", bin("<<", widened, shift.clone()), shift)
    } else {
        bin("&", v, int((1u64 << bits) - 1))
    }
}

fn binary(op: String, l: Expr, r: Expr, ty: Option<Int>) -> Expr {
    let Some(name) = ty else {
        return Expr::Binary(op, Box::new(l), Box::new(r));
    };
    let (signed, bits) = int_ty_info(name).expect("Ty::Int names an integer width");
    match op.as_str() {
        "+" | "-" | "*" => wrap(bin(&op, l, r), signed, bits),
        "<<" | ">>" => {
            // LLVM's i64 shifts may yield poison if the count exceeds
            // their width. Rust release counts are masked to the *source*
            // width, including a signed negative dynamic shift count.
            let count = bin("&", r, int(u64::from(bits - 1)));
            // Mask before converting to the left operand's type; only
            // 0..bits-1 remains, representable in either signedness.
            let count = Expr::Cast(Box::new(count), name.to_string());
            wrap(bin(&op, l, count), signed, bits)
        }
        "/" | "%" => {
            // Narrow unsigned values are nonnegative in i64, so the signed
            // helper computes exact division. Only the full u64 domain
            // requires the unsigned helper.
            let base = if op == "/" {
                "rsa_div_raw"
            } else {
                "rsa_rem_raw"
            };
            let helper = if !signed && bits == 64 {
                format!("{base}_u")
            } else {
                format!("{base}_i{bits}")
            };
            let call = Expr::Call {
                func: Box::new(Expr::Path(helper)),
                ty_args: Vec::new(),
                args: vec![l, r],
            };
            if op == "/" && signed {
                wrap(call, signed, bits)
            } else {
                call
            }
        }
        _ => Expr::Binary(op, Box::new(l), Box::new(r)),
    }
}
