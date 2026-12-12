//! A .chars() item is displayed as a one-rune Str. Numeric use of that
//! same, unshadowed binding can read the existing RuneStep.r (i32).
use super::{collect_locals_stmts, stmt_uses_name, Expr, HashSet, Stmt};

pub(crate) fn unshadowed(body: &[Stmt], var: &str) -> bool {
    let mut bindings = HashSet::new();
    collect_locals_stmts(body, &mut bindings);
    !bindings.contains(var)
}

pub(super) fn projected(body: &[Stmt], var: &str, step: &str) -> Option<Vec<Stmt>> {
    // Never make an unresolved source path into a compiler temporary.
    if !unshadowed(body, var) || body.iter().any(|s| stmt_uses_name(s, step)) {
        return None;
    }
    let mut result = body.to_vec();
    let mut pass = Projection { var, step, changed: false };
    pass.block(&mut result);
    pass.changed.then_some(result)
}

struct Projection<'a> {
    var: &'a str,
    step: &'a str,
    changed: bool,
}

impl Projection<'_> {
    fn block(&mut self, body: &mut [Stmt]) {
        for stmt in body {
            match stmt {
                Stmt::Let { init: Some(e), .. } | Stmt::Return(Some(e))
                | Stmt::Expr(e) | Stmt::Assign { value: e, .. } => self.expr(e),
                _ => {}
            }
        }
    }

    fn expr(&mut self, e: &mut Expr) {
        match e {
            Expr::Cast(inner, ty) if ty == "i32"
                && matches!(inner.as_ref(), Expr::Path(p) if p == self.var) =>
            {
                *e = Expr::Field {
                    recv: Box::new(Expr::Path(self.step.to_owned())),
                    name: "r".to_owned(),
                };
                self.changed = true;
            }
            Expr::Binary(_, left, right) => {
                self.expr(left);
                self.expr(right);
            }
            Expr::If { cond, then, els } => {
                self.expr(cond);
                self.block(then);
                if let Some(other) = els {
                    self.expr(other);
                }
            }
            Expr::Block(stmts) => self.block(stmts),
            Expr::BuiltinPrint { args, .. } => {
                for arg in args {
                    self.expr(arg);
                }
            }
            // Do not infer aliases or carry a proof into a second loop,
            // match arm, arbitrary receiver, call or nested cast.
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::emit_sla;

    #[test]
    fn chars_i32_keeps_display_and_reads_the_existing_step() {
        let sla = emit_sla(include_str!("../../tests/sagrep/projection.rsa")).unwrap();
        assert_eq!(sla.matches(" = str_rune_step(").count(), 1, "{sla}");
        assert_eq!(sla.matches("str_from_rune(__s08_c_st.r)").count(), 1);
        assert!(sla.contains("format(\"{}\", c)"), "{sla}");
        assert!(sla.contains("format(\"{}\", __s08_c_st.r)"), "{sla}");
        assert!(!sla.contains("(c as i64)"), "{sla}");
    }

    #[test]
    fn chars_i32_distinguishes_loop_scope_and_generated_name_collisions() {
        let sla = emit_sla(include_str!("../../tests/sagrep/collision.rsa")).unwrap();
        assert!(sla.contains("let __s08_c_st_2 = str_rune_step("), "{sla}");
        assert!(sla.contains(" = __s08_c_st_2.r;"), "{sla}");
        let scope = emit_sla(include_str!("../../tests/sagrep/scope.rsa")).unwrap();
        let after = scope.split_once("__s08_c_idx + __s08_c_st.w;").unwrap().1;
        assert!(!after.contains("__s08_c_st.r"), "{after}");
        assert!(after.contains("c as i64"), "{after}");
    }

    #[test]
    fn chars_i32_projects_all_six_option_checks_without_changing_the_source() {
        let sla = emit_sla(include_str!("../../tests/sagrep/classify.rsa")).unwrap();
        for code in [110, 99, 108, 105, 70, 114] {
            assert!(sla.contains(&format!("__s08_c_st.r == {code}")), "{sla}");
        }
    }

    #[test]
    fn chars_i32_never_projects_strings_or_different_and_shadowed_names() {
        for source in [
            r#"fn main() { let c = format!("{}", "n"); println!("{}", c as i32); }"#,
            r#"fn main() { let x = format!("{}", "n"); for c in "n".chars() { println!("{}", x as i32); } }"#,
            r#"fn main() { for c in "n".chars() { let c = format!("{}", "s"); println!("{}", c as i32); } }"#,
            r#"fn main() { for c in "n".chars() { let c: i32 = 7; println!("{}", c as i32); } }"#,
        ] {
            if let Ok(sla) = emit_sla(source) {
                assert!(!sla.contains("format(\"{}\", __s08_c_st.r)"), "{sla}");
            }
        }
    }
}
