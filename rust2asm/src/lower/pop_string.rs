//! Closed value match after ordinary source, move and borrow checks.
//! A Vec<String> payload is already Str; a format buffer is not. Keep
//! the fallback inside None, using the existing owned literal copy.
use super::{
    lower_expected, lower_expr, lower_pattern, map_ty, Cx, Expr, FnItem, HashMap, HashSet,
    Pattern, RsaResult, Stmt, StrKind, StrSite,
};
use crate::parser::ordinary_scalar_binding;

pub(super) struct Plan<'a> {
    result: &'a str,
    pop: &'a Expr,
    some: &'a Pattern,
    payload: &'a Expr,
    none: &'a Pattern,
    literal: &'a Expr,
}

fn proved_vector(recv: &str, prior: &[Stmt], f: &FnItem) -> bool {
    let mut proven = false;
    for p in f.params.iter().filter(|p| p.name == recv) {
        if proven || !p.ty.split_whitespace().eq(["&", "mut", "Vec", "<", "String", ">"]) {
            return false;
        }
        proven = true;
    }
    for stmt in prior {
        let Stmt::Let { name, ty, init, mutable } = stmt else { continue };
        if name != recv {
            continue;
        }
        let Some(Expr::Call { func, args, ty_args }) = init else { return false };
        if proven || !*mutable
            || !ty.as_ref().is_some_and(|t| t.split_whitespace().eq(["Vec", "<", "String", ">"]))
            || !matches!(func.as_ref(), Expr::Path(p) if p == "Vec::new")
            || !args.is_empty() || !ty_args.is_empty()
        {
            return false;
        }
        proven = true;
    }
    proven
}

pub(super) fn prove<'a>(
    stmt: &'a Stmt,
    prior: &[Stmt],
    f: &FnItem,
    cur: &[String],
    cx: &Cx,
    locals: &HashSet<String>,
) -> Option<Plan<'a>> {
    let Stmt::Let {
        name: result, mutable: false, ty: Some(ty),
        init: Some(Expr::Match { scrutinee, arms }),
    } = stmt else { return None };
    if ty != "String" || f.has_qualified_format || !cx.pop_string_prelude.contains(cur)
        || ["Vec", "String", "Some", "None", "Option", "format"].iter().any(|&s| locals.contains(s))
    {
        return None;
    }
    let Expr::MethodCall { recv, name, args } = scrutinee.as_ref() else { return None };
    let Expr::Path(receiver) = recv.as_ref() else { return None };
    if name != "pop" || !args.is_empty() || !proved_vector(receiver, prior, f) {
        return None;
    }
    let [some, none] = arms.as_slice() else { return None };
    if arms.iter().any(|a| !a.stmts.is_empty() || a.if_let.is_some()) {
        return None;
    }
    let Pattern::Variant { path, bindings } = &some.pattern else { return None };
    let [binding] = bindings.as_slice() else { return None };
    let payload = some.tail.as_ref()?;
    if path != "Some" || !matches!(payload, Expr::Path(p) if p == binding)
        || !matches!(&none.pattern, Pattern::Variant { path, bindings } if path == "None" && bindings.is_empty())
        || result == binding || receiver == result || receiver == binding
        || [receiver, result, binding].iter()
            .any(|n| !ordinary_scalar_binding(n) || !cx.is_scalar_pair_binding(cur, n))
    {
        return None;
    }
    // Never reinterpret a same-spelled outer binding as a fresh
    // payload or a fresh result. Other lexical shapes stay on the
    // original lowering, even where rustc accepts the shadow.
    let overlaps = |n: &str| n == binding || n == result;
    if f.params.iter().any(|p| overlaps(&p.name))
        || prior.iter().any(|s| matches!(s, Stmt::Let { name, .. } if overlaps(name)))
    {
        return None;
    }
    let Expr::BuiltinPrint { name, args } = none.tail.as_ref()? else { return None };
    let [Expr::Str(fmt), literal @ Expr::Str(_)] = args.as_slice() else { return None };
    if name != "format" || fmt != "{}" {
        return None;
    }
    Some(Plan { result, pop: scrutinee, some: &some.pattern, payload, none: &none.pattern, literal })
}

impl Plan<'_> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn lower(
        &self, in_main: bool, ret_ty: &str, fname: &str, cur: &[String],
        locals: &HashSet<String>, kinds: &HashMap<String, StrKind>, cx: &Cx,
    ) -> RsaResult<String> {
        let render = |e| lower_expr(e, in_main, fname, ret_ty, cur, locals, kinds, cx);
        let ty = map_ty("String", &format!("fn '{fname}'"), cur, cx)?;
        let pop = render(self.pop)?;
        let some = lower_pattern(self.some, cur, cx, fname)?;
        let payload = render(self.payload)?;
        let none = lower_pattern(self.none, cur, cx, fname)?;
        // The single closed literal is pure. Copy its bytes via the
        // established return path; never lend a branch-local buffer.
        let fallback = lower_expected(
            self.literal, "String", StrSite::Copy, in_main, fname, ret_ty, cur, locals, kinds, cx,
        )?;
        Ok(format!(
            "    let {}: {ty} = match {pop} {{\n    {some} => {{ {payload} }},\n    {none} => {{ {fallback} }},\n}};\n",
            self.result
        ))
    }
}

#[cfg(test)]
mod tests {
    use crate::emit_sla;

    const DIRECT: &str = include_str!("../../tests/sagrep/pop/literal.rsa");
    const COPY: &str = "None => { str_from_bytes(STR_PTR(";

    #[test]
    fn pop_string_keeps_one_pop_and_a_lazy_owned_literal() {
        let value = emit_sla(DIRECT).unwrap();
        assert_eq!(value.matches("name_box.pop()").count(), 1);
        assert!(value.contains("Some(n) => { n },"), "{value}");
        assert!(value.contains("None => { str_from_bytes(STR_PTR(\"\") as u64, STR_LEN(\"\")) },"), "{value}");
        assert_eq!(value.matches("str_from_bytes(").count(), 1);
    }

    #[test]
    fn pop_string_distinct_successors_and_utf8_fallback() {
        let value = emit_sla(include_str!("../../tests/sagrep/pop/local.rsa")).unwrap();
        assert_eq!(value.matches("name_box.pop()").count(), 3);
        assert_eq!(value.matches(COPY).count(), 3);
        assert!(value.contains("STR_LEN(\"丸😀\")"), "{value}");
        let value = emit_sla(include_str!("../../tests/sagrep/pop/unicode.rsa")).unwrap();
        assert!(value.contains("STR_PTR(\"丸😀\")"), "{value}");
    }

    #[test]
    fn pop_string_preserves_unproved_arms_and_qualified_macros() {
        for (from, to) in [
            ("Some(n) => n,", "Some(n) => backup,"),
            ("None => format!", "None => other::format!"),
            ("format!(\"{}\", \"\")", "format!(\"{}\", backup)"),
            ("let name: String", "let name"),
            ("let name: String", "let mut name: String"),
            ("let name: String", "let n: i32 = 7; let name: String"),
        ] {
            assert!(DIRECT.contains(from));
            let input = DIRECT.replace(from, to);
            if let Ok(text) = emit_sla(&input) {
                assert!(!text.contains(COPY), "{text}");
            }
        }
    }

    #[test]
    fn pop_string_needs_a_checked_receiver_and_consumer() {
        for (from, to) in [
            ("name_box: &mut Vec<String>", "name_box: &Vec<String>"),
            ("name_box: &mut Vec<String>", "name_box: &mut Vec<i32>"),
            ("let name: String", "let name: i32"),
        ] {
            assert!(DIRECT.contains(from));
            let input = DIRECT.replace(from, to);
            if let Ok(text) = emit_sla(&input) {
                assert!(!text.contains(COPY), "{text}");
            }
        }
    }
}
