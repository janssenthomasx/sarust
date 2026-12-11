use rust2asm::ast::{Expr, Item, Pattern, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn option_if_let_keeps_both_arms_and_hygienic_scalar_names() {
    let src = r#"
fn main() {
    let n:i32 = 9;
    let value:Option<i32> = Some(4);
    if let Some(n) = value {
        let n:i32 = n + 1;
        println!("{}", n);
    } else { println!("{}", n); }
    println!("{}", n);
}
"#;
    let tree = parse_file(src).unwrap();
    let [Item::Fn(f)] = tree.items.as_slice() else {
        panic!("missing function");
    };
    let [_, _, Stmt::Expr(Expr::Match { scrutinee, arms }), _] = f.body.as_slice() else {
        panic!("missing ordinary statement Match");
    };
    assert_eq!(scrutinee.as_ref(), &Expr::Path("value".into()));
    let [matched, fallback] = arms.as_slice() else {
        panic!("missing explicit Option complement");
    };
    let Pattern::Variant { path, bindings } = &matched.pattern else {
        panic!("missing Some binding");
    };
    assert_eq!(path, "Some");
    let [pattern_name] = bindings.as_slice() else {
        panic!("wrong Some arity");
    };
    assert_ne!(pattern_name, "n");
    assert!(matches!(&fallback.pattern,
        Pattern::Variant { path, bindings } if path == "None" && bindings.is_empty()));
    let [Stmt::Let { name, init: Some(Expr::Binary(op, prev, _)), .. }, _] =
        matched.stmts.as_slice()
    else {
        panic!("missing checked nested shadow");
    };
    assert_eq!(op, "+");
    assert_eq!(prev.as_ref(), &Expr::Path(pattern_name.clone()));
    assert_ne!(name, pattern_name);
    let output = emit_sla(src).unwrap();
    assert!(output.contains(&format!("Some({pattern_name})")));
    assert_eq!(output.matches("match value").count(), 1);
    assert_eq!(output.matches(r#"format("{}", n)"#).count(), 2);
}

#[test]
fn option_if_let_checks_typed_and_untaken_cases_before_sla() {
    for (source, reason) in [
        (
            r#"fn main() { let v:Option<i32> = None; if let Some(n) = v { let b:bool = n; } }"#,
            "expected `bool`, found `i32`",
        ),
        (
            r#"fn main() { let v:Option<i32> = None; if let Some(n) = v {} else { println!("{}", n); } }"#,
            "`n` is not a proven initialized scalar local",
        ),
        (
            r#"fn main() { let v:Option<i32> = Some(4); if let Some(n) = v {} println!("{}", n); }"#,
            "unresolved name 'n'",
        ),
        (
            r#"struct Other(i32); use crate::Other as Some; fn main() { let v = Some(3); if let Some(n) = v {} }"#,
            "unshadowed prelude",
        ),
        (
            r#"fn main() { let v:Option<String> = Some(String::from("text")); if let Some(n) = v {} }"#,
            "explicitly typed immutable local",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn option_none_complement_cannot_capture_the_source_else_name() {
    let output = emit_sla(r#"
fn main() {
    let __wild:i32 = 9;
    let value:Option<i32> = Some(4);
    if let None = value {} else { println!("{}", __wild); }
}
"#).unwrap();
    assert!(output.contains("None =>"));
    assert!(output.contains("Some(__rsa_scalar_block_"));
    assert!(!output.contains("Some(__wild)"));
    assert!(output.contains(r#"format("{}", __wild)"#));
}
