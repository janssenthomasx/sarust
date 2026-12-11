use rust2asm::ast::{Expr, Item, Pattern, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn statement_if_let_is_a_binding_free_match_with_a_fallback() {
    let file = parse_file(
        "enum Mode { Ready, Waiting } fn main() { let mode = Mode::Ready; \
         if let Mode::Ready = mode { println!(\"ready\"); } }",
    )
    .unwrap();
    let [Item::Enum { .. }, Item::Fn(main)] = file.items.as_slice() else {
        panic!("expected an enum and function");
    };
    let Some(Stmt::Expr(Expr::Match { scrutinee, arms })) = main.body.last() else {
        panic!("if let must use the ordinary Match control node");
    };
    assert_eq!(scrutinee.as_ref(), &Expr::Path("mode".into()));
    assert_eq!(arms.len(), 2);
    assert!(matches!(&arms[0].pattern, Pattern::Variant { path, bindings }
        if path == "Mode::Ready" && bindings.is_empty()));
    assert!(matches!(arms[1].pattern, Pattern::Wildcard));
    assert!(arms.iter().all(|arm| arm.tail.is_none()));
    assert!(arms[1].stmts.is_empty());
}

#[test]
fn exact_enum_identity_and_declared_unit_shape_are_required() {
    for (src, reason) in [
        (
            "mod a { pub enum Mode { Ready } } mod b { pub enum Mode { Ready } } \
             fn main() { let mode = a::Mode::Ready; if let b::Mode::Ready = mode {} }",
            "expected enum `a::Mode`, found pattern of `b::Mode`",
        ),
        (
            "enum Mode { Ready(), Waiting } fn main() { let mode = Mode::Waiting; \
             if let Mode::Ready = mode {} }",
            "enum with only declared unit variants",
        ),
    ] {
        let error = emit_sla(src).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
