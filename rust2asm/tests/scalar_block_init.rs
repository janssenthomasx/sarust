use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn scalar_block_rhs_sees_the_binding_before_shadowing() {
    let file = parse_file(
        "fn main() { let base:i32 = 4; let answer:i32 = { \
         let base:i32 = base + 1; let base:i32 = base + 2; base }; }",
    )
    .unwrap();
    let [Item::Fn(main)] = file.items.as_slice() else {
        panic!("expected one function");
    };
    let Some(Stmt::Let { init: Some(Expr::BuiltinPrint { args, .. }), .. }) = main.body.last() else {
        panic!("expected marked scalar result block");
    };
    let [Expr::Block(block)] = args.as_slice() else {
        panic!("expected ordinary Block node");
    };
    let [
        Stmt::Let { name: first, init: Some(Expr::Binary(_, first_read, _)), .. },
        Stmt::Let { name: second, init: Some(Expr::Binary(_, second_read, _)), .. },
        Stmt::Expr(Expr::Path(result)),
    ] = block.as_slice() else {
        panic!("expected two ordinary let statements and a scalar path");
    };
    assert_ne!(first, "base");
    assert_ne!(first, second);
    assert_eq!(first_read.as_ref(), &Expr::Path("base".into()));
    assert_eq!(second_read.as_ref(), &Expr::Path(first.clone()));
    assert_eq!(result, second);
}

#[test]
fn scalar_block_checks_source_names_and_rejects_dropped_results() {
    for (source, expected) in [
        (
            "fn get() -> i32 { 3 } fn main() { let n:i32 = { let get:i32 = 4; get() }; }",
            "expected a function, found local binding `get`",
        ),
        (
            "struct pair(i32); fn main() { let n:i32 = { let pair:i32 = 3; 4 }; }",
            "scalar block binding `pair` conflicts with a source item",
        ),
        (
            "fn main() { let n:i32 = { let a:i32 = 4; a; }; }",
            "scalar block initializer needs a tail value without a semicolon",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}
