use rust2asm::ast::{Expr, Item, Pattern, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn scoped_match_tail_uses_a_real_block_and_does_not_rebind_the_scrutinee() {
    let file = parse_file(
        "fn main() { let n:i32 = 1; let result:i32 = match n { \
         1 => { let n:i32 = n+3; n }, _ => 5 }; }",
    )
    .unwrap();
    let [Item::Fn(main)] = file.items.as_slice() else {
        panic!("expected main");
    };
    let Some(Stmt::Let { init: Some(Expr::BuiltinPrint { args, .. }), .. }) = main.body.last() else {
        panic!("expected typed match");
    };
    let [Expr::Match { scrutinee, arms }] = args.as_slice() else {
        panic!("expected the ordinary match AST");
    };
    assert_eq!(scrutinee.as_ref(), &Expr::Path("n".into()));
    assert!(matches!(arms[0].pattern, Pattern::I32Literal(1)));
    assert!(arms[0].stmts.is_empty());
    let Some(Expr::BuiltinPrint { args, .. }) = &arms[0].tail else {
        panic!("expected scoped arm value");
    };
    let [Expr::Block(body)] = args.as_slice() else {
        panic!("expected ordinary lexical block");
    };
    let [Stmt::Let { name, init: Some(Expr::Binary(_, read, _)), .. }, Stmt::Expr(Expr::Path(tail))] = body.as_slice() else {
        panic!("expected a checked binding and tail");
    };
    assert_eq!(read.as_ref(), &Expr::Path("n".into()));
    assert_ne!(name, "n");
    assert_eq!(name, tail);
    assert!(matches!(arms[1].pattern, Pattern::Wildcard));
}

#[test]
fn checks_an_untaken_block_and_does_not_admit_general_statements() {
    for (source, expected) in [
        (
            "fn main() { let n:i32 = match 1 { 1 => 3, _ => { let v:bool = false; v } }; }",
            "expected `i32`, found `bool`",
        ),
        (
            "fn main() { let n:i32 = match 1 { 1 => { println!(\"x\"); 3 }, _ => 4 }; }",
            "scalar block needs immutable explicitly typed scalar bindings",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}
