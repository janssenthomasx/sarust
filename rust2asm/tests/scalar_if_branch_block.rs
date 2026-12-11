use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn sibling_arms_only_rename_their_own_binding() {
    let file = parse_file(
        "fn main() { let base:i32 = 4; let n:i32 = if base == 4 { \
         let base:i32 = base + 1; base \
         } else { let base:i32 = base + 2; base }; }",
    )
    .unwrap();
    let [Item::Fn(main)] = file.items.as_slice() else {
        panic!("expected a function");
    };
    let Some(Stmt::Let { init: Some(Expr::BuiltinPrint { args, .. }), .. }) = main.body.last() else {
        panic!("expected typed if initializer");
    };
    let [Expr::If { cond, then, els: Some(otherwise) }] = args.as_slice() else {
        panic!("expected an ordinary If node");
    };
    let Expr::Binary(_, condition_left, _) = cond.as_ref() else {
        panic!("expected condition");
    };
    assert_eq!(condition_left.as_ref(), &Expr::Path("base".into()));
    let Expr::Block(otherwise) = otherwise.as_ref() else {
        panic!("expected else block");
    };
    let binding = |branch: &[Stmt]| {
        let [Stmt::Expr(Expr::BuiltinPrint { args, .. })] = branch else {
            panic!("expected marked scalar branch");
        };
        let [Expr::Block(body)] = args.as_slice() else {
            panic!("expected ordinary Block");
        };
        let [Stmt::Let { name, init: Some(Expr::Binary(_, read, _)), .. }, Stmt::Expr(Expr::Path(result))] =
            body.as_slice()
        else {
            panic!("expected let and tail value");
        };
        assert_eq!(read.as_ref(), &Expr::Path("base".into()));
        assert_eq!(result, name);
        name.clone()
    };
    let left = binding(then);
    let right = binding(otherwise);
    assert_ne!(left, right);
    assert_ne!(left, "base");
    assert_ne!(right, "base");
}

#[test]
fn checks_late_branches_even_if_they_do_not_run() {
    let error = emit_sla(
        "fn main() { let n:i32 = if true { 3 } else { let v:bool = false; v }; }",
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("expected `i32`, found `bool`"), "{error}");
}
