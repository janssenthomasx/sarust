use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn inclusive_for_preserves_the_loop_and_bound_expressions() {
    let file = parse_file(
        "fn main() { for n in first()..=last() { continue; } for m in 0..3 {} }",
    )
    .unwrap();
    let [Item::Fn(main)] = file.items.as_slice() else {
        panic!("expected main");
    };
    let [
        Stmt::Expr(Expr::For { inclusive: true, iter, body, .. }),
        Stmt::Expr(Expr::For { inclusive: false, .. }),
    ] = main.body.as_slice()
    else {
        panic!("expected one inclusive and one half-open for");
    };
    assert!(matches!(body.as_slice(), [Stmt::Continue]));
    let Expr::Range(lo, hi) = iter.as_ref() else {
        panic!("expected checked range bounds to remain ordinary expressions");
    };
    for (expr, function) in [(lo, "first"), (hi, "last")] {
        assert!(matches!(expr.as_ref(), Expr::Call { func, args, .. }
            if args.is_empty() && func.as_ref() == &Expr::Path(function.into())));
    }
}

#[test]
fn inclusive_for_checks_even_a_reversed_body_and_the_immutable_binding() {
    for (source, expected) in [
        (
            "fn main() { for _ in 3..=2 { let wrong: i32 = true; } }",
            "expected `i32`, found `bool`",
        ),
        (
            "fn main() { for n in 1..=2 { n += 1; } }",
            "cannot assign to immutable inclusive for binding `n`",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}
