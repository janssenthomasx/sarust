use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn direct_function_tail_preserves_a_scoped_value_and_outer_rhs() {
    let file = parse_file(
        "fn value(n: i32) -> i32 { { let n: i32 = n + 1; n } }",
    )
    .unwrap();
    let [Item::Fn(value)] = file.items.as_slice() else {
        panic!("expected the helper");
    };
    assert!(value.has_implicit_tail);
    let [Stmt::Return(Some(Expr::BuiltinPrint { args, .. }))] = value.body.as_slice() else {
        panic!("expected an ordinary return containing the checked block");
    };
    let [Expr::Block(block)] = args.as_slice() else {
        panic!("expected lexical block, not flattened function locals");
    };
    let [
        Stmt::Let { name, init: Some(Expr::Binary(_, outer, _)), .. },
        Stmt::Expr(Expr::Path(result)),
    ] = block.as_slice()
    else {
        panic!("expected local setup followed by the value");
    };
    assert_eq!(outer.as_ref(), &Expr::Path("n".into()));
    assert_ne!(name, "n");
    assert_eq!(name, result);
}

#[test]
fn direct_tail_block_needs_the_declared_result_not_a_nominal_lookalike() {
    for (source, expected) in [
        (
            "fn value() -> i32 { { let n: bool = true; n } } fn main() {}",
            "expected `i32`, found `bool`",
        ),
        (
            "struct i32 { flag: bool } fn value() -> i32 { { let n:bool = true; n } } fn main() {}",
            "non-primitive or ambiguous type binding",
        ),
        (
            "fn value<T>() -> i32 { { let n: i32 = 4; n } } fn main() {}",
            "unsupported tail expression",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}
