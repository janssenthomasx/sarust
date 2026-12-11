use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn a_written_return_keeps_the_checked_scope_and_is_not_an_implicit_tail() {
    let file = parse_file(
        "fn value(n:i32)->i32 { return { let n:i32 = n+1; n }; }",
    )
    .unwrap();
    let [Item::Fn(value)] = file.items.as_slice() else {
        panic!("expected helper");
    };
    assert!(!value.has_implicit_tail);
    let [Stmt::Return(Some(Expr::BuiltinPrint { args, .. }))] = value.body.as_slice() else {
        panic!("expected an ordinary explicit return under the existing scalar block marker");
    };
    let [Expr::Block(body)] = args.as_slice() else {
        panic!("expected a lexical block");
    };
    let [
        Stmt::Let { name, init: Some(Expr::Binary(_, old, _)), .. },
        Stmt::Expr(Expr::Path(result)),
    ] = body.as_slice()
    else {
        panic!("expected scalar binding and result");
    };
    assert_eq!(old.as_ref(), &Expr::Path("n".into()));
    assert_ne!(name, "n");
    assert_eq!(name, result);
}

#[test]
fn terminal_return_reuses_scalar_block_lowering_with_or_without_semicolon() {
    let sources = [
        "fn value()->i32 { return { let n:i32=4; n }; } fn main() {}",
        "fn value()->i32 { return { let n:i32=4; n } } fn main() {}",
        "fn value()->i32 { { let n:i32=4; n } } fn main() {}",
    ];
    let a = emit_sla(sources[0]).unwrap();
    for source in &sources[1..] {
        assert_eq!(emit_sla(source).unwrap(), a);
    }
    for (source, expected) in [
        (
            "fn value()->i32 { return { let n:bool = true; n }; } fn main() {}",
            "expected `i32`, found `bool`",
        ),
        (
            "fn value()->i32 { return 7; return { let n:i32=4; n }; } fn main() {}",
            "unsupported tail expression",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}
