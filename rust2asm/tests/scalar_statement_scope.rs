use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn statement_scope_renames_only_the_block_binding_and_its_reads() {
    let file = parse_file(
        r#"fn main() {
            let n: i32 = 9;
            { let n: i32 = n + 1; println!("{}", n); }
            println!("{}", n);
        }"#,
    )
    .unwrap();
    let [Item::Fn(main)] = file.items.as_slice() else {
        panic!("expected main");
    };
    let [
        Stmt::Let { .. },
        Stmt::Expr(Expr::BuiltinPrint { args: scope, .. }),
        Stmt::Expr(Expr::BuiltinPrint { args: outside, .. }),
    ] = main.body.as_slice()
    else {
        panic!("expected a scoped statement between two ordinary statements");
    };
    let [Expr::Block(body)] = scope.as_slice() else {
        panic!("expected the lexical scope");
    };
    let [
        Stmt::Let { name, init: Some(Expr::Binary(_, rhs_read, _)), .. },
        Stmt::Expr(Expr::BuiltinPrint { args: inside, .. }),
    ] = body.as_slice()
    else {
        panic!("expected ordinary let and println! in the block");
    };
    assert_ne!(name, "n");
    assert_eq!(rhs_read.as_ref(), &Expr::Path("n".into()));
    assert_eq!(inside[1], Expr::Path(name.clone()));
    assert_eq!(outside[1], Expr::Path("n".into()));
}

#[test]
fn statement_scope_preserves_type_proofs_dead_code_limits_and_capture_rules() {
    for (source, reason) in [
        (
            r#"struct bool { value:i32 } fn main() { { let n:bool = true; } }"#,
            "scalar block local type `bool` is not an unshadowed source primitive",
        ),
        (
            r#"fn main() { let n:i32 = 9; { let n:i32 = n+1; println!("{n}"); } }"#,
            "scalar statement block supports only plain positional println! formats",
        ),
        (
            r#"fn main() { return; { let n:i32 = 4; println!("{}", n); } }"#,
            "bare block as a statement",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
