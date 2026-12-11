use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn pair_is_two_scalar_evaluations_before_two_source_bindings() {
    let file = parse_file(
        "fn main() { let (left, right): (i32, i32) = (first(), second()); }",
    )
    .unwrap();
    let [Item::Fn(main)] = file.items.as_slice() else {
        panic!("expected main");
    };
    let [
        Stmt::Let { name: temp_left, init: Some(left), .. },
        Stmt::Let { name: temp_right, init: Some(right), .. },
        Stmt::Let { name: bound_left, init: Some(read_left), .. },
        Stmt::Let { name: bound_right, init: Some(read_right), .. },
    ] = main.body.as_slice()
    else {
        panic!("expected exactly two staged scalar lets followed by two source lets");
    };
    assert_ne!(temp_left, temp_right);
    assert_eq!(bound_left, "left");
    assert_eq!(bound_right, "right");
    for (value, callee) in [(left, "first"), (right, "second")] {
        let Expr::BuiltinPrint { args, .. } = value else {
            panic!("expected the checked scalar result");
        };
        let [Expr::Block(body)] = args.as_slice() else {
            panic!("expected the ordinary scoped value");
        };
        assert!(matches!(body.as_slice(),
            [Stmt::Expr(Expr::Call { func, args, .. })]
                if func.as_ref() == &Expr::Path(callee.into()) && args.is_empty()));
    }
    for (read, temp) in [(read_left, temp_left), (read_right, temp_right)] {
        assert!(matches!(read, Expr::BuiltinPrint { args, .. }
            if args.as_slice() == [Expr::Path(temp.clone())]));
    }
}

#[test]
fn pair_keeps_ordinary_immutability_and_exact_primitive_types() {
    for (source, expected) in [
        (
            "fn main() { let (a,b): (i32,i32) = (1,2); a = 7; }",
            "cannot assign to immutable local `a`",
        ),
        (
            "struct bool { value:i32 } fn main() { let (a,b): (bool,i32) = (true,4); }",
            "scalar block result type `bool` is not an unshadowed source primitive",
        ),
        (
            "fn main() { let (a,b): (i32,i32) = (1,a); }",
            "`a` is not a proven initialized scalar local",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
    }
}
