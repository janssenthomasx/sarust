use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn checked_value_block_stays_on_the_right_of_the_tighter_boolean_operator() {
    let file = parse_file(
        "fn value(ready:bool)->bool { return false || ready && { let n:i32=4; n>2 }; }",
    )
    .unwrap();
    let [Item::Fn(value)] = file.items.as_slice() else {
        panic!("expected helper");
    };
    let [Stmt::Return(Some(Expr::Binary(or, left, and)))] = value.body.as_slice() else {
        panic!("expected ordinary Boolean expression");
    };
    assert_eq!(or, "||");
    assert_eq!(left.as_ref(), &Expr::Bool(false));
    let Expr::Binary(op, lhs, rhs) = and.as_ref() else {
        panic!("expected && to bind more tightly");
    };
    assert_eq!(op, "&&");
    assert_eq!(lhs.as_ref(), &Expr::Path("ready".into()));
    let Expr::BuiltinPrint { args, .. } = rhs.as_ref() else {
        panic!("expected the existing checked value marker on the RHS");
    };
    assert!(matches!(args.as_slice(),
        [Expr::Block(stmts)] if matches!(stmts.as_slice(), [Stmt::Let { .. }, Stmt::Expr(_)])));
}

#[test]
fn skipped_rhs_is_still_checked_and_tighter_continuations_are_not_regrouped() {
    for (source, reason) in [
        (
            "fn main() { let out:bool = true || { let n:i32=false; n>2 }; }",
            "expected `i32`, found `bool`",
        ),
        (
            "fn main() { let out:bool = true || { let n:i32=4; n>2 } && false; }",
            "unsupported tail expression",
        ),
        (
            "fn main() { let flag:bool; let out:bool = flag && { let n:i32=4; n>2 }; }",
            "`flag` is not a proven initialized scalar local",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
