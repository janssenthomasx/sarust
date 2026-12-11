use rust2asm::ast::{AssignTarget, Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn direct_integer_arms_use_the_existing_assignment_ast() {
    let file = parse_file(
        "fn main() { let mut n: i32 = 2; match 1 { 1 => { n += 3; }, _ => { n = 4; } } }",
    )
    .unwrap();
    let [Item::Fn(f)] = file.items.as_slice() else {
        panic!("expected one function");
    };
    let Some(Stmt::Expr(Expr::Match { arms, .. })) = f.body.last() else {
        panic!("expected a statement match");
    };
    assert!(arms.iter().all(|arm| arm.tail.is_none()));
    assert!(matches!(
        arms[0].stmts.as_slice(),
        [Stmt::Assign {
            target: AssignTarget::Path(name),
            value: Expr::Binary(op, left, right),
        }] if name == "n" && op == "+" && **left == Expr::Path("n".into())
            && **right == Expr::Int("3".into())
    ));
    assert!(matches!(
        arms[1].stmts.as_slice(),
        [Stmt::Assign { target: AssignTarget::Path(name), value: Expr::Int(value) }]
            if name == "n" && value == "4"
    ));
}

#[test]
fn direct_arms_check_lexical_mutability_and_leave_value_arms_out() {
    for (src, reason) in [
        (
            "fn main() { let mut x:i32 = 0; match 1 { 1 => { let x:i32 = 2; x = 3; }, _ => { x = 5; } } }",
            "cannot assign to immutable local `x`",
        ),
        (
            "fn main() { let mut x:i32 = 0; match 1 { 1 => {}, _ => { x = false; } } }",
            "expected `i32`, found `bool`",
        ),
        (
            "fn main() { let mut x:i32 = 0; let n:i32 = match 1 { 1 => { x = 2; 3 }, _ => 4 }; }",
            "expected ';' after expression statement",
        ),
    ] {
        let err = emit_sla(src).unwrap_err().to_string();
        assert!(err.contains(reason), "{err}");
    }
}
