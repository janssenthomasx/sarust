use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn each_literal_array_read_stages_both_elements_before_choosing() {
    for (expected, source) in [
        (0, include_str!("literal_array_read/effect_index_0.rsa")),
        (1, include_str!("literal_array_read/effect_index_1.rsa")),
    ] {
        let tree = parse_file(source).unwrap();
        let [_, _, Item::Fn(main)] = tree.items.as_slice() else {
            panic!("expected the two callee declarations and main");
        };
        let [Stmt::Expr(Expr::BuiltinPrint { args, .. })] = main.body.as_slice() else {
            panic!("expected the ordinary print statement");
        };
        let [Expr::Str(_), Expr::BuiltinPrint { args: array, .. }] = args.as_slice() else {
            panic!("expected the literal array read as the print argument");
        };
        let [Expr::BuiltinPrint { args: block, .. }] = array.as_slice() else {
            panic!("expected the established checked scalar value block");
        };
        let [Expr::Block(stmts)] = block.as_slice() else {
            panic!("expected the real scoped setup");
        };
        let [first, second, Stmt::Expr(Expr::Path(selected))] = stmts.as_slice() else {
            panic!("expected exactly two staged element evaluations before selection");
        };
        let check = |stmt: &Stmt, callee: &str| {
            let Stmt::Let {
                name,
                mutable: false,
                ty: Some(ty),
                init: Some(Expr::Call { func, args, .. }),
            } = stmt
            else {
                panic!("expected an immutable initialized scalar temporary");
            };
            assert_eq!(ty, "i32");
            assert_eq!(func.as_ref(), &Expr::Path(callee.into()));
            assert!(args.is_empty());
            name.clone()
        };
        let names = [check(first, "first"), check(second, "second")];
        assert_ne!(names[0], names[1]);
        assert_eq!(selected, &names[expected]);
        let sla = emit_sla(source).unwrap();
        let first_at = sla.find(" = first();").unwrap();
        let second_at = sla.find(" = second();").unwrap();
        assert!(first_at < second_at);
        assert_eq!(sla.matches(" = first();").count(), 1);
        assert_eq!(sla.matches(" = second();").count(), 1);
        assert!(sla[second_at..].contains(&format!("({selected} as i32)")));
    }
}

#[test]
fn wrong_index_and_unselected_types_remain_source_errors() {
    for (source, reason) in [
        (
            r#"fn main() { println!("{}", [4, 9][1i32]); }"#,
            "cannot be indexed by `i32`",
        ),
        (
            r#"fn main() { println!("{}", [4, true][0]); }"#,
            "expected `i32`, found `bool`",
        ),
        (
            r#"fn main() { let x:i32 = [4, absent][0]; println!("{}", x); }"#,
            "`absent` is not a proven initialized scalar local",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn array_abi_and_general_result_shadowing_stay_outside_this_slice() {
    for (source, reason) in [
        (
            r#"fn main() { let values:[i32; 4] = [4, 9, 12, 15]; println!("{}", values[1]); }"#,
            "has no SLA mapping",
        ),
        (
            r#"fn main() { let n:i32=8; let n:i32=[n, n + 1][1]; println!("{}", n); }"#,
            "direct array read result `n` needs a fresh local",
        ),
        (
            r#"fn main() { let index=1; println!("{}", [4, 9][index]); }"#,
            "array literal lowering lands in M3",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
