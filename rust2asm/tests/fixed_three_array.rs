use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn the_frozen_three_element_source_keeps_its_array_until_checked() {
    let source = include_str!("fixed_three_array/frozen_c06.rsa");
    let ast = parse_file(source).unwrap();
    let [Item::Fn(main)] = ast.items.as_slice() else {
        panic!("expected main");
    };
    let [
        Stmt::Let { ty: Some(ty), init: Some(Expr::Array(elements)), .. },
        Stmt::Let { init: Some(Expr::Index { recv, idx }), .. },
        _,
    ] = main.body.as_slice()
    else {
        panic!("expected the ordinary source array and getter");
    };
    assert_eq!(ty, "[ i32 ; 3 ]");
    assert_eq!(elements.len(), 3);
    assert_eq!(recv.as_ref(), &Expr::Path("values".into()));
    assert_eq!(idx.as_ref(), &Expr::Int("1".into()));
    let sla = emit_sla(source).unwrap();
    assert!(sla.contains("let __rsa_fixed_array_slot_0_2: i32 = 6;"), "{sla}");
    assert!(sla.contains("let selected: i32 = __rsa_fixed_array_slot_0_1;"), "{sla}");
    assert!(!sla.contains("values["), "{sla}");
}

#[test]
fn all_three_elements_stage_before_the_first_read() {
    let source = r#"
fn first() -> i32 { println!("first"); return 2; }
fn second() -> i32 { println!("second"); return 4; }
fn third() -> i32 { println!("third"); return 6; }
fn main() {
    let values:[i32;3] = [first(), second(), third()];
    println!("middle");
    println!("{} {}", values[0], values[0]);
}
"#;
    let sla = emit_sla(source).unwrap();
    let first = sla.find(" = first();").unwrap();
    let second = sla.find(" = second();").unwrap();
    let third = sla.find(" = third();").unwrap();
    let middle = sla.find(r#"format("middle")"#).unwrap();
    assert!(first < second && second < third && third < middle);
    assert_eq!(sla.matches(" = first();").count(), 1);
    assert_eq!(sla.matches(" = second();").count(), 1);
    assert_eq!(sla.matches(" = third();").count(), 1);
}

#[test]
fn allowed_indices_are_tied_to_the_exact_declared_extent() {
    for (source, reason) in [
        (
            r#"fn main() { let values:[i32;3] = [2,4,6]; println!("{}", values[3]); }"#,
            "needs direct reads at index 0, 1 or 2",
        ),
        (
            r#"fn main() { let values:[i32;2] = [2,4]; println!("{}", values[2]); }"#,
            "needs direct reads at index 0 or 1",
        ),
        (
            r#"fn main() { let values:[i32;3] = [2,4,false]; println!("{}", values[0]); }"#,
            "expected `i32`, found `bool`",
        ),
        (
            r#"fn main() { let values:[i32;4] = [2,4,6,8]; println!("{}", values[2]); }"#,
            "has no SLA mapping",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
