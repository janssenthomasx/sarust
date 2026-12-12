use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn the_frozen_field_initializers_are_evaluated_in_written_order_after_source_checks() {
    let source = include_str!("named_struct_order/frozen-field-order.rsa");
    let ast = parse_file(source).unwrap();
    let Some(Item::Fn(main)) = ast.items.last() else {
        panic!("expected main");
    };
    let Some(Stmt::Let { init: Some(Expr::StructLit { fields, .. }), .. }) = main.body.first() else {
        panic!("expected the unmodified named struct initializer");
    };
    assert_eq!(fields.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), ["y", "x"]);

    let sla = emit_sla(source).unwrap();
    let first = sla.find("let __rsa_ordered_field_0: i32 = first();").unwrap();
    let second = sla.find("let __rsa_ordered_field_1: i32 = second();").unwrap();
    let ctor = sla.find("let pair: Pair = Pair { y: __rsa_ordered_field_0, x: __rsa_ordered_field_1 };").unwrap();
    assert!(first < second && second < ctor);
    assert_eq!(sla.matches(" = first();").count(), 1);
    assert_eq!(sla.matches(" = second();").count(), 1);
    assert!(sla.contains("struct Pair {\n    x: i32,\n    y: i32,\n}"), "{sla}");
}

#[test]
fn declaration_order_and_reversed_pure_values_keep_ordinary_construction() {
    for (initializer, expected) in [
        ("x:make(), y:5", "Pair { x: make(), y: 5 }"),
        ("y:5, x:3", "Pair { y: 5, x: 3 }"),
        ("y:forward(5), x:3", "Pair { y: forward(5), x: 3 }"),
    ] {
        let source = format!(r#"
struct Pair {{ x:i32, y:i32 }}
fn make()->i32 {{ return 3; }}
fn forward(n:i32)->i32 {{ return n; }}
fn main() {{ let p:Pair = Pair {{ {initializer} }}; println!("{{}}", p.x); }}
"#);
        let sla = emit_sla(&source).unwrap();
        assert!(sla.contains(expected), "{sla}");
        assert!(!sla.contains("__rsa_ordered_field_"), "{sla}");
    }
}

#[test]
fn staged_fields_still_require_ordinary_contextually_typed_source_values() {
    for (source, reason) in [
        (
            r#"struct Pair {x:i32,y:i32} fn f()->bool{return true;} fn main(){let p:Pair=Pair{y:f(),x:2};println!("{}",p.x);}"#,
            "rustc E0308",
        ),
        (
            r#"struct Pair {x:i32,y:i32} fn f(n:i32)->i32{return n;} fn main(){let p:Pair=Pair{y:f(),x:2};println!("{}",p.x);}"#,
            "ordered struct fields need checked i32 values",
        ),
        (
            r#"struct Pair {x:i32,y:i32} fn f()->i32{return 7;} fn main(){let f:i32=2;let p:Pair=Pair{y:f(),x:2};println!("{}",p.x);}"#,
            "expected a function, found local binding",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
