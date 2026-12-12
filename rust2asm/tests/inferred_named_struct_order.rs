use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn the_frozen_constructor_retains_the_inferred_local_and_both_effects() {
    let source = include_str!("inferred_named_struct_order/frozen-inferred-field-order.rsa");
    let ast = parse_file(source).unwrap();
    let Some(Item::Fn(main)) = ast.items.last() else {
        panic!("expected ordinary Rust main");
    };
    let Some(Stmt::Let { ty: None, init: Some(Expr::StructLit { name, fields }), .. }) = main.body.first()
    else {
        panic!("expected an inferred local with the original direct constructor");
    };
    assert_eq!(name, "Pair");
    assert_eq!(fields.iter().map(|(name, _)| name.as_str()).collect::<Vec<_>>(), ["y", "x"]);
    let sla = emit_sla(source).unwrap();
    let a = sla.find("let __rsa_ordered_field_0: i32 = first();").unwrap();
    let b = sla.find("let __rsa_ordered_field_1: i32 = second();").unwrap();
    let ctor = sla.find("let p = Pair { y: __rsa_ordered_field_0, x: __rsa_ordered_field_1 };").unwrap();
    assert!(a < b && b < ctor);
    assert_eq!(sla.matches(" = first();").count(), 1);
    assert_eq!(sla.matches(" = second();").count(), 1);
    assert!(!sla.contains("let p: "), "{sla}");
    assert!(sla.contains("struct Pair {\n    x: i32,\n    y: i32,\n}"), "{sla}");
}

#[test]
fn inferred_fallbacks_do_not_widen_nominal_or_effect_scope() {
    for (prefix, initializer) in [
        ("", "let p = Pair { x:make(), y:5 };"),
        ("", "let p = Pair { y:5, x:3 };"),
        ("", "let p = Pair { y:through(5), x:3 };"),
        ("type Alias = Pair;", "let p:Alias = Pair { y:make(), x:3 };"),
    ] {
        let source = format!(r#"
struct Pair {{ x:i32, y:i32 }}
fn make()->i32 {{ return 3; }}
fn through(n:i32)->i32 {{ return n; }}
{prefix}
fn main() {{ {initializer} println!("{{}}", p.x); }}
"#);
        let sla = emit_sla(&source).unwrap();
        assert!(!sla.contains("__rsa_ordered_field_"), "{sla}");
    }
}

#[test]
fn inferred_structs_require_the_existing_nominal_field_and_scalar_checks() {
    for (source, reason) in [
        (
            r#"struct Pair {x:i32,y:i32} fn f()->bool{return true;} fn main(){let p=Pair{y:f(),x:2};println!("{}",p.x);}"#,
            "rustc E0308",
        ),
        (
            r#"struct Pair {x:i32,y:i32} fn f(n:i32)->i32{return n;} fn main(){let p=Pair{y:f(),x:2};println!("{}",p.x);}"#,
            "ordered struct fields need checked i32 values",
        ),
        (
            r#"struct Pair {x:i32,y:i32} fn f()->i32{return 7;} fn main(){let x:i32;let p=Pair{y:f(),x};println!("{}",p.x);}"#,
            "is not a proven initialized scalar local",
        ),
    ] {
        let e = emit_sla(source).unwrap_err().to_string();
        assert!(e.contains(reason), "{e}");
    }
}
