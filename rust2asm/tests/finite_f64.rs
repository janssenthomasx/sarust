use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn the_frozen_source_lowers_to_actual_f64_storage_and_uses_the_runtime() {
    let src = include_str!("finite_f64/finite-f64.rsa");
    let ast = parse_file(src).unwrap();
    let [Item::Fn(main)] = ast.items.as_slice() else {
        panic!("expected main");
    };
    let [
        Stmt::Let { ty: Some(positive), init: Some(Expr::BuiltinPrint { args: a, .. }), .. },
        Stmt::Let { ty: Some(negative), init: Some(Expr::BuiltinPrint { args: b, .. }), .. },
        ..
    ] = main.body.as_slice()
    else {
        panic!("expected the two explicit f64 declarations");
    };
    assert_eq!(positive, "f64");
    assert_eq!(negative, "f64");
    assert_eq!(a, &[Expr::Str("1.25".into())]);
    assert_eq!(b, &[Expr::Str("-2.5".into())]);

    let sla = emit_sla(src).unwrap();
    assert!(sla.contains("let x: f64 = 1.25;"), "{sla}");
    assert!(sla.contains("let y: f64 = -2.5;"), "{sla}");
    assert!(sla.contains("sa_fmt_f64(value, places)"), "{sla}");
    assert!(sla.contains("__rsa_print_f64_0(x, 2);"), "{sla}");
    assert!(sla.contains("__rsa_print_f64_0(y, 1);"), "{sla}");
    assert!(!sla.contains("\"1.25\"") && !sla.contains("\"-2.5\""), "{sla}");
}

#[test]
fn exact_display_retains_sign_normalizes_decimal_places_and_handles_unit_tail() {
    let sla = emit_sla(r#"
fn main() {
    let x:f64 = -0.031250f64;
    let y:f64 = -18.0;
    let zero:f64 = 0.0;
    println!("{}", x);
    println!("{}", y);
    println!("{}", zero)
}
"#).unwrap();
    assert!(sla.contains("let x: f64 = -0.03125;"), "{sla}");
    assert!(sla.contains("let y: f64 = -18.0;"), "{sla}");
    assert!(sla.contains("let zero: f64 = 0.0;"), "{sla}");
    assert!(sla.contains("__rsa_print_f64_0(x, 5);"), "{sla}");
    assert!(sla.contains("__rsa_print_f64_0(y, 0);"), "{sla}");
    assert!(sla.contains("__rsa_print_f64_0(zero, 0);\n    return 0;"), "{sla}");
}

#[test]
fn other_float_representations_and_unproved_uses_stay_explicit() {
    for (source, reason) in [
        (include_str!("finite_f64/finite-f32.rsa"), "floating-point literals are rejected in rust2asm v1"),
        (
            r#"fn main() { let value:f64 = -0.0; println!("{}", value); }"#,
            "negative zero is not yet preserved by both native f64 paths",
        ),
        (
            r#"fn main() { let value:f64 = 0.1; println!("{}", value); }"#,
            "exactly representable binary fraction",
        ),
        (
            r#"type f64=f32; fn main() { let value:f64 = 1.25; println!("{}", value); }"#,
            "need the unshadowed source primitive f64",
        ),
        (
            r#"fn main() { let value:f64 = 1.25; println!("{}", value); println!("{value}"); }"#,
            "gained a named or changed format use",
        ),
        (
            r#"fn main() { let value:f64 = 1.25; value = 2 as f64; println!("{}", value); }"#,
            "checked f64 local 'value' may not be assigned",
        ),
        (
            r#"fn main() { let value:f64 = 1.25; return println!("{}", value); println!("dead"); }"#,
            "needs a terminal print return, without later statements",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
