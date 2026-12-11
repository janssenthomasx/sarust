use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn preserves_the_written_tuple_and_numeric_projection_until_lowering() {
    let source = include_str!("fixed_local_tuple/tuple_typed.rsa");
    let ast = parse_file(source).unwrap();
    let [Item::Fn(main)] = ast.items.as_slice() else {
        panic!("expected main");
    };
    let [
        Stmt::Let { ty: Some(ty), init: Some(Expr::Tuple(elements)), .. },
        Stmt::Expr(Expr::BuiltinPrint { args, .. }),
    ] = main.body.as_slice()
    else {
        panic!("expected the original tuple local and print");
    };
    let [Expr::Str(_), Expr::Field { recv, name }] = args.as_slice() else {
        panic!("expected a numeric tuple projection");
    };
    assert_eq!(ty, "( i32 , i32 )");
    assert_eq!(elements.len(), 2);
    assert_eq!(recv.as_ref(), &Expr::Path("pair".into()));
    assert_eq!(name, "__tuple_1");
    let sla = emit_sla(source).unwrap();
    assert!(sla.contains("let __rsa_fixed_tuple_slot_0_0: i32 = 2;"), "{sla}");
    assert!(sla.contains("let __rsa_fixed_tuple_slot_0_1: i32 = 4;"), "{sla}");
    assert!(sla.contains(r#"format("{}", __rsa_fixed_tuple_slot_0_1)"#), "{sla}");
    assert!(!sla.contains("let pair:") && !sla.contains("pair.__tuple_"), "{sla}");
}

#[test]
fn both_source_components_run_once_before_the_first_read() {
    let sla = emit_sla(include_str!("fixed_local_tuple/tuple_effects.rsa")).unwrap();
    let first = sla.find(" = first();").unwrap();
    let second = sla.find(" = second();").unwrap();
    let middle = sla.find(r#"format("middle")"#).unwrap();
    assert!(first < second && second < middle);
    assert_eq!(sla.matches(" = first();").count(), 1);
    assert_eq!(sla.matches(" = second();").count(), 1);
}

#[test]
fn the_proof_does_not_confuse_numeric_source_with_legacy_field_names() {
    for field in ["__tuple_0", "__tuple_1", "00", "01"] {
        let source = format!(
            r#"fn main() {{ let pair:(i32,i32) = (2,4); println!("{{}} {{}}", pair.0, pair.{field}); }}"#
        );
        let error = emit_sla(&source).unwrap_err().to_string();
        assert!(error.contains("requires the exact numeric field tokens .0 or .1"), "{error}");
    }
    let named = r#"
struct Named { __tuple_1:i32 }
fn main() { let record:Named = Named { __tuple_1: 7 }; println!("{}", record.__tuple_1); }
"#;
    assert!(emit_sla(named).unwrap().contains("record.__tuple_1"));
}

#[test]
fn the_tuple_proof_keeps_both_types_and_all_uses_checked() {
    for (source, reason) in [
        (
            r#"fn main() { let pair:(i32,i32) = (2,false); println!("{}", pair.0); }"#,
            "expected `i32`, found `bool`",
        ),
        (
            r#"fn main() { let pair:(i32,i32) = (2,4); println!("{}", pair.2); }"#,
            "needs direct reads at field .0 or .1",
        ),
        (
            r#"fn main() { let pair:(i32,i32) = (2,4); println!("{:?}", pair); }"#,
            "needs direct reads at field .0 or .1",
        ),
        (
            r#"fn main() { let pair:(i32,i32) = (2,4); println!("{} {}", pair.0, __rsa_fixed_tuple_slot_0_1); }"#,
            "unresolved name '__rsa_fixed_tuple_slot_0_1'",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
