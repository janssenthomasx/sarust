use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn fixed_scalar_storage_is_initialized_once_at_the_source_declaration() {
    let source = r#"
fn left() -> i32 { println!("left"); return 4; }
fn right() -> i32 { println!("right"); return 9; }
fn main() {
    let values:[i32;2] = [left(), right()];
    println!("middle");
    println!("{} {}", values[1], values[0]);
    println!("{}", values[1]);
}
"#;
    let tree = parse_file(source).unwrap();
    let Item::Fn(main) = tree.items.last().unwrap() else {
        panic!("expected main");
    };
    let [
        Stmt::Let { ty: Some(ty), init: Some(Expr::Array(elements)), .. },
        _,
        Stmt::Expr(Expr::BuiltinPrint { args, .. }),
        _,
    ] = main.body.as_slice()
    else {
        panic!("expected the original array binding and ordinary print");
    };
    assert_eq!(ty, "[ i32 ; 2 ]");
    assert_eq!(elements.len(), 2);
    assert!(matches!(&args[1], Expr::Index { recv, .. }
        if recv.as_ref() == &Expr::Path("values".into())));

    let output = emit_sla(source).unwrap();
    let left = output.find(" = left();").unwrap();
    let right = output.find(" = right();").unwrap();
    let middle = output.find("format(\"middle\")").unwrap();
    assert!(left < right && right < middle);
    assert_eq!(output.matches(" = left();").count(), 1);
    assert_eq!(output.matches(" = right();").count(), 1);
    assert!(!output.contains("let values"), "{output}");
    assert!(!output.contains("values["), "{output}");
    assert_eq!(output.matches("__rsa_fixed_array_slot_0_1").count(), 3);

    // An existing checked scalar scope has already made its source
    // local hygienic. It cannot conflict with the surrounding slots.
    let hygienic = emit_sla(r#"fn main() {
        let values:[i32;2] = [4,9];
        { let values:i32=7; println!("{}", values); }
        println!("{}", values[1]);
    }"#).unwrap();
    assert!(hygienic.contains("let __rsa_scalar_block_0_values: i32 = 7;"), "{hygienic}");
    assert!(hygienic.contains(r#""{}", __rsa_fixed_array_slot_0_1"#), "{hygienic}");
}

#[test]
fn the_other_element_and_the_original_lexical_scope_are_still_checked() {
    for (source, reason) in [
        (
            r#"fn main() { let values:[i32;2] = [4,false]; println!("{}", values[0]); }"#,
            "expected `i32`, found `bool`",
        ),
        (
            r#"fn main() { println!("{}", values[1]); let values:[i32;2] = [4,9]; println!("{}", values[1]); }"#,
            "read before its declaration",
        ),
        (
            r#"fn main() { let values:[i32;2] = [4,9]; if true { let values:i32=7; println!("{}", values); } println!("{}", values[1]); }"#,
            "needs a fresh nonconflicting binding",
        ),
        (
            r#"fn main() { __rsa_fixed_array_slot_0_0 = 7; let values:[i32;2] = [4,9]; println!("{}", values[1]); }"#,
            "protected storage `__rsa_fixed_array_slot_0_0` may not be assigned",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn no_dynamic_indexing_whole_value_or_mutable_storage_is_introduced() {
    for (source, reason) in [
        (
            r#"fn main() { let index=1; let values:[i32;2] = [4,9]; println!("{}", values[index]); }"#,
            "needs direct reads at index 0 or 1",
        ),
        (
            r#"fn main() { let values:[i32;2] = [4,9]; let copy=values; println!("{}", copy[1]); }"#,
            "needs direct reads at index 0 or 1",
        ),
        (
            r#"fn main() { let mut values:[i32;2] = [4,9]; println!("{}", values[1]); }"#,
            "has no SLA mapping",
        ),
        (
            r#"fn main() { let values:[i32;2] = [4,9]; std::println!("{}", values[1]); }"#,
            "needs unqualified println!",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
