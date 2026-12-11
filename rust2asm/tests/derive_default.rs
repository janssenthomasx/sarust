use rust2asm::{emit_sla, parse_file};

#[test]
fn a_supported_default_derive_is_not_erased_without_semantics() {
    let source = "#[derive(Default)] struct S { n: i32, enabled: bool }";
    let ast = parse_file(source).unwrap();
    assert!(matches!(
        &ast.items[0],
        rust2asm::ast::Item::Struct { derive_default: true, attrs, .. } if attrs.is_empty()
    ));
    let derived =
        format!("{source} fn main() {{ let s = S::default(); println!(\"{{}}\", s.n); }}");
    let explicit = "struct S { n: i32, enabled: bool }
        fn main() { let s = S { n: 0, enabled: false }; println!(\"{}\", s.n); }";
    assert_eq!(emit_sla(&derived).unwrap(), emit_sla(explicit).unwrap());
}

#[test]
fn default_fallback_cannot_take_a_real_module_function_or_an_inherent_method() {
    let sla = emit_sla(include_str!("derive_default/native.rsa")).unwrap();
    assert!(sla.contains("configured__default()"), "{sla}");
    let inherent = "#[derive(Default)] struct S { n: i32 }
        impl S { fn default() -> Self { S { n: 41 } } }
        fn main() { let s = S::default(); }";
    let error = emit_sla(inherent).unwrap_err().to_string();
    assert!(error.contains("impl 'S' lowering"), "{error}");
}

#[test]
fn malformed_or_unproved_default_derives_still_fail() {
    for (source, reason) in [
        (
            "#[derive(Default)] struct S { n: i32 } fn main() { let s = S::default(7); }",
            "takes 0 arguments",
        ),
        (
            "#[derive(Default)] #[derive(Default)] struct S { n: i32 }",
            "conflicting `Default` derives",
        ),
        (
            "#[derive(Default)] struct S { n: String }",
            "needs directly spelled",
        ),
        (
            "#[derive(Default)] struct i32 { ok: bool } #[derive(Default)] struct S { n: i32 }",
            "not an unshadowed primitive",
        ),
        (
            "#[derive(Default, Clone)] struct S { n: i32 }",
            "derive generates code",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{source}: {error}");
    }
}
