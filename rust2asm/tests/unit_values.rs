use rust2asm::emit_sla;

#[test]
fn empty_unit_value_and_explicit_unit_return_share_the_zero_abi() {
    for tail in ["()", "return ();", "return ()"] {
        let source = format!("fn main() -> () {{ {tail} }}");
        let sla = emit_sla(&source).unwrap();
        assert!(sla.contains("fn main() -> i32"), "{sla}");
        assert_eq!(sla.matches("return 0;").count(), 1, "{sla}");
    }
}

#[test]
fn printed_unit_is_emitted_once_then_returns_zero() {
    for tail in [r#"println!("seen")"#, r#"return (println!("seen"));"#] {
        let source = format!("fn main() {{ {tail} }}");
        let sla = emit_sla(&source).unwrap();
        assert_eq!(sla.matches("seen").count(), 1, "{sla}");
        assert_eq!(sla.matches("return 0;").count(), 1, "{sla}");
        assert!(sla.find("seen").unwrap() < sla.find("return 0;").unwrap(), "{sla}");
        assert!(!sla.contains("return println("), "{sla}");
    }
}

#[test]
fn unit_tail_call_requires_resolved_source_unit_and_not_a_local_value() {
    let unit = emit_sla("mod mod1 { pub fn f() -> () {} } fn main() { mod1::f() }").unwrap();
    assert!(unit.contains("return mod1__f();"), "{unit}");

    for (source, message) in [
        ("fn f() -> i32 { 7 } fn main() { f() }", "E0308"),
        ("fn f() {} fn main() { let f: i32 = 7; f() }", "E0618"),
        ("fn main() { unresolved() }", "known zero-argument unit function"),
        (r#"fn main() { return made_up::println!("wrong"); }"#, "must be unqualified"),
    ] {
        let err = emit_sla(source).unwrap_err().to_string();
        assert!(err.contains(message), "{err}");
    }
}
