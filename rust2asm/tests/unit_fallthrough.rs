use rust2asm::emit_sla;

#[test]
fn unit_if_can_fall_through_to_zero_exit() {
    for signature in ["fn main()", "fn main() -> ()"] {
        let source = format!("{signature} {{ if true {{}} else {{}} }}");
        let sla = emit_sla(&source).unwrap();
        assert!(sla.contains("fn main() -> i32"), "{sla}");
        assert!(sla.contains("};\n    return 0;\n}"), "{sla}");
        assert_eq!(sla.matches("return 0;").count(), 1, "{sla}");
    }
}

#[test]
fn exhaustive_return_keeps_only_the_original_branch_returns() {
    let sla = emit_sla("fn main() { if true { return; } else { return; } }").unwrap();
    assert_eq!(sla.matches("return 0;").count(), 2, "{sla}");
    assert!(!sla.contains("};\n    return 0;\n}"), "{sla}");
}

#[test]
fn zero_exit_never_replaces_source_type_checks() {
    for (source, diagnostic) in [
        ("fn main() -> () { if true { return 7; } else {} }", "E0308"),
        ("fn main(flag: bool) { if flag {} else {} }", "E0580"),
        ("fn f() -> i32 { if true {} else {} } fn main() {}", "E0308"),
    ] {
        let err = emit_sla(source).unwrap_err();
        assert!(err.to_string().contains(diagnostic), "{err}");
    }
}
