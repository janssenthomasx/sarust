use rust2asm::emit_sla;

#[test]
fn only_the_proven_return_prefix_is_emitted() {
    let sla = emit_sla(
        r#"fn main() {
            std::println!("before");
            return;
            if false { println!("not emitted"); } else {}
            println!("not emitted either");
        }"#,
    )
    .unwrap();
    assert!(sla.contains("before"), "{sla}");
    assert!(!sla.contains("not emitted"), "{sla}");
    assert_eq!(sla.matches("return 0;").count(), 1, "{sla}");
}

#[test]
fn tail_must_have_canonical_literal_provenance() {
    for source in [
        r#"fn main() { return; std::println!("still emitted"); }"#,
        r#"fn f(flag: bool) { return; if flag { println!("still emitted"); } } fn main() {}"#,
        r#"fn f(flag: bool) { if flag { return; } println!("still emitted"); } fn main() {}"#,
        r#"fn main() { return; println!("still emitted {}", 1); }"#,
    ] {
        let sla = emit_sla(source).unwrap();
        assert!(sla.contains("still emitted"), "{sla}");
    }
}

#[test]
fn full_validation_runs_before_optional_emission_elision() {
    for (source, reason) in [
        ("fn main() { return; let n: i32 = false; }", "E0308"),
        ("fn main() { return; missing(); }", "unresolved function"),
        (
            r#"fn main() { return; { println!("dead"); } }"#,
            "bare block as a statement",
        ),
    ] {
        let err = emit_sla(source).unwrap_err().to_string();
        assert!(err.contains(reason), "{err}");
    }
}
