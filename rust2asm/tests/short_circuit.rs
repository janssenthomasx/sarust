use rust2asm::emit_sla;

#[test]
fn a_literally_skipped_panic_is_not_diagnosed_but_guarded_lowering_stays() {
    let sla = emit_sla(include_str!("short_circuit/skipped_arithmetic.rsa")).unwrap();
    assert!(sla.contains("if false") && sla.contains("if true"), "{sla}");
    assert!(
        sla.contains("rsa_div_raw_i32") && sla.contains("rsa_rem_raw_i32"),
        "{sla}"
    );
}

#[test]
fn short_circuit_does_not_hide_type_errors_or_a_reachable_panic() {
    for (source, diagnostic) in [
        ("fn f() -> bool { false && 5 }", "E0308"),
        ("fn f() -> bool { true && (10 / 0 == 3) }", "divide by zero"),
        (
            "fn f() -> bool { false || (10 % 0 == 3) }",
            "divisor of zero",
        ),
        (
            "fn f() -> bool { let skipped = true || (10 % 0 == 3); true && (10 / 0 == 3) }",
            "divide by zero",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(diagnostic), "{source}: {error}");
    }
}
