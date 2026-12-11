use rust2asm::emit_sla;

#[test]
fn explicit_zero_fill_and_the_numeric_zero_flag_lower_differently() {
    let fill = emit_sla("fn main() { println!(\"[{:0>5}]\", -12); }").unwrap();
    let flag = emit_sla("fn main() { println!(\"[{:05}]\", -12); }").unwrap();
    assert_ne!(fill, flag);
    assert!(fill.contains(", 5, 48, 1, false)"), "{fill}");
    assert!(flag.contains(", 5, 48, 1, true)"), "{flag}");
}

#[test]
fn an_independent_numeric_zero_flag_overrides_explicit_fill_and_alignment() {
    let sla = emit_sla("fn main() { println!(\"[{:*<05}]\", 12); }").unwrap();
    assert!(sla.contains(", 5, 48, 1, true)"), "{sla}");
    let text = emit_sla("fn main() { println!(\"[{:0<5}]\", \"-é\"); }").unwrap();
    assert!(
        text.contains("rsa_fmt_pad_str(view, width, fill, align, false)"),
        "{text}"
    );
}
