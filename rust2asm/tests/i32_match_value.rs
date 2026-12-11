use rust2asm::emit_sla;

#[test]
fn value_match_renders_a_lazy_typed_result() {
    let sla = emit_sla(
        "fn answer() -> i64 { 5 } fn main() { let code: i32 = 2;\
         let n: i64 = match code { 1 => 9, 2 => { answer() } _ => 7 };\
         println!(\"{}\", n); }",
    )
    .unwrap();
    assert!(
        sla.contains(
            "let n: i64 = (if (code == (1 as i32)) { (9 as i64) } else if (code == (2 as i32)) { (answer() as i64) } else { (7 as i64) });"
        ),
        "{sla}"
    );
}

#[test]
fn checks_unselected_arms_and_keeps_untyped_context_out() {
    for (source, diagnostic) in [
        (
            "fn main() { let n: u32 = match 1 { 1 => 3, _ => -0 }; }",
            "E0600",
        ),
        (
            "fn main() { let n: bool = match 1 { 1 => true, _ => { false; } }; }",
            "each arm must contain one value without a semicolon",
        ),
        (
            "fn main() { let n: bool = match 1 { 1 => true, _ => 3 }; }",
            "expected `bool`",
        ),
        (
            "fn main() { let n = match 1 { 1 => 3, _ => 4 }; }",
            "integer match statement arms must be blocks without tail values",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(diagnostic), "{error}");
    }
}
