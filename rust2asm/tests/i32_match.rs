use rust2asm::emit_sla;

#[test]
fn integer_statement_match_uses_ordered_checked_comparisons() {
    let sla = emit_sla(
        r#"fn main() {
            let n: i32 = 2;
            match n {
                -1 => { println!("neg"); }
                2 => { println!("two"); }
                _ => { println!("default"); }
            }
        }"#,
    )
    .unwrap();
    assert!(sla.contains("if (n == (-1 as i32))"), "{sla}");
    assert!(sla.contains("else if (n == (2 as i32))"), "{sla}");
    assert!(sla.contains("else {"), "{sla}");
    assert!(!sla.contains("match n"), "{sla}");
}

#[test]
fn coverage_and_reachability_limits_are_checked_before_output() {
    for (source, diagnostic) in [
        (
            "fn main() { let x:i32 = 1; match x { 1 => {} } }",
            "E0004",
        ),
        (
            "fn main() { let x:i32 = 1; match x { 1 => {}, 01i32 => {}, _ => {} } }",
            "duplicate integer match pattern",
        ),
        (
            "fn main() { let x:i32 = 1; match x { _ => {}, 1 => {} } }",
            "wildcard must be last",
        ),
        (
            "fn main() { let x:i32 = 1; match x { 1 => {}, _ => { let n:bool = 1; } } }",
            "expected `bool`",
        ),
    ] {
        let err = emit_sla(source).unwrap_err().to_string();
        assert!(err.contains(diagnostic), "{err}");
    }
}

#[test]
fn an_already_terminal_integer_match_has_no_synthetic_epilogue() {
    let sla = emit_sla(
        "fn f(x:i32)->i32 { match x { 1 => { return 7 }, _ => { return 3 }, } } fn main() {}",
    )
    .unwrap();
    let helper = sla.split("fn main()").next().unwrap();
    assert!(helper.contains("return 7;") && helper.contains("return 3;"), "{sla}");
    assert!(!helper.contains("return 0;"), "{sla}");
}
