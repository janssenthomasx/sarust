use rust2asm::emit_sla;

#[test]
fn scalar_result_stays_at_the_conditional_binding() {
    let sla = emit_sla(
        "fn main() { let flag: bool = true; let n: i64 = if flag { 5000000000 } else { 2 }; println!(\"{}\", n); }",
    )
    .unwrap();
    assert!(
        sla.contains("let n: i64 = (if flag { (5000000000 as i64) } else { (2 as i64) });"),
        "{sla}"
    );
}

#[test]
fn a_unit_branch_or_unproven_value_cannot_use_the_scalar_path() {
    for (source, message) in [
        (
            "fn main() { let n: i32 = if true { 3; } else { 4 }; }",
            "one value without a semicolon",
        ),
        (
            "fn main() { let n: i32 = (if true { 3; } else { 4; }); }",
            "`if` as a value lands in M2",
        ),
        (
            "fn value() -> i32 { 3 } fn main() { let value: i32 = 9; let n: i32 = if true { value() } else { 4 }; }",
            "E0618",
        ),
        (
            "struct i32 { named: bool } fn main() { let n: i32 = if true { 3 } else { 4 }; }",
            "not an unshadowed source primitive",
        ),
    ] {
        let err = emit_sla(source).unwrap_err().to_string();
        assert!(err.contains(message), "{err}");
    }
}
