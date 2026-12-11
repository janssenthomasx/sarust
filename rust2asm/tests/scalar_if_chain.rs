use rust2asm::emit_sla;

#[test]
fn scalar_if_chain_keeps_every_branch_and_its_result_type() {
    let sla = emit_sla(
        "fn main() { let first: bool = false; let second: bool = true;\
         let n: i64 = if first { 1 } else if second { 5000000000 } else { 2 };\
         println!(\"{}\", n); }",
    )
    .unwrap();
    assert!(
        sla.contains(
            "let n: i64 = (if first { (1 as i64) } else if second { (5000000000 as i64) } else { (2 as i64) });"
        ),
        "{sla}"
    );
}

#[test]
fn validates_later_conditions_and_values_before_lowering() {
    for (src, reason) in [
        (
            "fn main() { let n: u32 = if true { 3 } else if false { -0 } else { 5 }; }",
            "E0600",
        ),
        (
            "fn main() { let n: i32 = if true { 3 } else if 1 { 4 } else { 5 }; }",
            "expected `bool`",
        ),
        (
            "fn main() { let n: i32 = if true { 3 } else if false { 4 }; }",
            "needs an explicit `else { value }`",
        ),
    ] {
        let error = emit_sla(src).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
