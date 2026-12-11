use rust2asm::{emit_sla, parse_source};

#[test]
fn brace_terminated_jump_has_the_same_ast_and_emits_the_same_sla() {
    for (before, jump, after) in [
        ("fn main() { if true { ", "return", " } println!(\"live\"); }"),
        ("fn f() -> i32 { ", "return 4", " } fn main() {}"),
        ("fn main() { loop { ", "break", " } }"),
        ("fn main() { while false { ", "continue", " } }"),
        (
            "enum E { A } fn f(e: E) -> i32 { match e { E::A => { ",
            "return 4",
            " }, } } fn main() {}",
        ),
    ] {
        let plain = format!("{before}{jump}{after}");
        let semicolon = format!("{before}{jump};{after}");
        assert_eq!(
            parse_source(&plain).unwrap(),
            parse_source(&semicolon).unwrap(),
            "{jump}"
        );
        assert_eq!(
            emit_sla(&plain).unwrap(),
            emit_sla(&semicolon).unwrap(),
            "{jump}"
        );
    }
}

#[test]
fn an_out_of_loop_jump_is_not_allowed_just_because_it_is_last() {
    for jump in ["break", "continue"] {
        let source = format!("fn main() {{ {jump} }}");
        let err = emit_sla(&source).unwrap_err().to_string();
        assert!(err.contains("outside a loop"), "{err}");
    }
}
