use rust2asm::emit_sla;

#[test]
fn implicit_scalar_value_uses_the_same_checked_return_as_explicit_source() {
    let implicit = "fn f(x: i32) -> i32 { x + 1 }";
    let explicit = "fn f(x: i32) -> i32 { return x + 1; }";
    assert_eq!(emit_sla(implicit).unwrap(), emit_sla(explicit).unwrap());
    assert!(emit_sla(include_str!("scalar_tail/scalars.rsa")).is_ok());
}

#[test]
fn direct_if_tail_preserves_the_branch_structure() {
    let implicit = "fn f(b: bool, x: i32) -> i32 { if b { x } else { x + 1 } }";
    let explicit = "fn f(b: bool, x: i32) -> i32 { if b { return x; } else { return x + 1; } }";
    assert_eq!(emit_sla(implicit).unwrap(), emit_sla(explicit).unwrap());
    assert!(emit_sla(include_str!("scalar_tail/branches.rsa")).is_ok());
}

#[test]
fn missing_or_mismatched_results_are_rejected() {
    for (source, reason) in [
        ("fn f() -> i32 { 3; }", "E0308"),
        ("fn f() -> i32 { true }", "E0308"),
        ("fn f(b: bool) -> i32 { if b { 3 } }", "E0317"),
        (
            "fn f(b: bool) -> i32 { if b { 3 } else { 4; } }",
            "each reachable branch",
        ),
        (
            "fn f(b: bool) -> i32 { if b { 3 } else { false } }",
            "E0308",
        ),
        (
            "fn f() -> u32 { 4294967296 }",
            "literal out of range for `u32`",
        ),
    ] {
        let result = emit_sla(source).unwrap_err().to_string();
        assert!(result.contains(reason), "{source}: {result}");
    }
}

#[test]
fn discarded_branches_do_not_become_implicit_returns() {
    let source = "fn f(b: bool) -> i32 { if b { 3 } else { 4 }; 5 }";
    let err = emit_sla(source).unwrap_err().to_string();
    assert!(err.contains("only as a scalar function tail"), "{err}");
    assert!(emit_sla(include_str!("scalar_tail/explicit_control.rsa")).is_ok());
}

#[test]
fn a_tail_uses_the_alias_in_the_signature_module() {
    let sla = emit_sla(include_str!("scalar_tail/aliases.rsa")).unwrap();
    assert!(sla.contains("fn constant() -> i32"), "{sla}");
    assert!(sla.contains("fn wide__constant() -> i64"), "{sla}");
    assert!(sla.contains("fn unsigned__maximum() -> u32"), "{sla}");
    assert!(sla.contains("fn invert(x: bool) -> bool"), "{sla}");

    let wrong = "type Number = i32; mod inner { type Number = bool; fn f() -> Number { 3 } }";
    let err = emit_sla(wrong).unwrap_err().to_string();
    assert!(
        err.contains("E0308") && err.contains("expected `bool`"),
        "{err}"
    );
}

#[test]
fn implicit_tails_require_a_source_primitive_not_a_compatible_sla_spelling() {
    for (source, reason) in [
        ("type A = char; fn f() -> A { 'a' }", "same-module alias"),
        (
            "struct i32 { n: bool } type A = i32; fn f() -> A { i32 { n: true } }",
            "non-primitive or ambiguous",
        ),
        (
            "type A = i32; fn f<A>(value: A) -> A { value }",
            "generic parameter",
        ),
        (
            "type A = B; type B = A; fn f() -> A { 3 }",
            "cyclic type alias",
        ),
    ] {
        let err = emit_sla(source).unwrap_err().to_string();
        assert!(err.contains(reason), "{source}: {err}");
    }
}

#[test]
fn self_qualified_tail_aliases_use_the_exact_declaration_module() {
    let sla = emit_sla(include_str!("scalar_tail/self_alias.rsa")).unwrap();
    assert!(sla.contains("fn next(x: i32) -> i32"), "{sla}");
    assert!(sla.contains("fn wide__high() -> i64"), "{sla}");
    assert!(
        sla.contains("fn wide__flags__positive(n: i32) -> bool"),
        "{sla}"
    );
    assert!(!sla.contains("self::"), "{sla}");

    let wrong = "type N = i32; mod inner { fn f() -> self::N { 3 } }";
    let err = emit_sla(wrong).unwrap_err().to_string();
    assert!(err.contains("alias declared in this module"), "{err}");
}

#[test]
fn self_qualified_tail_does_not_gain_cross_module_or_nominal_resolution() {
    for (source, reason) in [
        (
            "struct S { n: bool } fn f() -> self::S { S { n: true } }",
            "alias declared in this module",
        ),
        (
            "struct i32 { n: bool } type A = i32; fn f() -> self::A { i32 { n: true } }",
            "non-primitive or ambiguous",
        ),
        (
            "mod m { pub(crate) type A = i32; } fn f() -> self::m::A { 3 }",
            "outside a scalar function body",
        ),
        (
            "type A = i32; fn f<T>() -> self::A { 3 }",
            "requires a non-generic function",
        ),
    ] {
        let err = emit_sla(source).unwrap_err().to_string();
        assert!(err.contains(reason), "{source}: {err}");
    }
}

#[test]
fn crate_qualified_tail_uses_the_private_root_alias_and_its_definition_scope() {
    let source = "type Width = i64; type A = Width; mod inner {
        type A = i32; type Width = bool;
        pub(crate) fn root() -> crate::A { 4294967296 }
        pub(crate) fn local() -> self::A { 3 }
    }";
    let sla = emit_sla(source).unwrap();
    assert!(sla.contains("fn inner__root() -> i64"), "{sla}");
    assert!(sla.contains("fn inner__local() -> i32"), "{sla}");

    let wrong = "type A = bool; mod inner { type A = i32; fn f() -> crate::A { 3 } }";
    let err = emit_sla(wrong).unwrap_err().to_string();
    assert!(
        err.contains("E0308") && err.contains("expected `bool`"),
        "{err}"
    );
}

#[test]
fn crate_qualified_tail_does_not_fall_back_to_a_local_or_nominal_name() {
    for (source, reason) in [
        (
            "mod inner { type A = i32; fn f() -> crate::A { 3 } }",
            "alias declared at the crate root",
        ),
        (
            "fn f() -> crate::i32 { 3 }",
            "alias declared at the crate root",
        ),
        (
            "struct i32 { n: bool } type A = i32;
             pub(crate) fn make() -> A { return i32 { n: true }; }
             mod inner { type A = i32; fn f() -> crate::A { crate::make() } }",
            "non-primitive or ambiguous",
        ),
    ] {
        let err = emit_sla(source).unwrap_err().to_string();
        assert!(err.contains(reason), "{source}: {err}");
    }
}
