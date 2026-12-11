use rust2asm::emit_sla;

#[test]
fn ordinary_last_use_shapes_keep_lowering() {
    let cases = [
        (
            "straight_line",
            include_str!("nll_positive/straight_line.rsa"),
        ),
        (
            "mutable_last_use",
            include_str!("nll_positive/mutable_last_use.rsa"),
        ),
        ("branch_both", include_str!("nll_positive/branch_both.rsa")),
        ("branch_one", include_str!("nll_positive/branch_one.rsa")),
        (
            "disjoint_locals",
            include_str!("nll_positive/disjoint_locals.rsa"),
        ),
        ("loop_local", include_str!("nll_positive/loop_local.rsa")),
        (
            "scalar_calls",
            include_str!("nll_positive/scalar_calls.rsa"),
        ),
        (
            "disjoint_fields",
            include_str!("nll_positive/disjoint_fields.rsa"),
        ),
    ];
    for (name, source) in cases {
        emit_sla(source).unwrap_or_else(|error| panic!("{name}: {error}"));
    }
}
