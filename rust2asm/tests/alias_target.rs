use rust2asm::{emit_sla, parse_file};

#[test]
fn an_unused_alias_with_a_missing_target_is_not_erased() {
    let cases = [
        (
            "type Unused = Missing; fn main() {}",
            "crate::Unused",
            "Missing",
        ),
        (
            "mod child { type Unused = self::Missing; } fn main() {}",
            "crate::child::Unused",
            "self::Missing",
        ),
        (
            "mod child { type Unused = crate::Missing; } fn main() {}",
            "crate::child::Unused",
            "crate::Missing",
        ),
        (
            "type First = Second; type Second = Missing; fn main() {}",
            "crate::Second",
            "Missing",
        ),
    ];
    for (source, alias, missing) in cases {
        assert!(parse_file(source).is_ok(), "{source}");
        let err = emit_sla(source).unwrap_err().to_string();
        assert!(err.contains(&format!("type alias `{alias}`")), "{err}");
        assert!(
            err.contains(&format!("cannot find type `{missing}`")),
            "{err}"
        );
    }
}

#[test]
fn builtin_nominal_and_opaque_sdk_alias_targets_keep_existing_paths() {
    for source in [
        include_str!("alias_target/known.rsa"),
        include_str!("alias_target/ignored_sdk_binding.rsa"),
    ] {
        assert!(emit_sla(source).is_ok());
    }
}
