//! Check definition-site field typing through the public rust2asm CLI.
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rust2asm-field-types-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).expect("create scratch directory");
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn emit(src: &str) -> Result<String, String> {
    let d = Scratch::new();
    fs::write(d.0.join("case.rsa"), src).unwrap();
    let child = Command::new(env!("CARGO_BIN_EXE_rust2asm"))
        .current_dir(&d.0)
        .args(["--emit-sla", "case.rsa", "case.sla"])
        .output()
        .expect("run rust2asm CLI");
    if child.status.success() {
        Ok(fs::read_to_string(d.0.join("case.sla")).unwrap())
    } else {
        assert_eq!(child.status.code(), Some(1));
        assert!(!d.0.join("case.sla").exists());
        Err(String::from_utf8_lossy(&child.stderr).into_owned())
    }
}

#[test]
fn declared_struct_fields_reject_known_mismatches_before_output() {
    for (source, field, expected, actual) in [
        (
            include_str!("field_types/bool_named.rsa"),
            "Counter.n",
            "i32",
            "bool",
        ),
        (
            include_str!("field_types/bool_tuple.rsa"),
            "Counter.0",
            "i32",
            "bool",
        ),
        (
            include_str!("field_types/bool_update.rsa"),
            "Counter.n",
            "i32",
            "bool",
        ),
        (
            include_str!("field_types/bool_enum_field.rsa"),
            "Switch.mode",
            "crate::Mode",
            "bool",
        ),
        (
            include_str!("field_types/wrong_nominal.rsa"),
            "Envelope.item",
            "crate::a::Item",
            "crate::b::Item",
        ),
        (
            include_str!("field_types/wrong_definition_alias.rsa"),
            "Boxed.n",
            "i64",
            "bool",
        ),
    ] {
        let diagnostic = emit(source).expect_err(field);
        assert!(diagnostic.contains(field), "{diagnostic}");
        assert!(
            diagnostic.contains("E0308")
                && diagnostic.contains(&format!("expected `{expected}`"))
                && diagnostic.contains(&format!("found `{actual}`")),
            "{diagnostic}"
        );
    }
}

#[test]
fn integer_literal_is_range_checked_against_the_field_type() {
    let diagnostic = emit(include_str!("field_types/u32_literal_range.rsa")).unwrap_err();
    assert!(diagnostic.contains("Counter.n"), "{diagnostic}");
    assert!(
        diagnostic.contains("literal out of range for `u32`"),
        "{diagnostic}"
    );
}

#[test]
fn legal_named_and_tuple_fields_keep_width_and_nominal_identity() {
    let sla = emit(include_str!("field_types/positive.rsa")).unwrap();
    assert!(
        sla.contains("2147483648") && sla.contains("4294967295"),
        "{sla}"
    );
    assert!(
        sla.contains("__tuple_0") && sla.contains("struct Envelope"),
        "{sla}"
    );
}
