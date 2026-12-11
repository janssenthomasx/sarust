//! Check the release-width and runtime-guard decisions at the CLI boundary.
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "rust2asm-numeric-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&path).expect("create scratch directory");
        Self(path)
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
        assert!(!d.0.join("case.sla").exists());
        Err(String::from_utf8_lossy(&child.stderr).into_owned())
    }
}

#[test]
fn reassignment_does_not_drop_division_or_remainder_guards() {
    for (src, helper) in [
        (
            include_str!("numeric/rebound_zero_divisor.rsa"),
            "rsa_div_raw_i32",
        ),
        (
            include_str!("numeric/rebound_zero_remainder.rsa"),
            "rsa_rem_raw_i32",
        ),
    ] {
        let sla = emit(src).unwrap();
        assert!(
            sla.contains(&format!("{helper}(numerator, divisor)")),
            "{sla}"
        );
    }
}

#[test]
fn runtime_shift_count_uses_value_width_not_count_width() {
    let sla = emit(include_str!("numeric/release_values.rsa")).unwrap();
    assert!(sla.contains("((count & 31) as i32)"), "{sla}");
    assert!(sla.contains("((count & 31) as u32)"), "{sla}");
    assert!(sla.contains("((count & 63) as i64)"), "{sla}");
}

#[test]
fn statically_invalid_literal_shift_is_rejected() {
    let reason = emit(include_str!("numeric/literal_shift_overflow.rsa")).unwrap_err();
    assert!(
        reason.contains("literal shift count 32 out of range"),
        "{reason}"
    );
}
