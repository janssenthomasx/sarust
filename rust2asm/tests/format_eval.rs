//! CLI regression for ordinary formatting (no native SA toolchain required).
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!(
            "rust2asm-format-eval-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir(&dir).expect("create test directory");
        Self(dir)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn lower(dir: &Path, filename: &str) -> Output {
    Command::new(env!("CARGO_BIN_EXE_rust2asm"))
        .current_dir(dir)
        .args(["--emit-sla", filename, "out.sla"])
        .output()
        .expect("execute rust2asm")
}

#[test]
fn lowering_evaluates_reordered_and_repeated_arguments_once() {
    let dir = Scratch::new();
    fs::write(
        dir.0.join("sample.rsa"),
        include_str!("format_eval/positive.rsa"),
    )
    .unwrap();
    let res = lower(&dir.0, "sample.rsa");
    assert!(res.status.success(), "{}", String::from_utf8_lossy(&res.stderr));
    let sla = fs::read_to_string(dir.0.join("out.sla")).unwrap();
    for n in [1, 2, 3, 4, 15, 7, 8, 9, 10, 11, 12, 13, 20, 21] {
        assert_eq!(sla.matches(&format!("tap({n})")).count(), 1, "{sla}");
    }
    assert!(sla.find("tap(1)").unwrap() < sla.find("tap(2)").unwrap(), "{sla}");
    assert!(sla.find("tap(8)").unwrap() < sla.find("tap(9)").unwrap(), "{sla}");
    assert_eq!(sla.matches("text(6)").count(), 1, "{sla}");
    assert!(sla.find("tap(12)").unwrap() < sla.find("tap(13)").unwrap(), "{sla}");
    assert!(sla.find("if false").unwrap() < sla.find("tap(10)").unwrap(), "{sla}");
    assert!(sla.find("tap(20)").unwrap() < sla.find("tap(21)").unwrap(), "{sla}");
}

#[test]
fn unused_explicit_format_argument_is_rejected_before_output() {
    let dir = Scratch::new();
    for (filename, source) in [
        ("unused.rsa", include_str!("format_eval/unused.rsa")),
        ("unused_format.rsa", include_str!("format_eval/unused_format.rsa")),
        ("unused_print.rsa", include_str!("format_eval/unused_print.rsa")),
    ] {
        fs::write(dir.0.join(filename), source).unwrap();
        let res = lower(&dir.0, filename);
        assert!(!res.status.success(), "{filename} accepted");
        let err = String::from_utf8_lossy(&res.stderr);
        assert!(err.contains("argument never used"), "{filename}: {err}");
        assert!(!dir.0.join("out.sla").exists());
    }
}
