//! Positive check: every .rsa file under tests/e2e/ must parse inside the
//! v1 subset (M0 checks parsing only; full lowering + run lands in M1).

use std::path::Path;

#[test]
fn e2e_samples_parse() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("e2e");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "rsa").unwrap_or(false))
        .collect();
    files.sort();
    assert!(
        !files.is_empty(),
        "no e2e samples found in {}",
        dir.display()
    );
    let mut failures = Vec::new();
    for path in &files {
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        if let Err(e) = rust2asm::parse_file(&src) {
            failures.push(format!("{}: {e}", path.display()));
        }
    }
    assert!(
        failures.is_empty(),
        "e2e samples that failed to parse:\n{}",
        failures.join("\n")
    );
}
