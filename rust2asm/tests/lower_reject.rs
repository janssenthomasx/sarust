//! Lowering-reject harness: every .rsa file under tests/lower_reject/
//! must PARSE (it is a valid .rsa program) but fail to LOWER, and the
//! lowering error must name the rejected construct (the file's first
//! line declares the expected substring as `// expect: <substring>`).
//! M4: assignment/borrow shapes the translator must loudly reject
//! (P07/P08, live-borrow conflicts, escapes, index borrows, ...).
//! Parse-time rejections belong in tests/reject/ instead.

use std::path::Path;

fn expected_substring(src: &str, path: &Path) -> String {
    let first = src.lines().next().unwrap_or("");
    let rest = first
        .trim()
        .strip_prefix("//")
        .unwrap_or(first)
        .trim()
        .strip_prefix("expect:")
        .unwrap_or("")
        .trim();
    assert!(
        !rest.is_empty(),
        "{}: first line must be '// expect: <substring>'",
        path.display()
    );
    rest.to_string()
}

#[test]
fn lower_reject_samples_are_loud() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("lower_reject");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("cannot read {}: {e}", dir.display()))
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|x| x == "rsa").unwrap_or(false))
        .collect();
    files.sort();
    assert!(
        !files.is_empty(),
        "no lower-reject samples found in {}",
        dir.display()
    );
    let mut failures = Vec::new();
    for path in &files {
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let expect = expected_substring(&src, path);
        match rust2asm::emit_sla(&src) {
            Ok(_) => failures.push(format!(
                "{}: lowered OK, expected loud rejection containing {:?}",
                path.display(),
                expect
            )),
            Err(e) => {
                let msg = e.to_string();
                if !msg.contains(&expect) {
                    failures.push(format!(
                        "{}: error {:?} does not contain expected {:?}",
                        path.display(),
                        msg,
                        expect
                    ));
                }
            }
        }
    }
    assert!(
        failures.is_empty(),
        "lower-reject harness failures ({} samples):\n{}",
        files.len(),
        failures.join("\n")
    );
}
