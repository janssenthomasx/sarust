//! rust2asm CLI (M0: parse check only).
//!
//! Usage: `rust2asm <file.rsa>` — exits 0 when the file parses inside the
//! v1 subset, 1 with a loud rejection naming the construct otherwise.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 2 {
        eprintln!("usage: rust2asm <file.rsa>   (M0: parse check only)");
        return ExitCode::from(2);
    }
    let path = &args[1];
    let src = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("rust2asm: cannot read {path}: {e}");
            return ExitCode::from(2);
        }
    };
    match rust2asm::parse_file(&src) {
        Ok(f) => {
            println!("ok: {path} parses ({} items)", f.items.len());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}
