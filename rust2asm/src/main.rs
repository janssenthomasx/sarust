//! rust2asm CLI.
//!
//! Usage:
//!   `rust2asm <file.rsa>` — parse check only (M0).
//!   `rust2asm --emit-sla <file.rsa> <file.sla>` — lower to .sla (M1).

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 4 && args[1] == "--emit-sla" {
        let (inp, outp) = (&args[2], &args[3]);
        let src = match std::fs::read_to_string(inp) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("rust2asm: cannot read {inp}: {e}");
                return ExitCode::from(2);
            }
        };
        match rust2asm::emit_sla(&src) {
            Ok(sla) => match std::fs::write(outp, &sla) {
                Ok(()) => {
                    println!("wrote {outp} ({} bytes)", sla.len());
                    ExitCode::SUCCESS
                }
                Err(e) => {
                    eprintln!("rust2asm: cannot write {outp}: {e}");
                    ExitCode::from(2)
                }
            },
            Err(e) => {
                eprintln!("{e}");
                ExitCode::FAILURE
            }
        }
    } else if args.len() == 2 {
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
    } else {
        eprintln!("usage: rust2asm <file.rsa> | rust2asm --emit-sla <file.rsa> <file.sla>");
        ExitCode::from(2)
    }
}
