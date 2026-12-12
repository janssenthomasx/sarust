//! rust2asm: self-developed .rsa subset parser lowering directly to SLA.
//!
//! M0: parse check only. M1: `--emit-sla` lowering lands here.
//! M2 second step: `--emit-sla` goes through the crate driver
//! (`driver::emit_sla_file`), so `mod` trees and `Cargo.toml` path
//! dependencies resolve from the entry file.

pub mod ast;
pub mod attr;
pub mod driver;
pub mod dseg;
pub mod error;
mod finite_f64;
pub mod lexer;
pub mod lower;
pub mod moveck;
pub mod parser;
pub mod typeck;

pub use ast::File;
pub use error::{RsaError, RsaResult};
pub use parser::parse_source;

/// Parse `.rsa` source text into the AST, or return a loud rejection.
pub fn parse_file(src: &str) -> RsaResult<File> {
    parse_source(src)
}

/// Lower `.rsa` source text to `.sla` source text (M1), or return a loud
/// rejection naming the construct that has no lowering yet.
pub fn emit_sla(src: &str) -> RsaResult<String> {
    lower::emit_sla(&parse_source(src)?)
}

/// Lower an entry `.rsa` file (plus its module tree and `Cargo.toml`)
/// to `.sla` source text.
pub fn emit_sla_file(entry: &std::path::Path) -> RsaResult<String> {
    driver::emit_sla_file(entry)
}
