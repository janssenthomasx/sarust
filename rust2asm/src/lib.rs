//! rust2asm: self-developed .rsa subset parser lowering directly to SLA.
//!
//! M0: parse check only. `--emit-sla` and the lowering land in M1.

pub mod ast;
pub mod error;
pub mod lexer;
pub mod parser;

pub use ast::File;
pub use error::{RsaError, RsaResult};
pub use parser::parse_source;

/// Parse `.rsa` source text into the AST, or return a loud rejection.
pub fn parse_file(src: &str) -> RsaResult<File> {
    parse_source(src)
}
