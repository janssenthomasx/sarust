//! Error type for rust2asm: every rejection carries a line:col span and a
//! message naming the rejected construct, so failures are loud, not silent.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub line: usize,
    pub col: usize,
}

impl fmt::Display for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}:{}", self.line, self.col)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RsaError {
    pub span: Span,
    pub message: String,
}

impl RsaError {
    pub fn new(line: usize, col: usize, message: impl Into<String>) -> Self {
        Self {
            span: Span { line, col },
            message: message.into(),
        }
    }

    /// Lowering errors carry no source span (the M0 AST keeps none);
    /// the message names the function and construct instead.
    pub fn lower(message: impl Into<String>) -> Self {
        Self {
            span: Span { line: 0, col: 0 },
            message: message.into(),
        }
    }
}

impl fmt::Display for RsaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.span.line == 0 {
            write!(f, "rust2asm: error: {}", self.message)
        } else {
            write!(f, "rust2asm: error at {}: {}", self.span, self.message)
        }
    }
}

impl std::error::Error for RsaError {}

pub type RsaResult<T> = Result<T, RsaError>;
