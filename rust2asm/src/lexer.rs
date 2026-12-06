//! rust2asm lexer: .rsa source -> tokens with line/col spans.
//! M0 scope: identifiers, integer/float/string/char literals, punctuation.
//! Keywords are lexed as idents and decided by the parser. Lifetimes are a
//! distinct token so the parser can reject them loudly (explicit lifetimes
//! are out of the v1 subset, PLAN.md §1).

use crate::error::{RsaError, RsaResult};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Tok {
    Ident(String),
    IntLit(String),
    FloatLit(String),
    StrLit(String),
    CharLit(String),
    Lifetime(String),
    Punct(String),
    Eof,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub tok: Tok,
    pub line: usize,
    pub col: usize,
}

impl Token {
    pub fn describe(&self) -> String {
        match &self.tok {
            Tok::Ident(s) => format!("identifier '{s}'"),
            Tok::IntLit(s) => format!("integer literal '{s}'"),
            Tok::FloatLit(s) => format!("float literal '{s}'"),
            Tok::StrLit(s) => format!("string literal \"{s}\""),
            Tok::CharLit(s) => format!("char literal '{s}'"),
            Tok::Lifetime(s) => format!("lifetime '{s}'"),
            Tok::Punct(s) => format!("'{s}'"),
            Tok::Eof => "end of file".to_string(),
        }
    }
}

const MULTI_PUNCT: &[&str] = &[
    "...", "..=", "::", "->", "=>", "==", "!=", "<=", ">=", "&&", "||", "<<=", ">>=", "<<", ">>",
    "+=", "-=", "*=", "/=", "%=", "&=", "|=", "^=", "..",
];

pub fn lex(src: &str) -> RsaResult<Vec<Token>> {
    let chars: Vec<char> = src.chars().collect();
    let mut toks = Vec::new();
    let mut i = 0usize;
    let mut line = 1usize;
    let mut col = 1usize;
    while i < chars.len() {
        let c = chars[i];
        let (l, cc) = (line, col);
        match c {
            '\n' => {
                line += 1;
                col = 1;
                i += 1;
            }
            c if c.is_whitespace() => {
                col += 1;
                i += 1;
            }
            '/' if i + 1 < chars.len() && chars[i + 1] == '/' => {
                while i < chars.len() && chars[i] != '\n' {
                    i += 1;
                    col += 1;
                }
            }
            '/' if i + 1 < chars.len() && chars[i + 1] == '*' => {
                i += 2;
                col += 2;
                let mut closed = false;
                while i < chars.len() {
                    if chars[i] == '*' && i + 1 < chars.len() && chars[i + 1] == '/' {
                        i += 2;
                        col += 2;
                        closed = true;
                        break;
                    }
                    if chars[i] == '\n' {
                        line += 1;
                        col = 1;
                    } else {
                        col += 1;
                    }
                    i += 1;
                }
                if !closed {
                    return Err(RsaError::new(l, cc, "unterminated block comment"));
                }
            }
            '"' => {
                let mut s = String::new();
                i += 1;
                col += 1;
                let mut closed = false;
                while i < chars.len() {
                    let ch = chars[i];
                    if ch == '\\' && i + 1 < chars.len() {
                        s.push(ch);
                        s.push(chars[i + 1]);
                        i += 2;
                        col += 2;
                        continue;
                    }
                    if ch == '"' {
                        i += 1;
                        col += 1;
                        closed = true;
                        break;
                    }
                    if ch == '\n' {
                        return Err(RsaError::new(l, cc, "unterminated string literal"));
                    }
                    s.push(ch);
                    i += 1;
                    col += 1;
                }
                if !closed {
                    return Err(RsaError::new(l, cc, "unterminated string literal"));
                }
                toks.push(Token {
                    tok: Tok::StrLit(s),
                    line: l,
                    col: cc,
                });
            }
            '\'' => {
                // char literal 'x' / escape, otherwise a lifetime 'name
                if i + 2 < chars.len() && chars[i + 2] == '\'' && chars[i + 1] != '\\' {
                    let s: String = chars[i + 1..i + 2].iter().collect();
                    toks.push(Token {
                        tok: Tok::CharLit(s),
                        line: l,
                        col: cc,
                    });
                    i += 3;
                    col += 3;
                } else if i + 2 < chars.len() && chars[i + 1] == '\\' {
                    let mut j = i + 2;
                    while j < chars.len() && chars[j] != '\'' && chars[j] != '\n' {
                        j += 1;
                    }
                    if j < chars.len() && chars[j] == '\'' {
                        let s: String = chars[i + 1..j].iter().collect();
                        toks.push(Token {
                            tok: Tok::CharLit(s),
                            line: l,
                            col: cc,
                        });
                        col += j - i + 1;
                        i = j + 1;
                    } else {
                        return Err(RsaError::new(l, cc, "unterminated char literal"));
                    }
                } else {
                    let mut j = i + 1;
                    if j < chars.len() && (chars[j].is_ascii_alphabetic() || chars[j] == '_') {
                        while j < chars.len()
                            && (chars[j].is_ascii_alphanumeric() || chars[j] == '_')
                        {
                            j += 1;
                        }
                        let s: String = chars[i + 1..j].iter().collect();
                        toks.push(Token {
                            tok: Tok::Lifetime(s),
                            line: l,
                            col: cc,
                        });
                        col += j - i;
                        i = j;
                    } else {
                        return Err(RsaError::new(l, cc, "unexpected character '''"));
                    }
                }
            }
            c if c.is_ascii_digit() => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let mut is_float = false;
                // Desugar batch (muse 35798): a number directly after
                // a `.` punct is a tuple field index (`s.0`, `o.0.0`),
                // never a float literal -- the `.` already belongs to
                // the field access, so `0.0` must lex as `0` `.` `0`.
                let after_dot =
                    matches!(toks.last(), Some(t) if matches!(&t.tok, Tok::Punct(s) if s == "."));
                if !after_dot
                    && i < chars.len()
                    && chars[i] == '.'
                    && i + 1 < chars.len()
                    && chars[i + 1].is_ascii_digit()
                {
                    is_float = true;
                    i += 1;
                    while i < chars.len()
                        && (chars[i].is_ascii_alphanumeric() || chars[i] == '_')
                    {
                        i += 1;
                    }
                }
                let s: String = chars[start..i].iter().collect();
                col += i - start;
                if is_float {
                    toks.push(Token {
                        tok: Tok::FloatLit(s),
                        line: l,
                        col: cc,
                    });
                } else {
                    toks.push(Token {
                        tok: Tok::IntLit(s),
                        line: l,
                        col: cc,
                    });
                }
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start = i;
                while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                col += i - start;
                toks.push(Token {
                    tok: Tok::Ident(s),
                    line: l,
                    col: cc,
                });
            }
            _ => {
                let rest: String = chars[i..].iter().take(3).collect();
                let mut matched: Option<&str> = None;
                for p in MULTI_PUNCT {
                    if rest.starts_with(p) {
                        matched = Some(p);
                        break;
                    }
                }
                if let Some(p) = matched {
                    toks.push(Token {
                        tok: Tok::Punct(p.to_string()),
                        line: l,
                        col: cc,
                    });
                    i += p.len();
                    col += p.len();
                } else {
                    toks.push(Token {
                        tok: Tok::Punct(c.to_string()),
                        line: l,
                        col: cc,
                    });
                    i += 1;
                    col += 1;
                }
            }
        }
    }
    toks.push(Token {
        tok: Tok::Eof,
        line,
        col,
    });
    Ok(toks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_minimal_main() {
        let toks = lex("fn main() { println!(\"hi\"); }").unwrap();
        let kinds: Vec<String> = toks
            .iter()
            .map(|t| match &t.tok {
                Tok::Ident(s) => format!("id:{s}"),
                Tok::Punct(s) => format!("p:{s}"),
                Tok::StrLit(s) => format!("str:{s}"),
                _ => "?".to_string(),
            })
            .collect();
        assert_eq!(
            kinds,
            vec![
                "id:fn", "id:main", "p:(", "p:)", "p:{", "id:println", "p:!", "p:(",
                "str:hi", "p:)", "p:;", "p:}", "?",
            ]
        );
    }

    #[test]
    fn lexes_lifetime_and_float_distinctly() {
        let toks = lex("fn f<'a>(x: i32) { let y = 1.5; }").unwrap();
        assert!(toks.iter().any(|t| matches!(&t.tok, Tok::Lifetime(s) if s == "a")));
        assert!(toks
            .iter()
            .any(|t| matches!(&t.tok, Tok::FloatLit(s) if s == "1.5")));
    }

    #[test]
    fn lexes_tuple_index_after_dot_as_int() {
        // Desugar batch (muse 35798): `o.0.0` lexes as `o` `.` `0`
        // `.` `0` (tuple field chain), while a standalone `1.5` is
        // still one float literal.
        let toks = lex("let a = o.0.0; let b = 1.5;").unwrap();
        let ints: Vec<&str> = toks
            .iter()
            .filter_map(|t| match &t.tok {
                Tok::IntLit(s) if s == "0" => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(ints.len(), 2, "{toks:?}");
        assert!(toks
            .iter()
            .any(|t| matches!(&t.tok, Tok::FloatLit(s) if s == "1.5")));
    }

    #[test]
    fn lexes_shift_assign_ops() {
        let toks = lex("x <<= 2; y >>= 3; z += 1;").unwrap();
        let puncts: Vec<&str> = toks
            .iter()
            .filter_map(|t| match &t.tok {
                Tok::Punct(s) => Some(s.as_str()),
                _ => None,
            })
            .collect();
        assert_eq!(puncts, vec!["<<=", ";", ">>=", ";", "+=", ";"]);
    }
}
