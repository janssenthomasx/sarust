use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn adjacent_terminal_alias_keeps_the_source_ast_and_emits_the_known_item() {
    let definitions = r#"
fn left() -> i32 { println!("left"); return 4; }
fn right() -> i32 { println!("right"); return 9; }
fn show(a:i32, b:i32) { println!("{} {}", a, b); }
"#;
    let alias = format!("{definitions}fn main() {{ let callback=show; callback(left(), right()); }}");
    let direct = format!("{definitions}fn main() {{ show(left(), right()); }}");
    let ast = parse_file(&alias).unwrap();
    let Item::Fn(main) = ast.items.last().unwrap() else {
        panic!("expected main");
    };
    let [
        Stmt::Let { name, mutable: false, ty: None, init: Some(Expr::Path(item)) },
        Stmt::Expr(Expr::Call { func, args, .. }),
    ] = main.body.as_slice()
    else {
        panic!("the source binding and call should still be present");
    };
    assert_eq!(name, "callback");
    assert_eq!(item, "show");
    assert_eq!(func.as_ref(), &Expr::Path("callback".into()));
    assert!(matches!(args.as_slice(),
        [Expr::Call { func: left, .. }, Expr::Call { func: right, .. }]
            if left.as_ref() == &Expr::Path("left".into())
                && right.as_ref() == &Expr::Path("right".into())));

    let sla = emit_sla(&alias).unwrap();
    assert_eq!(sla, emit_sla(&direct).unwrap());
    assert!(sla.contains("    show(left(), right());\n    return 0;"), "{sla}");
    assert!(!sla.contains("callback"), "{sla}");
}

#[test]
fn the_proven_function_and_its_alias_have_their_normal_source_checks() {
    for (source, reason) in [
        (
            "fn show(n:i32) {} fn main() { let callback=show; callback(false); }",
            "expected `i32`, found `bool`",
        ),
        (
            "fn show(n:i32) {} fn main() { let callback=show; callback(7,9); }",
            "expects 1 argument, found 2",
        ),
        (
            "fn show(n:i32) {} fn main() { let show:i32=9; let callback=show; callback(7); }",
            "local function item source `show` is shadowed",
        ),
        (
            "fn show(n:i32) {} fn main() { if false { callback=show; } let callback=show; callback(7); }",
            "does not permit assignment to `callback`",
        ),
        (
            "fn show(n:i32) {} fn main() { if false { show=show; } let callback=show; callback(7); }",
            "does not permit assignment to `show`",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn no_function_pointer_or_escaping_binding_is_introduced() {
    for (source, reason) in [
        (
            "fn show(n:i32) {} fn main() { let callback:fn(i32)=show; callback(7); }",
            "has no SLA mapping",
        ),
        (
            "fn show(n:i32) {} fn main() { let callback=show; callback(7); callback(9); }",
            "unresolved function 'callback'",
        ),
        (
            "fn show(n:i32) {} fn main() { let callback=show; callback(7) }",
            "not a local callable",
        ),
        (
            "fn recurse(n:i32) { if n == 0 { return; } let callback=recurse; callback(0); } fn main() { recurse(1); }",
            "cannot call its own enclosing function",
        ),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
