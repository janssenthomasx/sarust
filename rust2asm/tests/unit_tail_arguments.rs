use rust2asm::ast::{Expr, Item, Stmt};
use rust2asm::{emit_sla, parse_file};

#[test]
fn an_implicit_unit_call_keeps_the_existing_explicit_return_shape() {
    let helpers = r#"
fn left() -> i32 { println!("left"); return 4; }
fn right() -> bool { println!("right"); return true; }
fn report(a:i32, b:bool) -> () { println!("{} {}", a, b); }
"#;
    let tail = format!("{helpers}fn main() {{ report(left(), right()) }}");
    let explicit = format!("{helpers}fn main() {{ return report(left(), right()); }}");
    let discarded = format!("{helpers}fn main() {{ report(left(), right()); }}");

    let tree = parse_file(&tail).unwrap();
    let Item::Fn(main) = tree.items.last().unwrap() else {
        panic!("expected main");
    };
    let [Stmt::Return(Some(Expr::Call { func, args, .. }))] = main.body.as_slice() else {
        panic!("expected a real call under the existing unit return");
    };
    assert_eq!(func.as_ref(), &Expr::Path("report".into()));
    let [Expr::Call { func: first, .. }, Expr::Call { func: second, .. }] = args.as_slice() else {
        panic!("expected the two source argument calls");
    };
    assert_eq!(first.as_ref(), &Expr::Path("left".into()));
    assert_eq!(second.as_ref(), &Expr::Path("right".into()));

    let sla = emit_sla(&tail).unwrap();
    assert_eq!(sla, emit_sla(&explicit).unwrap());
    assert!(sla.contains("return report(left(), right());"), "{sla}");
    let discarded = emit_sla(&discarded).unwrap();
    assert!(discarded.contains("    report(left(), right());\n    return 0;"), "{discarded}");
}

#[test]
fn checked_unit_tail_resolves_its_actual_scope_and_proves_its_signature() {
    let source = r#"
mod reporter { pub fn report(n:i32) { println!("{}", n); } }
fn main() { let report:i32 = 7; reporter::report(report) }
"#;
    let sla = emit_sla(source).unwrap();
    assert!(sla.contains("return reporter__report(report);"), "{sla}");

    for (source, reason) in [
        ("fn report(n:i32) {} fn main() { let report:i32=7; report(4) }", "E0618"),
        ("fn report(a:i32,b:bool) {} fn main() { report(4, 9) }",
         "expected `bool`, found `integer literal`"),
        ("fn report(n:i32) {} fn main() { report(4,9) }", "expects 1 argument, found 2"),
        ("fn report<T>(n:T) {} fn main() { report(4) }", "known non-generic unit function"),
        ("fn main() { REPORT(4) } const REPORT:i32=7;", "known non-generic unit function"),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn the_entry_point_and_indirect_callables_keep_their_distinct_boundaries() {
    for (source, reason) in [
        ("fn relay() { main() } fn main() {}", "known zero-argument unit function"),
        ("fn report(n:i32) {} fn main() { let callback=report; callback(4) }",
         "not a local callable"),
        ("fn report(n:i32) {} fn main() { return; report(4) }",
         "scalar unit call tail after a definite exit"),
    ] {
        let error = emit_sla(source).unwrap_err().to_string();
        assert!(error.contains(reason), "{error}");
    }
}
