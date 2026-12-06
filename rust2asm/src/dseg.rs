//! D1: CFG construction over rsa `Stmt`/`Expr` (muse 36479).
//!
//! Read-only analysis: building a `Cfg` never changes lowering output.
//! D2 consumes it for use/kill extraction, D3 for the liveness fixpoint,
//! D4 hooks it into `desugar_borrows`.
//!
//! Scope (v1, ANALYSIS-D §7 D1 row): statement-level control flow —
//! straight-line statements, `if`/`else` (incl. `else if` chains),
//! `loop` / `while` / `for` (back-edge, `break`/`continue`, `return`),
//! `match` arms with a join, nested `{ ... }` blocks flattened inline.
//! `?` (`Expr::Try`) inside a statement adds a conservative edge to the
//! function exit (it may early-return on `Err`).
//!
//! Registered v1 gaps (sound over-approximations, NOT silent accepts):
//! - Control-flow expressions in value position (`let x = if c {..} else
//!   {..};`, `match` as a value, `if` as a `match`-arm tail) are NOT
//!   split into blocks; the whole statement stays straight-line. Uses
//!   inside them are still found textually by D2's `expr_uses_name`, so
//!   liveness only loses precision, never soundness.
//! - `Try` inside a loop/branch *condition* adds no exit edge (only
//!   statement-level `Try` does); same precision-only consequence.
//! - `break`/`continue` outside any loop target the function exit (the
//!   parser/lowering rejects those shapes loudly elsewhere; the CFG
//!   stays total).
//! - Empty join blocks are kept (no block-merging pass yet); an empty
//!   list builds to its continuation block directly.

use crate::ast::{AssignTarget, Expr, Stmt};

/// A basic-block identifier: the index into `Cfg::blocks`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub usize);

/// What a CFG edge means. `Fallthrough` is the straight-line successor;
/// `Branch` is a taken/not-taken arm of `if`/`while`/`for`;
/// `BackEdge` closes a loop body to its head; `Break`/`Continue`/`Return`
/// are the matching terminators; `MatchArm` selects one `match` arm.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeKind {
    Fallthrough,
    Branch,
    BackEdge,
    Break,
    Continue,
    Return,
    MatchArm,
}

/// One basic block: straight-line statements plus its successors.
#[derive(Debug, Clone)]
pub struct Block {
    pub id: BlockId,
    pub stmts: Vec<Stmt>,
    pub succs: Vec<(BlockId, EdgeKind)>,
}

/// Control-flow graph of one function body.
#[derive(Debug, Clone)]
pub struct Cfg {
    pub blocks: Vec<Block>,
    pub entry: BlockId,
    pub exit: BlockId,
}

impl Cfg {
    /// Build the CFG of a statement list (one function body).
    /// `entry` is the first block; `exit` is the (empty) function-exit
    /// block reached by fallthrough, `return`, and `?` edges.
    pub fn build(stmts: &[Stmt]) -> Cfg {
        let mut b = Builder {
            blocks: Vec::new(),
            open: None,
            exit: BlockId(0),
        };
        let exit = b.new_block();
        b.exit = exit;
        let entry = b.build_list(stmts, (exit, EdgeKind::Fallthrough), None, None);
        Cfg {
            blocks: b.blocks,
            entry,
            exit,
        }
    }

    pub fn successors(&self, id: BlockId) -> &[(BlockId, EdgeKind)] {
        &self.blocks[id.0].succs
    }

    /// Predecessors, computed on demand (D3 needs them; no stored copy).
    pub fn predecessors(&self, id: BlockId) -> Vec<BlockId> {
        let mut preds = Vec::new();
        for b in &self.blocks {
            if b.succs.iter().any(|(s, _)| *s == id) {
                preds.push(b.id);
            }
        }
        preds
    }

    /// One line per block, for debugging and tests.
    pub fn dump(&self) -> String {
        let mut out = String::new();
        for b in &self.blocks {
            let succs: Vec<String> = b
                .succs
                .iter()
                .map(|(s, k)| format!("{}:{:?}", s.0, k))
                .collect();
            out.push_str(&format!(
                "block {}: {} stmts -> [{}]\n",
                b.id.0,
                b.stmts.len(),
                succs.join(", ")
            ));
        }
        out
    }
}

/// Innermost loop context while building: (head, exit-join).
type LoopCtx = (BlockId, BlockId);

struct Builder {
    blocks: Vec<Block>,
    /// Block currently accumulating straight-line statements, if any.
    /// Invariant: `build_list` leaves this `None` on return.
    open: Option<BlockId>,
    exit: BlockId,
}

impl Builder {
    fn new_block(&mut self) -> BlockId {
        let id = BlockId(self.blocks.len());
        self.blocks.push(Block {
            id,
            stmts: Vec::new(),
            succs: Vec::new(),
        });
        id
    }

    fn set_succs(&mut self, id: BlockId, succs: Vec<(BlockId, EdgeKind)>) {
        self.blocks[id.0].succs = succs;
    }

    /// The block straight-line statements accumulate into, creating it
    /// (and recording it as this list's entry) on first use.
    fn ensure_open(&mut self, entry: &mut Option<BlockId>) -> BlockId {
        if let Some(id) = self.open {
            return id;
        }
        let id = self.new_block();
        if entry.is_none() {
            *entry = Some(id);
        }
        self.open = Some(id);
        id
    }

    /// Close the open block with the given successors.
    fn close_open(&mut self, succs: Vec<(BlockId, EdgeKind)>) {
        if let Some(id) = self.open.take() {
            self.set_succs(id, succs);
        }
    }

    /// Build blocks for `stmts` whose fallthrough continuation is `next`.
    /// Returns the entry block of this list (`next.0` when the list is
    /// empty). `loop_ctx` is the innermost enclosing loop, if any.
    /// `open_override` makes the list's statements accumulate into an
    /// already-created block (the `loop` head) instead of a fresh one.
    fn build_list(
        &mut self,
        stmts: &[Stmt],
        next: (BlockId, EdgeKind),
        loop_ctx: Option<LoopCtx>,
        open_override: Option<BlockId>,
    ) -> BlockId {
        let mut entry: Option<BlockId> = open_override;
        if let Some(id) = open_override {
            debug_assert!(self.open.is_none());
            self.open = Some(id);
        }
        for stmt in stmts {
            match stmt {
                Stmt::Return(_) => {
                    let id = self.ensure_open(&mut entry);
                    self.blocks[id.0].stmts.push(stmt.clone());
                    let exit = self.exit;
                    self.close_open(vec![(exit, EdgeKind::Return)]);
                }
                Stmt::Break => {
                    let id = self.ensure_open(&mut entry);
                    self.blocks[id.0].stmts.push(stmt.clone());
                    let tgt = loop_ctx.map_or(self.exit, |(_, e)| e);
                    self.close_open(vec![(tgt, EdgeKind::Break)]);
                }
                Stmt::Continue => {
                    let id = self.ensure_open(&mut entry);
                    self.blocks[id.0].stmts.push(stmt.clone());
                    let tgt = loop_ctx.map_or(self.exit, |(h, _)| h);
                    self.close_open(vec![(tgt, EdgeKind::Continue)]);
                }
                Stmt::Expr(Expr::If { .. }) => self.build_if(stmt, loop_ctx, &mut entry),
                Stmt::Expr(Expr::Loop(_)) => self.build_loop(stmt, &mut entry),
                Stmt::Expr(Expr::While { .. }) => self.build_while(stmt, &mut entry),
                Stmt::Expr(Expr::For { .. }) => self.build_while(stmt, &mut entry),
                Stmt::Expr(Expr::Match { .. }) => self.build_match(stmt, loop_ctx, &mut entry),
                Stmt::Expr(Expr::Block(inner)) => {
                    let join = self.new_block();
                    let inner_entry =
                        self.build_list(inner, (join, EdgeKind::Fallthrough), loop_ctx, None);
                    if entry.is_none() {
                        entry = Some(inner_entry);
                    }
                    self.open = Some(join);
                }
                // Straight-line statement. A `?` anywhere inside may
                // early-return, so the block also edges to the exit.
                _ => {
                    let id = self.ensure_open(&mut entry);
                    self.blocks[id.0].stmts.push(stmt.clone());
                    if stmt_has_try(stmt) {
                        let join = self.new_block();
                        let exit = self.exit;
                        self.close_open(vec![
                            (join, EdgeKind::Fallthrough),
                            (exit, EdgeKind::Return),
                        ]);
                        self.open = Some(join);
                    }
                }
            }
        }
        if let Some(id) = self.open.take() {
            self.set_succs(id, vec![next]);
        }
        entry.unwrap_or(next.0)
    }

    fn build_if(
        &mut self,
        stmt: &Stmt,
        loop_ctx: Option<LoopCtx>,
        entry: &mut Option<BlockId>,
    ) {
        let (then, els) = match stmt {
            Stmt::Expr(Expr::If { then, els, .. }) => (then, els),
            _ => unreachable!(),
        };
        let join = self.new_block();
        let head = self.ensure_open(entry);
        self.blocks[head.0].stmts.push(stmt.clone());
        self.open = None;
        let then_entry = self.build_list(then, (join, EdgeKind::Fallthrough), loop_ctx, None);
        let else_entry = match els {
            Some(e) => match &**e {
                Expr::Block(stmts) => {
                    self.build_list(stmts, (join, EdgeKind::Fallthrough), loop_ctx, None)
                }
                Expr::If { .. } => {
                    let s = Stmt::Expr((**e).clone());
                    self.build_list(
                        std::slice::from_ref(&s),
                        (join, EdgeKind::Fallthrough),
                        loop_ctx,
                        None,
                    )
                }
                // Non-block `else` value: not a statement shape; flow
                // falls through to the join (v1 gap, see module docs).
                _ => join,
            },
            None => join,
        };
        self.set_succs(
            head,
            vec![
                (then_entry, EdgeKind::Branch),
                (else_entry, EdgeKind::Branch),
            ],
        );
        self.open = Some(join);
    }

    fn build_loop(&mut self, stmt: &Stmt, entry: &mut Option<BlockId>) {
        let body = match stmt {
            Stmt::Expr(Expr::Loop(body)) => body,
            _ => unreachable!(),
        };
        let head = self.new_block();
        let join = self.new_block();
        let pred = self.ensure_open(entry);
        self.blocks[pred.0].stmts.push(stmt.clone());
        self.close_open(vec![(head, EdgeKind::Fallthrough)]);
        self.build_list(
            body,
            (head, EdgeKind::BackEdge),
            Some((head, join)),
            Some(head),
        );
        self.open = Some(join);
    }

    /// Shared shape for `while` and `for`: the head block holds the
    /// statement (condition/iteration), the body back-edges to it, and
    /// the false/exhausted arm falls through to the join. (`for` lowers
    /// to an index loop with a synthesized var; the CFG shape is the
    /// same as `while`, see module docs.)
    ///
    /// Note: no outer `loop_ctx` parameter — inside the body,
    /// `break`/`continue` target this loop (innermost), so the body
    /// builds with `Some((head, join))` and shadows any outer loop.
    fn build_while(&mut self, stmt: &Stmt, entry: &mut Option<BlockId>) {
        let body = match stmt {
            Stmt::Expr(Expr::While { body, .. }) => body,
            Stmt::Expr(Expr::For { body, .. }) => body,
            _ => unreachable!(),
        };
        let join = self.new_block();
        let head = self.ensure_open(entry);
        self.blocks[head.0].stmts.push(stmt.clone());
        self.open = None;
        let body_entry = self.build_list(
            body,
            (head, EdgeKind::BackEdge),
            Some((head, join)),
            None,
        );
        self.set_succs(
            head,
            vec![
                (body_entry, EdgeKind::Branch),
                (join, EdgeKind::Branch),
            ],
        );
        self.open = Some(join);
    }

    fn build_match(
        &mut self,
        stmt: &Stmt,
        loop_ctx: Option<LoopCtx>,
        entry: &mut Option<BlockId>,
    ) {
        let arms = match stmt {
            Stmt::Expr(Expr::Match { arms, .. }) => arms,
            _ => unreachable!(),
        };
        let join = self.new_block();
        let head = self.ensure_open(entry);
        self.blocks[head.0].stmts.push(stmt.clone());
        self.open = None;
        let mut succs = Vec::new();
        for arm in arms {
            // Arm tail expressions are values, not split in v1 (see
            // module docs); arm statement lists build normally.
            let e = self.build_list(&arm.stmts, (join, EdgeKind::Fallthrough), loop_ctx, None);
            succs.push((e, EdgeKind::MatchArm));
        }
        if succs.is_empty() {
            succs.push((join, EdgeKind::Fallthrough));
        }
        self.set_succs(head, succs);
        self.open = Some(join);
    }
}

/// Does this statement contain a `?` (`Expr::Try`) anywhere?
fn stmt_has_try(s: &Stmt) -> bool {
    match s {
        Stmt::Let { init, .. } => init.as_ref().map_or(false, expr_has_try),
        Stmt::Return(e) => e.as_ref().map_or(false, expr_has_try),
        Stmt::Expr(e) => expr_has_try(e),
        Stmt::Assign { value, target } => {
            expr_has_try(value)
                || match target {
                    AssignTarget::Field { recv, .. } | AssignTarget::Index { recv, .. } => {
                        expr_has_try(recv)
                    }
                    AssignTarget::Deref(e) => expr_has_try(e),
                    AssignTarget::Path(_) => false,
                }
        }
        _ => false,
    }
}

fn expr_has_try(e: &Expr) -> bool {
    match e {
        Expr::Try(_) => true,
        Expr::Call { func, args } => {
            expr_has_try(func) || args.iter().any(expr_has_try)
        }
        Expr::MethodCall { recv, args, .. } => {
            expr_has_try(recv) || args.iter().any(expr_has_try)
        }
        Expr::Field { recv, .. }
        | Expr::Index { recv, .. }
        | Expr::Deref(recv)
        | Expr::Unary(_, recv)
        | Expr::Cast(recv, _)
        | Expr::Ref { inner: recv, .. } => expr_has_try(recv),
        Expr::Binary(_, l, r) | Expr::Range(l, r) => expr_has_try(l) || expr_has_try(r),
        Expr::Block(stmts) => stmts.iter().any(stmt_has_try),
        Expr::If { cond, then, els } => {
            expr_has_try(cond)
                || then.iter().any(stmt_has_try)
                || els.as_ref().map_or(false, |e| expr_has_try(e))
        }
        Expr::Loop(body) => body.iter().any(stmt_has_try),
        Expr::While { cond, body } => {
            expr_has_try(cond) || body.iter().any(stmt_has_try)
        }
        Expr::For { iter, body, .. } => {
            expr_has_try(iter) || body.iter().any(stmt_has_try)
        }
        Expr::Match { scrutinee, arms } => {
            expr_has_try(scrutinee)
                || arms.iter().any(|a| {
                    a.stmts.iter().any(stmt_has_try)
                        || a.tail.as_ref().map_or(false, expr_has_try)
                })
        }
        Expr::StructLit { fields, .. } => fields.iter().any(|(_, e)| expr_has_try(e)),
        Expr::BuiltinPrint { args, .. } => args.iter().any(expr_has_try),
        Expr::Tuple(es) | Expr::Array(es) => es.iter().any(expr_has_try),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::Item;
    use crate::parser::parse_source;

    fn cfg_of(src: &str) -> Cfg {
        let f = parse_source(src).expect("parse test fn");
        let body = f
            .items
            .iter()
            .find_map(|i| match i {
                Item::Fn(f) if f.name == "main" => Some(f.body.clone()),
                _ => None,
            })
            .expect("main fn");
        Cfg::build(&body)
    }

    fn succs(cfg: &Cfg, id: usize) -> Vec<(usize, EdgeKind)> {
        cfg.successors(BlockId(id))
            .iter()
            .map(|(b, k)| (b.0, *k))
            .collect()
    }

    #[test]
    fn straight_line_is_one_block_to_exit() {
        let cfg = cfg_of("fn main() { let a = 1; let b = 2; }");
        assert_eq!(cfg.blocks.len(), 2, "{}", cfg.dump());
        assert_eq!(cfg.entry, BlockId(1));
        assert_eq!(cfg.blocks[1].stmts.len(), 2);
        assert_eq!(succs(&cfg, 1), vec![(0, EdgeKind::Fallthrough)]);
        assert!(cfg.blocks[0].stmts.is_empty());
    }

    #[test]
    fn empty_body_is_just_exit() {
        let cfg = cfg_of("fn main() {}");
        assert_eq!(cfg.blocks.len(), 1, "{}", cfg.dump());
        assert_eq!(cfg.entry, cfg.exit);
    }

    #[test]
    fn return_terminates_and_rest_is_unreachable_block() {
        let cfg = cfg_of("fn main() { let a = 1; return; let b = 2; }");
        assert_eq!(cfg.blocks.len(), 3, "{}", cfg.dump());
        assert_eq!(succs(&cfg, 1), vec![(0, EdgeKind::Return)]);
        assert_eq!(succs(&cfg, 2), vec![(0, EdgeKind::Fallthrough)]);
        assert_eq!(cfg.predecessors(BlockId(0)), vec![BlockId(1), BlockId(2)]);
    }

    #[test]
    fn if_else_branches_join() {
        let cfg = cfg_of(
            "fn main() { let c = true; let mut a = 1; if c { a = 2; } else { a = 3; } let b = 4; }",
        );
        // 0 exit, 1 head [let c, let a, if], 2 join [let b],
        // 3 then [a=2], 4 else [a=3].
        assert_eq!(cfg.blocks.len(), 5, "{}", cfg.dump());
        assert_eq!(
            succs(&cfg, 1),
            vec![(3, EdgeKind::Branch), (4, EdgeKind::Branch)]
        );
        assert_eq!(succs(&cfg, 3), vec![(2, EdgeKind::Fallthrough)]);
        assert_eq!(succs(&cfg, 4), vec![(2, EdgeKind::Fallthrough)]);
        assert_eq!(succs(&cfg, 2), vec![(0, EdgeKind::Fallthrough)]);
    }

    #[test]
    fn if_without_else_falls_through_to_join() {
        let cfg = cfg_of("fn main() { let c = true; if c { let a = 1; } let b = 2; }");
        // 0 exit, 1 head [let c, if], 2 join [let b], 3 then [let a].
        assert_eq!(cfg.blocks.len(), 4, "{}", cfg.dump());
        assert_eq!(
            succs(&cfg, 1),
            vec![(3, EdgeKind::Branch), (2, EdgeKind::Branch)]
        );
        assert_eq!(succs(&cfg, 3), vec![(2, EdgeKind::Fallthrough)]);
    }

    #[test]
    fn while_back_edge_break_and_continue() {
        let cfg = cfg_of(
            "fn main() { let mut i = 0; while i < 3 { if i == 1 { break; } if i == 2 { continue; } i = i + 1; } return; }",
        );
        // 0 exit, 1 head [let i, while], 2 join [return],
        // 3 body head [if break], 4 join2 [if continue], 5 then [break],
        // 6 body head2 [if continue]... (ids assigned in build order;
        // assert the shape, not every id).
        assert_eq!(cfg.blocks.len(), 8, "{}", cfg.dump());
        // Head branches to the body and to the join.
        let head_succs = succs(&cfg, 1);
        assert_eq!(head_succs.len(), 2);
        assert!(head_succs.iter().all(|(_, k)| *k == EdgeKind::Branch));
        // Exactly one back edge, targeting the head block.
        let back: Vec<_> = cfg
            .blocks
            .iter()
            .flat_map(|b| b.succs.iter().map(move |(s, k)| (b.id.0, s.0, *k)))
            .filter(|(_, _, k)| *k == EdgeKind::BackEdge)
            .collect();
        assert_eq!(back.len(), 1, "{}", cfg.dump());
        assert_eq!(back[0].1, 1);
        // One break edge to the join (block 2), one continue to head.
        let breaks: Vec<_> = cfg
            .blocks
            .iter()
            .flat_map(|b| b.succs.iter().map(move |(s, k)| (b.id.0, s.0, *k)))
            .filter(|(_, _, k)| *k == EdgeKind::Break)
            .collect();
        assert_eq!(breaks.len(), 1, "{}", cfg.dump());
        assert_eq!(breaks[0].1, 2);
        let conts: Vec<_> = cfg
            .blocks
            .iter()
            .flat_map(|b| b.succs.iter().map(move |(s, k)| (b.id.0, s.0, *k)))
            .filter(|(_, _, k)| *k == EdgeKind::Continue)
            .collect();
        assert_eq!(conts.len(), 1, "{}", cfg.dump());
        assert_eq!(conts[0].1, 1);
        // The join holds the return and exits.
        assert_eq!(succs(&cfg, 2), vec![(0, EdgeKind::Return)]);
    }

    #[test]
    fn loop_head_is_body_entry_with_back_edge() {
        let cfg = cfg_of("fn main() { loop { if true { break; } } let b = 1; }");
        // Creation order: 0 exit, 1 head [if], 2 join [let b],
        // 3 pred [loop], 4 join2 (empty, back-edges to head),
        // 5 then [break].
        assert_eq!(cfg.blocks.len(), 6, "{}", cfg.dump());
        assert_eq!(succs(&cfg, 3), vec![(1, EdgeKind::Fallthrough)]);
        assert_eq!(
            succs(&cfg, 1),
            vec![(5, EdgeKind::Branch), (4, EdgeKind::Branch)]
        );
        assert_eq!(succs(&cfg, 4), vec![(1, EdgeKind::BackEdge)]);
        assert_eq!(succs(&cfg, 5), vec![(2, EdgeKind::Break)]);
        assert_eq!(succs(&cfg, 2), vec![(0, EdgeKind::Fallthrough)]);
    }

    #[test]
    fn for_shape_matches_while() {
        let cfg = cfg_of("fn main() { let mut s = 0; for i in 0..3 { s = s + i; } let b = 1; }");
        // 0 exit, 1 head [let s, for], 2 join [let b], 3 body [s = s+i].
        assert_eq!(cfg.blocks.len(), 4, "{}", cfg.dump());
        assert_eq!(
            succs(&cfg, 1),
            vec![(3, EdgeKind::Branch), (2, EdgeKind::Branch)]
        );
        assert_eq!(succs(&cfg, 3), vec![(1, EdgeKind::BackEdge)]);
        assert_eq!(succs(&cfg, 2), vec![(0, EdgeKind::Fallthrough)]);
    }

    #[test]
    fn match_arms_join() {
        // NOTE: a bare assignment does not parse inside a match-arm
        // block (parse_block_tail takes let/return/expr-statements
        // only; D0 finding 3b), so the arms bind with `let` here.
        let cfg = cfg_of(
            "fn main() { let mut y = 0; let x = 1; match x { Some(v) => { let z = v; }, _ => { let w = 1; }, } }",
        );
        // 0 exit, 1 head [let y, let x, match], 2 join,
        // 3 arm Some [let z], 4 arm _ [let w].
        assert_eq!(cfg.blocks.len(), 5, "{}", cfg.dump());
        assert_eq!(
            succs(&cfg, 1),
            vec![(3, EdgeKind::MatchArm), (4, EdgeKind::MatchArm)]
        );
        assert_eq!(succs(&cfg, 3), vec![(2, EdgeKind::Fallthrough)]);
        assert_eq!(succs(&cfg, 4), vec![(2, EdgeKind::Fallthrough)]);
        assert_eq!(succs(&cfg, 2), vec![(0, EdgeKind::Fallthrough)]);
    }

    #[test]
    fn nested_block_flattens_inline() {
        let cfg = cfg_of("fn main() { { let a = 1; } let b = 2; }");
        // 0 exit, 1 join [let b], 2 inner [let a].
        assert_eq!(cfg.blocks.len(), 3, "{}", cfg.dump());
        assert_eq!(succs(&cfg, 2), vec![(1, EdgeKind::Fallthrough)]);
        assert_eq!(succs(&cfg, 1), vec![(0, EdgeKind::Fallthrough)]);
    }

    #[test]
    fn try_statement_edges_to_exit() {
        let cfg = cfg_of("fn main() { let x = f()?; let y = 2; }");
        // 0 exit, 1 [let x] with fallthrough + return edges, 2 [let y].
        assert_eq!(cfg.blocks.len(), 3, "{}", cfg.dump());
        assert_eq!(
            succs(&cfg, 1),
            vec![(2, EdgeKind::Fallthrough), (0, EdgeKind::Return)]
        );
        assert_eq!(succs(&cfg, 2), vec![(0, EdgeKind::Fallthrough)]);
    }
}

// ---------- D2: use/kill extraction + generation tracking ----------
// (muse 36596; ANALYSIS-D §7 D2 row, deps D1.)
//
// For one function body (already built into a `Cfg` by D1), extract,
// per basic block and per borrow *generation*:
// * `uses` — borrow generations read in the block;
// * `kills` — borrow generations ended in the block (rebind of the
//   binding name, `!r;` release, re-`let` of the name);
// * `defs` — borrow generations created in the block (`let r = &...`,
//   `r = &...`; borrow-typed params are live at entry, not defs);
// * `writes` — places written in the block (assignments, `push` /
//   `pop` / `remove` calls, writes through a `&mut` borrow).
//
// A *generation* is one lifetime of one borrow binding name: `let r =
// &x;` starts generation 0 of `r`; `r = &y;` ends generation 0 and
// starts generation 1. Borrow-typed params are generation 0 of their
// name, live at entry. D3's fixpoint consumes these sets; D4 hooks
// them into `desugar_borrows`; D6 relaxes the conservative
// push-while-shared reject with the precise last use.
//
// Soundness rules (over-approximate, never under-approximate):
// * Names are unique per function (SLA rejects shadowing): a name has
//   one declaration, so a `let r` inside a `Block` expression is the
//   same binding `r`, scoped to that expression. D2 does not model
//   that inner scope separately; uses of `r` outside the expression
//   attribute to the same generations (in valid code there are none,
//   or they refer to an outer generation with an earlier sequence).
// * A use of a name whose current generation is unknown at that point
//   (block entry, or after a join) counts as a use of every generation
//   of that name created earlier in walk order (sequence comparison).
//   A rebind / release kills every generation of the name created
//   before it in walk order. A generation created later in walk order
//   than the kill is NOT killed (loop-carried generations: the kill in
//   an earlier-visited block does not see a generation created in a
//   later-visited block of the same loop body) — it stays live, which
//   is sound but less precise; registered gap D2-G1.
// * Statement-position control flow (`if` / `while` / `for` / `match`
//   as a statement) is split by D1: only the head part (condition /
//   iterator / scrutinee) executes in the head block; arm bodies live
//   in their own blocks. Uses in a value tail (non-block `else` value,
//   `match`-arm tail) execute in an arm, before the join, so they are
//   attributed to the JOIN block (first block reached by every arm
//   entry; the function exit if some arm diverges) — attributing them
//   to the head would let D5 release before the tail executes.
//   Kills / defs found in value tails have no block of their own:
//   they are recorded unattributed (`tail_kills` / `tail_defs`) and D3
//   must NOT treat them as kills (the borrow stays live — sound
//   over-approximation). Writes in value tails are attributed to the
//   join (conservative for conflict checks).
// * Value-position control flow (`let x = if ..`, `match` as a value,
//   `if` as a `match`-arm tail, `Block` expressions) is NOT split by
//   D1 (registered v1 gap): the whole statement stays in one block, so
//   all its effects are attributed to that block in full.
// * `push` / `pop` / `remove` (the M3 whitelist, `MUTATING_METHODS` in
//   lower.rs) and writes through a `&mut` borrow (`*m = v`, `m.a = v`,
//   `m[i] = v`, `m.push(..)`) are modeled as writes to the receiver /
//   target place, so D6 can tell a mutating call from a read. Other
//   calls that may write through a `&mut` argument (`f(&mut x)`) are
//   NOT modeled here — D8 (cross-function summaries) owns them.
// * Temp borrows (`&x` in call-argument position, `&v[i]` guard reads,
//   `for`-loop iterators over a borrow) are statement-local: they are
//   not generations and are not tracked; their inner uses still count
//   (a use of a borrow name inside a temp is a use of that borrow).
// * `&r` where `r` is itself a borrow (`&&T`) is rejected elsewhere
//   (lower.rs); `&*r` reborrows are tracked with `reborrow_of`. A
//   borrow of a field through a borrow (`&r.a`) records `reborrow_of`
//   when the root is a borrow name; otherwise the target is the
//   root-named place and D6 must resolve it conservatively.
// * Uses are found with `stmt_uses_name` / `expr_uses_name`, reused
//   from lower.rs, so the use traversal cannot drift from the pass's
//   own. Kills / defs / writes come from the structural walker below,
//   which mirrors the CFG's split: head-only for statement-position
//   control flow, full recursion inside expressions.
// * Releases are statement-granular: a use and a kill of one name in
//   the SAME statement (only via a `Block`-expression rebind, which
//   SLA's no-shadowing rule rejects) attributes the use to the
//   pre-kill generation. D5 must never emit a release after such a
//   statement for the killed generation.

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

use crate::ast::FnItem;
use crate::lower::{expr_uses_name, stmt_uses_name};

/// Identity of one borrow generation: index into `UseKill::borrows`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct BorrowId(pub usize);

/// One segment of a [`UsePlace`]: a field access or an index.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum UseSeg {
    Field(String),
    Index,
}

/// A borrow target / written place: root local + field/index segments.
/// Same overlap rule as `Place` in lower.rs (a place overlaps another
/// iff one path is a prefix of the other; index segments always
/// overlap, so two index borrows of one Vec always conflict).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct UsePlace {
    pub root: String,
    pub segs: Vec<UseSeg>,
}

impl UsePlace {
    pub fn overlaps(&self, other: &UsePlace) -> bool {
        if self.root != other.root {
            return false;
        }
        let n = self.segs.len().min(other.segs.len());
        self.segs[..n] == other.segs[..n]
    }

    pub fn display(&self) -> String {
        let mut s = self.root.clone();
        for seg in &self.segs {
            match seg {
                UseSeg::Field(f) => {
                    s.push('.');
                    s.push_str(f);
                }
                UseSeg::Index => s.push_str("[..]"),
            }
        }
        s
    }
}

/// What kind of write a [`BlockWrite`] is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WriteKind {
    /// Plain assignment to a field / index / deref place (`p.a = v`,
    /// `v[i] = v`, `*m = v`).
    Assign,
    /// Mutating Vec method call (M3 whitelist): `v.push(..)`,
    /// `v.pop()`, `v.remove(..)`.
    Push,
    Pop,
    Remove,
}

impl WriteKind {
    fn from_method(name: &str) -> Option<WriteKind> {
        match name {
            "push" => Some(WriteKind::Push),
            "pop" => Some(WriteKind::Pop),
            "remove" => Some(WriteKind::Remove),
            _ => None,
        }
    }
}

/// One write to a place inside a block.
#[derive(Debug, Clone)]
pub struct BlockWrite {
    pub place: UsePlace,
    pub kind: WriteKind,
    /// The borrow binding the write goes through, if any (`*m = v`,
    /// `m.a = v`, `m.push(..)`): the written place is that borrow's
    /// target. `None` for a direct write to a local (`x = 1`,
    /// `v.push(..)`).
    pub through_borrow: Option<String>,
    /// Index of the statement in its block; `usize::MAX` for a write
    /// attributed from a value tail (it executes in an arm, before the
    /// join — see the section docs).
    pub stmt: usize,
}

/// One borrow generation: one lifetime of one binding name.
#[derive(Debug, Clone)]
pub struct BorrowDef {
    pub id: BorrowId,
    pub name: String,
    /// Per-name generation index: 0 for the first creation (or a
    /// borrow-typed param), +1 at each rebind.
    pub gen: usize,
    pub mutable: bool,
    /// Target place, if the borrowed expression resolves to one
    /// (`&p.a` -> `p.a`; `&v[i]` -> `v[..]`). `None` for params
    /// (their target lives in the caller) and for unresolvable
    /// shapes — D3/D6 must treat those conservatively.
    pub target: Option<UsePlace>,
    /// The borrow this generation draws its target through, if any
    /// (`&*r` reborrows; `&r.a` where `r` is a borrow). Resolved by
    /// target-root membership in the borrow-name set.
    pub reborrow_of: Option<String>,
    /// Borrow-typed fn param: live at entry, never created here.
    pub param: bool,
    /// Block holding the creation statement (entry block for params;
    /// join block for `tail_defs`, with `stmt == usize::MAX`).
    pub block: BlockId,
    /// Index of the creation statement in its block (`usize::MAX`
    /// for params and tail defs).
    pub stmt: usize,
    /// Global walk-order sequence of the creation; kill/use
    /// resolution compares sequences (see `UseKill` docs).
    pub seq: u64,
}

/// Per-block use/kill/def/write sets for one [`Cfg`].
#[derive(Debug, Clone, Default)]
pub struct BlockUseKill {
    pub uses: BTreeSet<BorrowId>,
    pub kills: BTreeSet<BorrowId>,
    pub defs: Vec<BorrowId>,
    pub writes: Vec<BlockWrite>,
}

/// Use/kill extraction for one function body. Load-bearing contracts
/// for D3/D5:
/// * a use recorded for a generation is a use *at or after* that
///   generation's creation on some path — never before it (uses are
///   resolved to generations created earlier in walk order; a use
///   with no known generation attributes to every earlier generation
///   of the name);
/// * a kill recorded for a generation ends it — a later release must
///   never be placed for that generation after its kill, and a use
///   after a kill belongs to a later generation (or is unattributed);
/// * a borrow is live only at/after its def: D3 must intersect
///   liveness with def-reachability, because a use may attribute to a
///   generation on a path where an earlier creation of the same name
///   has not run (join-before-arm walk order);
/// * `tail_defs` / `tail_kills` are unattributed: D3 must NOT treat
///   them as kills (the borrow stays live) and must treat a tail def
///   as may-defined at the join.
#[derive(Debug, Clone, Default)]
pub struct UseKill {
    pub borrows: Vec<BorrowDef>,
    pub blocks: Vec<BlockUseKill>,
    /// Defs found in value tails (`match`-arm tails, non-block `else`
    /// values): no block of their own; may-defined at the join.
    pub tail_defs: Vec<BorrowDef>,
    /// Names rebound / released in value tails: not modeled as kills.
    pub tail_kills: Vec<String>,
}

impl UseKill {
    /// Analyze `cfg` for one function body. `params` are the
    /// borrow-typed parameters as (name, `&mut`?) pairs, live at entry.
    pub fn analyze(cfg: &Cfg, params: &[(String, bool)]) -> UseKill {
        let mut az = Analyzer::new(cfg, params);
        az.prepass_names();
        az.walk();
        az.finish()
    }

    /// Generations of one binding name, in creation order.
    pub fn gens_of(&self, name: &str) -> Vec<BorrowId> {
        self.borrows
            .iter()
            .filter(|b| b.name == name)
            .map(|b| b.id)
            .collect()
    }

    /// One line per borrow and per block, for debugging and tests.
    pub fn dump(&self) -> String {
        let mut out = String::new();
        for b in &self.borrows {
            out.push_str(&format!(
                "borrow {}: {} gen{} {} target={} reborrow_of={:?} param={} @block{}:{}\n",
                b.id.0,
                b.name,
                b.gen,
                if b.mutable { "&mut" } else { "&" },
                b.target
                    .as_ref()
                    .map(|t| t.display())
                    .unwrap_or_else(|| "?".to_string()),
                b.reborrow_of,
                b.param,
                b.block.0,
                if b.stmt == usize::MAX {
                    "-".to_string()
                } else {
                    b.stmt.to_string()
                },
            ));
        }
        for (i, blk) in self.blocks.iter().enumerate() {
            let uses: Vec<String> = blk.uses.iter().map(|id| id.0.to_string()).collect();
            let kills: Vec<String> = blk.kills.iter().map(|id| id.0.to_string()).collect();
            let defs: Vec<String> = blk.defs.iter().map(|id| id.0.to_string()).collect();
            let writes: Vec<String> = blk
                .writes
                .iter()
                .map(|w| {
                    format!(
                        "{}:{:?}{}",
                        w.place.display(),
                        w.kind,
                        w.through_borrow
                            .as_ref()
                            .map(|t| format!(" via {t}"))
                            .unwrap_or_default()
                    )
                })
                .collect();
            out.push_str(&format!(
                "block {i}: uses=[{}] kills=[{}] defs=[{}] writes=[{}]\n",
                uses.join(","),
                kills.join(","),
                defs.join(","),
                writes.join(",")
            ));
        }
        if !self.tail_defs.is_empty() {
            out.push_str(&format!(
                "tail_defs: {:?}\n",
                self.tail_defs.iter().map(|b| b.id.0).collect::<Vec<_>>()
            ));
        }
        if !self.tail_kills.is_empty() {
            out.push_str(&format!("tail_kills: {:?}\n", self.tail_kills));
        }
        out
    }
}

/// Borrow-typed params of a function item, as (name, `&mut`?) pairs —
/// same rule as `desugar_borrows` in lower.rs (whitespace-stripped type
/// starts with `&`; `&mut` for mutable).
pub fn param_borrows_of(f: &FnItem) -> Vec<(String, bool)> {
    f.params
        .iter()
        .filter_map(|p| {
            let t: String = p.ty.chars().filter(|c| !c.is_whitespace()).collect();
            if t.starts_with('&') {
                Some((p.name.clone(), t.starts_with("&mut")))
            } else {
                None
            }
        })
        .collect()
}

/// Where a walker effect executes: in the block holding the statement,
/// or in a value tail (an arm of the statement's control flow).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffectLoc {
    Here,
    Tail,
}

/// One structural effect found by the walker. Uses are NOT events:
/// they come from `stmt_uses_name` / `expr_uses_name` (reused from
/// lower.rs) so the use traversal cannot drift from the pass's own.
#[derive(Debug, Clone)]
enum Effect {
    Create {
        name: String,
        mutable: bool,
        target: Option<UsePlace>,
    },
    Kill {
        name: String,
    },
    Write {
        place: UsePlace,
        kind: WriteKind,
        recv_root: Option<String>,
        /// True when the write is a bare-Path assignment (`x = 1`):
        /// the written place is the local itself. Such a write to a
        /// borrow *binding* is a rebind, not a write to its target,
        /// so the analyzer drops it when the root is a borrow name
        /// (the Kill already covers it).
        path_assign: bool,
    },
}

/// The place an expression denotes, if it is a place chain
/// (Path / Field / Index / Deref). The second element is the root
/// name, for `through_borrow` resolution.
fn place_of_expr(e: &Expr) -> Option<(UsePlace, Option<String>)> {
    match e {
        Expr::Path(n) => Some((
            UsePlace {
                root: n.clone(),
                segs: Vec::new(),
            },
            Some(n.clone()),
        )),
        Expr::Field { recv, name } => {
            let (mut p, root) = place_of_expr(recv)?;
            p.segs.push(UseSeg::Field(name.clone()));
            Some((p, root))
        }
        Expr::Index { recv, .. } => {
            let (mut p, root) = place_of_expr(recv)?;
            p.segs.push(UseSeg::Index);
            Some((p, root))
        }
        Expr::Deref(inner) => place_of_expr(inner),
        _ => None,
    }
}

/// The place an assignment target denotes (`None` for a bare-Path
/// target: the binding itself is rebound, not a borrow target).
fn target_place(t: &AssignTarget) -> Option<(UsePlace, Option<String>)> {
    match t {
        AssignTarget::Path(_) => None,
        AssignTarget::Field { recv, name } => {
            let (mut p, root) = place_of_expr(recv)?;
            p.segs.push(UseSeg::Field(name.clone()));
            Some((p, root))
        }
        AssignTarget::Index { recv, .. } => {
            let (mut p, root) = place_of_expr(recv)?;
            p.segs.push(UseSeg::Index);
            Some((p, root))
        }
        AssignTarget::Deref(inner) => place_of_expr(inner),
    }
}

/// Structural effects of a statement at the top level of a CFG block.
/// Statement-position control flow is head-only (arm bodies live in
/// their own blocks); value tails are flagged `Tail`.
fn walk_stmt_top(s: &Stmt, emit: &mut dyn FnMut(Effect, EffectLoc)) {
    match s {
        Stmt::Expr(Expr::If { cond, els, .. }) => {
            walk_expr_struct(cond, emit, EffectLoc::Here);
            if let Some(els) = els {
                match &**els {
                    Expr::Block(_) | Expr::If { .. } => {}
                    tail => walk_expr_struct(tail, emit, EffectLoc::Tail),
                }
            }
        }
        Stmt::Expr(Expr::While { cond, .. }) => {
            walk_expr_struct(cond, emit, EffectLoc::Here);
        }
        Stmt::Expr(Expr::For { iter, .. }) => {
            walk_expr_struct(iter, emit, EffectLoc::Here);
        }
        Stmt::Expr(Expr::Match { scrutinee, arms }) => {
            walk_expr_struct(scrutinee, emit, EffectLoc::Here);
            for arm in arms {
                if let Some(tail) = &arm.tail {
                    walk_expr_struct(tail, emit, EffectLoc::Tail);
                }
            }
        }
        Stmt::Expr(Expr::Loop(_)) => {}
        _ => walk_stmt_full(s, emit, EffectLoc::Here),
    }
}

/// Structural effects of a statement with full recursion (used for
/// statements nested inside expressions, where D1 splits nothing).
fn walk_stmt_full(s: &Stmt, emit: &mut dyn FnMut(Effect, EffectLoc), loc: EffectLoc) {
    match s {
        Stmt::Let { name, init, .. } => {
            if let Some(init) = init {
                walk_expr_struct(init, emit, loc);
                if let Expr::Ref { mutable, inner } = init {
                    // Re-`let` ends any prior generation of this name
                    // (the Kill is a no-op for a first creation: no
                    // generation exists yet with a smaller sequence).
                    emit(Effect::Kill { name: name.clone() }, loc);
                    emit(
                        Effect::Create {
                            name: name.clone(),
                            mutable: *mutable,
                            target: place_of_expr(inner).map(|(p, _)| p),
                        },
                        loc,
                    );
                } else {
                    emit(Effect::Kill { name: name.clone() }, loc);
                }
            } else {
                emit(Effect::Kill { name: name.clone() }, loc);
            }
        }
        Stmt::Assign { target, value } => {
            walk_expr_struct(value, emit, loc);
            walk_target_struct(target, emit, loc);
            match target {
                AssignTarget::Path(n) => {
                    emit(Effect::Kill { name: n.clone() }, loc);
                    if let Expr::Ref { mutable, inner } = value {
                        emit(
                            Effect::Create {
                                name: n.clone(),
                                mutable: *mutable,
                                target: place_of_expr(inner).map(|(p, _)| p),
                            },
                            loc,
                        );
                    } else {
                        // A plain assignment to a local writes that
                        // place (`x = 1` writes `x` — the borrow
                        // target D6 checks against). If the local is
                        // a borrow binding this is a rebind instead;
                        // the analyzer drops the write then.
                        emit(
                            Effect::Write {
                                place: UsePlace {
                                    root: n.clone(),
                                    segs: Vec::new(),
                                },
                                kind: WriteKind::Assign,
                                recv_root: Some(n.clone()),
                                path_assign: true,
                            },
                            loc,
                        );
                    }
                }
                _ => {
                    if let Some((place, root)) = target_place(target) {
                        emit(
                            Effect::Write {
                                place,
                                kind: WriteKind::Assign,
                                recv_root: root,
                                path_assign: false,
                            },
                            loc,
                        );
                    }
                }
            }
        }
        Stmt::Return(Some(e)) => walk_expr_struct(e, emit, loc),
        Stmt::Release(n) => emit(Effect::Kill { name: n.clone() }, loc),
        Stmt::Expr(e) => walk_expr_struct(e, emit, loc),
        _ => {}
    }
}

/// Structural effects inside an expression (full recursion: nothing
/// inside an expression is split by D1).
fn walk_expr_struct(e: &Expr, emit: &mut dyn FnMut(Effect, EffectLoc), loc: EffectLoc) {
    match e {
        Expr::Call { func, args } => {
            walk_expr_struct(func, emit, loc);
            for a in args {
                walk_expr_struct(a, emit, loc);
            }
        }
        Expr::MethodCall { recv, name, args } => {
            walk_expr_struct(recv, emit, loc);
            for a in args {
                walk_expr_struct(a, emit, loc);
            }
            if let Some(kind) = WriteKind::from_method(name) {
                if let Some((place, root)) = place_of_expr(recv) {
                    emit(
                        Effect::Write {
                            place,
                            kind,
                            recv_root: root,
                            path_assign: false,
                        },
                        loc,
                    );
                }
            }
        }
        Expr::Field { recv, .. }
        | Expr::Deref(recv)
        | Expr::Unary(_, recv)
        | Expr::Try(recv)
        | Expr::Cast(recv, _) => walk_expr_struct(recv, emit, loc),
        Expr::Index { recv, idx } => {
            walk_expr_struct(recv, emit, loc);
            walk_expr_struct(idx, emit, loc);
        }
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            walk_expr_struct(l, emit, loc);
            walk_expr_struct(r, emit, loc);
        }
        Expr::Ref { inner, .. } => walk_expr_struct(inner, emit, loc),
        Expr::Block(stmts) => {
            for s in stmts {
                walk_stmt_full(s, emit, loc);
            }
        }
        Expr::If { cond, then, els } => {
            walk_expr_struct(cond, emit, loc);
            for s in then {
                walk_stmt_full(s, emit, loc);
            }
            if let Some(els) = els {
                walk_expr_struct(els, emit, loc);
            }
        }
        Expr::Loop(body) => {
            for s in body {
                walk_stmt_full(s, emit, loc);
            }
        }
        Expr::While { cond, body } => {
            walk_expr_struct(cond, emit, loc);
            for s in body {
                walk_stmt_full(s, emit, loc);
            }
        }
        Expr::For { iter, body, .. } => {
            walk_expr_struct(iter, emit, loc);
            for s in body {
                walk_stmt_full(s, emit, loc);
            }
        }
        Expr::Match { scrutinee, arms } => {
            walk_expr_struct(scrutinee, emit, loc);
            for arm in arms {
                for s in &arm.stmts {
                    walk_stmt_full(s, emit, loc);
                }
                if let Some(t) = &arm.tail {
                    walk_expr_struct(t, emit, loc);
                }
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                walk_expr_struct(v, emit, loc);
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                walk_expr_struct(a, emit, loc);
            }
        }
        Expr::Tuple(es) | Expr::Array(es) => {
            for x in es {
                walk_expr_struct(x, emit, loc);
            }
        }
        _ => {}
    }
}

/// Structural effects inside an assignment target's sub-expressions.
fn walk_target_struct(t: &AssignTarget, emit: &mut dyn FnMut(Effect, EffectLoc), loc: EffectLoc) {
    match t {
        AssignTarget::Path(_) => {}
        AssignTarget::Field { recv, .. } => walk_expr_struct(recv, emit, loc),
        AssignTarget::Index { recv, idx } => {
            walk_expr_struct(recv, emit, loc);
            walk_expr_struct(idx, emit, loc);
        }
        AssignTarget::Deref(inner) => walk_expr_struct(inner, emit, loc),
    }
}

/// Raw per-block sets during the walk; resolved to `BlockUseKill` at
/// the end (names -> generations by sequence).
#[derive(Default)]
struct RawBlock {
    /// (name, exact generation if known, walk sequence of the use).
    uses: Vec<(String, Option<BorrowId>, u64)>,
    /// (name, walk sequence of the kill).
    kills: Vec<(String, u64)>,
    defs: Vec<BorrowId>,
    writes: Vec<BlockWrite>,
}

struct Analyzer<'a> {
    cfg: &'a Cfg,
    borrows: Vec<BorrowDef>,
    /// name -> generations in creation order.
    name_gens: HashMap<String, Vec<BorrowId>>,
    /// name -> next generation index.
    next_gen: HashMap<String, usize>,
    /// All borrow names (params + creations), collected in a pre-pass
    /// so use detection never misses a name created later in walk
    /// order.
    borrow_names: HashSet<String>,
    blocks: Vec<RawBlock>,
    tail_defs: Vec<BorrowDef>,
    tail_kills: Vec<String>,
    join_cache: HashMap<BlockId, BlockId>,
    /// Global walk-order counter; params have seq 0, Create/Kill
    /// events take increasing values from 1.
    seq: u64,
}

impl<'a> Analyzer<'a> {
    fn new(cfg: &'a Cfg, params: &[(String, bool)]) -> Self {
        let mut az = Analyzer {
            cfg,
            borrows: Vec::new(),
            name_gens: HashMap::new(),
            next_gen: HashMap::new(),
            borrow_names: HashSet::new(),
            blocks: (0..cfg.blocks.len()).map(|_| RawBlock::default()).collect(),
            tail_defs: Vec::new(),
            tail_kills: Vec::new(),
            join_cache: HashMap::new(),
            seq: 0,
        };
        for (name, mutable) in params {
            let id = BorrowId(az.borrows.len());
            az.borrows.push(BorrowDef {
                id,
                name: name.clone(),
                gen: 0,
                mutable: *mutable,
                target: None,
                reborrow_of: None,
                param: true,
                block: cfg.entry,
                stmt: usize::MAX,
                seq: 0,
            });
            az.name_gens.entry(name.clone()).or_default().push(id);
            az.next_gen.insert(name.clone(), 1);
            az.borrow_names.insert(name.clone());
        }
        az
    }

    /// Pre-pass: collect every borrow name (params are already in).
    /// Use detection in the main walk then never misses a name whose
    /// creation sits later in walk order than its use.
    fn prepass_names(&mut self) {
        let cfg = self.cfg;
        for block in &cfg.blocks {
            for stmt in &block.stmts {
                let mut names: Vec<String> = Vec::new();
                walk_stmt_top(stmt, &mut |e, _| {
                    if let Effect::Create { name, .. } = e {
                        names.push(name);
                    }
                });
                for n in names {
                    self.borrow_names.insert(n);
                }
            }
        }
    }

    fn walk(&mut self) {
        let cfg = self.cfg;
        for b in 0..cfg.blocks.len() {
            let mut cur_gen: HashMap<String, BorrowId> = HashMap::new();
            for (i, stmt) in cfg.blocks[b].stmts.iter().enumerate() {
                self.process_stmt(BlockId(b), stmt, i, &mut cur_gen);
            }
        }
    }

    /// Borrow names used by this statement in its own block: for
    /// statement-position control flow only the head part (condition /
    /// iterator / scrutinee) — arm bodies live in their own blocks.
    fn stmt_use_names(&self, stmt: &Stmt) -> Vec<String> {
        let mut out = Vec::new();
        match stmt {
            Stmt::Expr(Expr::If { cond, .. }) => {
                for n in &self.borrow_names {
                    if expr_uses_name(cond, n) {
                        out.push(n.clone());
                    }
                }
            }
            Stmt::Expr(Expr::While { cond, .. }) => {
                for n in &self.borrow_names {
                    if expr_uses_name(cond, n) {
                        out.push(n.clone());
                    }
                }
            }
            Stmt::Expr(Expr::For { iter, .. }) => {
                for n in &self.borrow_names {
                    if expr_uses_name(iter, n) {
                        out.push(n.clone());
                    }
                }
            }
            Stmt::Expr(Expr::Match { scrutinee, .. }) => {
                for n in &self.borrow_names {
                    if expr_uses_name(scrutinee, n) {
                        out.push(n.clone());
                    }
                }
            }
            Stmt::Expr(Expr::Loop(_)) => {}
            _ => {
                for n in &self.borrow_names {
                    if stmt_uses_name(stmt, n) {
                        out.push(n.clone());
                    }
                }
            }
        }
        out
    }

    /// Borrow names used in this statement's value tails (non-block
    /// `else` value, `match`-arm tails): they execute in an arm,
    /// before the join.
    fn stmt_tail_use_names(&self, stmt: &Stmt) -> Vec<String> {
        let mut out = Vec::new();
        match stmt {
            Stmt::Expr(Expr::If { els: Some(els), .. }) => {
                if !matches!(&**els, Expr::Block(_) | Expr::If { .. }) {
                    for n in &self.borrow_names {
                        if expr_uses_name(els, n) {
                            out.push(n.clone());
                        }
                    }
                }
            }
            Stmt::Expr(Expr::Match { arms, .. }) => {
                for arm in arms {
                    if let Some(tail) = &arm.tail {
                        for n in &self.borrow_names {
                            if expr_uses_name(tail, n) {
                                out.push(n.clone());
                            }
                        }
                    }
                }
            }
            _ => {}
        }
        out
    }

    fn record_use(
        &mut self,
        block: BlockId,
        name: &str,
        cur_gen: &HashMap<String, BorrowId>,
        seq: u64,
    ) {
        let gen = cur_gen.get(name).copied();
        self.blocks[block.0]
            .uses
            .push((name.to_string(), gen, seq));
    }

    fn process_stmt(
        &mut self,
        b: BlockId,
        stmt: &Stmt,
        i: usize,
        cur_gen: &mut HashMap<String, BorrowId>,
    ) {
        // Sequence at statement start: a generation created by an
        // earlier statement has seq <= this; one created inside this
        // statement (a `Block`-expression creation) has a larger seq
        // and is excluded from this statement's uses (harmless: a
        // release is statement-granular, so it lands after the use
        // inside the statement anyway).
        let use_seq = self.seq;
        // 1. Uses in this block (entry `cur_gen`: uses belong to the
        // generation live at statement entry).
        for name in self.stmt_use_names(stmt) {
            self.record_use(b, &name, cur_gen, use_seq);
        }
        // 2. Tail uses -> join block (same entry generation: the head
        // statement itself does not rebind).
        let tail_uses = self.stmt_tail_use_names(stmt);
        if !tail_uses.is_empty() {
            let join = self.join_of(b);
            for name in &tail_uses {
                self.record_use(join, name, cur_gen, use_seq);
            }
        }
        // 3. Structural effects, in walk order.
        let mut effects: Vec<(Effect, EffectLoc)> = Vec::new();
        walk_stmt_top(stmt, &mut |e, loc| effects.push((e, loc)));
        for (effect, loc) in effects {
            match loc {
                EffectLoc::Here => self.apply_effect(b, effect, cur_gen, i),
                EffectLoc::Tail => {
                    let join = self.join_of(b);
                    self.apply_tail_effect(join, effect);
                }
            }
        }
    }

    fn next_gen(&mut self, name: &str) -> usize {
        let g = *self.next_gen.get(name).unwrap_or(&0);
        self.next_gen.insert(name.to_string(), g + 1);
        g
    }

    fn reborrow_of(&self, target: &Option<UsePlace>) -> Option<String> {
        target.as_ref().and_then(|t| {
            if self.borrow_names.contains(&t.root) {
                Some(t.root.clone())
            } else {
                None
            }
        })
    }

    fn apply_effect(
        &mut self,
        b: BlockId,
        effect: Effect,
        cur_gen: &mut HashMap<String, BorrowId>,
        i: usize,
    ) {
        match effect {
            Effect::Create {
                name,
                mutable,
                target,
            } => {
                let gen = self.next_gen(&name);
                let id = BorrowId(self.borrows.len());
                self.seq += 1;
                let reborrow_of = self.reborrow_of(&target);
                self.borrows.push(BorrowDef {
                    id,
                    name: name.clone(),
                    gen,
                    mutable,
                    target,
                    reborrow_of,
                    param: false,
                    block: b,
                    stmt: i,
                    seq: self.seq,
                });
                self.name_gens.entry(name.clone()).or_default().push(id);
                self.blocks[b.0].defs.push(id);
                cur_gen.insert(name, id);
            }
            Effect::Kill { name } => {
                self.seq += 1;
                self.blocks[b.0].kills.push((name.clone(), self.seq));
                cur_gen.remove(&name);
            }
            Effect::Write {
                place,
                kind,
                recv_root,
                path_assign,
            } => {
                // A bare-Path assignment to a borrow binding is a
                // rebind, not a write to its target; the Kill covers
                // it, so no write is recorded.
                if !(path_assign && self.borrow_names.contains(&place.root)) {
                    let through_borrow = recv_root.filter(|r| self.borrow_names.contains(r));
                    self.blocks[b.0].writes.push(BlockWrite {
                        place,
                        kind,
                        through_borrow,
                        stmt: i,
                    });
                }
            }
        }
    }

    fn apply_tail_effect(&mut self, join: BlockId, effect: Effect) {
        match effect {
            Effect::Create {
                name,
                mutable,
                target,
            } => {
                let gen = self.next_gen(&name);
                let id = BorrowId(self.borrows.len());
                self.seq += 1;
                let reborrow_of = self.reborrow_of(&target);
                let def = BorrowDef {
                    id,
                    name: name.clone(),
                    gen,
                    mutable,
                    target,
                    reborrow_of,
                    param: false,
                    block: join,
                    stmt: usize::MAX,
                    seq: self.seq,
                };
                self.borrows.push(def.clone());
                self.name_gens.entry(name.clone()).or_default().push(id);
                self.tail_defs.push(def);
            }
            Effect::Kill { name } => {
                self.seq += 1;
                self.tail_kills.push(name);
            }
            Effect::Write {
                place,
                kind,
                recv_root,
                path_assign,
            } => {
                if !(path_assign && self.borrow_names.contains(&place.root)) {
                    let through_borrow = recv_root.filter(|r| self.borrow_names.contains(r));
                    self.blocks[join.0].writes.push(BlockWrite {
                        place,
                        kind,
                        through_borrow,
                        stmt: usize::MAX,
                    });
                }
            }
        }
    }

    /// The join block of the control-flow statement in `head`: the
    /// first block reached by every arm entry (multi-source BFS,
    /// completion order); the function exit if some arm diverges.
    fn join_of(&mut self, head: BlockId) -> BlockId {
        if let Some(&j) = self.join_cache.get(&head) {
            return j;
        }
        let arms: Vec<BlockId> = self
            .cfg
            .successors(head)
            .iter()
            .map(|(b, _)| *b)
            .collect();
        let j = self.first_common_reachable(&arms);
        self.join_cache.insert(head, j);
        j
    }

    fn first_common_reachable(&self, sources: &[BlockId]) -> BlockId {
        if sources.is_empty() {
            return self.cfg.exit;
        }
        if sources.len() == 1 {
            return sources[0];
        }
        // `reached[b]` = source indices that reach b.
        let n = self.cfg.blocks.len();
        let mut reached: Vec<HashSet<usize>> = vec![HashSet::new(); n];
        let mut queue: VecDeque<(BlockId, usize)> = VecDeque::new();
        for (i, &s) in sources.iter().enumerate() {
            if reached[s.0].insert(i) {
                queue.push_back((s, i));
            }
        }
        while let Some((b, src)) = queue.pop_front() {
            if reached[b.0].len() == sources.len() {
                return b;
            }
            for (s, _) in self.cfg.successors(b) {
                if reached[s.0].insert(src) {
                    queue.push_back((*s, src));
                }
            }
        }
        self.cfg.exit
    }

    fn finish(self) -> UseKill {
        let Self {
            borrows,
            name_gens,
            blocks,
            tail_defs,
            tail_kills,
            ..
        } = self;
        let mut out_blocks: Vec<BlockUseKill> = Vec::with_capacity(blocks.len());
        for raw in blocks {
            let mut uses = BTreeSet::new();
            for (name, exact, use_seq) in raw.uses {
                match exact {
                    Some(id) => {
                        uses.insert(id);
                    }
                    None => {
                        // Unknown generation: every generation created
                        // at or before this statement (sequence <=).
                        // A generation created inside this same
                        // statement, or later in walk order, is
                        // excluded — in valid code a use before a
                        // creation refers to an outer generation.
                        if let Some(gens) = name_gens.get(&name) {
                            for &id in gens {
                                if borrows[id.0].seq <= use_seq {
                                    uses.insert(id);
                                }
                            }
                        }
                    }
                }
            }
            let mut kills = BTreeSet::new();
            for (name, kill_seq) in raw.kills {
                // A kill ends every generation created strictly
                // before it; the generation created by the same
                // statement's rebind (larger sequence) survives.
                if let Some(gens) = name_gens.get(&name) {
                    for &id in gens {
                        if borrows[id.0].seq < kill_seq {
                            kills.insert(id);
                        }
                    }
                }
            }
            out_blocks.push(BlockUseKill {
                uses,
                kills,
                defs: raw.defs,
                writes: raw.writes,
            });
        }
        UseKill {
            borrows,
            blocks: out_blocks,
            tail_defs,
            tail_kills,
        }
    }
}

// ---------- D3: backward liveness fixpoint + last-use ----------
// (muse 36674; ANALYSIS-D §7 D3 row, deps D2; §2.1, §3 option L2.)
//
// For one function body (D1 `Cfg` + D2 `UseKill`), compute may-liveness
// per borrow *generation* to a least fixpoint, and derive each
// generation's last-use blocks from it. Read-only: nothing here feeds
// back into lowering yet (D4 hooks it into `desugar_borrows`); D5
// places releases from `last_uses`, D6 reads `live_out` for the
// push-while-shared-live check.
//
// Equations (standard backward may-liveness, block granularity):
// * `live_out[b] = (∪ live_in[s] for s in succs[b]) ∩ def_out[b]`
// * `live_in[b]  = (uses[b] ∪ (live_out[b] − kills[b])) ∩ def_in[b]`
// * `def_out[b]  = def_in[b] ∪ defs[b]`
// * `def_in[b]   = seeds[b] ∪ ∪ def_out[p] for p in preds[b]`,
//   where `seeds[b]` is the borrow-typed params (at the entry block)
//   plus the `tail_defs` whose join is `b`.
//
// The `∩ def_in/def_out` is the D2-G4 contract (muse 36674): liveness
// must be intersected with def-reachability. D2 attributes a use to
// every generation created earlier in walk order, so a use may name a
// generation on a path where its creation has not run (join-before-arm
// walk order: a post-join use is walked before the arm that creates
// the generation). Without the intersection, backward propagation
// through the arm would report the generation live *before* its
// creation (e.g. live at the `if` head). With it, a generation is live
// at a point only if it may have been defined on some path reaching
// that point. The intersection is sound in the other direction too:
// def-reachability is a *may* analysis (union over predecessors, so a
// generation defined on any path reaching the block counts), and the
// backward fixpoint is the least fixpoint of the intersected
// equations, so no live generation is ever dropped — only generations
// that cannot exist at the point are removed. (A generation defined
// in a loop body is may-defined at the loop head via the back-edge,
// so loop-carried liveness still flows — see the loop tests.)
//
// D2-G3 contract: `tail_kills` are NOT kills — they are ignored
// entirely (a borrow rebound/released in a value tail stays live; the
// rebind is scoped to the arm and the outer generation survives). A
// `tail_def` is may-defined at its join block: it seeds `def_in` of
// the join (it executes in an arm, before the join, so on the arm's
// path it exists at the join's entry).
//
// Registered gaps / D4-D5 contracts:
// * D3-G1 (block granularity): a generation defined and used in the
//   same block counts as live at the block's entry when it is also
//   may-defined there (loop back-edge, or a redefinition). The
//   standard block-level equation cannot order statements inside a
//   block, so liveness is over-approximate within a block — sound,
//   less precise. Per-statement liveness would sharpen it; D5 must
//   not release before a block whose entry the table calls live.
// * D3-G2 (carried from D2-G2): a same-statement use+kill (only via a
//   `Block`-expression rebind, which SLA rejects) makes the block a
//   last-use of the killed generation; D5 must never emit a release
//   after such a statement for the killed generation (the kill — the
//   rebind — already ends it; a `!r;` there would release the *new*
//   generation).
// * D3-G3 (carried from D2-G4): a post-join use attributes to the
//   pre-rebind generation only (the arm-created generation is walked
//   later), so the old generation stays live out of the rebind arm
//   into the join. Sound over-approximation; D5 releases the old
//   generation after the join, never inside the arm.
// * D3-G4 (carried from D2-G1): a kill does not end a generation
//   created later in walk order (loop-carried); the generation stays
//   live across the back-edge. Sound, less precise.
// * D3-G5: `writes` (D2 `BlockWrite`s) do not enter the liveness
//   equations — liveness is uses/kills/defs only. Conflict checks
//   (D4/D6) combine `live_out` with `writes` themselves.
// * D3-G6 (carried from D1 v1 gap): value-position control flow is
//   not split, so all its uses/kills land in the enclosing block;
//   liveness loses precision there, never soundness.

/// Backward may-liveness over the D1 `Cfg` with the D2 `UseKill` sets,
/// per borrow generation. All sets are block-granular; see the section
/// docs for the equations and the D2-G3/D2-G4 contracts.
#[derive(Debug, Clone, Default)]
pub struct Liveness {
    /// Generations live at each block's entry (may-live, intersected
    /// with def-reachability).
    pub live_in: Vec<BTreeSet<BorrowId>>,
    /// Generations live at each block's exit.
    pub live_out: Vec<BTreeSet<BorrowId>>,
    /// Generations that may have been defined on some path reaching
    /// each block's entry (params at entry; tail defs at their join).
    pub def_in: Vec<BTreeSet<BorrowId>>,
    /// Generations that may have been defined on some path reaching
    /// each block's exit.
    pub def_out: Vec<BTreeSet<BorrowId>>,
    /// Per borrow generation (index = `BorrowId.0`): blocks where the
    /// generation is used and not live after the block — its last-use
    /// points. A generation with no use has no last uses.
    pub last_uses: Vec<Vec<BlockId>>,
}

impl Liveness {
    /// Analyze `cfg`/`uk` for one function body: forward may-def
    /// fixpoint first (G4), then the backward liveness fixpoint, then
    /// last-use derivation. Both fixpoints start from empty sets and
    /// grow monotonically to the least fixpoint; the iteration caps
    /// are the total number of (block, borrow) pairs that can be
    /// added, so a breach means a bug, not a slow convergence.
    pub fn analyze(cfg: &Cfg, uk: &UseKill) -> Liveness {
        debug_assert_eq!(
            uk.blocks.len(),
            cfg.blocks.len(),
            "D3: UseKill blocks must match Cfg blocks"
        );
        let n = cfg.blocks.len();
        let nb = uk.borrows.len();

        // Predecessors, built once from successors (O(N + E)).
        let mut preds: Vec<Vec<BlockId>> = vec![Vec::new(); n];
        for b in &cfg.blocks {
            for (s, _) in &b.succs {
                preds[s.0].push(b.id);
            }
        }

        // Defs per block: the block's own defs. Tail defs do NOT go
        // here — they seed `def_in` of their join block instead (G3).
        let mut defs: Vec<BTreeSet<BorrowId>> = vec![BTreeSet::new(); n];
        for (i, blk) in uk.blocks.iter().enumerate() {
            defs[i].extend(blk.defs.iter().copied());
        }
        // Seeds for `def_in`: borrow-typed params at the entry block,
        // tail defs at their join block (may-defined at the join).
        let mut def_seed: Vec<BTreeSet<BorrowId>> = vec![BTreeSet::new(); n];
        for b in &uk.borrows {
            if b.param {
                def_seed[cfg.entry.0].insert(b.id);
            }
        }
        for td in &uk.tail_defs {
            def_seed[td.block.0].insert(td.id);
        }

        // Forward may-def fixpoint: def_in[b] = seeds[b] ∪ ∪ def_out[p]
        // over predecessors; def_out[b] = def_in[b] ∪ defs[b].
        let mut def_in = vec![BTreeSet::new(); n];
        let mut def_out = vec![BTreeSet::new(); n];
        let mut iter = 0usize;
        loop {
            let mut changed = false;
            for b in 0..n {
                let mut new_in = def_seed[b].clone();
                for &p in &preds[b] {
                    new_in.extend(def_out[p.0].iter().copied());
                }
                if new_in != def_in[b] {
                    def_in[b] = new_in;
                    changed = true;
                }
                let mut new_out = def_in[b].clone();
                new_out.extend(defs[b].iter().copied());
                if new_out != def_out[b] {
                    def_out[b] = new_out;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            iter += 1;
            assert!(
                iter <= 2 * n * nb + 2,
                "D3: def-reachability fixpoint did not converge"
            );
        }

        // Backward liveness fixpoint (least fixpoint from empty sets),
        // intersected with def-reachability at both ends (G4).
        let mut live_in = vec![BTreeSet::new(); n];
        let mut live_out = vec![BTreeSet::new(); n];
        let mut iter = 0usize;
        loop {
            let mut changed = false;
            for b in (0..n).rev() {
                let mut new_out = BTreeSet::new();
                for (s, _) in cfg.successors(BlockId(b)) {
                    new_out.extend(live_in[s.0].iter().copied());
                }
                new_out.retain(|id| def_out[b].contains(id));
                if new_out != live_out[b] {
                    live_out[b] = new_out;
                    changed = true;
                }
                let mut new_in: BTreeSet<BorrowId> = uk.blocks[b].uses.clone();
                for id in live_out[b].iter() {
                    if !uk.blocks[b].kills.contains(id) {
                        new_in.insert(*id);
                    }
                }
                new_in.retain(|id| def_in[b].contains(id));
                if new_in != live_in[b] {
                    live_in[b] = new_in;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            iter += 1;
            assert!(
                iter <= 2 * n * nb + 2,
                "D3: liveness fixpoint did not converge"
            );
        }

        // Last uses: a block where the generation is used and not live
        // after the block. `tail_kills` play no part here — a use in a
        // block after a (tail) kill still counts (G3).
        let mut last_uses: Vec<Vec<BlockId>> = vec![Vec::new(); nb];
        for (b, blk) in uk.blocks.iter().enumerate() {
            for &id in &blk.uses {
                if !live_out[b].contains(&id) {
                    last_uses[id.0].push(BlockId(b));
                }
            }
        }

        Liveness {
            live_in,
            live_out,
            def_in,
            def_out,
            last_uses,
        }
    }

    /// Live at the block's entry.
    pub fn is_live_in(&self, block: BlockId, id: BorrowId) -> bool {
        self.live_in[block.0].contains(&id)
    }

    /// Live at the block's exit (live after the block).
    pub fn is_live_out(&self, block: BlockId, id: BorrowId) -> bool {
        self.live_out[block.0].contains(&id)
    }

    /// Alias of `is_live_out`: live after the block.
    pub fn is_live_after(&self, block: BlockId, id: BorrowId) -> bool {
        self.is_live_out(block, id)
    }

    /// Alias of `is_live_in`: live at the block's entry.
    pub fn is_live_at(&self, block: BlockId, id: BorrowId) -> bool {
        self.is_live_in(block, id)
    }

    /// Last-use blocks of a generation: blocks where it is used and
    /// not live after. Empty for a generation with no use.
    pub fn last_uses_of(&self, id: BorrowId) -> &[BlockId] {
        &self.last_uses[id.0]
    }

    /// One line per block (live/def sets) plus last uses, for
    /// debugging and tests.
    pub fn dump(&self) -> String {
        fn fmt(s: &BTreeSet<BorrowId>) -> String {
            s.iter()
                .map(|id| id.0.to_string())
                .collect::<Vec<_>>()
                .join(",")
        }
        let mut out = String::new();
        for i in 0..self.live_in.len() {
            out.push_str(&format!(
                "block {}: live_in=[{}] live_out=[{}] def_in=[{}] def_out=[{}]\n",
                i,
                fmt(&self.live_in[i]),
                fmt(&self.live_out[i]),
                fmt(&self.def_in[i]),
                fmt(&self.def_out[i]),
            ));
        }
        for (id, lus) in self.last_uses.iter().enumerate() {
            let blocks: Vec<String> = lus.iter().map(|b| b.0.to_string()).collect();
            out.push_str(&format!("last_uses: {}->[{}]\n", id, blocks.join(",")));
        }
        out
    }
}

#[cfg(test)]
mod tests_d2 {
    use super::*;
    use crate::ast::Item;
    use crate::parser::parse_source;

    fn usekill_of(src: &str, fname: &str) -> (Cfg, UseKill) {
        let f = parse_source(src).expect("parse test fn");
        let item = f
            .items
            .iter()
            .find_map(|i| match i {
                Item::Fn(f) if f.name == fname => Some(f),
                _ => None,
            })
            .expect("fn");
        let cfg = Cfg::build(&item.body);
        let params = param_borrows_of(item);
        let uk = UseKill::analyze(&cfg, &params);
        (cfg, uk)
    }

    fn uses_has(uk: &UseKill, block: usize, id: BorrowId) -> bool {
        uk.blocks[block].uses.contains(&id)
    }

    #[test]
    fn shared_borrow_use_in_block() {
        let (_cfg, uk) = usekill_of("fn main() { let mut x = 0; let r = &x; let y = *r; }", "main");
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let b = &uk.borrows[0];
        assert_eq!(b.name, "r");
        assert_eq!(b.gen, 0);
        assert!(!b.mutable);
        assert!(!b.param);
        assert_eq!(b.target.as_ref().map(|t| t.display()), Some("x".to_string()));
        assert_eq!(b.reborrow_of, None);
        // 0 exit, 1 [let x, let r, let y].
        assert_eq!(b.block, BlockId(1));
        assert!(uses_has(&uk, 1, b.id));
        assert!(uk.blocks[1].kills.is_empty());
        assert_eq!(uk.blocks[1].defs, vec![b.id]);
        assert!(uk.blocks[1].writes.is_empty());
        assert!(uk.tail_defs.is_empty() && uk.tail_kills.is_empty());
    }

    #[test]
    fn rebind_splits_generations() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let mut y = 1; let r = &x; let a = *r; r = &y; let b = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 2, "{}", uk.dump());
        let (g0, g1) = (uk.borrows[0].id, uk.borrows[1].id);
        assert_eq!(uk.borrows[0].gen, 0);
        assert_eq!(uk.borrows[1].gen, 1);
        assert_eq!(
            uk.borrows[0].target.as_ref().map(|t| t.display()),
            Some("x".to_string())
        );
        assert_eq!(
            uk.borrows[1].target.as_ref().map(|t| t.display()),
            Some("y".to_string())
        );
        // One block: both generations used, only gen0 killed (the
        // rebind's Kill precedes the new generation in sequence).
        assert!(uses_has(&uk, 1, g0));
        assert!(uses_has(&uk, 1, g1));
        assert!(uk.blocks[1].kills.contains(&g0));
        assert!(!uk.blocks[1].kills.contains(&g1));
        assert_eq!(uk.blocks[1].defs, vec![g0, g1]);
    }

    #[test]
    fn release_kills() {
        let f = parse_source("fn main() { let mut x = 0; let r = &x; let a = *r; }")
            .expect("parse test fn");
        let mut body = f
            .items
            .iter()
            .find_map(|i| match i {
                Item::Fn(f) if f.name == "main" => Some(f.body.clone()),
                _ => None,
            })
            .expect("main fn");
        body.push(Stmt::Release("r".to_string()));
        let cfg = Cfg::build(&body);
        let uk = UseKill::analyze(&cfg, &[]);
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        assert!(uses_has(&uk, 1, g0));
        assert!(uk.blocks[1].kills.contains(&g0));
    }

    #[test]
    fn branch_uses_in_arms_and_join() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let c = true; let r = &x; if c { let a = *r; } else { let b = *r; } let d = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, if], 2 join [let d], 3 then, 4 else.
        assert!(uk.blocks[1].uses.is_empty());
        assert!(uses_has(&uk, 3, g0));
        assert!(uses_has(&uk, 4, g0));
        assert!(uses_has(&uk, 2, g0));
        assert!(uk.blocks.iter().all(|b| b.kills.is_empty()));
    }

    #[test]
    fn assign_is_a_write() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let r = &x; x = 1; let y = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        assert_eq!(uk.blocks[1].writes.len(), 1, "{}", uk.dump());
        let w = &uk.blocks[1].writes[0];
        assert_eq!(w.place.display(), "x");
        assert_eq!(w.kind, WriteKind::Assign);
        assert_eq!(w.through_borrow, None);
        assert!(uses_has(&uk, 1, g0));
    }

    #[test]
    fn mutating_call_is_a_write() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut v = Vec::new(); let r = &v; v.push(1); let y = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        assert_eq!(uk.blocks[1].writes.len(), 1, "{}", uk.dump());
        let w = &uk.blocks[1].writes[0];
        assert_eq!(w.place.display(), "v");
        assert_eq!(w.kind, WriteKind::Push);
        assert_eq!(w.through_borrow, None);
        // The D6 input shape: a use of the borrow after the push.
        assert!(uses_has(&uk, 1, g0));
    }

    #[test]
    fn write_through_mut_borrow() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let m = &mut x; *m = 1; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        assert!(uk.borrows[0].mutable);
        assert_eq!(uk.blocks[1].writes.len(), 1, "{}", uk.dump());
        let w = &uk.blocks[1].writes[0];
        assert_eq!(w.place.display(), "m");
        assert_eq!(w.kind, WriteKind::Assign);
        assert_eq!(w.through_borrow.as_deref(), Some("m"));
    }

    #[test]
    fn param_borrow_live_at_entry() {
        let (_cfg, uk) = usekill_of("fn f(p: &i32) { let y = *p; }", "f");
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let b = &uk.borrows[0];
        assert_eq!(b.name, "p");
        assert_eq!(b.gen, 0);
        assert!(!b.mutable);
        assert!(b.param);
        assert_eq!(b.target, None);
        // 0 exit, 1 [let y]: the param is used there, not defined there.
        assert!(uses_has(&uk, 1, b.id));
        assert!(uk.blocks[1].defs.is_empty());
    }

    #[test]
    fn match_tail_use_goes_to_join() {
        let (cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let r = &x; let y = 1; match y { Some(v) => { *r }, _ => { 2 }, } }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, match], 2 join (both arms are tails).
        assert_eq!(cfg.blocks.len(), 3, "{}", cfg.dump());
        assert!(uk.blocks[1].uses.is_empty());
        assert!(uses_has(&uk, 2, g0));
    }

    #[test]
    fn tail_use_with_diverging_arm_goes_to_exit() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let r = &x; let y = 1; match y { Some(v) => { return; }, _ => { *r }, } }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head, 2 join, 3 return-arm: the only block both
        // arms reach is the exit, so the tail use lands there.
        assert!(uk.blocks[1].uses.is_empty());
        assert!(uses_has(&uk, 0, g0));
    }

    #[test]
    fn value_position_if_uses_found() {
        // NOTE: `parse_if` uses `parse_block` (statements only, no
        // tail), so value-position `if` branches hold statements, not
        // bare tail values. The use lives in a branch statement; the
        // whole `if` stays in block 1 (D1 v1 gap), so the use is
        // found there.
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let r = &x; let c = true; let y = if c { let z = *r; } else { let w = 0; }; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        assert!(uses_has(&uk, 1, g0));
    }

    #[test]
    fn while_body_use() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let r = &x; let mut i = 0; while i < 3 { let y = *r; i = i + 1; } }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, while], 2 join, 3 body.
        assert!(uk.blocks[1].uses.is_empty());
        assert!(uses_has(&uk, 3, g0));
        assert!(uk.blocks.iter().all(|b| b.kills.is_empty()));
    }

    #[test]
    fn reborrow_records_source() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let r = &x; let r2 = &*r; let y = *r2; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 2, "{}", uk.dump());
        let r2 = &uk.borrows[1];
        assert_eq!(r2.name, "r2");
        assert_eq!(r2.target.as_ref().map(|t| t.display()), Some("r".to_string()));
        assert_eq!(r2.reborrow_of.as_deref(), Some("r"));
        assert!(uses_has(&uk, 1, uk.borrows[0].id));
        assert!(uses_has(&uk, 1, uk.borrows[1].id));
    }

    #[test]
    fn dump_mentions_borrows() {
        let (_cfg, uk) = usekill_of("fn main() { let mut x = 0; let r = &x; let y = *r; }", "main");
        assert!(uk.dump().contains("borrow 0: r gen0"));
        assert!(uk.dump().contains("block 1: uses=[0]"));
    }
}

#[cfg(test)]
mod tests_d3 {
    use super::*;
    use crate::ast::Item;
    use crate::parser::parse_source;

    fn liveness_of(src: &str, fname: &str) -> (Cfg, UseKill, Liveness) {
        let f = parse_source(src).expect("parse test fn");
        let item = f
            .items
            .iter()
            .find_map(|i| match i {
                Item::Fn(f) if f.name == fname => Some(f),
                _ => None,
            })
            .expect("fn");
        let cfg = Cfg::build(&item.body);
        let params = param_borrows_of(item);
        let uk = UseKill::analyze(&cfg, &params);
        let lv = Liveness::analyze(&cfg, &uk);
        (cfg, uk, lv)
    }

    fn live_in(lv: &Liveness, block: usize, id: BorrowId) -> bool {
        lv.is_live_in(BlockId(block), id)
    }

    fn live_out(lv: &Liveness, block: usize, id: BorrowId) -> bool {
        lv.is_live_out(BlockId(block), id)
    }

    #[test]
    fn straight_line_last_use() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; let y = *r; let z = 0; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 [lets]: the generation is not defined at the
        // block's entry, so it is not live_in; it is used in the block
        // and not live after it, so the block is its only last use.
        assert!(!live_in(&lv, 1, g0), "{}", lv.dump());
        assert!(!live_out(&lv, 1, g0), "{}", lv.dump());
        assert_eq!(lv.last_uses_of(g0), &[BlockId(1)], "{}", lv.dump());
        assert!(!lv.is_live_at(BlockId(1), g0));
        assert!(!lv.is_live_after(BlockId(1), g0));
    }

    #[test]
    fn param_live_from_entry_to_last_use() {
        let (_cfg, uk, lv) = liveness_of("fn f(p: &i32) { let y = *p; let z = 0; }", "f");
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        assert!(uk.borrows[0].param);
        // 0 exit, 1 [lets]: a borrow-typed param is may-defined at the
        // entry, so it is live_in at the entry block and its last use
        // is that block.
        assert!(live_in(&lv, 1, g0), "{}", lv.dump());
        assert!(!live_out(&lv, 1, g0), "{}", lv.dump());
        assert_eq!(lv.last_uses_of(g0), &[BlockId(1)], "{}", lv.dump());
    }

    #[test]
    fn branch_join_last_use_is_join() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let c = true; let r = &x; if c { let a = *r; } else { let b = *r; } let d = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, if], 2 join [let d], 3 then, 4 else.
        // Used in both arms and after the join: the only last use is
        // the join; the borrow is live out of both arms and out of the
        // head, but not live at the head's entry (defined there).
        assert_eq!(lv.last_uses_of(g0), &[BlockId(2)], "{}", lv.dump());
        assert!(live_out(&lv, 3, g0), "{}", lv.dump());
        assert!(live_out(&lv, 4, g0), "{}", lv.dump());
        assert!(live_out(&lv, 1, g0), "{}", lv.dump());
        assert!(!live_in(&lv, 1, g0), "{}", lv.dump());
        assert!(live_in(&lv, 2, g0), "{}", lv.dump());
    }

    #[test]
    fn branch_one_sided_use_last_use_in_arm() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let c = true; let r = &x; if c { let a = *r; } else { let b = 0; } let d = 0; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head, 2 join [let d], 3 then [let a], 4 else.
        // Used only in the then-arm: the last use is the arm; the
        // borrow is not live in the join or out of the else-arm, but
        // it is live out of the head (via the then-arm).
        assert_eq!(lv.last_uses_of(g0), &[BlockId(3)], "{}", lv.dump());
        assert!(!live_in(&lv, 2, g0), "{}", lv.dump());
        assert!(!live_out(&lv, 4, g0), "{}", lv.dump());
        assert!(live_out(&lv, 1, g0), "{}", lv.dump());
        assert!(!live_in(&lv, 1, g0), "{}", lv.dump());
    }

    #[test]
    fn loop_back_edge_keeps_borrow_live() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; let mut i = 0; while i < 3 { let y = *r; i = i + 1; } let z = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, while], 2 join [let z], 3 body.
        // The §3.1 soundness fact: the borrow is used in the body and
        // after the loop, so it is live across the back-edge — the body
        // is NOT a last use; only the join is. The def reaches the head
        // via the back-edge, so it is live at the head's entry too.
        assert_eq!(lv.last_uses_of(g0), &[BlockId(2)], "{}", lv.dump());
        assert!(live_out(&lv, 3, g0), "{}", lv.dump());
        assert!(live_in(&lv, 3, g0), "{}", lv.dump());
        assert!(live_in(&lv, 1, g0), "{}", lv.dump());
        assert!(live_in(&lv, 2, g0), "{}", lv.dump());
    }

    #[test]
    fn loop_body_write_does_not_end_liveness() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; let mut i = 0; while i < 3 { let y = *r; x = 1; i = i + 1; } let z = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head, 2 join, 3 body [let y, x = 1, i = i+1].
        // The ANALYSIS-D §3.1 hazard shape (use-then-write in the
        // body): the borrow stays live out of the body across the
        // back-edge. D3 does not judge the conflict — D6 reads this
        // live_out fact — but the liveness must not be fooled by the
        // write. The write itself is recorded by D2.
        assert_eq!(uk.blocks[3].writes.len(), 2, "{}", uk.dump());
        assert!(
            uk.blocks[3]
                .writes
                .iter()
                .any(|w| w.place.display() == "x" && w.kind == WriteKind::Assign),
            "{}",
            uk.dump()
        );
        assert!(live_out(&lv, 3, g0), "{}", lv.dump());
        assert_eq!(lv.last_uses_of(g0), &[BlockId(2)], "{}", lv.dump());
    }

    #[test]
    fn for_loop_back_edge() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; for i in 0..3 { let y = *r; } let z = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, for], 2 join [let z], 3 body.
        // Same shape as the while test: live across the back-edge.
        assert_eq!(lv.last_uses_of(g0), &[BlockId(2)], "{}", lv.dump());
        assert!(live_out(&lv, 3, g0), "{}", lv.dump());
        assert!(live_in(&lv, 1, g0), "{}", lv.dump());
    }

    #[test]
    fn rebind_in_arm_splits_liveness() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let mut y = 1; let r = &x; let a = *r; let c = true; if c { r = &y; } else { let b = 0; } let d = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 2, "{}", uk.dump());
        let (g0, g1) = (uk.borrows[0].id, uk.borrows[1].id);
        // 0 exit, 1 head [lets, if], 2 join [let d], 3 then [r = &y],
        // 4 else [let b]. The rebind kills g0 in the then-arm; the
        // post-join use attributes to g0 only (D2-G4: the arm-created
        // generation is walked later), so g0 stays live out of the
        // rebind arm into the join (D3-G3) and its only last use is
        // the join; g1 is never used, so it has no last uses.
        assert_eq!(lv.last_uses_of(g0), &[BlockId(2)], "{}", lv.dump());
        assert!(lv.last_uses_of(g1).is_empty(), "{}", lv.dump());
        assert!(!live_in(&lv, 3, g0), "{}", lv.dump());
        assert!(live_out(&lv, 3, g0), "{}", lv.dump());
        assert!(live_in(&lv, 4, g0), "{}", lv.dump());
        assert!(!live_in(&lv, 1, g0), "{}", lv.dump());
        assert!(live_out(&lv, 1, g0), "{}", lv.dump());
    }

    #[test]
    fn def_reachability_excludes_pre_creation_liveness() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let c = true; if c { let r = &x; let a = *r; } else { let b = 0; } let d = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, if], 2 join [let d], 3 then [let r,
        // let a], 4 else. The G4 contract (muse 36674): g0 is created
        // only in the then-arm, so it must NOT be live at the head's
        // entry or exit — without the def-reachability intersection,
        // backward propagation through the arm would leak it there.
        // Its only use is in the arm, so the arm is its last use; the
        // post-join use attributes to no generation (walked before the
        // arm creates it) and keeps nothing live.
        assert_eq!(lv.last_uses_of(g0), &[BlockId(3)], "{}", lv.dump());
        assert!(!live_in(&lv, 1, g0), "{}", lv.dump());
        assert!(!live_out(&lv, 1, g0), "{}", lv.dump());
        assert!(!live_in(&lv, 3, g0), "{}", lv.dump());
        assert!(!live_in(&lv, 2, g0), "{}", lv.dump());
        assert!(uk.blocks[2].uses.is_empty(), "{}", uk.dump());
    }

    #[test]
    fn tail_kill_does_not_end_borrow() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let mut y = 1; let r = &x; let c = true; let z = 1; match z { Some(v) => { if c { let r = &y; } else { let w = 0; } }, _ => { 2 }, } let w2 = *r; }",
            "main",
        );
        // The match arm tail is an `if` expression, so the `let r`
        // inside it is a value-tail effect: a tail def (new generation)
        // plus a tail kill of the name. The fixture must really
        // produce them — otherwise this test proves nothing.
        assert_eq!(uk.borrows.len(), 2, "{}", uk.dump());
        assert_eq!(uk.tail_defs.len(), 1, "{}", uk.dump());
        assert!(uk.tail_kills.contains(&"r".to_string()), "{}", uk.dump());
        let (g0, g1) = (uk.borrows[0].id, uk.borrows[1].id);
        // 0 exit, 1 head [lets, match], 2 join [let w2]. The G3
        // contract (muse 36674): the tail kill must NOT end g0 — it
        // is live at the join's entry — and the tail def is
        // may-defined at the join, so g1 is live there too. Both
        // generations are used in the join and not live after it, so
        // the join is the last use of both.
        assert!(live_in(&lv, 2, g0), "{}", lv.dump());
        assert!(live_in(&lv, 2, g1), "{}", lv.dump());
        assert_eq!(lv.last_uses_of(g0), &[BlockId(2)], "{}", lv.dump());
        assert_eq!(lv.last_uses_of(g1), &[BlockId(2)], "{}", lv.dump());
        assert!(live_out(&lv, 1, g0), "{}", lv.dump());
        assert!(!live_in(&lv, 1, g0), "{}", lv.dump());
    }

    #[test]
    fn unused_borrow_has_no_last_use() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; let z = 0; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // Never used: nothing is live anywhere, and there is no last
        // use. D5 needs a separate rule for releasing unused borrows;
        // D3 reports the absence as-is.
        assert!(lv.last_uses_of(g0).is_empty(), "{}", lv.dump());
        assert!(!live_in(&lv, 1, g0), "{}", lv.dump());
        assert!(!live_out(&lv, 1, g0), "{}", lv.dump());
    }

    #[test]
    fn dump_mentions_liveness() {
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; let y = *r; }",
            "main",
        );
        assert!(lv.dump().contains("block 1: live_in=[] live_out=[]"));
        assert!(lv.dump().contains("last_uses: 0->[1]"));
        assert_eq!(uk.borrows.len(), 1);
    }
}
