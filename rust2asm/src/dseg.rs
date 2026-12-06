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
