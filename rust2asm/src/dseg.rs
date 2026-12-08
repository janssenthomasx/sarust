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

/// A statement-list identifier: one `build_list` call in the CFG
/// builder (D4). The top-level function body is list 0; nested lists
/// (arms, bodies, block expressions) take fresh ids in build order.
/// D4 keys the pass-side list map on this id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ListId(pub usize);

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
    /// (list, index-in-list) -> (block, stmt-in-block): where each
    /// statement list's statements landed. Recorded by the builder
    /// (the single source of truth for block assignment). Only
    /// statement-position lists are built; value-position lists (D1
    /// v1 gap) have no entry, and D4 falls back to the old scan for
    /// them.
    pub stmt_loc: HashMap<(ListId, usize), (BlockId, usize)>,
    /// (block, stmt-in-block) -> (list, index-in-list): where a use
    /// point attributes. The inverse of `stmt_loc`, plus the
    /// `else if` head statements (clones, not list statements),
    /// which attribute to the outer `if` statement.
    pub block_loc: HashMap<(BlockId, usize), (ListId, usize)>,
    /// Nested list -> the (list, index) of the statement that owns
    /// it (the `if` / `loop` / `while` / `for` / `match` /
    /// block-expression statement in the enclosing list). Absent for
    /// the top list.
    pub list_owner: HashMap<ListId, (ListId, usize)>,
    /// Statement-list buffer address -> its id. The builder records
    /// the slice pointer it was handed; the pass looks a list up by
    /// the buffer address of the list it is processing
    /// (`std::mem::take` preserves the buffer). Addresses are keys
    /// only — never dereferenced. Empty lists are not recorded
    /// (their pointers are dangling and non-unique); they hold no
    /// statements, so the pass never queries them.
    pub list_ptrs: HashMap<*const Stmt, ListId>,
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
            next_list: 0,
            list_ptrs: HashMap::new(),
            list_owner: HashMap::new(),
            stmt_loc: HashMap::new(),
            block_loc: HashMap::new(),
        };
        let exit = b.new_block();
        b.exit = exit;
        let entry = b.build_list(stmts, (exit, EdgeKind::Fallthrough), None, None, None);
        Cfg {
            blocks: b.blocks,
            entry,
            exit,
            stmt_loc: b.stmt_loc,
            block_loc: b.block_loc,
            list_owner: b.list_owner,
            list_ptrs: b.list_ptrs,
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
    /// Next fresh statement-list id (D4).
    next_list: usize,
    /// Statement-list buffer address -> its id (D4; see `Cfg`).
    list_ptrs: HashMap<*const Stmt, ListId>,
    /// Nested list -> owning (list, index) (D4; see `Cfg`).
    list_owner: HashMap<ListId, (ListId, usize)>,
    /// (list, index) -> (block, stmt-in-block) (D4; see `Cfg`).
    stmt_loc: HashMap<(ListId, usize), (BlockId, usize)>,
    /// (block, stmt-in-block) -> (list, index) (D4; see `Cfg`).
    block_loc: HashMap<(BlockId, usize), (ListId, usize)>,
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

    /// Push a statement into a block, recording where it landed
    /// (D4 location maps; see `Cfg`).
    fn push_stmt(&mut self, list: ListId, idx: usize, block: BlockId, stmt: Stmt) {
        let pos = self.blocks[block.0].stmts.len();
        self.blocks[block.0].stmts.push(stmt);
        self.stmt_loc.insert((list, idx), (block, pos));
        self.block_loc.insert((block, pos), (list, idx));
    }

    /// Build blocks for `stmts` whose fallthrough continuation is `next`.
    /// Returns the entry block of this list (`next.0` when the list is
    /// empty). `loop_ctx` is the innermost enclosing loop, if any.
    /// `open_override` makes the list's statements accumulate into an
    /// already-created block (the `loop` head) instead of a fresh one.
    /// `owner` is the (list, index) of the statement that owns this
    /// list, if it is nested (D4; `None` for the top-level body).
    fn build_list(
        &mut self,
        stmts: &[Stmt],
        next: (BlockId, EdgeKind),
        loop_ctx: Option<LoopCtx>,
        open_override: Option<BlockId>,
        owner: Option<(ListId, usize)>,
    ) -> BlockId {
        let list_id = ListId(self.next_list);
        self.next_list += 1;
        if !stmts.is_empty() {
            self.list_ptrs.insert(stmts.as_ptr(), list_id);
        }
        if let Some(owner) = owner {
            self.list_owner.insert(list_id, owner);
        }
        let mut entry: Option<BlockId> = open_override;
        if let Some(id) = open_override {
            debug_assert!(self.open.is_none());
            self.open = Some(id);
        }
        for (idx, stmt) in stmts.iter().enumerate() {
            match stmt {
                Stmt::Return(_) => {
                    let id = self.ensure_open(&mut entry);
                    self.push_stmt(list_id, idx, id, stmt.clone());
                    let exit = self.exit;
                    self.close_open(vec![(exit, EdgeKind::Return)]);
                }
                Stmt::Break => {
                    let id = self.ensure_open(&mut entry);
                    self.push_stmt(list_id, idx, id, stmt.clone());
                    let tgt = loop_ctx.map_or(self.exit, |(_, e)| e);
                    self.close_open(vec![(tgt, EdgeKind::Break)]);
                }
                Stmt::Continue => {
                    let id = self.ensure_open(&mut entry);
                    self.push_stmt(list_id, idx, id, stmt.clone());
                    let tgt = loop_ctx.map_or(self.exit, |(h, _)| h);
                    self.close_open(vec![(tgt, EdgeKind::Continue)]);
                }
                Stmt::Expr(Expr::If { .. }) => {
                    self.build_if(stmt, list_id, idx, loop_ctx, &mut entry)
                }
                Stmt::Expr(Expr::Loop(_)) => self.build_loop(stmt, list_id, idx, &mut entry),
                Stmt::Expr(Expr::While { .. }) => {
                    self.build_while(stmt, list_id, idx, &mut entry)
                }
                Stmt::Expr(Expr::For { .. }) => {
                    self.build_while(stmt, list_id, idx, &mut entry)
                }
                Stmt::Expr(Expr::Match { .. }) => {
                    self.build_match(stmt, list_id, idx, loop_ctx, &mut entry)
                }
                Stmt::Expr(Expr::Block(inner)) => {
                    let join = self.new_block();
                    let inner_entry = self.build_list(
                        inner,
                        (join, EdgeKind::Fallthrough),
                        loop_ctx,
                        None,
                        Some((list_id, idx)),
                    );
                    if entry.is_none() {
                        entry = Some(inner_entry);
                    }
                    self.open = Some(join);
                }
                // Straight-line statement. A `?` anywhere inside may
                // early-return, so the block also edges to the exit.
                _ => {
                    let id = self.ensure_open(&mut entry);
                    self.push_stmt(list_id, idx, id, stmt.clone());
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
        list: ListId,
        idx: usize,
        loop_ctx: Option<LoopCtx>,
        entry: &mut Option<BlockId>,
    ) {
        let (then, els) = match stmt {
            Stmt::Expr(Expr::If { then, els, .. }) => (then, els),
            _ => unreachable!(),
        };
        let join = self.new_block();
        let head = self.ensure_open(entry);
        self.push_stmt(list, idx, head, stmt.clone());
        self.open = None;
        let then_entry = self.build_list(
            then,
            (join, EdgeKind::Fallthrough),
            loop_ctx,
            None,
            Some((list, idx)),
        );
        let else_entry = match els {
            Some(e) => match &**e {
                Expr::Block(stmts) => self.build_list(
                    stmts,
                    (join, EdgeKind::Fallthrough),
                    loop_ctx,
                    None,
                    Some((list, idx)),
                ),
                Expr::If { .. } => {
                    // `else if`: build the chain from the ORIGINAL
                    // expression (D4; see `build_if_chain`).
                    self.build_if_chain(e, join, loop_ctx, (list, idx))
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

    /// Build an `else if` chain from the ORIGINAL inner expression.
    /// Same blocks and edges as building it from a synthesized
    /// one-statement list (the pre-D4 shape: the chain gets its own
    /// join, which falls through to `outer_join`, and its head block
    /// is returned as the else entry) — but the inner arms are built
    /// from the original slices, so `list_ptrs` keys on the buffers
    /// the pass itself processes, and the inner head statement (a
    /// clone, not a list statement) attributes its uses to the outer
    /// `if` statement (`owner`).
    fn build_if_chain(
        &mut self,
        e: &Expr,
        outer_join: BlockId,
        loop_ctx: Option<LoopCtx>,
        owner: (ListId, usize),
    ) -> BlockId {
        let (then, els) = match e {
            Expr::If { then, els, .. } => (then, els),
            _ => unreachable!(),
        };
        let join = self.new_block();
        let head = self.new_block();
        let pos = self.blocks[head.0].stmts.len();
        self.blocks[head.0].stmts.push(Stmt::Expr(e.clone()));
        self.block_loc.insert((head, pos), owner);
        let then_entry = self.build_list(
            then,
            (join, EdgeKind::Fallthrough),
            loop_ctx,
            None,
            Some(owner),
        );
        let else_entry = match els {
            Some(e2) => match &**e2 {
                Expr::Block(stmts) => self.build_list(
                    stmts,
                    (join, EdgeKind::Fallthrough),
                    loop_ctx,
                    None,
                    Some(owner),
                ),
                Expr::If { .. } => self.build_if_chain(e2, join, loop_ctx, owner),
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
        self.set_succs(join, vec![(outer_join, EdgeKind::Fallthrough)]);
        head
    }

    fn build_loop(
        &mut self,
        stmt: &Stmt,
        list: ListId,
        idx: usize,
        entry: &mut Option<BlockId>,
    ) {
        let body = match stmt {
            Stmt::Expr(Expr::Loop(body)) => body,
            _ => unreachable!(),
        };
        let head = self.new_block();
        let join = self.new_block();
        let pred = self.ensure_open(entry);
        self.push_stmt(list, idx, pred, stmt.clone());
        self.close_open(vec![(head, EdgeKind::Fallthrough)]);
        self.build_list(
            body,
            (head, EdgeKind::BackEdge),
            Some((head, join)),
            Some(head),
            Some((list, idx)),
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
    fn build_while(
        &mut self,
        stmt: &Stmt,
        list: ListId,
        idx: usize,
        entry: &mut Option<BlockId>,
    ) {
        let body = match stmt {
            Stmt::Expr(Expr::While { body, .. }) => body,
            Stmt::Expr(Expr::For { body, .. }) => body,
            _ => unreachable!(),
        };
        let join = self.new_block();
        let head = self.ensure_open(entry);
        self.push_stmt(list, idx, head, stmt.clone());
        self.open = None;
        let body_entry = self.build_list(
            body,
            (head, EdgeKind::BackEdge),
            Some((head, join)),
            None,
            Some((list, idx)),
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
        list: ListId,
        idx: usize,
        loop_ctx: Option<LoopCtx>,
        entry: &mut Option<BlockId>,
    ) {
        let arms = match stmt {
            Stmt::Expr(Expr::Match { arms, .. }) => arms,
            _ => unreachable!(),
        };
        let join = self.new_block();
        let head = self.ensure_open(entry);
        self.push_stmt(list, idx, head, stmt.clone());
        self.open = None;
        let mut succs = Vec::new();
        for arm in arms {
            // Arm tail expressions are values, not split in v1 (see
            // module docs); arm statement lists build normally.
            let e = self.build_list(
                &arm.stmts,
                (join, EdgeKind::Fallthrough),
                loop_ctx,
                None,
                Some((list, idx)),
            );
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
        Expr::Call { func, args, .. } => {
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
//   recorded as edge-uses on the join's incoming edges (`tail_uses`,
//   D3 rework muse 36722): a may-use on every incoming edge of the
//   join (first block reached by every arm entry; the function exit
//   if some arm diverges) — attributing them to the head would let D5
//   release before the tail executes, and attributing them to the
//   join itself would let D5 release at a loop-head join for a use
//   that repeats every iteration. Kills / defs found in value tails
//   have no block of their own: they are recorded unattributed
//   (`tail_kills` / `tail_defs`) and D3 must NOT treat them as kills
//   (the borrow stays live — sound over-approximation). Writes in
//   value tails are attributed to the join (conservative for conflict
//   checks).
// * Value-position control flow (`let x = if ..`, `match` as a value,
//   `if` as a `match`-arm tail, `Block` expressions) is NOT split by
//   D1 (registered v1 gap): the whole statement stays in one block, so
//   all its effects are attributed to that block in full.
// * `push` / `pop` / `remove` (the M3 whitelist, `MUTATING_METHODS` in
//   lower.rs) and writes through a `&mut` borrow (`*m = v`, `m.a = v`,
//   `m[i] = v`, `m.push(..)`) are modeled as writes to the receiver /
//   target place, so D6 can tell a mutating call from a read. An
//   opaque call with a direct `&mut` argument (`f(&mut x)`,
//   `f(&mut *r)`) is modeled as a may-write to the argument's place
//   (`WriteKind::Call`, D3 rework muse 36722 — SubQ ruled the
//   unmodeled case a soundness hole, not precision loss). A method
//   call on a `&mut` borrow receiver with a non-whitelisted name, and
//   `&mut` references nested inside array/tuple literals or other
//   non-place arguments, are still NOT modeled — D8 (cross-function
//   summaries) owns them.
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
    /// Opaque call with a direct `&mut` argument (`f(&mut x)`): a
    /// may-write to the argument's place (D3 rework, muse 36722).
    Call,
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
/// * a borrow is live only at/after its def: G4 lives inside D3's
///   transfer function (`live_in[b] = (uses[b] ∪ (live_out[b] −
///   kills[b])) ∩ def_in[b]`) with edge-conditioned kills (D3 rework,
///   muse 36695/36722) — never a post-hoc intersection on the joined
///   live set, which shrinks the fixpoint too far and releases early;
///   a use may attribute to a generation on a path where an earlier
///   creation of the same name has not run (join-before-arm walk order);
/// * `tail_defs` / `tail_kills` are unattributed: D3 must NOT treat
///   them as kills (the borrow stays live) and must treat a tail def
///   as may-defined at the join;
/// * `tail_uses` are edge-uses, not block uses: a tail use is a
///   may-use on every incoming edge of its join, and never a use of
///   the join block itself — D3 derives last uses per incoming edge,
///   and a loop-head join carries loop taint (no last use from it).
#[derive(Debug, Clone, Default)]
pub struct UseKill {
    pub borrows: Vec<BorrowDef>,
    pub blocks: Vec<BlockUseKill>,
    /// Defs found in value tails (`match`-arm tails, non-block `else`
    /// values): no block of their own; may-defined at the join.
    pub tail_defs: Vec<BorrowDef>,
    /// Names rebound / released in value tails: not modeled as kills.
    pub tail_kills: Vec<String>,
    /// Uses in value tails (`match`-arm tails, non-block `else`
    /// values): a may-use on every incoming edge of the join, never
    /// a use of the join block itself (D3 rework, muse 36722).
    pub tail_uses: Vec<TailUse>,
    /// Per borrow generation (index = `BorrowId.0`): its use points
    /// — (block, stmt-in-block) where the generation is used, in
    /// walk order (D4). Same generation resolution as the block
    /// `uses` sets (an unknown generation resolves to every earlier
    /// generation by sequence), so a use point may appear in several
    /// generations' lists; D4 queries union them per name. The
    /// block-level `uses` sets stay the D3 liveness input.
    pub use_points: Vec<Vec<(BlockId, usize)>>,
}

/// One use in a value tail: a may-use on every incoming edge of the
/// join block. The generation is resolved at walk time (same
/// sequence rule as block uses); `loop_head` marks a join that is a
/// loop head (some incoming edge is a back-edge) — the use repeats
/// every iteration, so it never yields a last use (D5 must place the
/// release at the loop exit instead). `head` is the head statement
/// the tail belongs to (the `if` / `match` statement in its block):
/// a tail use attributes to this statement's list position in D4
/// queries (the old pass's `stmt_uses_name` counts it there).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TailUse {
    pub id: BorrowId,
    pub join: BlockId,
    pub loop_head: bool,
    pub head: (BlockId, usize),
}

impl UseKill {
    /// Analyze `cfg` for one function body. `params` are the
    /// borrow-typed parameters as (name, `&mut`?) pairs, live at entry.
    pub fn analyze(cfg: &Cfg, params: &[(String, bool)]) -> UseKill {
        let mut az = Analyzer::new(cfg, params);
        az.prepass_names();
        az.walk();
        let mut uk = az.finish();
        // Loop taint (D3 rework, muse 36722): a tail-use join is a
        // loop head when some incoming edge is a back-edge — the use
        // repeats every iteration and never yields a last use.
        for tu in &mut uk.tail_uses {
            tu.loop_head = cfg.blocks.iter().any(|b| {
                b.succs
                    .iter()
                    .any(|(s, k)| *s == tu.join && *k == EdgeKind::BackEdge)
            });
        }
        uk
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
        if !self.tail_uses.is_empty() {
            out.push_str(&format!(
                "tail_uses: {:?}\n",
                self.tail_uses
                    .iter()
                    .map(|t| (t.id.0, t.join.0, t.loop_head))
                    .collect::<Vec<_>>()
            ));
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

/// May-writes of an opaque call's direct `&mut` arguments
/// (`f(&mut x)`, `f(&mut *r)`): one `WriteKind::Call` per argument
/// whose place resolves (D3 rework, muse 36722 — SubQ ruled the
/// unmodeled case a soundness hole, not precision loss). `&mut`
/// references nested inside literals, and non-place arguments, are
/// not modeled (D8).
fn emit_call_arg_writes(
    args: &[Expr],
    emit: &mut dyn FnMut(Effect, EffectLoc),
    loc: EffectLoc,
) {
    for a in args {
        if let Expr::Ref {
            mutable: true,
            inner,
        } = a
        {
            if let Some((place, root)) = place_of_expr(inner) {
                emit(
                    Effect::Write {
                        place,
                        kind: WriteKind::Call,
                        recv_root: root,
                        path_assign: false,
                    },
                    loc,
                );
            }
        }
    }
}

/// Structural effects inside an expression (full recursion: nothing
/// inside an expression is split by D1).
fn walk_expr_struct(e: &Expr, emit: &mut dyn FnMut(Effect, EffectLoc), loc: EffectLoc) {
    match e {
        Expr::Call { func, args, .. } => {
            walk_expr_struct(func, emit, loc);
            for a in args {
                walk_expr_struct(a, emit, loc);
            }
            emit_call_arg_writes(args, emit, loc);
        }
        Expr::MethodCall { recv, name, args } => {
            walk_expr_struct(recv, emit, loc);
            for a in args {
                walk_expr_struct(a, emit, loc);
            }
            emit_call_arg_writes(args, emit, loc);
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
    /// (name, exact generation if known, walk sequence of the use,
    /// statement index in the block). The index is D4: it turns the
    /// block-level use into a statement-level use point.
    uses: Vec<(String, Option<BorrowId>, u64, usize)>,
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
    /// Raw tail uses: (name, exact generation if known, walk
    /// sequence, join block, head block, head statement index) —
    /// resolved to `TailUse` in `finish()` with the same sequence
    /// rule as block uses. The head (D4) is the `if` / `match`
    /// statement the tail belongs to.
    tail_uses: Vec<(String, Option<BorrowId>, u64, BlockId, BlockId, usize)>,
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
            tail_uses: Vec::new(),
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
        stmt: usize,
        name: &str,
        cur_gen: &HashMap<String, BorrowId>,
        seq: u64,
    ) {
        let gen = cur_gen.get(name).copied();
        self.blocks[block.0]
            .uses
            .push((name.to_string(), gen, seq, stmt));
    }

    fn record_tail_use(
        &mut self,
        join: BlockId,
        head: (BlockId, usize),
        name: &str,
        cur_gen: &HashMap<String, BorrowId>,
        seq: u64,
    ) {
        let gen = cur_gen.get(name).copied();
        self.tail_uses
            .push((name.to_string(), gen, seq, join, head.0, head.1));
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
            self.record_use(b, i, &name, cur_gen, use_seq);
        }
        // 2. Tail uses -> edge-uses on the join's incoming edges
        // (D3 rework, muse 36722): recorded in `tail_uses`, never in
        // the join block's uses — the use executes in an arm, before
        // the join. Same entry generation: the head statement itself
        // does not rebind.
        let tail_uses = self.stmt_tail_use_names(stmt);
        if !tail_uses.is_empty() {
            let join = self.join_of(b);
            for name in &tail_uses {
                self.record_tail_use(join, (b, i), name, cur_gen, use_seq);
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
            tail_uses: raw_tail_uses,
            ..
        } = self;
        let mut out_blocks: Vec<BlockUseKill> = Vec::with_capacity(blocks.len());
        // D4 use points, per generation (index = `BorrowId.0`):
        // same generation resolution as the block `uses` sets below.
        let mut use_points: Vec<Vec<(BlockId, usize)>> = vec![Vec::new(); borrows.len()];
        for (blk_idx, raw) in blocks.into_iter().enumerate() {
            let mut uses = BTreeSet::new();
            for (name, exact, use_seq, stmt) in raw.uses {
                // Resolve to generations (same rule as `uses`); the
                // point is recorded for every resolved generation.
                let resolve = |id: BorrowId,
                               uses: &mut BTreeSet<BorrowId>,
                               use_points: &mut [Vec<(BlockId, usize)>]| {
                    uses.insert(id);
                    use_points[id.0].push((BlockId(blk_idx), stmt));
                };
                match exact {
                    Some(id) => {
                        resolve(id, &mut uses, &mut use_points);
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
                                    resolve(id, &mut uses, &mut use_points);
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
        // Tail uses resolve with the same sequence rule as block
        // uses; `loop_head` is set by `UseKill::analyze` (it needs
        // the CFG). The same generation used in two arms' tails
        // records once per join.
        let mut tail_uses = Vec::new();
        for (name, exact, use_seq, join, head_block, head_stmt) in raw_tail_uses {
            let head = (head_block, head_stmt);
            let push = |id: BorrowId, tail_uses: &mut Vec<TailUse>| {
                if !tail_uses.iter().any(|t| t.id == id && t.join == join) {
                    tail_uses.push(TailUse {
                        id,
                        join,
                        loop_head: false,
                        head,
                    });
                }
            };
            match exact {
                Some(id) => push(id, &mut tail_uses),
                None => {
                    // Unknown generation: every generation created
                    // at or before this statement (sequence <=).
                    if let Some(gens) = name_gens.get(&name) {
                        for &id in gens {
                            if borrows[id.0].seq <= use_seq {
                                push(id, &mut tail_uses);
                            }
                        }
                    }
                }
            }
        }
        UseKill {
            borrows,
            blocks: out_blocks,
            tail_defs,
            tail_kills,
            tail_uses,
            use_points,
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
// Equations (standard backward may-liveness, block granularity;
// D3 rework, muse 36695/36722):
// * `live_out[b] = ∪ edge_live[b→s] for s in succs[b]`, where the
//   per-edge flow is
//   `edge_live[p→s] = { g ∈ uses[s] : g ∈ def_out[p] }`
//   `              ∪ { g ∈ live_in[s] : g ∉ kills[s] ∨ g ∉ def_out[p] }`
//   `              ∪ { g : tail use (g, s) ∧ g ∈ def_out[p] }`
//   (a use in `s` flows back only on edges where its generation is
//   defined at the source's exit; a kill in `s` applies strongly
//   only on such edges, otherwise the generation is weakly retained;
//   a tail use is a may-use on every incoming edge of its join).
//   Given the transfer function below, the first two terms coincide
//   with `live_in[s]`; the per-edge form is kept because it is the
//   specified semantics (kills are edge-conditioned) and because the
//   tail term needs the edge.
// * `live_in[b]  = (uses[b] ∪ (live_out[b] − kills[b])) ∩ def_in[b]`
//   — G4 lives here, in the transfer function.
// * `def_out[b]  = def_in[b] ∪ defs[b]`
// * `def_in[b]   = seeds[b] ∪ ∪ def_out[p] for p in preds[b]`,
//   where `seeds[b]` is the borrow-typed params (at the entry block)
//   plus the `tail_defs` whose join is `b`.
//
// G4 (muse 36674, reworked muse 36722): liveness must be
// conditioned on def-reachability, because D2 attributes a use to
// every generation created earlier in walk order, so a use may name
// a generation on a path where its creation has not run
// (join-before-arm walk order: a post-join use is walked before the
// arm that creates the generation). The conditioning lives in the
// transfer function (`∩ def_in[b]` in `live_in`) and in the
// per-edge flow above — NEVER as a post-hoc intersection on the
// joined live set: the old `live_out[b] = (∪ live_in[succ]) ∩
// def_out[b]` computed liveness unconditionally and then shrank it,
// and the shrunken fixpoint cannot grow back, so a generation live
// on some path was dropped from a predecessor's exit and released
// early (SubQ first vote, muse 36695). The intersection is sound in
// the other direction: def-reachability is a *may* analysis (union
// over predecessors, so a generation defined on any path reaching
// the block counts), and the backward fixpoint is the least fixpoint
// of the edge-conditioned equations, so no live generation is ever
// dropped — only generations that cannot exist at the point are
// removed. (A generation defined in a loop body is may-defined at
// the loop head via the back-edge, so loop-carried liveness still
// flows — see the loop tests.) The weak-retain disjunct is the
// sound direction on purpose: releases are name-based (`!r;`), so
// dropping a generation on an edge where its def does not reach
// could let D5 release the name while it holds a different, live
// generation.
//
// Last uses are derived only from the CONVERGED live set, never
// mid-iteration (a value-tail loop is the biting case: recording a
// last use while the back-edge has not yet propagated the use makes
// the loop body look dead). A block use counts only when the
// generation is really defined at the block's exit (`g ∈
// def_out[b]`): a walk-order phantom use of an undefined generation
// is not a last use (D3-G7). A tail use counts per incoming edge of
// its join — never at the join itself — and never when the join is
// a loop head (loop taint: the use repeats every iteration, so the
// release belongs after the loop, which is D5's job).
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
//   generation after the join, never inside the arm. (Tail uses no
//   longer share this: since the rework they are edge-uses with
//   per-edge last-use derivation, see above.)
// * D3-G4 (carried from D2-G1): a kill does not end a generation
//   created later in walk order (loop-carried); the generation stays
//   live across the back-edge. Sound, less precise. (The kill
//   itself is now edge-conditioned — D3 rework, muse 36722 — but the
//   walk-order limitation behind G4 is unchanged.)
// * D3-G5: `writes` (D2 `BlockWrite`s) do not enter the liveness
//   equations — liveness is uses/kills/defs only. Conflict checks
//   (D4/D6) combine `live_out` with `writes` themselves. Since the
//   rework, opaque calls with a direct `&mut` argument are modeled
//   as may-writes (`WriteKind::Call`); `&mut` references nested in
//   literals and non-place arguments are still unmodeled (D8).
// * D3-G6 (carried from D1 v1 gap): value-position control flow is
//   not split, so all its uses/kills land in the enclosing block;
//   liveness loses precision there, never soundness.
// * D3-G7 (walk-order phantom uses): a use may resolve to a
//   generation that is not defined on the use's path (join-before-arm
//   walk order). The last-use candidacy condition (`g ∈ def_out[b]`)
//   keeps such a use from becoming a last-use, but the attribution
//   itself is still D2's; D5 must only release a generation that is
//   really live at the release point.
// * D5 input (loop-carried tail uses): a tail use on a loop-head
//   join yields no last use (loop taint), so a generation used only
//   in a loop-body tail has no last-use block — D5 must place its
//   release at the loop exit, not inside the loop.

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
    /// Per borrow generation (index = `BorrowId.0`): its last-use
    /// points — blocks where it is used and not live after the block,
    /// plus predecessor blocks of a tail-use join (edge-uses; never
    /// the join itself, never from a loop-head join). A generation
    /// with no (real) use has no last uses.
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

        // Tail uses grouped by join block, for the edge-conditioned
        // flow: a tail use is a may-use on every incoming edge of its
        // join (D3 rework, muse 36722).
        let mut tail_by_join: Vec<BTreeSet<BorrowId>> = vec![BTreeSet::new(); n];
        for tu in &uk.tail_uses {
            tail_by_join[tu.join.0].insert(tu.id);
        }

        // Backward liveness fixpoint (least fixpoint from empty sets).
        // G4 lives in the transfer function below (`∩ def_in[b]`)
        // and in the per-edge flow — never a post-hoc intersection
        // on the joined live set (see section docs).
        let mut live_in = vec![BTreeSet::new(); n];
        let mut live_out = vec![BTreeSet::new(); n];
        let mut iter = 0usize;
        loop {
            let mut changed = false;
            for b in (0..n).rev() {
                // `live_out[b] = ∪ edge_live[b→s]`: a use in `s`
                // flows back only on edges where its generation is
                // defined at `b`'s exit; a generation live in `s`
                // flows back unless `s` kills it on a def-reaching
                // edge (weak retain otherwise); a tail use on the
                // edge contributes when defined at `b`'s exit.
                let mut new_out = BTreeSet::new();
                for (s, _) in cfg.successors(BlockId(b)) {
                    for &id in &uk.blocks[s.0].uses {
                        if def_out[b].contains(&id) {
                            new_out.insert(id);
                        }
                    }
                    for &id in &live_in[s.0] {
                        if !uk.blocks[s.0].kills.contains(&id) || !def_out[b].contains(&id) {
                            new_out.insert(id);
                        }
                    }
                    for &id in &tail_by_join[s.0] {
                        if def_out[b].contains(&id) {
                            new_out.insert(id);
                        }
                    }
                }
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

        // Last uses, derived only from the CONVERGED live set (never
        // mid-iteration). A block use counts only when the generation
        // is really defined at the block's exit (D3-G7: a walk-order
        // phantom use of an undefined generation is not a last use).
        // A tail use counts per incoming edge of its join — never at
        // the join itself, and never when the join is a loop head
        // (loop taint: the use repeats every iteration). `tail_kills`
        // play no part here — a use in a block after a (tail) kill
        // still counts (G3).
        let mut last_uses: Vec<Vec<BlockId>> = vec![Vec::new(); nb];
        for (b, blk) in uk.blocks.iter().enumerate() {
            for &id in &blk.uses {
                if def_out[b].contains(&id) && !live_out[b].contains(&id) {
                    last_uses[id.0].push(BlockId(b));
                }
            }
        }
        for tu in &uk.tail_uses {
            if tu.loop_head {
                continue;
            }
            for &p in &preds[tu.join.0] {
                if p == tu.join {
                    continue;
                }
                if def_out[p.0].contains(&tu.id) && !live_in[tu.join.0].contains(&tu.id) {
                    last_uses[tu.id.0].push(p);
                }
            }
        }
        for v in last_uses.iter_mut() {
            v.sort_by_key(|b| b.0);
            v.dedup();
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

// ---------- D4: hook into `desugar_borrows` ----------
// (muse 36833; ANALYSIS-D §7 D4 row, deps D3; §2.2.)
//
// One `DsegTable` per function, built once in `desugar_borrows` on
// the hoisted body, read-only thereafter. `BorrowPass` consults it
// for `last_use_of` / `is_live_at` instead of rescanning statement
// lists; `check_stmt` stays the only conflict-judgement centre (R1)
// and `Place` / P07 / P08 are untouched.
//
// Query semantics — deliberately the OLD scan's semantics, so no
// already-accepted code changes output:
// * Name-based, not per-generation: `last_use_in_list` unions the
//   use points of ALL generations of the name, exactly as the old
//   `last_use_of` counted every use of the name in the list window
//   (a use after a nested rebind still counts — the old scan did
//   not split generations at nested rebinds). Per-generation
//   precision is D5/D6's to exploit, not D4's.
// * No `def_out` (D3-G7) guard here: a walk-order phantom use is
//   counted, as the old scan counted it. The guard lives in
//   `Liveness::last_uses` (D5's input), not in this query.
// * The window `[from, to)` is the caller's (the old
//   `rebind_indices` cap on top-level rebinds in the list); `from`
//   is the borrow's `created` index read as an index into the
//   CURRENT list, phantom-quirk included (an entry borrow created
//   at index 5 in an enclosing list scans a 1-statement nested list
//   from 5, i.e. finds nothing — the old behaviour).
// * A use in a nested list counts at its owner statement's index
//   (owner links); a tail use counts at its head statement's index.
// * Lists the CFG does not split (value-position control flow, D1
//   v1 gap) have no `ListId`; the pass falls back to the old scan
//   for them, as it does for borrows created inside them.
//
// The table is built from the same body the pass then processes,
// so the `list_ptrs` buffer addresses stay valid for the lookup in
// `process_list` (`std::mem::take` preserves the buffer).

/// Per-function dseg table for `desugar_borrows`.
#[derive(Debug, Clone)]
pub struct DsegTable {
    pub cfg: Cfg,
    pub uk: UseKill,
    pub live: Liveness,
}

impl DsegTable {
    /// Analyze one function body: CFG + use/kill + liveness.
    /// `params` are the borrow-typed parameters as (name, `&mut`?)
    /// pairs, live at entry.
    pub fn analyze(stmts: &[Stmt], params: &[(String, bool)]) -> DsegTable {
        let cfg = Cfg::build(stmts);
        let uk = UseKill::analyze(&cfg, params);
        let live = Liveness::analyze(&cfg, &uk);
        DsegTable { cfg, uk, live }
    }

    /// List id of the statement list at this buffer address, if the
    /// CFG builder built it (statement-position lists only).
    pub fn list_id_of(&self, ptr: *const Stmt) -> Option<ListId> {
        self.cfg.list_ptrs.get(&ptr).copied()
    }

    /// Map a use point (block, stmt-in-block) to a statement index
    /// in `list`, following owner links up (a use in a nested list
    /// counts at its owner statement's index). `None` if the point
    /// is not in `list`'s subtree.
    fn index_in_list(&self, list: ListId, block: BlockId, stmt: usize) -> Option<usize> {
        let (mut cur_list, mut cur_idx) = self.cfg.block_loc.get(&(block, stmt)).copied()?;
        loop {
            if cur_list == list {
                return Some(cur_idx);
            }
            let (owner_list, owner_idx) = self.cfg.list_owner.get(&cur_list).copied()?;
            cur_list = owner_list;
            cur_idx = owner_idx;
        }
    }

    /// Last statement index in `list` that uses borrow `name`,
    /// within [`from`, `to`) — the D4 table-backed `last_use_of`.
    /// Block uses map through `block_loc` + owner links; tail uses
    /// count at their head statement.
    pub fn last_use_in_list(
        &self,
        list: ListId,
        name: &str,
        from: usize,
        to: usize,
    ) -> Option<usize> {
        let mut last = None;
        let consider = |idx: usize, last: &mut Option<usize>| {
            if idx >= from && idx < to && last.map_or(true, |l| idx > l) {
                *last = Some(idx);
            }
        };
        for id in self.uk.gens_of(name) {
            for &(block, stmt) in &self.uk.use_points[id.0] {
                if let Some(idx) = self.index_in_list(list, block, stmt) {
                    consider(idx, &mut last);
                }
            }
        }
        for tu in &self.uk.tail_uses {
            if self.uk.borrows[tu.id.0].name != name {
                continue;
            }
            let (hblock, hstmt) = tu.head;
            if let Some(idx) = self.index_in_list(list, hblock, hstmt) {
                consider(idx, &mut last);
            }
        }
        last
    }

    /// D-core (r_a2): first statement index in `list` that uses
    /// borrow `name` at or after `at_or_after`, within [`from`, `to`)
    /// — the mirror of `last_use_in_list` for the reborrow write
    /// exemption in `check_assign`. Same name-union, owner-link and
    /// tail-use (head-statement) semantics as `last_use_in_list`;
    /// `None` when the name has no use at or after the point in the
    /// window.
    pub fn first_use_in_list(
        &self,
        list: ListId,
        name: &str,
        from: usize,
        to: usize,
        at_or_after: usize,
    ) -> Option<usize> {
        let mut first = None;
        let consider = |idx: usize, first: &mut Option<usize>| {
            if idx >= from && idx < to && idx >= at_or_after && first.map_or(true, |f| idx < f) {
                *first = Some(idx);
            }
        };
        for id in self.uk.gens_of(name) {
            for &(block, stmt) in &self.uk.use_points[id.0] {
                if let Some(idx) = self.index_in_list(list, block, stmt) {
                    consider(idx, &mut first);
                }
            }
        }
        for tu in &self.uk.tail_uses {
            if self.uk.borrows[tu.id.0].name != name {
                continue;
            }
            let (hblock, hstmt) = tu.head;
            if let Some(idx) = self.index_in_list(list, hblock, hstmt) {
                consider(idx, &mut first);
            }
        }
        first
    }

    /// D5: is the point after statement `(list, idx)` a sound release
    /// point for borrow `name` in generation window [`from`, `to`)?
    /// True iff (1) the last use of `name` in this list (within the
    /// window, D4 name-union) is exactly `idx`, and (2) the borrow is
    /// dead after that statement on EVERY path (`dead_after` below).
    /// Tail uses are counted by (1) via their head mapping. This is
    /// a CANDIDATE predicate: it may hold at both an arm position and
    /// the join position; the pass picks exactly one (inner lists are
    /// processed first, and `released_below` in the pass suppresses
    /// the join release once an arm released).
    pub fn is_release_point(
        &self,
        list: ListId,
        idx: usize,
        name: &str,
        from: usize,
        to: usize,
    ) -> bool {
        if self.last_use_in_list(list, name, from, to) != Some(idx) {
            return false;
        }
        let gens = self.window_gens(list, name, from, to);
        self.dead_after(list, idx, name, &gens)
    }

    /// D6: is any generation of borrow `name` live at the point just
    /// before statement `(list, idx)`? True iff some generation has
    /// a use in the same block at or after the statement's position,
    /// or is live-out of that block (used in a successor block, or
    /// again via a back edge). Tail uses are NOT covered here (they
    /// are edge-uses, never block uses) — the caller must also
    /// consult `last_use_in_list`, which counts them at their head
    /// statement. The two queries are a conjunction; each covers the
    /// other's hole. Conservative on every unknown: an unmapped
    /// statement, or a name with no generations in the table, counts
    /// as live. The D5 `def_before_uses_in_block` shortcut applies
    /// (a generation created in this block whose uses all precede the
    /// point is dead here despite live-out via the back edge — D5 bug
    /// 1, the l_d fix): "dead before statement `stmt`" is "dead after
    /// statement `stmt - 1`".
    pub fn is_live_at_point(&self, list: ListId, idx: usize, name: &str) -> bool {
        let Some(&(block, stmt)) = self.cfg.stmt_loc.get(&(list, idx)) else {
            return true;
        };
        let gens = self.uk.gens_of(name);
        if gens.is_empty() {
            return true;
        }
        for id in gens {
            if self.uk.use_points[id.0]
                .iter()
                .any(|&(b, s)| b == block && s >= stmt)
            {
                return true;
            }
            if self.live.is_live_out(block, id) {
                if stmt > 0 && self.def_before_uses_in_block(id, block, stmt - 1) {
                    continue;
                }
                return true;
            }
        }
        false
    }

    /// D5 (m4_mut_rebind fix): generations of `name` with a use
    /// point mapping into this list inside `[from, to)` — the
    /// generations active in the release window. A later generation
    /// (created by a rebind at or after `to`) does not exist yet at
    /// the release point and must not block it: its later use would
    /// otherwise veto the old generation's copy-back (the old
    /// generation's release is a copy-back-only rebind skip, never a
    /// `!r;` — the rebind itself ends it).
    fn window_gens(&self, list: ListId, name: &str, from: usize, to: usize) -> Vec<BorrowId> {
        self.uk
            .gens_of(name)
            .into_iter()
            .filter(|&id| {
                self.uk.use_points[id.0].iter().any(|&(b2, s2)| {
                    matches!(self.index_in_list(list, b2, s2), Some(idx2) if from <= idx2 && idx2 < to)
                })
            })
            .collect()
    }

    /// D5: is borrow `name` dead immediately after statement
    /// `(list, idx)` on every path? `gens` is the window-filtered
    /// generation set (`window_gens`): only generations active in
    /// the release window are checked — a later generation must not
    /// veto the current one's release (m4_mut_rebind). The
    /// statement's continuation is the next statement in this list
    /// if one exists — in the same block (straight-line: dead iff no
    /// generation is live-out of the block) or in another block
    /// (branch / loop: the next statement starts at or after the
    /// join — dead iff no generation is live-in there). If `idx` is
    /// the last statement of the list, the continuation is after the
    /// owner statement (recurse up the owner chain; the top list's
    /// end is the function exit, where nothing is live).
    /// Intra-block later uses that do not map into this list keep
    /// the borrow live (defensive).
    fn dead_after(&self, list: ListId, idx: usize, name: &str, gens: &[BorrowId]) -> bool {
        let Some(&(block, s)) = self.cfg.stmt_loc.get(&(list, idx)) else {
            return false;
        };
        for &id in gens {
            for &(b2, s2) in &self.uk.use_points[id.0] {
                if b2 == block && s2 > s {
                    match self.index_in_list(list, b2, s2) {
                        Some(idx2) if idx2 > idx => return false,
                        Some(_) => {}
                        None => return false,
                    }
                }
            }
        }
        for tu in &self.uk.tail_uses {
            if self.uk.borrows[tu.id.0].name != name {
                continue;
            }
            if !gens.contains(&tu.id) {
                continue;
            }
            let (hb, hs) = tu.head;
            if hb == block && hs > s && self.index_in_list(list, hb, hs).is_none() {
                return false;
            }
        }
        if let Some(&(next_block, _)) = self.cfg.stmt_loc.get(&(list, idx + 1)) {
            if next_block == block {
                return gens.iter().all(|&id| {
                    !self.live.is_live_out(block, id)
                        || self.def_before_uses_in_block(id, block, s)
                });
            }
            return gens
                .iter()
                .all(|&id| !self.live.is_live_in(next_block, id));
        }
        match self.cfg.list_owner.get(&list) {
            Some(&(owner_list, owner_idx)) => self.dead_after(owner_list, owner_idx, name, gens),
            None => true,
        }
    }

    /// D5 (l_d fix): is generation `id` dead after statement `s` in
    /// block `block` even though block-level liveness says live-out?
    /// True iff the generation is self-contained in this block: its
    /// first creation (`gen == 0`, a real `let`, not a param and not
    /// a tail def) sits in this block, every use point is in this
    /// block after the def and at or before `s`, and it has no tail
    /// use. Then any path from the end of the block back to a use
    /// re-enters the block and executes the def before any use, so
    /// the conservative live-out (the use reachable around the back
    /// edge, D2-G1) does not apply. A rebind (`gen > 0`) does NOT
    /// qualify: the rebind needs the binding live to replace it, so
    /// a release before the next iteration's rebind would be a
    /// UseAfterMove (see `release_point_rebind_window_in_loop_body`).
    fn def_before_uses_in_block(&self, id: BorrowId, block: BlockId, s: usize) -> bool {
        let b = &self.uk.borrows[id.0];
        if b.param || b.gen != 0 || b.block != block {
            return false;
        }
        if self.uk.tail_defs.iter().any(|d| d.id == id) {
            return false;
        }
        if self.uk.tail_uses.iter().any(|tu| tu.id == id) {
            return false;
        }
        let d = b.stmt;
        self.uk.use_points[id.0]
            .iter()
            .all(|&(b2, s2)| b2 == block && d < s2 && s2 <= s)
    }

    /// D6 (G5 gate, muse 37225): places of `&` / `&mut` references
    /// that may escape the function as a borrow. A reference counts
    /// iff its VALUE may leave its statement bound, returned, or
    /// passed to a call that may return it — the callee may return an
    /// alias the pass never tracks (call-result borrows are not in
    /// `live` / `seen_*`; P-M2 lowers today, D8 input). Direct `Ref`
    /// creations (`let r = &v;`, `r = &v;`) do NOT count: the borrow
    /// is tracked by the pass itself. A `Ref` under a `Deref` does
    /// not count either (consumed immediately, `*&mut v[0]`). The
    /// gate is deliberately broad — it does not resolve callee return
    /// types (D8 owns cross-function summaries), so a call returning
    /// `i32` whose `&mut` argument is bound still blocks relaxation
    /// (D6-L2) — and function-wide, not ordered (D6-L3). Computed
    /// once per function in `desugar_borrows` (static scan, no `live`).
    pub fn escaping_ref_places(&self, stmts: &[Stmt]) -> Vec<UsePlace> {
        let mut out: Vec<UsePlace> = Vec::new();
        collect_escaping_refs_stmts(stmts, &self.uk, &mut out);
        out
    }
}

// ---------- D6: G5 gate walk (muse 37225) ----------
//
// Collect the places of `&` / `&mut` references whose value may escape
// the function as a borrow (see `DsegTable::escaping_ref_places`).
// `escapes` = the value of the expression may be bound, returned, or
// passed to a call that may return it. Direct `Ref` creations in
// `let` / rebind position are tracked creations and never count.

fn collect_escaping_refs_stmts(stmts: &[Stmt], uk: &UseKill, out: &mut Vec<UsePlace>) {
    for s in stmts {
        collect_escaping_refs_stmt(s, uk, out);
    }
}

fn collect_escaping_refs_stmt(s: &Stmt, uk: &UseKill, out: &mut Vec<UsePlace>) {
    match s {
        Stmt::Let {
            init: Some(init), ..
        } => {
            if let Expr::Ref { inner, .. } = init {
                // Tracked creation (`let r = &v;`): the borrow itself
                // is in `live` / `seen_*`; the inner is a place.
                collect_escaping_refs_expr(inner, false, uk, out);
            } else {
                collect_escaping_refs_expr(init, true, uk, out);
            }
        }
        Stmt::Let { init: None, .. } => {}
        Stmt::Assign { target, value } => {
            match target {
                AssignTarget::Field { recv, .. } => {
                    collect_escaping_refs_expr(recv, false, uk, out)
                }
                AssignTarget::Index { recv, idx } => {
                    collect_escaping_refs_expr(recv, false, uk, out);
                    collect_escaping_refs_expr(idx, false, uk, out);
                }
                AssignTarget::Deref(inner) => collect_escaping_refs_expr(inner, false, uk, out),
                AssignTarget::Path(_) => {}
            }
            if let Expr::Ref { inner, .. } = value {
                // Tracked rebind (`r = &v;`).
                collect_escaping_refs_expr(inner, false, uk, out);
            } else {
                collect_escaping_refs_expr(value, true, uk, out);
            }
        }
        Stmt::Return(Some(e)) => collect_escaping_refs_expr(e, true, uk, out),
        Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Release(_) => {}
        // Bare statement: the value is discarded, so nothing escapes.
        Stmt::Expr(e) => collect_escaping_refs_expr(e, false, uk, out),
    }
}

fn collect_escaping_refs_expr(e: &Expr, escapes: bool, uk: &UseKill, out: &mut Vec<UsePlace>) {
    match e {
        Expr::Ref { inner, .. } => {
            if escapes {
                for p in resolve_ref_places(inner, uk) {
                    if !out.contains(&p) {
                        out.push(p);
                    }
                }
            }
        }
        // The reference is consumed immediately by the deref.
        Expr::Deref(inner) => collect_escaping_refs_expr(inner, false, uk, out),
        Expr::Call { func, args, .. } => {
            collect_escaping_refs_expr(func, false, uk, out);
            for a in args {
                collect_escaping_refs_expr(a, escapes, uk, out);
            }
        }
        Expr::MethodCall { recv, args, .. } => {
            collect_escaping_refs_expr(recv, escapes, uk, out);
            for a in args {
                collect_escaping_refs_expr(a, escapes, uk, out);
            }
        }
        // Field / index access consumes the receiver; the accessed
        // value escaping does not carry the reference itself.
        Expr::Field { recv, .. } => collect_escaping_refs_expr(recv, false, uk, out),
        Expr::Index { recv, idx } => {
            collect_escaping_refs_expr(recv, false, uk, out);
            collect_escaping_refs_expr(idx, false, uk, out);
        }
        // Operands are consumed by the operator; the value flows
        // through Try / Cast unchanged.
        Expr::Binary(_, l, r) | Expr::Range(l, r) => {
            collect_escaping_refs_expr(l, false, uk, out);
            collect_escaping_refs_expr(r, false, uk, out);
        }
        Expr::Unary(_, x) => collect_escaping_refs_expr(x, false, uk, out),
        Expr::Try(x) | Expr::Cast(x, _) => collect_escaping_refs_expr(x, escapes, uk, out),
        Expr::Tuple(xs) | Expr::Array(xs) => {
            for x in xs {
                collect_escaping_refs_expr(x, escapes, uk, out);
            }
        }
        Expr::StructLit { fields, .. } => {
            for (_, v) in fields {
                collect_escaping_refs_expr(v, escapes, uk, out);
            }
        }
        Expr::Block(stmts) => collect_escaping_refs_stmts(stmts, uk, out),
        Expr::If { cond, then, els } => {
            collect_escaping_refs_expr(cond, false, uk, out);
            collect_escaping_refs_stmts(then, uk, out);
            if let Some(els) = els {
                collect_escaping_refs_expr(els, escapes, uk, out);
            }
        }
        Expr::Loop(body) => collect_escaping_refs_stmts(body, uk, out),
        Expr::While { cond, body } => {
            collect_escaping_refs_expr(cond, false, uk, out);
            collect_escaping_refs_stmts(body, uk, out);
        }
        Expr::For { iter, body, .. } => {
            collect_escaping_refs_expr(iter, false, uk, out);
            collect_escaping_refs_stmts(body, uk, out);
        }
        Expr::Match { scrutinee, arms } => {
            collect_escaping_refs_expr(scrutinee, false, uk, out);
            for arm in arms {
                collect_escaping_refs_stmts(&arm.stmts, uk, out);
                if let Some(t) = &arm.tail {
                    collect_escaping_refs_expr(t, escapes, uk, out);
                }
            }
        }
        Expr::BuiltinPrint { args, .. } => {
            for a in args {
                collect_escaping_refs_expr(a, false, uk, out);
            }
        }
        Expr::Int(_) | Expr::Str(_) | Expr::Char(_) | Expr::Bool(_) | Expr::Path(_) => {}
    }
}

/// Resolve a `&` inner expression to places: the direct place, plus
/// — when the root names a borrow — every generation target of that
/// name, following `reborrow_of` transitively (so `f(&mut *r)` counts
/// against `r`'s target). Union over generations: over-approximation,
/// sound. A root that is a borrow param (target `None`) contributes
/// only the unresolved place itself: a param's target lives in the
/// caller and cannot be a local push target.
fn resolve_ref_places(inner: &Expr, uk: &UseKill) -> Vec<UsePlace> {
    let Some((place, _)) = place_of_expr(inner) else {
        return Vec::new();
    };
    // When the root resolves through a borrow, only the resolved
    // places are returned (the unresolved root names a borrow, never
    // a push target). When nothing resolves (e.g. a borrow param,
    // whose target lives in the caller), keep the raw place: it is
    // conservative and can only overlap a push on the same root.
    let mut out: Vec<UsePlace> = Vec::new();
    let mut visited: std::collections::HashSet<UsePlace> = std::collections::HashSet::new();
    let mut stack = vec![place.clone()];
    while let Some(p) = stack.pop() {
        if !visited.insert(p.clone()) {
            continue;
        }
        for b in uk.borrows.iter().filter(|b| b.name == p.root) {
            if let Some(t) = &b.target {
                let mut resolved = t.clone();
                resolved.segs.extend(p.segs.iter().cloned());
                if !out.contains(&resolved) {
                    out.push(resolved.clone());
                }
                stack.push(resolved);
            }
        }
    }
    if out.is_empty() {
        out.push(place);
    }
    out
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
    fn match_tail_use_is_edge_use() {
        let (cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let r = &x; let y = 1; match y { Some(v) => { *r }, _ => { 2 }, } }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, match], 2 join (both arms are tails).
        // D3 rework (muse 36722): a tail use is an edge-use on the
        // join's incoming edges, never a use of the join block itself.
        assert_eq!(cfg.blocks.len(), 3, "{}", cfg.dump());
        assert!(uk.blocks[1].uses.is_empty());
        assert!(uk.blocks[2].uses.is_empty(), "{}", uk.dump());
        assert_eq!(uk.tail_uses.len(), 1, "{}", uk.dump());
        assert_eq!(uk.tail_uses[0].id, g0);
        assert_eq!(uk.tail_uses[0].join, BlockId(2));
        assert!(!uk.tail_uses[0].loop_head);
    }

    #[test]
    fn tail_use_with_diverging_arm_edge_use_at_exit() {
        let (_cfg, uk) = usekill_of(
            "fn main() { let mut x = 0; let r = &x; let y = 1; match y { Some(v) => { return; }, _ => { *r }, } }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head, 2 join, 3 return-arm: the only block both
        // arms reach is the exit, so the tail use's join is the exit —
        // recorded as an edge-use there (D3 rework, muse 36722), not
        // as a use of the exit block.
        assert!(uk.blocks[1].uses.is_empty());
        assert!(uk.blocks[0].uses.is_empty(), "{}", uk.dump());
        assert_eq!(uk.tail_uses.len(), 1, "{}", uk.dump());
        assert_eq!(uk.tail_uses[0].id, g0);
        assert_eq!(uk.tail_uses[0].join, BlockId(0));
        assert!(!uk.tail_uses[0].loop_head);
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

    fn uses_has(uk: &UseKill, block: usize, id: BorrowId) -> bool {
        uk.blocks[block].uses.contains(&id)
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

    // --- D3 rework probes (muse 36722; SubQ first vote muse 36695) ---

    #[test]
    fn edge_conditioned_kill_retains_liveness() {
        // Item 1 (G4 in the transfer function + edge-conditioned
        // kills). `r` is created in the then-arm of the first `if`
        // and used+rebound in the then-arm of the second; the else
        // arm of the first `if` never defines it. The fixture is
        // deliberately out-of-scope (as in the G4 test above): it
        // probes the analysis machinery, not a real Rust program.
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let mut y = 1; let c1 = true; let c2 = true; if c1 { let r = &x; let a = *r; } else { let b = 0; } if c2 { let d = *r; r = &y; } else { let e = 0; } let f = 0; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 2, "{}", uk.dump());
        let (g0, g1) = (uk.borrows[0].id, uk.borrows[1].id);
        // 0 exit, 1 head [lets, if c1], 2 join1 [if c2], 3 then1
        // [let r, let a], 4 else1 [let b], 5 join2 [let f], 6 then2
        // [let d, r = &y], 7 else2 [let e]. The discriminating fact:
        // g0 is live out of the else1 arm (block 4) even though that
        // arm never defines it — the old post-hoc `∩ def_out[b]` in
        // live_out dropped it there (fixpoint shrunk too far); the
        // edge-conditioned form retains it (the join uses it, and the
        // kill in block 6 is a same-block use-then-kill, so the use
        // wins). The only last use is the then2 use.
        assert_eq!(lv.last_uses_of(g0), &[BlockId(6)], "{}", lv.dump());
        assert!(lv.last_uses_of(g1).is_empty(), "{}", lv.dump());
        assert!(live_out(&lv, 4, g0), "{}", lv.dump());
        assert!(live_out(&lv, 3, g0), "{}", lv.dump());
        assert!(live_in(&lv, 2, g0), "{}", lv.dump());
        assert!(live_in(&lv, 6, g0), "{}", lv.dump());
        assert!(!live_in(&lv, 1, g0), "{}", lv.dump());
    }

    #[test]
    fn tail_use_in_loop_has_no_last_use() {
        // Item 3 (value-tail use as a may-use on each incoming edge
        // of the join; loop-head join carries loop taint; last-use
        // never lands on the join itself). The match is the loop
        // body's statement (it lives in the loop head block — `loop`
        // builds its body into the head); its join flows back to the
        // head. The tail use (`*r`) repeats every iteration: it
        // yields no last use anywhere, and the borrow stays live at
        // the join. Note the shape: the join here is the match join
        // (block 4), not the loop head itself — `loop_head` is false
        // for it. A tail-use join that IS a loop head is not
        // producible with the current parser/builder (the D2 join is
        // first_common_reachable — the CFG join, the exit, or an arm
        // block — and arm bodies' `continue` goes through
        // parse_block_tail/parse_expr, so it does not bypass the CFG
        // join); the `loop_head` skip in the derivation is a
        // defensive guard for future D1 shapes, and it is exercised
        // only by that branch being present, not by a fixture.
        let (cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; let y = 1; loop { match y { Some(v) => { continue; }, _ => { let _a = 1; *r }, } } }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 [lets, loop], 2 loop head [match], 3 loop join,
        // 4 match join (-> 2 BackEdge), 5 continue-arm, 6 else-arm.
        assert_eq!(cfg.blocks.len(), 7, "{}", cfg.dump());
        assert_eq!(uk.tail_uses.len(), 1, "{}", uk.dump());
        assert_eq!(uk.tail_uses[0].id, g0);
        assert_eq!(uk.tail_uses[0].join, BlockId(4));
        assert!(!uk.tail_uses[0].loop_head);
        let join = uk.tail_uses[0].join;
        assert!(live_in(&lv, join.0, g0), "{}", lv.dump());
        assert!(lv.last_uses_of(g0).is_empty(), "{}", lv.dump());
    }

    #[test]
    fn tail_use_last_use_is_on_the_arm_not_the_join() {
        // Item 3 (non-loop case): a match-arm tail use is a may-use
        // on every incoming edge of the join, so the last uses land
        // on the predecessor blocks — never on the join itself, and
        // the join does not count the tail use as its own use.
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; let y = 1; match y { Some(v) => { let _a = 1; *r }, _ => { let _b = 2; 0 }, } let z = 0; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, match], 2 join [let z], 3 then-arm
        // [let _a], 4 else-arm [let _b].
        assert_eq!(uk.tail_uses.len(), 1, "{}", uk.dump());
        assert_eq!(uk.tail_uses[0].id, g0);
        assert_eq!(uk.tail_uses[0].join, BlockId(2));
        assert!(!uk.tail_uses[0].loop_head);
        assert!(uk.blocks[2].uses.is_empty(), "{}", uk.dump());
        assert!(!live_in(&lv, 2, g0), "{}", lv.dump());
        assert!(live_out(&lv, 3, g0), "{}", lv.dump());
        assert!(live_out(&lv, 4, g0), "{}", lv.dump());
        assert_eq!(lv.last_uses_of(g0), &[BlockId(3), BlockId(4)], "{}", lv.dump());
    }

    #[test]
    fn call_with_mut_arg_is_a_may_write() {
        // Item 4 (`f(&mut x)` is a may-write, not precision loss).
        let (_cfg, uk, _lv) = liveness_of(
            "fn main() { let mut x = 0; let r = &x; f(&mut x); let y = *r; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 [lets, f(&mut x), let y]: the call records a
        // may-write to `x`, and the borrow is still used after it.
        assert!(uk.blocks[1]
            .writes
            .iter()
            .any(|w| w.place.display() == "x" && w.kind == WriteKind::Call),
            "{}", uk.dump());
        assert!(uses_has(&uk, 1, g0), "{}", uk.dump());
    }

    #[test]
    fn call_with_mut_deref_arg_writes_through_borrow() {
        // Item 4 (`f(&mut *r)`): the may-write goes through the
        // borrow it dereferences.
        let (_cfg, uk, _lv) = liveness_of(
            "fn main() { let mut x = 0; let m = &mut x; f(&mut *m); }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        // 0 exit, 1 [lets, f(&mut *m)]: one may-write to `m`
        // through borrow `m`.
        assert!(uk.blocks[1].writes.iter().any(|w| w.place.display() == "m"
            && w.kind == WriteKind::Call
            && w.through_borrow.as_deref() == Some("m")),
            "{}", uk.dump());
    }

    #[test]
    fn phantom_use_is_not_a_last_use() {
        // Item 2 (last-use only from the converged live set, with a
        // real-use candidacy condition). `r` is created in the
        // then-arm but used in the else-arm — a walk-order phantom
        // (the generation is not defined on that path; the fixture
        // is deliberately out-of-scope, as in the G4 test). The
        // phantom use must not become a last-use: a phantom last-use
        // would let D5 release the name where it holds a different,
        // live generation.
        let (_cfg, uk, lv) = liveness_of(
            "fn main() { let mut x = 0; let c = true; if c { let r = &x; let a = *r; } else { let b = *r; } let d = 0; }",
            "main",
        );
        assert_eq!(uk.borrows.len(), 1, "{}", uk.dump());
        let g0 = uk.borrows[0].id;
        // 0 exit, 1 head [lets, if], 2 join [let d], 3 then [let r,
        // let a], 4 else [let b]. The else-arm use resolves to g0
        // (walk order) but g0 is not defined at the else-arm's exit,
        // so only the then-arm is a last use.
        assert!(uses_has(&uk, 4, g0), "{}", uk.dump());
        assert_eq!(lv.last_uses_of(g0), &[BlockId(3)], "{}", lv.dump());
    }
}

#[cfg(test)]
mod tests_d4 {
    use super::*;
    use crate::ast::{FnItem, Item};
    use crate::parser::parse_source;

    fn table_of(src: &str, fname: &str) -> (FnItem, DsegTable) {
        let parsed = parse_source(src).expect("parse test fn");
        let item = parsed
            .items
            .iter()
            .find_map(|i| match i {
                Item::Fn(f) if f.name == fname => Some(f.clone()),
                _ => None,
            })
            .expect("fn");
        let params = param_borrows_of(&item);
        let table = DsegTable::analyze(&item.body, &params);
        (item, table)
    }

    /// The list id of a nested list, by navigating the parsed body.
    /// (Exercises `list_id_of` on the real buffer addresses, as the
    /// pass does in `process_list`.)
    fn list_id_of_expr_list(table: &DsegTable, list: &[Stmt]) -> Option<ListId> {
        table.list_id_of(list.as_ptr())
    }

    #[test]
    fn straight_line_last_use_in_list() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let r = &x; let y = *r; let z = 0; }",
            "main",
        );
        // 0 exit, 1 [lets]: the use is statement 2 of the body.
        assert_eq!(table.list_id_of(item.body.as_ptr()), Some(ListId(0)));
        assert_eq!(table.uk.borrows.len(), 1, "{}", table.uk.dump());
        let g0 = table.uk.borrows[0].id;
        assert_eq!(table.uk.use_points[g0.0], vec![(BlockId(1), 2)]);
        assert_eq!(table.last_use_in_list(ListId(0), "r", 1, 4), Some(2));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 3, 4), None);
        assert_eq!(table.last_use_in_list(ListId(0), "r", 1, 2), None);
        assert_eq!(table.last_use_in_list(ListId(0), "q", 0, 4), None);
    }

    #[test]
    fn branch_use_counts_at_if_statement() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let c = true; let r = &x; if c { let a = *r; } else { let b = 0; } let d = *r; }",
            "main",
        );
        // Body: [let x, let c, let r, if, let d]. The then-arm use
        // counts at the `if` statement (index 3); the post-join use
        // is the last one.
        assert_eq!(table.last_use_in_list(ListId(0), "r", 2, 5), Some(4));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 2, 4), Some(3));
        // The arm lists, by AST navigation: then uses `r` at its
        // statement 0; else does not use it.
        let (then, els) = match &item.body[3] {
            Stmt::Expr(Expr::If { then, els, .. }) => (then, els),
            _ => panic!("body[3] is not an if"),
        };
        let then_id = list_id_of_expr_list(&table, then).expect("then list mapped");
        assert_eq!(table.last_use_in_list(then_id, "r", 0, 1), Some(0));
        let els_stmts = match els.as_deref() {
            Some(Expr::Block(stmts)) => stmts,
            _ => panic!("else is not a block"),
        };
        let else_id = list_id_of_expr_list(&table, els_stmts).expect("else list mapped");
        assert_eq!(table.last_use_in_list(else_id, "r", 0, 1), None);
    }

    #[test]
    fn loop_body_use_counts_at_while_statement() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let r = &x; let mut i = 0; while i < 3 { let y = *r; i = i + 1; } let z = 0; }",
            "main",
        );
        // Body: [let x, let r, let i, while, let z]. The body use
        // counts at the `while` statement (index 3).
        assert_eq!(table.last_use_in_list(ListId(0), "r", 1, 5), Some(3));
        let body = match &item.body[3] {
            Stmt::Expr(Expr::While { body, .. }) => body,
            _ => panic!("body[3] is not a while"),
        };
        let body_id = list_id_of_expr_list(&table, body).expect("loop body mapped");
        assert_eq!(table.last_use_in_list(body_id, "r", 0, 2), Some(0));
    }

    #[test]
    fn match_tail_use_counts_at_match_statement() {
        let (_item, table) = table_of(
            "fn main() { let mut x = 0; let r = &x; let y = 1; match y { Some(v) => { *r }, _ => { 2 }, } }",
            "main",
        );
        // Body: [let x, let r, let y, match]. The arm-tail use is an
        // edge-use whose head is the `match` statement (index 3).
        assert_eq!(table.uk.tail_uses.len(), 1, "{}", table.uk.dump());
        assert_eq!(table.uk.tail_uses[0].head, (BlockId(1), 3));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 1, 4), Some(3));
    }

    #[test]
    fn else_if_chain_arm_uses_map() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let c = true; let d = false; let r = &x; if c { let a = *r; } else if d { let b = *r; } else { let e = 0; } let z = 0; }",
            "main",
        );
        // Body: [let x, let c, let d, let r, if, let z]. Both arm
        // uses count at the outer `if` statement (index 4).
        assert_eq!(table.last_use_in_list(ListId(0), "r", 3, 6), Some(4));
        let (then, els) = match &item.body[4] {
            Stmt::Expr(Expr::If { then, els, .. }) => (then, els),
            _ => panic!("body[4] is not an if"),
        };
        let then_id = list_id_of_expr_list(&table, then).expect("then list mapped");
        assert_eq!(table.last_use_in_list(then_id, "r", 0, 1), Some(0));
        // The `else if` arm is built from the ORIGINAL expression
        // (D4 `build_if_chain`): its list is mapped, and its owner
        // is the outer `if` statement — without the chain fix the
        // list id lookup below would be `None`.
        let (inner_then, inner_els) = match els.as_deref() {
            Some(Expr::If { then, els, .. }) => (then, els),
            _ => panic!("else is not an if"),
        };
        let inner_then_id =
            list_id_of_expr_list(&table, inner_then).expect("else-if then list mapped");
        assert_eq!(
            table.cfg.list_owner.get(&inner_then_id),
            Some(&(ListId(0), 4))
        );
        assert_eq!(table.last_use_in_list(inner_then_id, "r", 0, 1), Some(0));
        let inner_else = match inner_els.as_deref() {
            Some(Expr::Block(stmts)) => stmts,
            _ => panic!("inner else is not a block"),
        };
        let inner_else_id =
            list_id_of_expr_list(&table, inner_else).expect("else-if else list mapped");
        assert_eq!(table.last_use_in_list(inner_else_id, "r", 0, 1), None);
    }

    #[test]
    fn value_position_list_is_unmapped_but_use_counts_at_let() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let r = &x; let c = true; let y = if c { let z = *r; } else { let w = 0; }; }",
            "main",
        );
        // The value-position `if`'s then-list is NOT split by D1, so
        // it has no list id (the pass falls back to the old scan
        // there) — but the use inside it still counts at the enclosing
        // `let` statement (index 3) for the body list.
        let init_if = match &item.body[3] {
            Stmt::Let {
                init: Some(Expr::If { then, .. }),
                ..
            } => then,
            _ => panic!("body[3] is not a let-if"),
        };
        assert_eq!(list_id_of_expr_list(&table, init_if), None);
        assert_eq!(table.last_use_in_list(ListId(0), "r", 1, 4), Some(3));
    }

    #[test]
    fn rebind_window_is_name_based() {
        let (_item, table) = table_of(
            "fn main() { let mut x = 0; let mut y = 1; let r = &x; let a = *r; r = &y; let b = *r; }",
            "main",
        );
        // Body: [let x, let y, let r, let a, r=&y, let b]. The
        // pass caps the window at the top-level rebind (index 4),
        // so the pre-rebind last use is 3; the query itself is
        // name-based (the union over generations), so a wider window
        // also sees the post-rebind use of the new generation at 5.
        assert_eq!(table.last_use_in_list(ListId(0), "r", 2, 4), Some(3));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 2, 6), Some(5));
    }
}

#[cfg(test)]
mod tests_d5 {
    use super::*;
    use crate::ast::{FnItem, Item};
    use crate::parser::parse_source;

    fn table_of(src: &str, fname: &str) -> (FnItem, DsegTable) {
        let parsed = parse_source(src).expect("parse test fn");
        let item = parsed
            .items
            .iter()
            .find_map(|i| match i {
                Item::Fn(f) if f.name == fname => Some(f.clone()),
                _ => None,
            })
            .expect("fn");
        let params = param_borrows_of(&item);
        let table = DsegTable::analyze(&item.body, &params);
        (item, table)
    }

    fn list_id_of_expr_list(table: &DsegTable, list: &[Stmt]) -> Option<ListId> {
        table.list_id_of(list.as_ptr())
    }

    fn if_arms<'a>(body: &'a [Stmt], idx: usize) -> (&'a [Stmt], Option<&'a [Stmt]>) {
        match &body[idx] {
            Stmt::Expr(Expr::If { then, els, .. }) => {
                let els_stmts = match els.as_deref() {
                    Some(Expr::Block(stmts)) => Some(stmts.as_slice()),
                    _ => None,
                };
                (then.as_slice(), els_stmts)
            }
            _ => panic!("body[{idx}] is not an if"),
        }
    }

    #[test]
    fn release_point_straight_line() {
        let (_item, table) = table_of(
            "fn main() { let mut x = 0; let r = &x; let y = *r; x = 1; }",
            "main",
        );
        // Body: [let x, let r, let y, x=1]. The release point is
        // after the last use (index 2); no other index qualifies.
        assert!(table.is_release_point(ListId(0), 2, "r", 1, 4));
        assert!(!table.is_release_point(ListId(0), 1, "r", 1, 4));
        assert!(!table.is_release_point(ListId(0), 3, "r", 1, 4));
    }

    #[test]
    fn release_point_in_arm_b_d() {
        let (item, table) = table_of(
            "fn f(c: bool) -> i32 { let mut x = 0; let r = &x; if c { let a = *r; x = 1; } return 0; }",
            "f",
        );
        // Body: [let x, let r, if, return]. Then-arm: [let a, x=1].
        // The in-arm release point is after the use (arm index 0);
        // the join position (after the `if`) is a candidate too —
        // the pass picks the arm one (inner lists are processed
        // first) and suppresses the join release via `released_below`.
        let (then, _els) = if_arms(&item.body, 2);
        let then_id = list_id_of_expr_list(&table, then).expect("then list mapped");
        assert!(table.is_release_point(then_id, 0, "r", 0, 2));
        assert!(!table.is_release_point(then_id, 1, "r", 0, 2));
        assert!(table.is_release_point(ListId(0), 2, "r", 1, 4));
    }

    #[test]
    fn release_point_join_when_used_after() {
        let (item, table) = table_of(
            "fn f(c: bool) -> i32 { let mut x = 0; let r = &x; if c { let a = *r; } let b = *r; x = 1; return 0; }",
            "f",
        );
        // Body: [let x, let r, if, let b, x=1, return]. The borrow
        // is used after the `if`, so the arm is NOT a release point
        // (the use after the join keeps it live-out of the arm); the
        // release point is after the post-join use (index 3).
        let (then, _els) = if_arms(&item.body, 2);
        let then_id = list_id_of_expr_list(&table, then).expect("then list mapped");
        assert!(!table.is_release_point(then_id, 0, "r", 0, 1));
        assert!(table.is_release_point(ListId(0), 3, "r", 1, 6));
        assert!(!table.is_release_point(ListId(0), 2, "r", 1, 6));
    }

    #[test]
    fn release_point_loop_body_is_not_a_point() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let r = &x; let mut i = 0; while i < 3 { let y = *r; i = i + 1; } x = 1; }",
            "main",
        );
        // Body: [let x, let r, let i, while, x=1]. The body use is
        // live-out of the body block via the back edge, so no
        // release point exists inside the body; the release point is
        // after the `while` statement (index 3).
        let body = match &item.body[3] {
            Stmt::Expr(Expr::While { body, .. }) => body,
            _ => panic!("body[3] is not a while"),
        };
        let body_id = list_id_of_expr_list(&table, body).expect("loop body mapped");
        assert!(!table.is_release_point(body_id, 0, "r", 0, 2));
        assert!(table.is_release_point(ListId(0), 3, "r", 1, 5));
    }

    #[test]
    fn release_point_in_body_created_borrow() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let mut i = 0; while i < 3 { let r = &x; let y = *r; x = 1; i = i + 1; } return 0; }",
            "main",
        );
        // Body: [let x, let i, while, return]. Loop body:
        // [let r, let y, x=1, i=i+1]. The borrow is created inside
        // the body each iteration (D0 l_d); its only use is the
        // `let y` (body index 1) and its def precedes every use in
        // the body block, so the release point is after the use
        // (body index 1) even though block-level liveness reports it
        // live-out via the back edge (D2-G1): the next iteration
        // re-creates it before any use.
        let body = match &item.body[2] {
            Stmt::Expr(Expr::While { body, .. }) => body,
            _ => panic!("body[2] is not a while"),
        };
        let body_id = list_id_of_expr_list(&table, body).expect("loop body mapped");
        assert!(table.is_release_point(body_id, 1, "r", 0, 4));
        assert!(!table.is_release_point(body_id, 0, "r", 0, 4));
        assert!(!table.is_release_point(body_id, 2, "r", 0, 4));
    }

    #[test]
    fn release_point_before_rebind() {
        let (_item, table) = table_of(
            "fn main() { let mut x = 0; let mut y = 1; let mut r = &x; let a = *r; r = &y; let b = *r; return 0; }",
            "main",
        );
        // Body: [let x, let y, let r, let a, r=&y, let b, return].
        // The old generation's last use is index 3; the rebind at 4
        // must not block its release point (the pass emits the cell
        // copy-back there, not `!r;`): the new generation's later
        // use is outside the old generation's window [2, 4).
        // (m4_mut_rebind: without the window scope the copy-back
        // was lost and `*r = 1` never wrote back.)
        assert!(table.is_release_point(ListId(0), 3, "r", 2, 4));
        assert!(!table.is_release_point(ListId(0), 4, "r", 2, 4));
        assert!(table.is_release_point(ListId(0), 5, "r", 4, 7));
    }

    #[test]
    fn release_point_rebind_window_in_loop_body() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let mut y = 1; let mut r = &x; let mut i = 0; while i < 3 { r = &y; let a = *r; i = i + 1; } }",
            "main",
        );
        // Body: [let x, let y, let r, let i, while]. Loop body:
        // [r=&y, let a, i=i+1]. The entry generation has no use in
        // the body before its rebind at 0 (empty window); the new
        // generation's use at 1 is live-out via the back edge, so
        // there is no in-body release point for either generation.
        let body = match &item.body[4] {
            Stmt::Expr(Expr::While { body, .. }) => body,
            _ => panic!("body[4] is not a while"),
        };
        let body_id = list_id_of_expr_list(&table, body).expect("loop body mapped");
        assert_eq!(table.last_use_in_list(body_id, "r", 0, 0), None);
        assert!(!table.is_release_point(body_id, 0, "r", 0, 0));
        assert!(!table.is_release_point(body_id, 1, "r", 0, 3));
    }

    #[test]
    fn release_point_both_arms() {
        let (item, table) = table_of(
            "fn f(c: bool) -> i32 { let mut x = 0; let r = &x; if c { let a = *r; } else { let b = *r; } return 0; }",
            "f",
        );
        // Each arm releases after its own last use (one release per
        // path); the join position is a candidate too, suppressed by
        // the pass once the arms release.
        let (then, els) = if_arms(&item.body, 2);
        let then_id = list_id_of_expr_list(&table, then).expect("then list mapped");
        let else_stmts = els.expect("else is a block");
        let else_id = list_id_of_expr_list(&table, else_stmts).expect("else list mapped");
        assert!(table.is_release_point(then_id, 0, "r", 0, 1));
        assert!(table.is_release_point(else_id, 0, "r", 0, 1));
        assert!(table.is_release_point(ListId(0), 2, "r", 1, 4));
    }
}

#[cfg(test)]
mod tests_d6 {
    use super::*;
    use crate::ast::{FnItem, Item};
    use crate::parser::parse_source;

    fn table_of(src: &str, fname: &str) -> (FnItem, DsegTable) {
        let parsed = parse_source(src).expect("parse test fn");
        let item = parsed
            .items
            .iter()
            .find_map(|i| match i {
                Item::Fn(f) if f.name == fname => Some(f.clone()),
                _ => None,
            })
            .expect("fn");
        let params = param_borrows_of(&item);
        let table = DsegTable::analyze(&item.body, &params);
        (item, table)
    }

    fn list_id_of(table: &DsegTable, list: &[Stmt]) -> Option<ListId> {
        table.list_id_of(list.as_ptr())
    }

    fn while_body<'a>(body: &'a [Stmt], idx: usize) -> &'a [Stmt] {
        match &body[idx] {
            Stmt::Expr(Expr::While { body, .. }) => body,
            _ => panic!("body[{idx}] is not a while"),
        }
    }

    fn escaping_displays(table: &DsegTable, body: &[Stmt]) -> Vec<String> {
        table
            .escaping_ref_places(body)
            .iter()
            .map(|p| p.display())
            .collect()
    }

    #[test]
    fn live_at_point_unused_borrow_l_c2() {
        let (_item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); let r = &v; v.push(30); return 0; }",
            "main",
        );
        // Body: [let v, let r, push, return]. `r` is never used, so
        // it is dead at the push (index 2).
        assert!(!table.is_live_at_point(ListId(0), 2, "r"));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 0, 4), None);
    }

    #[test]
    fn live_at_point_used_after_push() {
        let (_item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; v.push(30); println!(\"{}\", r[0]); return 0; }",
            "main",
        );
        // Body: [let v, push, let r, push, println, return]. The use
        // at 4 keeps `r` live at the push (index 3).
        assert!(table.is_live_at_point(ListId(0), 3, "r"));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 0, 6), Some(4));
    }

    #[test]
    fn live_at_point_loop_body_use_stays_live() {
        let (item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; let mut i = 0; while i < 3 { v.push(30); println!(\"{}\", r[0]); i = i + 1; } return 0; }",
            "main",
        );
        // Body: [let v, push, let r, let i, while, return]. Loop body:
        // [push, println, i=i+1]. The use at body 1 — and the back
        // edge to it — keeps `r` live at the in-body push (D0 L-c).
        let body = while_body(&item.body, 4);
        let body_id = list_id_of(&table, body).expect("loop body mapped");
        assert!(table.is_live_at_point(body_id, 0, "r"));
    }

    #[test]
    fn live_at_point_if_arm_use_then_push() {
        let (_item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; if true { println!(\"{}\", r[0]); } v.push(30); return 0; }",
            "main",
        );
        // Body: [let v, push, let r, if, push, return]. The push sits
        // in the join block; the arm use maps to the `if` (index 3),
        // before the push, so `r` is dead at the push (index 4).
        assert!(!table.is_live_at_point(ListId(0), 4, "r"));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 0, 6), Some(3));
    }

    #[test]
    fn live_at_point_push_in_loop_unused() {
        let (item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); let r = &v; let mut i = 0; while i < 3 { v.push(30); i = i + 1; } return 0; }",
            "main",
        );
        // Body: [let v, let r, let i, while, return]. Loop body:
        // [push, i=i+1]. `r` is never used: dead at the in-body push.
        let body = while_body(&item.body, 3);
        let body_id = list_id_of(&table, body).expect("loop body mapped");
        assert!(!table.is_live_at_point(body_id, 0, "r"));
    }

    #[test]
    fn live_at_point_body_created_borrow_shortcut() {
        let (item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let mut i = 0; while i < 3 { let r = &v; println!(\"{}\", r[0]); v.push(30); i = i + 1; } return 0; }",
            "main",
        );
        // Body: [let v, push, let i, while, return]. Loop body:
        // [let r, println, push, i=i+1]. `r` is created in the body
        // and its only use (body 1) precedes the push (body 2): the
        // D5 `def_before_uses_in_block` shortcut says dead despite
        // live-out via the back edge. At the `let` itself (body 0)
        // it is live (the use follows).
        let body = while_body(&item.body, 3);
        let body_id = list_id_of(&table, body).expect("loop body mapped");
        assert!(table.is_live_at_point(body_id, 0, "r"));
        assert!(!table.is_live_at_point(body_id, 2, "r"));
    }

    #[test]
    fn live_at_point_same_statement_use() {
        let (_item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; v.push(*r); return 0; }",
            "main",
        );
        // Body: [let v, push, let r, push(*r), return]. A use in the
        // push statement itself counts as live (matches Rust).
        assert!(table.is_live_at_point(ListId(0), 3, "r"));
    }

    #[test]
    fn live_at_point_use_in_later_arm() {
        let (_item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; v.push(30); if true { println!(\"{}\", r[0]); } return 0; }",
            "main",
        );
        // Body: [let v, push, let r, push, if, return]. The arm use
        // (index 4) keeps `r` live-out of the push's block, so the
        // push (index 3) is live.
        assert!(table.is_live_at_point(ListId(0), 3, "r"));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 0, 6), Some(4));
    }

    #[test]
    fn live_at_point_value_match_tail_use() {
        let (_item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; v.push(30); let y = match Some(1) { Some(n) => *r, None => 0, }; return 0; }",
            "main",
        );
        // Body: [let v, push, let r, push, let y, return]. The only
        // use of `r` is a match-arm tail use — but the match is in
        // VALUE position, so D1 does not split it (v1 gap): the whole
        // `let` stays in one block and the tail use is recorded as a
        // plain BLOCK use (verified by dump: block 1 uses=[0]). The
        // block query sees it via the intra-block clause, and the list
        // query counts it at its head statement (index 4).
        assert!(table.is_live_at_point(ListId(0), 3, "r"));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 0, 6), Some(4));
    }

    #[test]
    fn live_at_point_stmt_match_tail_use() {
        let (_item, table) = table_of(
            "fn main() -> i32 { let mut v: Vec<i32> = Vec::new(); v.push(10); let r = &v; v.push(30); match Some(1) { Some(n) => *r, None => 0, } return 0; }",
            "main",
        );
        // Body: [let v, push, let r, push, match, return]. The use
        // of `r` is a REAL tail use (statement-position match): an
        // edge-use on the arm -> join edges. The block query still
        // sees it: the D3 edge rule puts the generation in the arm
        // blocks' live_in, hence in the push block's live_out. The
        // list query counts it at its head statement (index 4).
        assert!(table.is_live_at_point(ListId(0), 3, "r"));
        assert_eq!(table.last_use_in_list(ListId(0), "r", 0, 6), Some(4));
    }

    #[test]
    fn gate_escaping_call_arg_blocks() {
        let (item, table) = table_of(
            "fn main() { let mut v: Vec<i32> = Vec::new(); let m2 = f(&mut v); }",
            "main",
        );
        // `&mut v` passed to a call whose value is bound: the borrow
        // may escape as the call's result (P-M shape).
        assert_eq!(escaping_displays(&table, &item.body), vec!["v".to_string()]);
    }

    #[test]
    fn gate_let_init_ref_does_not_count() {
        let (item, table) = table_of(
            "fn main() { let mut v: Vec<i32> = Vec::new(); let r = &v; }",
            "main",
        );
        // Tracked creation: the pass itself owns this borrow.
        assert!(escaping_displays(&table, &item.body).is_empty());
    }

    #[test]
    fn gate_bare_call_arg_does_not_count() {
        let (item, table) = table_of(
            "fn main() { let mut v: Vec<i32> = Vec::new(); f(&mut v); }",
            "main",
        );
        // Bare statement: the call's value is discarded, so the
        // `&mut` cannot escape as a bound alias.
        assert!(escaping_displays(&table, &item.body).is_empty());
    }

    #[test]
    fn gate_ref_under_deref_does_not_count() {
        let (item, table) = table_of(
            "fn main() { let mut v: Vec<i32> = Vec::new(); let x = *(&mut v[0]); }",
            "main",
        );
        // The `&mut` is consumed immediately by the deref.
        assert!(escaping_displays(&table, &item.body).is_empty());
    }

    #[test]
    fn gate_reborrow_through_borrow_resolves() {
        let (item, table) = table_of(
            "fn main() { let mut v: Vec<i32> = Vec::new(); let r = &v; let m2 = f(&mut *r); }",
            "main",
        );
        // `&mut *r` resolves through `r`'s target: the gate sees `v`.
        assert_eq!(escaping_displays(&table, &item.body), vec!["v".to_string()]);
    }
}

#[cfg(test)]
mod tests_dcore {
    use super::*;
    use crate::ast::{FnItem, Item};
    use crate::parser::parse_source;

    fn table_of(src: &str, fname: &str) -> (FnItem, DsegTable) {
        let parsed = parse_source(src).expect("parse test fn");
        let item = parsed
            .items
            .iter()
            .find_map(|i| match i {
                Item::Fn(f) if f.name == fname => Some(f.clone()),
                _ => None,
            })
            .expect("fn");
        let params = param_borrows_of(&item);
        let table = DsegTable::analyze(&item.body, &params);
        (item, table)
    }

    #[test]
    fn first_use_in_list_finds_earliest() {
        // r_a2 shape: 0 let x, 1 let r, 2 let s, 3 *s=9, 4 println *s,
        // 5 *r=1, 6 println x, 7 return.
        let (item, table) = table_of(
            "fn main() -> i32 { let mut x = 5; let r = &mut x; let s = &mut *r; *s = 9; println!(\"{}\", *s); *r = 1; println!(\"{}\", x); return 0; }",
            "main",
        );
        let list = table
            .list_id_of(item.body.as_ptr())
            .expect("top list mapped");
        // `r` is first used at-or-after 3 by the assign target `*r = 1` (5).
        assert_eq!(table.first_use_in_list(list, "r", 1, 8, 3), Some(5));
        assert_eq!(table.first_use_in_list(list, "r", 1, 8, 5), Some(5));
        assert_eq!(table.first_use_in_list(list, "r", 1, 8, 6), None);
        // `s` is first used at-or-after 3 by the write itself (3).
        assert_eq!(table.first_use_in_list(list, "s", 2, 8, 3), Some(3));
        assert_eq!(table.first_use_in_list(list, "s", 2, 8, 4), Some(4));
        assert_eq!(table.first_use_in_list(list, "s", 2, 8, 5), None);
        // Unknown name: no use.
        assert_eq!(table.first_use_in_list(list, "q", 0, 8, 0), None);
    }

    #[test]
    fn first_use_in_list_stops_at_rebind() {
        let (item, table) = table_of(
            "fn main() { let mut x = 0; let mut y = 1; let r = &x; let a = *r; r = &y; let b = *r; }",
            "main",
        );
        let list = table
            .list_id_of(item.body.as_ptr())
            .expect("top list mapped");
        // The rebind at 4 ends generation 0: `to` = 4, so the use at
        // 5 does not count for the first generation's window.
        assert_eq!(table.first_use_in_list(list, "r", 2, 4, 0), Some(3));
        assert_eq!(table.first_use_in_list(list, "r", 2, 4, 4), None);
    }
}
