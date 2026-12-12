# rustc differential harness (legacy entry point)

For each selected .rsa file, use the independently installed rustc
(--edition 2021 -O) as the source oracle. The default invocation checks source
acceptance; it does **not** certify that translations run correctly. Use
--full-chain for an actual target executable and raw stdout/exit-status comparison.

     tools/rustc-diff/run.sh --corpus /path/to/cases --out /path/to/empty-results
     RUSTC=/path/to/rustc R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
       tools/rustc-diff/run.sh --full-chain --corpus /path/to/cases --out /path/to/new-results
     python3 -B tools/rustc-diff/test_run_legacy.py

## Inputs, stages and output

- Repeat --corpus for multiple directories. The default is the checked-in
  corpus subdirectories. **Every selected directory must contain a .rsa file**;
  case IDs (<directory basename>/<file stem>) must be unique. The legacy
  wrap_rs.py accepts the exact entry shape fn main() -> i32 {; unsupported
  wrapper shapes are infrastructure failures, not source rejections.
- Explicit --out and RDIFF_OUT must name new or empty folders. Otherwise the
  driver creates and prints a fresh run directory under tools/rustc-diff/out.
  Raw stdout, stderr and texts remain available there. results.tsv keeps the
  legacy initial columns and adds oracle runtime rc, reason and coverage.
- RUSTC defaults to rustc in PATH. R2A defaults to the repo's debug binary;
  when it is missing and R2A was not explicitly set, the existing auto-build
  uses the installed stable toolchain and Cargo offline/locked mode.
- In --full-chain, prefer SLA_BIN and SA_EXE (or sla and sa from PATH).
  The driver runs SLA check, SLA-to-SA, SA check, SA native build, then
  executes the result. Explicit legacy SLA=/path/to/checkout still selects its
  target/debug/sla build-exe interface when SLA_BIN is unset. Set library and
  SDK environment variables as usual for your installed toolchain.
- RDIFF_TIMEOUT defaults to 60 seconds per stage. Do not run unreviewed
  fixtures or supply untrusted replacement tool commands.

## Explicit rejection contract

For a legitimate, independently established source rejection, place a
rejections.tsv next to the .rsa files in that corpus. It has exactly three
tab-separated columns, a name without .rsa, a primary rustc error code or
literal diagnostic fragment, and a literal fragment of the primary
rust2asm error. For example (separators are literal tabs):

     name	rustc_diagnostic	r2a_diagnostic
     unused-format-argument	argument never used	argument never used

An E-code must match rustc's primary code. Both compilers must return 1 with
named language diagnostics, and neither may emit an accepted artifact.
Unknown or duplicate declarations fail. Both compilers merely exiting nonzero,
different diagnostics, or a stray match in a source excerpt is **not** agreement.
Existing expected.tsv files and --gen-expected are oracle-only audit output
and cannot silently approve a candidate rejection. Historical negative cases
need a reviewed reason pair; they are not auto-whitelisted from legacy counts.

## Verdicts

- MATCH with source-acceptance covers compilation/lowering acceptance only;
  expected-rejection covers the declared pair; full-chain covers execution
  with equal exit status and raw stdout. Stderr is retained, not normalized into stdout.
- MISMATCH, MISMATCH-REJECT and MISMATCH-OUT are red; all return 1 in aggregate
  unless another case prevented verification. INFRA, an empty suite, duplicate
  IDs, missing tool or timeout returns 2. A failed build is not a successful run.

## Portable formatting argument regression

For the ordinary formatting correctness gate, build rust2asm with a stable
Rust toolchain and run:

    cargo +stable test --manifest-path rust2asm/Cargo.toml --test format_eval
    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_format_eval.py --out /path/to/new-results

The first command checks generated order and diagnostics through the
rust2asm CLI. The second requires the native SA/SLA standard libraries
configured for your build. Its native path records raw stdout, stderr and
exit status at each stage and compares against a fresh rustc oracle.

For the typed arithmetic regression, the same four tool overrides work with
check_numeric.py. That suite distinguishes ordinary raw runtime parity from
its separately declared arithmetic failure classes.

## Scalar function tails

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_scalar_tail.py --out /path/to/new-results

The gate uses the same Rust source in both compilers and compares native
exit status, stdout, and stderr. It also checks source error categories and
reports deliberate subset limits separately. The supported forms are a final
expression or a direct final `if`/`else` (including `else if`) of a function
declared with `bool`, `i32`, `i64`, `u32`, or an ordinary same-module type alias
to one of them. The alias chain is resolved in the function's own module,
including file modules, and its source type must be an unshadowed primitive.
In a non-generic function with such a tail, `-> self::Alias` and
`-> crate::Alias` also work when `Alias` is declared in the selected module
or crate root, respectively. Alias expansion uses that declaration scope,
not the caller's. A private root alias remains visible to descendants. The
compiler checks the actual binding before normalizing the signature.
The parse-only CLI recognizes the syntax; `--emit-sla` verifies the type
after loading the crate and before generating any SLA.
These forms use the checked explicit return path. A semicolon does not become
an implicit return; a value-bearing `if` outside the tail is still outside
the subset. This does not add general block values, qualified aliases in
other type positions, deeper paths or imported aliases, or implicit
aggregate/reference returns.

## Bounded builtin `Default` derive

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_derive_default.py --out /path/to/new-results

`#[derive(Default)]` is supported on a nonempty named struct with directly
spelled, unshadowed `bool`, `i32`, `i64`, or `u32` fields. A direct zero-argument
`Type::default()` in a non-generic function in the same module constructs a
fresh checked struct literal with `false` or zero per field. This is not
general trait lowering: imported types, trait-qualified calls, generic calls,
other derives, mixed derive lists, and unproven trait bindings remain out of
scope. A resolved ordinary function still wins; no derived call is substituted
when an inherent `impl` is present (inherent lowering remains unsupported).
The gate distinguishes byte-exact native execution, invalid source, and
deliberate subset refusals.

## Missing direct alias targets

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_alias_target.py --out /path/to/new-results

The frontend diagnoses a definitely missing name in a module declaration
`type Alias = Name;`, `self::Name`, or `crate::Name`, even when the alias
is unused. The check runs after import resolution and before SLA emission;
parse-only success is not type validation. Bound, prelude, and SDK names are
not required to have an SLA representation just to declare an unused alias.
Compound type shapes, longer paths, alias cycles, kind/visibility rules, and
other expression/annotation sites are not expanded by this check.

## Scalar short-circuiting

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_short_circuit.py --out /path/to/new-results

The gate checks exact evaluation order in ordinary value, call, return,
condition, and loop positions. When a literal `false &&` or `true ||` skips
its right operand, source type errors still apply but the zero-divisor
runtime-panic lint does not. Reachable integer division/remainder continues
to be diagnosed or guarded as before. This is not general constant folding
or support for arbitrary block values on a Boolean operand.

## Positive scalar last-use coverage

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_nll_positive.py --out /path/to/new-results

All eight fixtures are Rust-valid observations of nonescaping scalar
borrows: straight-line shared/mutable last use, one- and two-branch use,
disjoint locals/fields, a loop-local borrow, and sequential call arguments.
Every case must compile and run through both check/build stages, with exact
exit status, stdout and stderr against rustc. No refusal is counted as a
pass. This is bounded positive coverage, not a general borrow-check proof.

## Explicit zero fill and sign-aware numeric padding

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_format_padding.py --out /path/to/new-results

In the supported numeric Display/radix paths, `{:05}` is the independent
sign-aware zero flag, while `{:0>5}` is a right-aligned explicit fill
character. The numeric flag overrides explicit alignment and fill; text
ignores the flag and still respects its explicit fill character. The gate
compares raw native results against rustc and does not waive failures in
SLA check/build. In particular, a Zig SLA codegen failure of advanced
formatting helpers is a separate target blocker, not a native pass.

## Loop-header braces

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_loop_headers.py --out /path/to/new-results

Braces in `while flag {}`, `while n < limit {}`, and `for _ in 0..limit {}`
start the body instead of constructing a struct from the preceding name.
As with `if`, put any struct literal in parentheses or in a delimited
argument inside the header. The differential gate checks native loop and
bound evaluation against rustc and source rejection of non-Boolean
conditions, definite scalar non-iterables and mismatched integer range
bounds. This does not add inclusive ranges, general block values, or
arbitrary iterators. In particular, a Rust-valid empty-body iteration of
a `Vec<i32>` reaches the existing ownership checker but can still be
rejected there; it is not counted as supported.

## Unit function fallthrough

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_unit_fallthrough.py --out /path/to/new-results

Functions with no declared return type or a directly written `-> ()` use
the existing RSA unit convention: the generated function returns zero on
fallthrough, including when the final statement is an `if`/`else` with
statements or empty arms. Explicit early returns still exit at their original
sites, and scalar-valued tails keep their original lowering. A unit `main`
cannot declare parameters. The gate compares raw native status and outputs
and separately checks invalid source and known limits. Unit aliases, general
tuple/block expressions, and `Result`- or nominal-typed entry points do not
gain a zero-exit fallback from this change.

## Closed literal statements after a unit return

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_dead_unit_tail.py --out /path/to/new-results

After a direct top-level `return;` in a unit function, a suffix of plain
unqualified `println!("literal");` statements and `if` arms made only of
those statements with literal Boolean conditions is not emitted into SLA.
This prevents an unreachable trailing block that the target could not
terminate. The full body still passes through parsing, source checks,
ownership checks, and ordinary lowering; only successful output is eligible
for truncation. A return inside a branch is not a cutoff. Bindings, computed
conditions, extra formatting arguments or placeholders, qualified macros, and other
unproven dead statements keep their previous behavior. This is not a
general reachability analysis or a new support claim for other dead code.

## Jumps at the end of a block

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_brace_jumps.py --out /path/to/new-results

An ordinary function, branch or loop block can end with `return`,
`return value`, `break` or `continue` immediately before `}`. Those forms
produce the same AST statements and SLA as their semicolon forms; return
type checks and loop-depth checks still apply. Brace-bodied match arms also
accept a final `return`. This does not add value-bearing or labeled breaks,
single-expression match-arm jumps, or new types of return values.

## Unit result expressions

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_unit_values.py --out /path/to/new-results

For a function with no return annotation or a direct `-> ()`, a final `()`
or `return ()` uses the existing zero-valued target return convention.
Unqualified `println!` used as the final result or returned explicitly runs
once as a statement before the zero return. A direct no-argument tail call
must resolve to an in-crate function with that source unit signature, not a
local value, an external signature with no return information, or a function
that returns a scalar. The special target entry point is not eligible. The
source result still goes through normal checks.
This does not add arbitrary block or branch values, unit aliases, qualified
macro results or tuple lowering. The narrower scalar-argument tail call
form has a separate gate below.

## Static module files

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_module_files.py --out /path/to/new-results

With `rust2asm --emit-sla main.rs main.sla`, a static `mod helper;`
looks for `helper.rs` and `helper/mod.rs`. Both files present is an error,
as in Rust. File-backed children follow the Rust directory for their
module, including those declared in inline modules. Legacy `.rsa` entries
still use only `.rsa` candidates, with their existing flat-file precedence
and inline-directory behavior. The two layouts never fall back to each other.

Rust-layout module candidates must be ordinary source files beneath the
explicit entry's resolved directory; symbolic links on the entry file or
inside its module tree are refused. Use a stable, trusted project tree;
these layout checks are not a filesystem sandbox. `#[path]` remains unsupported;
Cargo dependency handling and package imports are unchanged. The one-argument parse-only
CLI still checks only the named input file, not its module tree.

## Scalar if initializers

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_scalar_if_init.py --out /path/to/new-results

A direct `let value: i32 = if condition { a } else { b };` works for
unshadowed `bool`, `i32`, `i64` and `u32`. An arm must be a single scalar
literal, a proven scalar local, or a direct zero-argument scalar function
call whose declaration can be resolved in the crate. Conditions can be a
Boolean operand of the same forms or a comparison of such operands. The
condition runs once and only the selected arm runs. Both arms' source types
are checked before emitting target widths, and writing `a;` discards its value
rather than making it a branch result. Untyped/aliased bindings, indirect or
argument-bearing calls in this form, and general statement blocks or
borrow-valued results are still outside this slice.

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_scalar_if_chain.py --out /path/to/new-results

The same direct, typed `let` form also accepts repeated `else if` branches
before the required final `else { value }`. Every condition and value is
source-checked, including those not reached during execution. Conditions
run in order until the first match, and only the selected arm computes its
value. This does not extend parenthesized or inferred initializers,
alternate patterns, computed arms or arm statement blocks.

A value arm may also introduce the same immutable, explicitly typed
scalar bindings as a direct scalar block initializer:

    let value: i32 = if selected {
        let base: i32 = 4;
        base
    } else {
        6
    };

Each arm has its own scope and inherits the declared result type.
Bindings cannot be read by another arm or by a later `else if`
condition. Initializers run only within the chosen arm, once each.
Unselected arms still pass source checks. This adds no inferred or
owned locals, mutations, other statements, or early exits inside these
value arms.

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_scalar_if_branch_block.py --out /path/to/new-results

## Literal i32 statement matches

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_i32_match.py --out /path/to/new-results

An integer-literal `match` used as a statement may select on a proven
`i32` local or an `i32` literal. Write distinct signed decimal patterns,
each with a brace-delimited statement arm, and one final `_` arm. A pattern
may use digit separators or an `i32` suffix. The existing source match
passes check every arm, then the target compares the pure scalar in order
and only runs the selected arm. The enum match path is unchanged.

This does not add general match values, inferred or different-width
scrutinees, computed scrutinees, guards, ranges, alternative patterns,
or duplicate/early wildcard arms.

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_i32_match_assign.py --out /path/to/new-results

The brace arms of this statement form can contain `local = value;` and
`local += value;`. The target must be an already-initialized mutable bare local with proven
`bool`, `i32`, `i64` or `u32` type (`+=` requires an integer).
Values are pure scalar literals or proven scalar locals, optionally combined
with one addition or comparison. For Boolean operands only `==` or `!=`
are admitted. The ordinary assignment passes check all arms, but only
the selected arm runs. Calls, owned values, projected targets, other
compound operators, omitted assignment semicolons, and new assignments
in enum or value-producing arms are not included in this slice. This path
uses the ordinary target literal form, so a signed minimum with magnitude
outside the target's signed literal range is diagnosed before emission.

## Scalar values from literal i32 matches

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_i32_match_value.py --out /path/to/new-results

A direct `let value: i32 = match code { 1 => 7, _ => 8 };` may
return an unshadowed `bool`, `i32`, `i64` or `u32`. The scrutinee
must be a proven `i32` local or literal; the patterns are distinct
signed decimal literals followed by one final `_`. A simple arm can be
a scalar literal, a proven scalar local, or a resolved direct zero-argument
scalar function in this crate. A semicolon discards its value.

These value arms may also use braces with the same immutable, explicitly
typed scalar bindings as a direct scalar block initializer. In that case
a local scrutinee must have its initial value from the declaration or
be a parameter. Its already-computed value selects the arm; the arm's
local bindings stay in their own scope and are evaluated only after
selection. Every arm still undergoes source checks. Statement and enum
matches are unchanged.

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_i32_match_branch_block.py --out /path/to/new-results

This slice does not add arbitrary match expressions, inferred or aliased
result types, computed scrutinees, general arm statements, guards, or other
patterns. The existing source checker still rejects an explicitly
suffixed signed minimum (e.g. `-2147483648i32`); the unsuffixed literal
in a simple matching typed arm is supported.

## Statement if-let on a unit enum

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_unit_if_let.py --out /path/to/new-results

`if let Mode::Ready = mode { statements; } else { statements; }` accepts
a qualified unit variant of an in-crate enum whose declarations are all
unit variants. The scrutinee must be a proven immutable parameter or
an immutable local initialized directly with a visible variant of the
same enum. An optional type annotation must resolve to that exact enum.
An omitted `else` makes the other arm empty, and only the selected arm
runs. Statements use the existing enum-match arm grammar; there are
no new bindings, moves, borrow behavior, or value-producing arms.

Tuple variants, even empty tuple variants, arbitrary scrutinee
expressions, aliases that the normal type checker does not equate, and
`if let` in a value position are not added. The normal Match ownership
checks still run and can conservatively reject later uses of the same
enum. Those Rust-valid cases are reported as outside this slice, not as
invalid Rust or native parity.

## Direct typed scalar block initializers

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_scalar_block_init.py --out /path/to/new-results

A direct `let answer: i32 = { let base: i32 = 4; base };` accepts the
unshadowed `bool`, `i32`, `i64` and `u32` types. Inside the block, each
binding must be immutable, explicitly typed and initialized, with an
ordinary lowercase or underscore-prefixed local name (not a constructor
pattern or keyword). The result is a final expression without a semicolon. Initializers and results
accept scalar literals, proven initialized local reads, known bare
zero-argument scalar functions, or one addition/comparison of pure
scalar atoms. Comparisons of Boolean values use equality or inequality.

Bindings introduced in this block get distinct target local names;
a binding is not visible on its own right side or after this block.
Evaluation stays at the original site and each initializer runs once,
even if its value is read repeatedly. A skipped enclosing branch does
not run its block. This does not extend general Rust block values,
inferred or aliased results, owned bindings, mutation, other statements,
nested blocks, or the target's signed literal magnitude.

## Direct i32 inclusive range loops

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_inclusive_range.py --out /path/to/new-results

`for n in 1..=3 { ... }` accepts ordinary immutable bindings or `_` and
direct ranges with two signed i32 bounds. A bound may be a checked integer
literal, a proven initialized i32 local or parameter, or a resolved
zero-argument in-crate function returning i32. The bounds run once in source
order, even for a reversed, empty range. The last element is included
without incrementing at i32::MAX. Break and continue retain the same loop
targets; half-open ranges are unchanged.

Range values, parentheses around the entire range, widths inferred only
from the body, arbitrary endpoint expressions, other widths, delayed
initialization, and complex patterns are not added. Valid Rust
outside this subset receives a diagnostic and is not counted as native
parity. The suite separately checks source-invalid bounds and assignment
to the immutable loop variable.

## Direct scalar function tail blocks

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_scalar_tail_block.py --out /path/to/new-results

A direct, final brace expression such as
`fn answer() -> i32 { { let base: i32 = 4; base } }` is accepted in a
non-generic helper with an explicit, unshadowed `bool`, `i32`, `i64` or
`u32` result. It uses the typed scalar block subset above: each local
is immutable, explicitly typed, initialized, and scoped to the block.
The final value must match the declared return type; a semicolon inside
the block discards the value and is not equivalent. An outer return
that exits first does not run the block.

Aliases, generic helpers, `main`, extra brace expressions inside `if` arms,
and discarded nonterminal blocks are unchanged. This does not introduce
general block values, inferred or owned bindings, or additional statements.
The direct explicit return form has its own gate below.

## Bare scalar statement scopes

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_scalar_statement_scope.py --out /path/to/new-results

A direct bare block in a non-generic unit-returning function can begin with
an immutable, initialized `let` annotated with unshadowed `bool`, `i32`,
`i64` or `u32`. The block keeps each local in its own lexical scope.
Its initializer still sees the old binding of a shadowed name when one
exists. The same checked initializer expressions as scalar value blocks
are supported.

These bindings can be interleaved with ordinary unqualified `println!`
statements. For this slice their format must be a literal with plain
positional substitutions, and all explicit operands must be already
declared locals of this block. Outside locals, named captures, width and
other formatting specs inside this new block are not added. Scope syntax
does not widen explicit block returns, nested statement scopes, scopes
after direct returns, ownership, mutation, or control statements.

## Explicit scalar pair bindings

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_scalar_pair_binding.py --out /path/to/new-results

A direct statement such as `let (left, right): (i32, i32) = (2, 3);`
works in a non-generic unit-returning function. Both names must be fresh
ordinary immutable locals, and both types must be explicitly spelled,
unshadowed `bool`, `i32`, `i64` or `u32`. The two-element tuple on the
right is a direct literal whose elements use the checked scalar value
block operand subset. Both elements run once, left to right, before
either new name is visible. No tuple object or calling convention is
introduced.

Computed tuple values, general tuple types, inference, wider patterns
(including wildcards and mutable bindings), owned values, and source
item or local shadowing are not added. The gate keeps the existing
general tuple-value mapping refusal separate from the new binding case.

## Direct explicit scalar block returns

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_explicit_scalar_block_return.py --out /path/to/new-results

A final written `return { let n:i32 = 4; n };` inside a non-generic
helper with an explicit unshadowed `bool`, `i32`, `i64` or `u32`
return uses the same checked lexical scalar block as an implicit
function tail. The semicolon after the closing brace is optional at
the end of the function. A semicolon after the result *inside* the
brace discards that result and is not equivalent.

The block is evaluated once only when the return is reached. The
scope does not extend to return expressions containing further
operators, nested return statements, returns after a proven exit,
returns followed by other statements, alias or generic declarations,
or new inferred/owned/mutable locals and other block statements.

## Lazy Boolean right-hand scalar blocks

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_lazy_boolean_block.py --out /path/to/new-results

A direct `ready && { let n:i32 = probe(); n > 2 }` or corresponding
`||` works in supported value positions and `if`/`while` headers. The
right operand begins with an immutable initialized local of explicitly
written scalar type and uses the existing lexical scalar block subset.
Its result must be Boolean. The left side uses checked Boolean atoms,
known no-argument scalar functions and supported scalar comparisons or
Boolean compositions.

The left side runs once. The right block runs once only when needed;
`false &&` and `true ||` skip its effects, not its source checks. The
block remains behind the existing lazy conditional. Ordinary Boolean
precedence is preserved: a tighter operator or postfix immediately
after the brace is not part of this slice. Parenthesizing an entire
Boolean operand is distinct from parenthesizing the bare block itself.

Unproved or owned operands, inferred/mutable locals, ordinary block
side statements, grouping just the RHS block, and discarded operator
statements do not gain support here.

## Statement if-let for prelude Option<i32>

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_option_if_let.py --out /path/to/new-results

In a non-generic function, a statement such as
`if let Some(number) = value { println!("{}", number); }` can inspect an
immutable local declared as `Option<i32>`, directly initialized with the
unshadowed prelude `None` or `Some` and a checked i32 literal, local, or
known zero-argument scalar call. A statement `if let None = value` or
`if let Some(_) = value` and a brace-delimited `else` are also supported.
The scrutinee is read once using the existing Option match representation.
Both branches are checked, and only the selected branch runs. A payload
or scalar arm local shadows outer bindings only in its own lexical scope.
The invisible binding in the `None` pattern's complement cannot capture
an outer variable with the same spelling.

The arm subset is empty statements, already checked immutable explicitly
typed scalar lets, and unqualified `println!` statements with literal
formats and simple implicit positional arguments. This does not extend
general patterns, inferred or mutable Option locals, Option parameters,
aliases or qualified variants, owned payloads or borrowing, computed or
value-position if-let, named/advanced formatting in these arms, or a general
assignment/return/control-flow body. Rust-valid subset refusals are reported
separately from invalid source and from real full-chain parity.

## Direct in-bounds reads of two i32 literal array elements

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_literal_array_read.py --out /path/to/new-results

In a non-generic function, a direct argument such as
`println!("{}", [first(), second()][1])` or an initializer such as
`let answer:i32 = [first(), second()][0];` reads a two-element i32 array
literal at the written index 0 or 1 (an exact `usize` suffix is optional).
Both elements are checked, and both evaluate exactly once in source
order before the result is selected, including when only the first
value is selected. The parent argument or branch still controls when
the whole expression runs. The frontend stages two scoped scalars and
reads one; the generated program has no array object, layout or index
operation for this form.

The elements use the checked scalar block operand rules, including
supported i32 literals, initialized scalar locals and known zero-argument
scalar functions. An initializer needs an immutable, fresh, explicitly
typed i32 result binding; result-name shadowing is not added. General
array locals, array types and ABI, other widths or element types, larger
arrays, dynamic indices, reference/place uses, general call arguments and
values nested under other operators are unchanged. Existing advanced
format requirements are not expanded.

## Direct unit tail calls with checked scalar arguments

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_unit_tail_arguments.py --out /path/to/new-results

A non-generic unit function can end directly in a call such as
`show(7)` or `show(left(), right())`, with no trailing semicolon.
The callee must be a visible, authored non-generic unit function in this
crate. One or two parameters use directly declared unshadowed `bool`,
`i32`, `i64` or `u32`. Their arguments use the checked scalar operand
rules (literals, initialized scalar locals, known zero-argument scalar
calls, or a supported pure addition/comparison). An already supported
qualified function path can still resolve past a same-spelled local
in another lexical namespace; a bare local or constant cannot turn
into a function item.

The existing explicit unit return and call convention is used.
Arguments evaluate once, left to right. This does not add indirect or
generic calls, function values, arbitrary expressions or branch tails,
constant values, other argument counts or nominal and owning parameters.
The special entry point does not become callable as a tail; a normally
terminating helper may call itself. A semicolon still discards the
source call result as an ordinary statement.

## Immediate local function item calls

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_local_item_call.py --out /path/to/new-results

The final two statements of a non-generic unit function can be
`let callback = show; callback(7);`. The immutable, unannotated local
must be fresh, unassigned, and used solely as the immediately following
call target. The item it names must resolve to a visible authored
non-generic unit function in this crate, with zero, one or two directly
written `i32` parameters. Rust scope rules apply to the original source;
a same-spelled local is not evidence of the named function item. The
arguments use checked i32 value operands (literals, proven initialized
locals, and known zero-argument scalar calls).

The original binding and call go through the frontend checks before
lowering emits a direct call to the resolved item, without a function
value or pointer at runtime. Arguments run once, left to right.
The alias must not escape, be reassigned, shadow a source binding,
be called more than once, or be a written function-pointer type.
Other expressions using the alias, a missing call semicolon, trailing
statements, the entry point as callee, direct self aliases, and generic
or other ABI signatures remain outside this rule.

## One closed immutable fixed local array

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_fixed_local_array.py --out /path/to/new-results

A non-generic unit function can declare one fresh immutable local as
`let values: [i32; 2] = [first(), second()];`, with directly written,
unshadowed `i32`. Each element is checked at the source declaration and
evaluates there once, left to right, even if only one element is used.
Reading `values[0]` or `values[1]` later reads the stored scalar, without
evaluating either initializer again. The exact `usize` index suffix is
optional. The read can be a direct positional argument of an ordinary
unqualified `println!` statement or the complete initializer of an
explicitly typed immutable `i32` local, in the same statement list.

The original initialization and reads are checked as source expressions.
Lowering emits two hygienic scalar locals, no target array storage, and
no unchecked index operation. Whole-array values or escapes, borrowing,
mutation, unproved name shadowing, nested or computed read positions,
dynamic indices, inferred array types, multiple array bindings and other array
lengths or element types are not added. Existing formatting limits
remain separate from these array restrictions.

## Three-element fixed local arrays

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_fixed_three_array.py --out /path/to/new-results

The same closed immutable local rule also supports the explicit shape
`[i32; 3]`. All three literal elements are independently checked and
each evaluates once, left to right at the declaration. Written indices
0, 1 and 2 read the corresponding stored scalar. This does not add index
2 to the two-element form; the index is proved against its particular
declaration. No array type, layout, dynamic index, mutation, reference
or whole-array use is introduced.

## One closed immutable fixed local tuple

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_fixed_local_tuple.py --out /path/to/new-results

A non-generic unit function can declare a fresh immutable local as
`let pair: (i32, i32) = (first(), second());`. The two directly
written unshadowed primitive types are checked at the declaration.
Both elements run once and left to right, even if one is never read.
A written `pair.0` or `pair.1` can be a direct plain positional
argument of an unqualified `println!` statement or the complete
initializer of a fresh immutable explicitly typed `i32` local in the
same statement list. Only the exact numeric field tokens qualify;
padded spellings and source identifiers that look like internal
tuple fields make this proof unavailable in that function. The
existing handling of named and tuple structs elsewhere is unchanged.

The source passes its usual checks before emission as two private
scalar slots with no tuple storage, layout or call ABI. This proof
does not add inferred or aliased tuple types, tuple temporary field
access, wider/other element types, multiple aggregate locals in the
same function, whole-value uses, mutation, borrows, call arguments,
escaping values, or nested/computed reads. See the separate tuple
binding and array gates for their supported forms.

## Closed ordinary f64 literal locals

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_finite_f64.py --out /path/to/new-results

In a non-generic unit function, a freshly bound immutable local such as
`let value: f64 = -1.25;` can be read by an ordinary unqualified
`println!("{}", value)` with no other operands or text. The decimal
may have an explicit `f64` suffix. Its magnitude must be below 1,000,000
and exactly representable in binary64, with at most six fractional
places after trimming trailing zeros. Positive zero and signed
nonzero values use the same rule. A plain print in the unit tail is
also allowed.

The source is checked before emission as real typed f64 values. The
existing SA f64 formatter receives those values and the separately
proved number of decimal places. This does not replace a float with
precomputed output text, nor change the shared runtime or backend.
Canonical decimal output is checked against Rust and each independent
native SLA route. Negative zero is explicitly unsupported because one
pinned native SLA route loses its sign. f32, inferred types, aliases,
general float literals or arithmetic, casts, nonlocal storage, float
parameters/returns, mutable bindings and other formatting remain outside
this slice.

## Evaluation order of direct named scalar field initializers

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_named_struct_order.py --out /path/to/new-results

For a direct immutable let in a non-generic function's outer statement
list, with its same-module nominal type written explicitly, a named
struct with exactly two unshadowed
i32 fields can initialize those fields out of declaration order.
When the written initializers include zero-argument ordinary scalar
calls, and either another such call or a literal/initialized scalar
local, the frontend checks both original expressions before sampling
each one once, left to right in written field order. Construction
uses the same declared field layout and only reads those staged
scalars. A field's initializer still runs if that field is never read.

Normal declaration-order and pure reversed constructors are unchanged.
Other field counts, types, aliases, type paths, mutable locals,
nested and non-let value positions, and more complex field expressions
do not gain an evaluation-order guarantee from this change. The existing
Option and Result match forms are independent controls, not a new Result
if-let implementation.

## Inferred locals from the same named constructor

    R2A=/path/to/rust2asm SLA_BIN=/path/to/sla SA_EXE=/path/to/sa \
      python3 tools/rustc-diff/check_inferred_named_order.py --out /path/to/new-results

Omitting the let type annotation is also supported for that exact
same-module named constructor. Its already resolved identity supplies
the two checked field types. The ordinary source local and emitted local
remain inferred rather than being rewritten with an explicit type.
Only the initializer's scalar evaluations are staged; nominal field
selection, field layout and the surrounding scope are unchanged.
