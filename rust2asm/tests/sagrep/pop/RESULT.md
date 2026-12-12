# RSA sagrep: typed String fallback on Vec<String>.pop()

**Scope:** one frontend shape, not general format, IO or CLI support.
Parent [f65eb67b](https://github.com/janssenthomasx/sarust/commit/f65eb67b8e1ae52c881f4e690a84441e1dc21a1d).
The [path_pair](path_pair.rsa) fixture includes ruili's original id_str and
dup_into functions and the unchanged consecutive name_box operations from
[scan_file](https://github.com/layola13/sarust/blob/db4baf0ee3c86df99e863fd3347c369f9a062603/examples/sagrep-rsa/sagrep.rsa#L214-L223).
The caller and output observer are synthetic. No file is read by the fixture.

## Scope and invariants

The vector payload already lowers to Str; the original fallback returned
a format buffer instead. The two match arms thus disagreed even though
the Rust source had an explicit String result.

After the regular checks, accept only a top-level immutable String let
with a direct pop on a named, explicitly typed mutable Vec<String>
constructed with Vec::new(), or a direct &mut Vec<String> parameter.
The Some arm must return its binding unchanged and the None arm must have
only a single closed string literal in the normalized "{}" format shape.
No setup statements, computed argument, qualified macro, type alias,
reordered arms, or shadowed payload are part of this proof. No branch is
pre-evaluated. The existing StrSite::Copy path copies the bytes of the
literal only in None; no view into an arm-local format buffer escapes.
The ordinary Some path retains its payload. There is no generated-SA
rewrite, ownership-rule change, new runtime API or backend change.

## Independent gates

All four compiled with rustc 1.100.1. Both SLA implementations rejected
all four at type check on the parent. After the change all four passed
both checks. **Only Rust SLA reached native execution (4/4 exact)**;
Zig SLA still failed all four builds with CodegenError, **0/4 native**.
Both routes use the same SA backend on one host. Each native stdout
matched the rustc oracle byte-for-byte, with empty stderr and status 0.

| Fixture | Output lines in order | Static pop call sites |
|---|---|---:|
| literal | `<kept>, <>` | 1 |
| unicode | `<kept>, <丸😀>` | 1 |
| local | `[last], [first], [丸😀]` | 3 |
| path_pair | `<path-丸>\|<path-丸>` | 2 |

The first two call the same helper twice to select both arms. The local
vector fixture distinguishes LIFO order, repeated reads and exhaustion.
Each of the seven source pop sites emitted one call; the corresponding
copy is in the fallback arm. The helper in path_pair additionally owns
its separate, pre-existing return copy.

Four focused and ten related Cargo tests passed (523 filtered out).
The six earlier character fixtures emitted byte-identical SLA. Of 12
adjacent controls, 11 preserved the old SLA bytes and the shared receiver
preserved its frontend refusal. These are not twelve native passes.
In particular, the inferred vector control still passes Zig SLA check
and fails Rust SLA check. The full submitted sagrep source still stops
during frontend emission at std::io::read_to_string on this fork.

## Recheck

See [the earlier route setup](../RESULT.md#recheck) for the pinned
toolchain. Use those isolated commands with fixtures under tests/sagrep/pop,
names literal, unicode, local and path_pair. Run the Cargo filter
`cargo test --frozen --lib -- pop_string_ chars_` in rust2asm. For each
fixture compare rustc --edition=2021 -O with Rust SLA 5a26bb90 then
SA 20e6e650. Repeat with Zig SLA c6e85c54 using --no-cache; record the
first failing stage rather than substituting another executable.
