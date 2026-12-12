# RSA sagrep: direct Unicode scalar use of a .chars() binding

Scope: P42 frontend only, not a runnable sagrep CLI or benchmark. Base:
`janssenthomasx/sarust@bda29ef3b92396f6bced40d1081ff65d38bdc74d`.
`classify.rsa` contains the unmodified classify_arg function from ruili's
`layola13/sarust@db4baf0ee3c86df99e863fd3347c369f9a062603:examples/sagrep-rsa/sagrep.rsa`
plus a small fixed caller. Original full application SHA-256:
`5677b5cd90c56edf5c9e4100c313370a02b0047371b36fad446e2b7d2b690f1b`.

## Change

A Rust char from .chars() has a Unicode scalar value. The existing display
path binds a single-character Str, so wrapping it in integer shifts is wrong.
For an unshadowed direct loop item cast to i32, use the r field of the
existing RuneStep, after the normal source checks. Keep the original display
binding and step increment. Do not read the receiver or step twice.

The pass is deliberately narrow. It does not establish aliases, infer
numeric meaning for arbitrary Str values or extend other cast widths. It
requires an ordinary zero-argument .chars() loop and refuses to project
through a second binding of that name. A caller's previously unknown
step name cannot become a reference to a generated temporary. No shared
runtime, ABI, IO bridge, layout or ownership pass was changed.

## Verified stages

Two independent SLA compilers were used on one host, both followed by
the same SA backend. The oracle was rustc 1.100.1, edition 2021, -O.
Each matching result includes raw stdout, stderr and exit code. Values
separated by commas are successive lines. All five numeric fixtures
failed SLA type checking before the change, on both routes.

| Fixture | Oracle | Zig SLA / SA | Rust SLA / SA |
| --- | --- | --- | --- |
| display | n,丸,😀 | exact | exact |
| mini | n | exact | exact |
| projection | n,110,丸,20024,😀,128512 | exact | exact |
| collision | 65,233,128512,7:5 | exact | exact |
| scope | 110,7 | exact | exact |
| classify | 7:,24:,64:,32:,256:,256:,0:a-b | SLA check passed; SLA build CodegenError | exact |

Old native matches: 1/6 per route. Fixed: Zig 5/6, Rust 6/6. The display
control retained byte-identical SLA and SA on the Zig route. Ten focused
Cargo tests passed (four new, six existing). No full historical run.

An invalid String cast remains a downstream rejection, and different-name
or shadowed String and non-string receiver probes remain rejected. A
Rust-valid same-name inner let still reaches SLA Redeclaration, not native.
On this fork, the full application still cannot emit: no lowering for
std::io::read_to_string. This is not fixed by the numeric projection.
On a **separate** diagnostic build based on the original IO submission,
the full application advances to mismatched match-arm types at SLA check.
That compiler and its different arithmetic lowering are not in this patch.

## Recheck

Use an existing, isolated toolchain. Zig SLA c6e85c54, independent Rust
SLA 5a26bb90, SA 20e6e650. Set SLA_STD_DIR and SA_STD_DIR to their matching
standard directories. From rust2asm/, use a new directory and set SLA to
one absolute compiler path per run. The Zig route's final classify build is
a recorded failure, not a passing check. Add --no-cache to Zig SLA build.

```sh
set -eu
root=$PWD
work=$(mktemp -d)
export CARGO_TARGET_DIR=$work/target CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0
cargo build --frozen --bin rust2asm
cargo test --frozen --lib chars_
for name in display mini projection collision scope classify; do
  mkdir "$work/$name"
  cd "$work/$name"
  cp "$root/tests/sagrep/$name.rsa" test.rsa
  rustc --edition=2021 -O test.rsa -o oracle
  ./oracle >expected.out 2>expected.err
  "$CARGO_TARGET_DIR/debug/rust2asm" --emit-sla test.rsa test.sla
  "$SLA" check test.sla
  "$SLA" build test.sla --out test.sa
  sa check test.sa
  sa build-exe test.sa --no-incremental -o actual
  ./actual >actual.out 2>actual.err
  cmp expected.out actual.out
  cmp expected.err actual.err
done
```
