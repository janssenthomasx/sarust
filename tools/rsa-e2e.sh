#!/usr/bin/env bash
# rsa e2e: .rsa -> sars -> mir.json -> mir2sa -> rsa-link -> .sa -> run.
#
# The rsa subset (user-fixed, BRIEF.md): CLI small tools over args, env,
# files, strings, Result + `?`. No macros of the user's own (macro_rules,
# proc macros, derive are refused loudly by tools/rsa-gate.py), no external
# crates, no silent fallbacks. Every case must satisfy ALL channels:
#
#   1. tools/rsa-gate.py accepts the source (subset gate, loud refusal)
#   2. sars emits mir.json (official rustc front-end must accept it)
#   3. mir2sa lower reports UNSUPPORTED=0
#   4. rsa-link maps every std/core callee (unmapped = loud refusal)
#   5. `sa check` clean, `sa run` AND `sa build` exit 0 and the program
#      output matches the case's .out file byte-for-byte
#
# Binaries: mir2sa rebuilt first (cheap, guarantees it matches the source);
# sars rebuilt only when a driver source is newer than the binary. The
# driver binds rustc_private, so it needs the nightly with rustc-dev.
#
# Usage: tools/rsa-e2e.sh [-v] [name ...]
#   no name -> every examples/rsa/*.rsa; -v keeps the work dir for inspection.
set -uo pipefail
WT=$(cd "$(dirname "$0")/.." && pwd)
OUT=${RSA_OUT:-/tmp/rsa-run}
VERBOSE=0
[ "${1:-}" = "-v" ] && { VERBOSE=1; shift; }
CORPUS="$WT/examples/rsa"
export PATH="$HOME/.cargo/bin:$PATH"
export RUSTUP_TOOLCHAIN=nightly
SYSROOT=$(rustc --print sysroot)
SARS=$WT/rsc/driver/target/sars
MIR2SA=$WT/rsc/target/debug/mir2sa
SA=${SA_BIN:-$HOME/sa_all/sci/zig-out/bin/sa}
[ -x "$SA" ] || SA=$(command -v sa)

(cd "$WT/rsc" && cargo build -j 2 -p mir2sa 2>/dev/null) || { echo "rsa-e2e: mir2sa build failed"; exit 1; }
if [ ! -x "$SARS" ] || [ -n "$(find "$WT/rsc/driver" -maxdepth 1 -name '*.rs' -newer "$SARS" -print -quit 2>/dev/null)" ]; then
  (cd "$WT/rsc/driver" && bash build.sh) || { echo "rsa-e2e: sars build failed"; exit 1; }
fi

rm -rf "$OUT"; mkdir -p "$OUT"
pass=0; fail=0; names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  for f in "$CORPUS"/*.rsa; do names+=("$(basename "$f" .rsa)"); done
fi
for n in "${names[@]}"; do
  f="$CORPUS/$n.rsa"
  d="$OUT/$n"; mkdir -p "$d"; fail_why=""
  [ -f "$f" ] || { echo "$n FAIL missing $f"; fail=$((fail+1)); continue; }
  # 1. subset gate (loud refusal for macros / external crates)
  python3 "$WT/tools/rsa-gate.py" "$f" >"$d/gate.log" 2>&1 || fail_why="gate"
  # 2. official rustc front-end -> mir.json
  if [ -z "$fail_why" ]; then
    LD_LIBRARY_PATH="$SYSROOT/lib" "$SARS" --edition 2021 "$f" --rsc-out "$d/mir.json" --crate-type bin >"$d/sars.log" 2>&1
    [ $? -eq 0 ] || fail_why="sars"
  fi
  # 3. mir2sa lower (UNSUPPORTED must be 0 for the subset)
  if [ -z "$fail_why" ]; then
    "$MIR2SA" lower "$d/mir.json" --out "$d/body.sa" >"$d/mir2sa.log" 2>&1 || fail_why="mir2sa"
    grep -q "UNSUPPORTED=0" "$d/mir2sa.log" || fail_why="mir2sa-loud"
  fi
  # 4. rsa_std link (unmapped std/core callee = loud refusal)
  if [ -z "$fail_why" ]; then
    python3 "$WT/tools/rsa-link.py" "$d/body.sa" "$d/final.sa" >"$d/link.log" 2>&1 || fail_why="link"
  fi
  # 5. both sa channels must run clean and match the expected output
  if [ -z "$fail_why" ]; then
    timeout 120 "$SA" check --no-incremental "$d/final.sa" >"$d/check.log" 2>&1 || fail_why="check"
  fi
  if [ -z "$fail_why" ]; then
    timeout 120 "$SA" run "$d/final.sa" >"$d/run.out" 2>"$d/run.log" || fail_why="run"
    [ -f "$CORPUS/$n.out" ] && diff -q "$d/run.out" "$CORPUS/$n.out" >/dev/null || fail_why="run-diff"
  fi
  if [ -z "$fail_why" ]; then
    timeout 300 "$SA" build --no-incremental "$d/final.sa" -o "$d/final.bin" >"$d/build.log" 2>&1 || fail_why="build"
    timeout 60 "$d/final.bin" >"$d/native.out" 2>"$d/native.log" || fail_why="native-run"
    diff -q "$d/native.out" "$CORPUS/$n.out" >/dev/null || fail_why="native-diff"
  fi
  if [ -n "$fail_why" ]; then
    echo "$n FAIL at=$fail_why"
    for l in "$d"/*.log; do [ -s "$l" ] && head -3 "$l" | sed "s|^|    |"; done
    fail=$((fail+1))
  else
    echo "$n PASS run+build $(head -c 120 "$d/run.out" | tr '\n' '~')"
    pass=$((pass+1))
  fi
done
echo "rsa-e2e: PASS=$pass FAIL=$fail (out: $OUT)"
[ $fail -eq 0 ]