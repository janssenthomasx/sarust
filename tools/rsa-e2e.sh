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

# Fixture for the read_to_string samples (result_file_q / result_file_match):
# exactly 17 bytes, "hello file world" + newline. Rewritten every run so
# the samples are hermetic and do not depend on a stale /tmp file.
printf 'hello file world\n' > /tmp/rsa-fixture.txt
export RSA_AN=hello  # fixture for the env samples (REPORT section 5 (4)); len 5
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
    loud=$(grep -o "UNSUPPORTED=[0-9]*" "$d/mir2sa.log" | head -1 | grep -o "[0-9]*")
    kinds=$(grep "UNSUPPORTED:" "$d/mir2sa.log" | sed 's/.*UNSUPPORTED: //' | awk '{print $NF}' | sed 's/.*://' | sort -u | tr '\n' ',' | sed 's/,$//')
    loud=${loud:-0}
    # Only the value-preserving overflow-assert fold is tolerated: it keeps
    # the trap semantics (see tools/fieldprec-runner.sh). Any other loud
    # reason is a blocker (never a silent pass).
    [ "$loud" -eq 0 ] || [ "$kinds" = "OverflowAssertFolded" ] || fail_why="mir2sa-loud"
  fi
  # 4. rsa_std link (unmapped std/core callee = loud refusal)
  if [ -z "$fail_why" ]; then
    for ch in run native; do
      python3 "$WT/tools/rsa-link.py" "$d/body.sa" "$d/final.$ch.sa" --channel "$ch" >"$d/link.$ch.log" 2>&1 || fail_why="link-$ch"
    done
  fi
  # 5. both sa channels must run clean and match the expected output. A case
  #    may declare a single channel in `<name>.channels` ("run" or "native")
  #    when one channel is documented as not yet covered.
  # 4b. rejection cases: `<name>.reject` holds the message fragment the gate
  #    must print (the sample must be REFUSED, not run).
  if [ -f "$CORPUS/$n.reject" ]; then
    if [ -f "$d/gate.log" ] && grep -q -f "$CORPUS/$n.reject" "$d/gate.log"; then
      echo "$n PASS rejected $(cat "$CORPUS/$n.reject")"
      pass=$((pass+1))
    else
      echo "$n FAIL expected refusal not produced"
      head -3 "$d/gate.log" 2>/dev/null | sed 's/^/    /'
      fail=$((fail+1))
    fi
    continue
  fi
  channels="run native"
  [ -f "$CORPUS/$n.channels" ] && channels=$(cat "$CORPUS/$n.channels")
  for ch in $channels; do
  if [ -z "$fail_why" ]; then
    timeout 120 "$SA" check --no-incremental "$d/final.$ch.sa" >"$d/check.$ch.log" 2>&1 || fail_why="$ch-check"
  fi
  if [ -z "$fail_why" ]; then
    if [ "$ch" = run ]; then
      timeout 120 "$SA" run "$d/final.$ch.sa" >"$d/run.out" 2>"$d/run.log" || fail_why="run"
    else
      timeout 300 "$SA" build --no-incremental "$d/final.$ch.sa" -o "$d/final.bin" >"$d/build.log" 2>&1 || fail_why="build"
      timeout 60 "$d/final.bin" >"$d/native.out" 2>"$d/native.log" || fail_why="native-run"
    fi
    if [ "$ch" = run ]; then got="$d/run.out"; else got="$d/native.out"; fi
    diff -q "$got" "$CORPUS/$n.out" >/dev/null || fail_why="$ch-diff"
  fi
  done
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