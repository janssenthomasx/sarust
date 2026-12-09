#!/bin/bash
# rustc differential harness for rust2asm (cluster1, muse 43632).
#
# For each corpus .rsa file:
#   1. rustc oracle: wrap main -> `rustc --edition 2021 -O`, record the
#      verdict (reject with error code, or accept + stdout). The oracle
#      is the ONLY source of expectations: never copy rust2asm's current
#      behaviour into an expectation.
#   2. rust2asm: `--emit-sla` lower-only verdict (reject with message,
#      or accept). With --full-chain, accepted files are additionally
#      built+run through SLA and their stdout is compared byte-for-byte
#      with the rustc run.
#   3. Verdict per file: MATCH iff rust2asm agrees with rustc
#      (both reject, or both accept; + stdout equal in --full-chain).
#
# Usage:
#   run.sh [--full-chain] [--gen-expected] [--corpus DIR]... [--out DIR]
# Defaults: corpus = tools/rustc-diff/corpus/*, out = $RDIFF_OUT or
# tools/rustc-diff/out (scratch, not committed).
# --gen-expected writes expected.tsv (rustc verdicts only) next to the
# corpus dirs, for audit; the check itself always re-runs rustc fresh.
# Exit 0 iff every file MATCHes, else 1. Single-test cap: 60 s per run.
#
# Env: R2A (rust2asm binary, default rust2asm/target/debug/rust2asm;
# built with stable cargo if missing), SLA (default /media/vdb/sa_all/sla),
# RUSTC (default rustc).
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
R2A="${R2A:-$REPO/rust2asm/target/debug/rust2asm}"
SLA="${SLA:-/media/vdb/sa_all/sla}"
RUSTC="${RUSTC:-rustc}"
FULL_CHAIN=0
GEN_EXPECTED=0
OUT="${RDIFF_OUT:-$REPO/tools/rustc-diff/out}"
CORPORA=()
while [ $# -gt 0 ]; do
    case "$1" in
        --full-chain) FULL_CHAIN=1; shift ;;
        --gen-expected) GEN_EXPECTED=1; shift ;;
        --corpus) CORPORA+=("$2"); shift 2 ;;
        --out) OUT="$2"; shift 2 ;;
        *) echo "unknown arg: $1" >&2; exit 2 ;;
    esac
done
if [ ${#CORPORA[@]} -eq 0 ]; then
    for d in "$REPO"/tools/rustc-diff/corpus/*/; do
        [ -d "$d" ] && CORPORA+=("$d")
    done
fi
if [ ! -x "$R2A" ]; then
    echo "building rust2asm (stable)..." >&2
    (cd "$REPO/rust2asm" && RUSTUP_TOOLCHAIN=stable HOME=/root cargo build --quiet) || exit 2
fi
export PATH=/tools/zig:$PATH
export SLA_NO_FRESHNESS_CACHE=1
export SCI_ROOT=/media/vdb/sa_all/sci
mkdir -p "$OUT"
TSV="$OUT/results.tsv"
: > "$TSV"
printf 'corpus\tname\trustc_rc\trustc_err_code\trustc_out_b64\tr2a_rc\tlower_err1\tsla_rc\trun_rc\trun_out_b64\tverdict\n' >> "$TSV"

firstline() { # file -> single-line, tab-safe, 400 chars max
    if [ -s "$1" ]; then head -1 "$1" | tr '\t\n\r' '   ' | cut -c1-400; else echo ""; fi
}
errcode() { # rustc stderr -> E-code or first "error:" line
    local f="$1"
    local code
    code=$(grep -oE 'error\[E[0-9]+\]' "$f" | head -1)
    if [ -n "$code" ]; then echo "$code"; else firstline "$f" | cut -c1-120; fi
}
b64() { if [ -f "$1" ] && [ -s "$1" ]; then base64 -w0 < "$1"; else echo ""; fi; }

MATCH=0; MISMATCH=0; FAILED=""
for cdir in "${CORPORA[@]}"; do
    corpus="$(basename "$cdir")"
    c_out="$OUT/$corpus"
    mkdir -p "$c_out"
    if [ "$GEN_EXPECTED" -eq 1 ]; then
        : > "$cdir/expected.tsv"
        printf 'name\trustc_rc\trustc_err_code\trustc_out_b64\n' >> "$cdir/expected.tsv"
    fi
    for f in "$cdir"/*.rsa; do
        [ -e "$f" ] || continue
        name="$(basename "$f" .rsa)"
        base="$c_out/$name"
        python3 "$REPO/tools/rustc-diff/wrap_rs.py" "$f" "$base.rs"
        "$RUSTC" --edition 2021 -O "$base.rs" -o "$base.rbin" 2> "$base.rustc.err"; rrc=$?
        rrun="SKIP"; rout=""
        if [ $rrc -eq 0 ]; then
            timeout 60 "$base.rbin" > "$base.rustc.out" 2> "$base.rustc.run.err"; rrun=$?
            rout=$(b64 "$base.rustc.out")
        fi
        rcode=""
        if [ $rrc -ne 0 ]; then rcode="$(errcode "$base.rustc.err")"; fi
        if [ "$GEN_EXPECTED" -eq 1 ]; then
            printf '%s\t%s\t%s\t%s\n' "$name" "$rrc" "$rcode" "$rout" >> "$cdir/expected.tsv"
        fi
        "$R2A" --emit-sla "$f" "$base.sla" > /dev/null 2> "$base.lower.err"; lrc=$?
        lerr="$(firstline "$base.lower.err")"
        brc="SKIP"; urc="SKIP"; uout=""
        if [ "$FULL_CHAIN" -eq 1 ] && [ $rrc -eq 0 ] && [ $lrc -eq 0 ]; then
            (cd "$SLA" && ./target/debug/sla build-exe "$base.sla" -o "$base.bin") 2> "$base.build.err"; brc=$?
            if [ $brc -eq 0 ]; then
                timeout 60 "$base.bin" > "$base.out" 2> "$base.run.err"; urc=$?
                uout=$(b64 "$base.out")
            fi
        fi
        verdict="MATCH"
        if [ $rrc -ne 0 ] && [ $lrc -eq 0 ]; then verdict="MISMATCH"; fi
        if [ $rrc -eq 0 ] && [ $lrc -ne 0 ]; then verdict="MISMATCH"; fi
        if [ "$FULL_CHAIN" -eq 1 ] && [ $rrc -eq 0 ] && [ $lrc -eq 0 ]; then
            if [ "$urc" != "$rrun" ] || [ "$uout" != "$rout" ]; then verdict="MISMATCH-OUT"; fi
        fi
        printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$corpus" "$name" "$rrc" "$rcode" "$rout" "$lrc" "$lerr" "$brc" "$urc" "$uout" "$verdict" >> "$TSV"
        if [ "$verdict" = "MATCH" ]; then MATCH=$((MATCH+1)); else MISMATCH=$((MISMATCH+1)); FAILED="$FAILED $corpus/$name"; fi
        echo "$verdict $corpus/$name rustc=$rrc/$rrun r2a=$lrc sla=$brc run=$urc"
    done
done
echo "TOTAL match=$MATCH mismatch=$MISMATCH"
if [ -n "$FAILED" ]; then echo "MISMATCHED:$FAILED"; exit 1; fi
exit 0
