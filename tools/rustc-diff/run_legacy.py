#!/usr/bin/env python3
"""Legacy Rust differential gate: observed stages, not merely two exit codes."""

import argparse
import base64
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
REJECT_HEADER = ["name", "rustc_diagnostic", "r2a_diagnostic"]
SUMMARY_HEADER = [
    "corpus", "name", "rustc_rc", "rustc_err_code", "rustc_out_b64",
    "r2a_rc", "lower_err1", "sla_rc", "run_rc", "run_out_b64", "verdict",
    "rustc_run_rc", "reason", "coverage",
]
ORACLE_HEADER = ["name", "rustc_rc", "rustc_err_code", "rustc_out_b64"]
RUSTC_ERROR = re.compile(r"^error(?:\[(E[0-9]{4})\])?: (.+)$")
R2A_ERROR = re.compile(r"^rust2asm: error(?: at [0-9]+:[0-9]+)?: (.+)$")


def text_lines(path):
    with path.open(encoding="utf-8", errors="replace") as stream:
        for line in stream:
            yield line.rstrip("\r\n")


def first_line(path, size=400):
    return next(text_lines(path), "").replace("\t", " ")[:size]


def rustc_diagnostic(path):
    for line in text_lines(path):
        match = RUSTC_ERROR.fullmatch(line)
        if match and not match[2].startswith("aborting due to"):
            return match[1], match[2]
    return None, None


def candidate_diagnostic(path):
    for line in text_lines(path):
        match = R2A_ERROR.fullmatch(line)
        if match:
            return match[1]
    return None


def expected_rejection(path, names):
    if not path.exists():
        return {}
    result = {}
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t")
        if next(rows, None) != REJECT_HEADER:
            raise ValueError(f"{path}: invalid rejection inventory header")
        for line, row in enumerate(rows, 2):
            if len(row) != 3 or not all(x and x == x.strip() for x in row):
                raise ValueError(f"{path}:{line}: expected a name and two diagnostic markers")
            name, ref, candidate = row
            if name not in names or name in result:
                issue = "duplicate" if name in result else "unexpected"
                raise ValueError(f"{path}:{line}: {issue} rejection case {name!r}")
            result[name] = (ref, candidate)
    return result


def inventory(directories):
    seen = set()
    suites = []
    for directory in directories:
        directory = directory.resolve()
        files = sorted(p for p in directory.glob("*.rsa") if p.is_file())
        if not files:
            raise ValueError(f"empty corpus (no .rsa files): {directory}")
        group = directory.name
        names = {f.stem for f in files}
        for name in sorted(names):
            case_id = f"{group}/{name}"
            if case_id in seen:
                raise ValueError(f"duplicate case ID: {case_id}")
            if any(c in case_id for c in "\t\r\n"):
                raise ValueError(f"invalid case ID: {case_id!r}")
            seen.add(case_id)
        suites.append((directory, files, expected_rejection(directory / "rejections.tsv", names)))
    if not suites:
        raise ValueError("empty corpus (no corpus directories)")
    return suites


def find_tool(name, configured):
    found = shutil.which(configured)
    if found is None:
        raise ValueError(f"{name} is not an executable: {configured}")
    # Make the path absolute before changing cwd, and preserve invocation names
    # such as rustup shims and multi-call compilers.
    return str(Path(found).absolute())


class Runner:
    def __init__(self, out, timeout_s, full_chain):
        self.out = out
        self.timeout = timeout_s
        self.env = dict(os.environ, LC_ALL="C", LANG="C", NO_COLOR="1",
                        SLA_NO_FRESHNESS_CACHE=os.environ.get("SLA_NO_FRESHNESS_CACHE", "1"))
        self.rustc = find_tool("RUSTC", os.environ.get("RUSTC", "rustc"))
        default_r2a = REPO / "rust2asm" / "target" / "debug" / "rust2asm"
        if "R2A" not in os.environ and not default_r2a.is_file():
            cargo = find_tool("cargo", "cargo")
            print("building rust2asm (installed stable toolchain, offline)...", file=sys.stderr)
            build_env = dict(self.env, RUSTUP_TOOLCHAIN=self.env.get("RUSTUP_TOOLCHAIN", "stable"))
            p = subprocess.run([cargo, "build", "--offline", "--locked", "--quiet"],
                               cwd=REPO / "rust2asm", env=build_env, check=False,
                               stdin=subprocess.DEVNULL, timeout=max(60, timeout_s))
            if p.returncode:
                raise ValueError("offline rust2asm build failed; build it first or set R2A")
        self.candidate = find_tool("R2A", os.environ.get("R2A", str(default_r2a)))
        self.full_chain = full_chain
        self.legacy_sla = None
        if full_chain:
            if "SLA_BIN" not in os.environ and os.environ.get("SLA"):
                self.legacy_sla = Path(os.environ["SLA"]).resolve()
                self.sla = find_tool("SLA", str(self.legacy_sla / "target/debug/sla"))
            else:
                self.sla = find_tool("SLA_BIN", os.environ.get("SLA_BIN", "sla"))
                self.sa = find_tool("SA_EXE", os.environ.get("SA_EXE", "sa"))

    def stage(self, argv, stdout, stderr, cwd=None):
        with stdout.open("wb") as out, stderr.open("wb") as err:
            try:
                return subprocess.run(
                    list(map(str, argv)), stdin=subprocess.DEVNULL, stdout=out,
                    stderr=err, cwd=cwd or stdout.parent, env=self.env,
                    timeout=self.timeout, check=False,
                ).returncode
            except subprocess.TimeoutExpired:
                return "TIMEOUT"
            except OSError as exc:
                err.write((str(exc) + "\n").encode(errors="replace"))
                return "UNAVAILABLE"

    def run_case(self, source, expected):
        group, name = source.parent.name, source.stem
        target = self.out / group
        target.mkdir(exist_ok=True)
        def artifact(suffix):
            return target / f"{name}.{suffix}"

        row = dict.fromkeys(SUMMARY_HEADER, "")
        row.update(corpus=group, name=name, rustc_rc="SKIP", r2a_rc="SKIP",
                   sla_rc="SKIP", run_rc="SKIP", rustc_run_rc="SKIP", coverage="none")

        def stop(verdict, reason, coverage=None):
            row.update(verdict=verdict, reason=reason)
            if coverage:
                row["coverage"] = coverage
            return row

        wrap = self.stage([sys.executable, HERE / "wrap_rs.py", source, artifact("rs")],
                          artifact("wrap.out"), artifact("wrap.err"))
        if wrap != 0:
            return stop("INFRA", f"oracle wrapper failed ({wrap})")
        rrc = self.stage([self.rustc, "--edition", "2021", "-O", artifact("rs"),
                          "-o", artifact("rbin")],
                         artifact("rustc.compile.out"), artifact("rustc.err"))
        lrc = self.stage([self.candidate, "--emit-sla", source, artifact("sla")],
                         artifact("lower.out"), artifact("lower.err"))
        rcode, rmessage = rustc_diagnostic(artifact("rustc.err"))
        lmessage = candidate_diagnostic(artifact("lower.err"))
        row.update(rustc_rc=rrc, r2a_rc=lrc, lower_err1=first_line(artifact("lower.err")))
        if rrc != 0:
            row["rustc_err_code"] = (f"error[{rcode}]" if rcode else
                                     (f"error: {rmessage}" if rmessage else
                                      first_line(artifact("rustc.err"), 120)))
        if rrc not in (0, 1) or lrc not in (0, 1):
            return stop("INFRA", "compiler timeout, signal, launch or tool failure")
        if rrc == 0 and not artifact("rbin").is_file():
            return stop("INFRA", "rustc reported success without its executable")
        if lrc == 0 and not artifact("sla").is_file():
            return stop("INFRA", "rust2asm reported success without its SLA file")

        if rrc == 0:
            rrun = self.stage([artifact("rbin")], artifact("rustc.out"), artifact("rustc.run.err"))
            row["rustc_run_rc"] = rrun
            row["rustc_out_b64"] = data_b64(artifact("rustc.out"))
            if not isinstance(rrun, int) or rrun < 0:
                return stop("INFRA", "oracle did not complete normally", "source-acceptance")

        # A genuine source rejection is opt-in and matches named diagnostics
        # on both compile stages; unrelated compiler failures never agree.
        if expected is not None:
            ref_marker, cand_marker = expected
            is_code = re.fullmatch(r"(E[0-9]{4})", ref_marker) or re.fullmatch(r"error\[(E[0-9]{4})\]", ref_marker)
            code_matches = is_code is not None and rcode == is_code[1]
            message_matches = is_code is None and rmessage is not None and ref_marker in rmessage
            if (rrc == lrc == 1 and (code_matches or message_matches)
                    and lmessage is not None and cand_marker in lmessage
                    and not artifact("rbin").exists() and not artifact("sla").exists()):
                return stop("MATCH", "both declared diagnostic causes observed", "expected-rejection")
            return stop("MISMATCH-REJECT", "declared rejection, diagnostic or artifact differed",
                        "source-acceptance")
        if rrc == lrc == 1:
            return stop("MISMATCH-REJECT", "both compilers rejected but no cause pair was declared",
                        "source-acceptance")
        if rrc != lrc:
            return stop("MISMATCH", "source acceptance differs", "source-acceptance")

        if not self.full_chain:
            return stop("MATCH", "source acceptance only; candidate binary not built or run",
                        "source-acceptance")

        if self.legacy_sla:
            stages = [("build", [self.sla, "build-exe", artifact("sla"), "-o", artifact("bin")],
                       self.legacy_sla)]
        else:
            stages = [
                ("sla.check", [self.sla, "check", artifact("sla")], None),
                ("sla.lower", [self.sla, "build", artifact("sla"), "--out", artifact("sa")], None),
                ("sa.check", [self.sa, "check", artifact("sa")], None),
                ("build", [self.sa, "build-exe", artifact("sa"), "--no-incremental",
                           "-o", artifact("bin")], None),
            ]
        for stage, argv, cwd in stages:
            status = self.stage(argv, artifact(stage + ".out"), artifact(stage + ".err"), cwd)
            artifact(stage + ".rc").write_text(f"{status}\n", encoding="utf-8")
            row["sla_rc"] = status
            if status != 0:
                if type(status) is not int or status < 0:
                    return stop("INFRA", f"target {stage} did not complete ({status})", "full-chain")
                return stop("MISMATCH-OUT", f"target {stage} did not build ({status})", "full-chain")
        # SA's native build is permitted to append .exe; always use the actual artifact.
        binary = artifact("bin")
        if not binary.is_file() and artifact("bin.exe").is_file():
            binary = artifact("bin.exe")
        urc = self.stage([binary], artifact("out"), artifact("run.err"))
        row["run_rc"] = urc
        row["run_out_b64"] = data_b64(artifact("out"))
        if not isinstance(urc, int) or urc < 0:
            return stop("INFRA", "candidate did not complete normally", "full-chain")
        if (urc, row["run_out_b64"]) != (rrun, row["rustc_out_b64"]):
            return stop("MISMATCH-OUT", "runtime exit status or raw stdout differed", "full-chain")
        return stop("MATCH", "runtime exit status and raw stdout matched", "full-chain")


def data_b64(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def write_expected(directory, rows):
    # Audit output remains oracle-only and is NEVER used as the rejection gate.
    if any(r["rustc_rc"] not in (0, 1)
           or (r["rustc_rc"] == 0 and (type(r["rustc_run_rc"]) is not int or r["rustc_run_rc"] < 0))
           for r in rows):
        return
    with (directory / "expected.tsv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, ORACLE_HEADER, delimiter="\t", extrasaction="ignore",
                                lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def output_path(request):
    if request:
        out = Path(request).resolve()
        out.mkdir(parents=True, exist_ok=True)
        if any(out.iterdir()):
            raise ValueError(f"output directory must be new or empty: {out}")
        return out
    scratch = HERE / "out"
    scratch.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="run-", dir=scratch))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="run.sh", description=__doc__)
    parser.add_argument("--full-chain", action="store_true")
    parser.add_argument("--gen-expected", action="store_true",
                        help="rewrite only rustc audit snapshots; never declares rejection pairs")
    parser.add_argument("--corpus", action="append", type=Path)
    parser.add_argument("--out", help="new or empty evidence directory (default: RDIFF_OUT or new run dir)")
    args = parser.parse_args(argv)
    try:
        timeout_s = float(os.environ.get("RDIFF_TIMEOUT", "60"))
        if not 0 < timeout_s <= 600:
            raise ValueError("RDIFF_TIMEOUT must be between 0 and 600 seconds")
        roots = args.corpus or sorted(p for p in (HERE / "corpus").iterdir() if p.is_dir())
        suites = inventory(roots)  # Reject empty/duplicate inputs before starting tools.
        out = output_path(args.out or os.environ.get("RDIFF_OUT"))
        runner = Runner(out, timeout_s, args.full_chain)
        matched, failed, incomplete = 0, [], False
        with (out / "results.tsv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, SUMMARY_HEADER, delimiter="\t", lineterminator="\n")
            writer.writeheader()
            for directory, sources, declarations in suites:
                summary = []
                for source in sources:
                    row = runner.run_case(source, declarations.get(source.stem))
                    writer.writerow(row)
                    f.flush()
                    summary.append(row)
                    case_id = f"{row['corpus']}/{row['name']}"
                    result = row["verdict"]
                    if result == "MATCH":
                        matched += 1
                    else:
                        failed.append(case_id)
                        incomplete |= result == "INFRA"
                    print(f"{result} {case_id} rustc={row['rustc_rc']}/{row['rustc_run_rc']} "
                          f"r2a={row['r2a_rc']} sla={row['sla_rc']} run={row['run_rc']} "
                          f"coverage={row['coverage']} ({row['reason']})")
                if args.gen_expected:
                    write_expected(directory, summary)
        print(f"TOTAL match={matched} mismatch={len(failed)}")
        print(f"Evidence: {out / 'results.tsv'}")
        if failed:
            print("MISMATCHED: " + " ".join(failed))
        return 2 if incomplete else int(bool(failed))
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"rustc-diff: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
