"""Black-box tests for run.sh, using only harmless local tool fixtures."""

import csv
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


RUN = Path(__file__).resolve().with_name("run.sh")
RUST_ERR = "error[E0308]: mismatched types\n"
R2A_ERR = "rust2asm: error at 2:9: mismatched types\n"
SOURCE = "fn main() -> i32 {\n    let n: i32 = false;\n    0\n}\n"
HEADER = "name\trustc_diagnostic\tr2a_diagnostic\n"


class LegacyGateTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="rsa-legacy-gate-")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.corpus = self.root / "corpus"
        self.corpus.mkdir()
        self.out = self.root / "run"
        self.oracle_trace = self.root / "oracle.called"
        self.candidate_trace = self.root / "candidate.called"

    def add_case(self, source=SOURCE):
        (self.corpus / "scalar.rsa").write_text(source, encoding="utf-8")

    def declare(self, rustc="E0308", candidate="mismatched types"):
        (self.corpus / "rejections.tsv").write_text(
            f"{HEADER}scalar\t{rustc}\t{candidate}\n", encoding="utf-8",
        )

    def stub(self, *, oracle, code, diagnostic, partial=False, delay=0):
        name = "oracle" if oracle else "candidate"
        path = self.root / name
        trace = self.oracle_trace if oracle else self.candidate_trace
        executable = f"#!{sys.executable}\nprint(42)\n"
        body = f"""#!{sys.executable}
import sys, time
from pathlib import Path
Path({str(trace)!r}).touch()
time.sleep({delay!r})
if {code == 0 or partial!r}:
    output = Path(sys.argv[-1])
    output.write_text({executable if oracle else "test SLA output"!r})
    if {oracle!r}:
        output.chmod(0o755)
sys.stderr.write({diagnostic!r})
sys.exit({code})
"""
        path.write_text(body, encoding="utf-8")
        path.chmod(0o755)
        return str(path)

    def run_gate(self, *args, rrc=1, lrc=1, rerr=RUST_ERR, lerr=R2A_ERR,
                 partial=False, delay=0, timeout=3):
        env = {**os.environ, "RUSTC": self.stub(oracle=True, code=rrc, diagnostic=rerr, delay=delay),
               "R2A": self.stub(oracle=False, code=lrc, diagnostic=lerr, partial=partial),
               "RDIFF_TIMEOUT": str(timeout)}
        return subprocess.run(
            [str(RUN), "--corpus", str(self.corpus), "--out", str(self.out), *args],
            cwd=self.root, env=env, capture_output=True, text=True, timeout=15, check=False,
        )

    def row(self):
        with (self.out / "results.tsv").open(encoding="utf-8", newline="") as f:
            return next(csv.DictReader(f, delimiter="\t"))

    def test_empty_corpus_fails_before_starting_tools(self):
        result = self.run_gate()
        self.assertEqual(result.returncode, 2, result)
        self.assertIn("empty corpus", result.stderr)
        self.assertFalse(self.oracle_trace.exists())
        self.assertFalse(self.candidate_trace.exists())

    def test_duplicate_case_ids_rejected_before_starting_tools(self):
        self.add_case()
        result = self.run_gate("--corpus", str(self.corpus))
        self.assertEqual(result.returncode, 2, result)
        self.assertIn("duplicate case ID", result.stderr)
        self.assertFalse(self.oracle_trace.exists())

    def test_identical_nonzero_codes_are_not_a_rejection_contract(self):
        self.add_case()
        result = self.run_gate("--gen-expected", lerr="rust2asm: error: unrelated translation refusal\n")
        self.assertEqual(result.returncode, 1, result)
        self.assertEqual(self.row()["verdict"], "MISMATCH-REJECT")
        self.assertIn("no cause pair was declared", self.row()["reason"])
        self.assertIn("error[E0308]", (self.corpus / "expected.tsv").read_text())
        self.assertFalse((self.corpus / "rejections.tsv").exists())

    def test_declared_rejection_with_both_signatures_matches(self):
        self.add_case()
        self.declare()
        result = self.run_gate(rerr="warning: illustration\n" + RUST_ERR)
        self.assertEqual(result.returncode, 0, result)
        self.assertEqual(self.row()["coverage"], "expected-rejection")
        self.assertEqual(self.row()["verdict"], "MATCH")
        self.assertEqual(self.row()["rustc_err_code"], "error[E0308]")

    def test_named_rejection_does_not_match_the_wrong_primary_diagnostic(self):
        self.add_case()
        self.declare()
        result = self.run_gate(lerr="rust2asm: error: unrelated diagnostic\nnote: mismatched types\n")
        self.assertEqual(result.returncode, 1, result)
        self.assertEqual(self.row()["verdict"], "MISMATCH-REJECT")

    def test_partial_sla_output_is_not_a_clean_rejection(self):
        self.add_case()
        self.declare()
        result = self.run_gate(partial=True)
        self.assertEqual(result.returncode, 1, result)
        self.assertTrue((self.out / "corpus" / "scalar.sla").exists())
        self.assertEqual(self.row()["verdict"], "MISMATCH-REJECT")

    def test_unexpected_declared_rejection_id_fails(self):
        self.add_case()
        (self.corpus / "rejections.tsv").write_text(
            f"{HEADER}foreign\tE0308\tmismatched types\n", encoding="utf-8",
        )
        result = self.run_gate()
        self.assertEqual(result.returncode, 2, result)
        self.assertIn("unexpected rejection case", result.stderr)
        self.assertFalse(self.oracle_trace.exists())

    def test_both_tool_errors_are_infrastructure_failure(self):
        self.add_case()
        self.declare()
        result = self.run_gate(rrc=2, lrc=2)
        self.assertEqual(result.returncode, 2, result)
        self.assertEqual(self.row()["verdict"], "INFRA")

    def test_timeout_is_not_a_rejection_even_with_declaration(self):
        self.add_case()
        self.declare()
        result = self.run_gate(delay=1, timeout=0.3)
        self.assertEqual(result.returncode, 2, result)
        self.assertEqual(self.row()["rustc_rc"], "TIMEOUT")
        self.assertEqual(self.row()["verdict"], "INFRA")

    def test_success_reports_source_acceptance_without_target_run(self):
        self.add_case("fn main() -> i32 {\n    0\n}\n")
        result = self.run_gate(rrc=0, lrc=0, rerr="", lerr="")
        self.assertEqual(result.returncode, 0, result)
        self.assertEqual(self.row()["coverage"], "source-acceptance")
        self.assertEqual(self.row()["rustc_run_rc"], "0")
        self.assertEqual(self.row()["run_rc"], "SKIP")


if __name__ == "__main__":
    unittest.main()
