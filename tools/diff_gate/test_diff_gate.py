"""Exercise the public command with independent, harmless fixture output."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


GATE = Path(__file__).resolve().with_name("diff_gate.py")


class DiffGateTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.manifest = self.root / "expected.json"
        self.results = self.root / "receipts" / "observed.jsonl"
        self.results.parent.mkdir()

    def invoke(self, expected, rows=None, *, raw=None):
        self.manifest.write_text(json.dumps(expected), encoding="utf-8")
        if raw is None:
            raw = "".join(json.dumps(row) + "\n" for row in rows)
        self.results.write_text(raw, encoding="utf-8")
        # Deliberately use a working directory other than the JSONL parent.
        return subprocess.run(
            [sys.executable, "-B", str(GATE), "--manifest", str(self.manifest),
             "--results", str(self.results)],
            cwd=self.root, capture_output=True, text=True, timeout=5, check=False,
        )

    def reject(self, result, *messages):
        self.assertEqual(result.returncode, 1, result)
        self.assertEqual(result.stdout, "")
        for message in messages:
            self.assertIn(message, result.stderr)

    def attach(self, name, contents):
        (self.results.parent / name).write_bytes(contents)

    def match_row(self, **changes):
        return {"case_id": "scalar", "outcome": "match", **changes}

    def test_true_match_compares_binary_data(self):
        self.attach("oracle.bin", b"42\r\n\x00\xff")
        self.attach("candidate.bin", b"42\r\n\x00\xff")
        row = self.match_row(oracle_stdout_path="oracle.bin", candidate_stdout_path="candidate.bin",
                             phases=[{"name": "run", "returncode": 0}])
        result = self.invoke([{"case_id": "scalar"}], [row])
        self.assertEqual(result.returncode, 0, result)
        self.assertEqual(result.stdout, "diff gate: PASS (1 case(s))\n")
        self.assertEqual(result.stderr, "")

    def test_difference_in_harmless_stdout_is_not_normalized(self):
        self.attach("oracle", b"42\r\n")
        self.attach("candidate", b"42\n")
        result = self.invoke(["scalar"], [self.match_row(
            oracle_stdout_path="oracle", candidate_stdout_path="candidate",
        )])
        self.reject(result, "stdout bytes differ at offset 2")

    def test_difference_after_chunk_boundary_and_trailing_byte(self):
        shared = b"a" * 65536
        self.attach("oracle", shared)
        self.attach("candidate", shared + b"\n")
        result = self.invoke(["scalar"], [self.match_row(
            oracle_stderr_path="oracle", candidate_stderr_path="candidate",
        )])
        self.reject(result, "stderr bytes differ at offset 65536")

    def test_empty_manifest_does_not_pass(self):
        self.reject(self.invoke([], []), "non-empty JSON list")

    def test_duplicate_inventory_and_duplicate_result(self):
        self.reject(self.invoke(["scalar", {"case_id": "scalar"}], [self.match_row(), self.match_row()]),
                    "duplicate case_id 'scalar'", "duplicate result case_id")

    def test_missing_and_unexpected_case_ids(self):
        self.reject(self.invoke(["scalar", "other"], [self.match_row(case_id="surprise")]),
                    "unexpected case_id", "missing case_id 'other'", "missing case_id 'scalar'")

    def test_row_missing_id_cannot_fill_inventory(self):
        self.reject(self.invoke(["scalar"], [{"outcome": "match"}]),
                    "missing or invalid case_id", "missing case_id 'scalar'")

    def test_non_green_and_unknown_outcomes(self):
        self.reject(self.invoke(["scalar", "other"], [self.match_row(outcome="silent_accept"),
                    self.match_row(case_id="other", outcome="surprise")]),
                    "non-green outcome 'silent_accept'", "unknown or missing outcome 'surprise'")

    def test_unexpected_nonzero_phase_fails_green_label(self):
        self.reject(self.invoke(["scalar"], [self.match_row(phases=[{"name": "run", "returncode": 7}])]),
                    "phase 'run' returned 7, expected 0")

    def test_known_rejection_can_specify_nonzero_status(self):
        result = self.invoke(["scalar"], [self.match_row(outcome="expected_reject",
            phases=[{"name": "compile", "returncode": 1, "expected_returncode": 1}])])
        self.assertEqual(result.returncode, 0, result)

    def test_unpaired_missing_or_outside_output_paths(self):
        self.reject(self.invoke(["scalar"], [self.match_row(oracle_stdout_path="only")]),
                    "requires both output paths")
        self.attach("present", b"x")
        self.reject(self.invoke(["scalar"], [self.match_row(oracle_stdout_path="present",
                    candidate_stdout_path="not-found")]), "cannot compare stdout")
        (self.root / "outside").write_bytes(b"x")
        self.reject(self.invoke(["scalar"], [self.match_row(oracle_stdout_path="../outside",
                    candidate_stdout_path="present")]), "under the results directory")

    def test_malformed_duplicate_json_field_is_not_silent(self):
        self.reject(self.invoke(["scalar"], raw='{"case_id":"scalar","case_id":"also","outcome":"match"}\n'),
                    "duplicate JSON field", "missing case_id 'scalar'")

    def test_phase_invalid_types_are_rejected(self):
        self.reject(self.invoke(["scalar"], [self.match_row(phases=[{"name": "run", "returncode": True}])]),
                    "requires integer returncode")


if __name__ == "__main__":
    unittest.main()
