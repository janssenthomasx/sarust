"""Exercise real run_cases.py CLI against only local Python fixture commands."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


RUNNER = Path(__file__).resolve().with_name("run_cases.py")


class RunnerTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.config = self.root / "config.json"
        self.out = self.root / "receipts"

    @staticmethod
    def python(body):
        return [sys.executable, "-B", "-c", body]

    def observe(self, *cases):
        self.config.write_text(json.dumps(cases), encoding="utf-8")
        return subprocess.run(
            [sys.executable, "-B", str(RUNNER), "--config", str(self.config), "--out", str(self.out)],
            cwd=self.root, capture_output=True, text=True, timeout=10, check=False,
        )

    def row(self):
        return json.loads((self.out / "observed.jsonl").read_text(encoding="utf-8").splitlines()[0])

    def test_same_raw_results_and_custom_phases(self):
        command = self.python("import sys; sys.stdout.buffer.write(b'42\\r\\n\\x00\\xff'); sys.exit(7)")
        r = self.observe(dict(case_id="pass", oracle=command, candidate=command,
                              oracle_exit=7, candidate_exit=7, oracle_phase="source_check",
                              candidate_phase="run"))
        self.assertEqual(r.returncode, 0, r)
        self.assertIn("PASS", r.stdout)
        row = self.row()
        self.assertEqual(row["outcome"], "match")
        self.assertEqual([p["name"] for p in row["phases"]], ["source_check", "run"])
        out = self.out / row["oracle_stdout_path"]
        self.assertEqual(out.read_bytes(), b"42\r\n\x00\xff")

    def test_semantic_drift_is_exit_one(self):
        r = self.observe(dict(case_id="drift", oracle=self.python("print(42)"),
                              candidate=self.python("print(43)")))
        self.assertEqual(r.returncode, 1, r)
        self.assertIn("stdout bytes differ", r.stderr)
        self.assertEqual(self.row()["outcome"], "mismatch")

    def test_bad_candidate_exit_is_mismatch(self):
        r = self.observe(dict(case_id="drift", oracle=self.python("print(42)"),
                              candidate=self.python("import sys; print(42); sys.exit(1)")))
        self.assertEqual(r.returncode, 1, r)
        self.assertIn("candidate_run' returned 1, expected 0", r.stderr)

    def test_wrong_oracle_exit_is_incomplete(self):
        r = self.observe(dict(case_id="incomplete", oracle=self.python("raise SystemExit(3)"),
                              candidate=self.python("print(42)")))
        self.assertEqual(r.returncode, 2, r)
        self.assertEqual(self.row()["outcome"], "tool_error")

    def test_missing_tool_and_timeout_keep_receipts(self):
        r = self.observe(
            dict(case_id="missing", oracle=[str(self.root / "not-installed")], candidate=self.python("pass")),
            dict(case_id="clipped", oracle=self.python("pass"), candidate=self.python("import time; time.sleep(2)"),
                 timeout_s=0.15),
        )
        self.assertEqual(r.returncode, 2, r)
        self.assertIn("tool_error", r.stderr)
        self.assertIn("timeout", r.stderr)
        rows = [json.loads(s) for s in (self.out / "observed.jsonl").read_text().splitlines()]
        self.assertEqual({x["outcome"] for x in rows}, {"tool_error", "timeout"})

    def test_argv_is_not_interpreted_by_shell_and_relative_cwd_is_caller(self):
        (self.root / "context.txt").write_text("relative", encoding="utf-8")
        body = "from pathlib import Path; import sys; print(Path('context.txt').read_text(), sys.argv[1])"
        cmd = [*self.python(body), "$(not-a-command); $literal"]
        r = self.observe(dict(case_id="argv", oracle=cmd, candidate=cmd))
        self.assertEqual(r.returncode, 0, r)
        oracle = self.out / self.row()["oracle_stdout_path"]
        self.assertEqual(oracle.read_bytes(), b"relative $(not-a-command); $literal\n")

    def test_duplicate_config_ids_fail_before_running(self):
        cmd = self.python("from pathlib import Path; Path('should-not-exist').touch()")
        case = dict(case_id="duplicate", oracle=cmd, candidate=cmd)
        r = self.observe(case, case)
        self.assertEqual(r.returncode, 2, r)
        self.assertIn("duplicate case_id", r.stderr)
        self.assertFalse((self.root / "should-not-exist").exists())


if __name__ == "__main__":
    unittest.main()
