import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().with_name("run_chain.py")


class ChainTest(unittest.TestCase):
    def test_phase_order_and_binary_tail(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "probe.txt").write_text("input", encoding="utf-8")
            base = dict(
                case_id="output",
                source="probe.txt",
                oracle=[dict(name="run", argv=["@python", "-c",
                                               "import sys; sys.stdout.buffer.write(b'A'*400+b'X')"])],
                candidate=[
                    dict(name="lower", argv=["@python", "-c", "print('intermediate')"],
                         stdout_to="artifact.txt"),
                    dict(name="run", argv=["@python", "-c",
                                           "import sys; sys.stdout.buffer.write(b'A'*400+b'Y')"])],
            )
            suite = root / "suite.json"
            suite.write_text(json.dumps([base]), encoding="utf-8")
            out = root / "results"
            r = subprocess.run([sys.executable, str(SCRIPT), "--suite", str(suite),
                                "--out", str(out)], capture_output=True, text=True)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn("stdout bytes differ at offset 400", r.stderr)
            row = json.loads((out / "observed.jsonl").read_text(encoding="utf-8"))
            self.assertEqual([p["name"] for p in row["phases"]],
                             ["oracle.run", "candidate.lower", "candidate.run"])
            self.assertEqual((out / "output" / "candidate" / "artifact.txt").read_bytes(),
                             b"intermediate\n")

    def test_missing_fixture_and_reused_output_fail(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            suite = root / "suite.json"
            case = dict(case_id="a", source="missing.txt",
                        oracle=[dict(name="run", argv=["@python", "-c", "pass"])],
                        candidate=[dict(name="run", argv=["@python", "-c", "pass"])])
            suite.write_text(json.dumps([case]), encoding="utf-8")
            out = root / "results"
            argv = [sys.executable, str(SCRIPT), "--suite", str(suite), "--out", str(out)]
            r = subprocess.run(argv, capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertIn("missing suite-local source", r.stderr)
            (root / "missing.txt").touch()
            out.mkdir()
            keep = out / "keep.txt"
            keep.write_text("unchanged", encoding="utf-8")
            r = subprocess.run(argv, capture_output=True, text=True)
            self.assertEqual(r.returncode, 2)
            self.assertEqual(keep.read_text(encoding="utf-8"), "unchanged")


if __name__ == "__main__":
    unittest.main()
