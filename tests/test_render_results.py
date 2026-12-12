"""Regression tests for benchmark table validation."""

import contextlib
import io
import shutil
import tempfile
import unittest
from pathlib import Path

import render_results


class ResultsCheckTests(unittest.TestCase):
    def test_multiple_summaries_in_one_run_use_the_linked_file(self):
        root = Path(__file__).resolve().parents[1]
        run = "2026-12-12-qwen4-35b-expanded"
        source = root / "runs" / run
        rows = [line for line in (root / "RESULTS.md").read_text(encoding="utf-8").splitlines()
                if line.startswith("| 2026-12-12 |")]
        self.assertEqual(len(rows), 3)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "runs" / run
            dest.mkdir(parents=True)
            for summary in source.glob("summary-*.json"):
                shutil.copy(summary, dest / summary.name)
            result = Path(tmp) / "RESULTS.md"
            result.write_text("\n".join(rows) + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(render_results.check(result), 0)
            result.write_text("\n".join(rows).replace("258/266", "257/266") + "\n", encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(render_results.check(result), 1)


if __name__ == "__main__":
    unittest.main()
