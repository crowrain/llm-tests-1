"""Offline regressions for the optional doubled-budget truncation retry."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import compare_quality as cq
import quality_common as qc


CASE = {
    "id": "c1",
    "category": "arc_challenge",
    "expected": "A",
    "prompt": "Choose.",
    "max_tokens": 32,
}


def completion(content, finish_reason, *, decode_tps=50.0):
    return {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {"completion_tokens": 32},
        "timings": {"predicted_per_second": decode_tps, "prompt_ms": 100.0},
    }


class TruncationRetryTests(unittest.TestCase):
    def process(self, responses, *, retry=True, tolerate_errors=True):
        with mock.patch.object(qc, "request", side_effect=responses) as fake:
            record = qc._process_case(
                "http://x",
                "m",
                dict(CASE),
                timeout=1,
                retry_delay=0,
                tolerate_errors=tolerate_errors,
                send_seed=True,
                send_reasoning_effort=True,
                retry_truncated=retry,
            )
        return record, fake

    def test_default_preserves_single_truncated_response(self):
        record, fake = self.process([completion("Answer:", "length")], retry=False)
        self.assertEqual(fake.call_count, 1)
        self.assertTrue(record["truncated"])
        self.assertFalse(record["retry_truncated"])
        self.assertEqual(record["max_completion_tokens"], 32)
        self.assertNotIn("truncation_retry", record)

    def test_length_retries_once_with_double_budget_and_preserves_initial(self):
        initial = completion("Answer:", "length", decode_tps=10.0)
        final = completion("Answer: A.", "stop", decode_tps=30.0)
        output = io.StringIO()
        case = dict(CASE)
        with mock.patch.object(qc, "request", side_effect=[initial, final]) as fake:
            records = qc.run_cases("http://x", "m", [case], output, retry_truncated=True)
        self.assertEqual([call.args[2]["max_tokens"] for call in fake.call_args_list], [32, 64])
        self.assertEqual(case["max_tokens"], 32, "the fixture itself must not be mutated")
        self.assertEqual(len(records), 1)
        self.assertEqual(len(output.getvalue().splitlines()), 1)
        record = records[0]
        self.assertTrue(record["correct"])
        self.assertFalse(record["truncated"])
        self.assertEqual(record["content"], "Answer: A.")
        self.assertEqual(record["max_completion_tokens"], 64)
        saved = record["truncation_retry"]["initial"]
        self.assertEqual(saved["content"], "Answer:")
        self.assertEqual(saved["finish_reason"], "length")
        self.assertEqual(saved["max_completion_tokens"], 32)
        self.assertEqual(saved["usage"], initial["usage"])
        summary = qc.summarize(records)
        self.assertEqual(summary["truncation_retries"], 1)
        self.assertEqual(summary["truncation_retry_completed"], 1)
        self.assertEqual(summary["truncation_retry_errors"], 0)
        self.assertEqual(summary["by_category"]["arc_challenge"]["truncation_retries"], 1)
        self.assertEqual(summary["median_decode_tps"], 20.0, "both real completions must affect speed")

    def test_non_length_response_does_not_retry(self):
        record, fake = self.process([completion("Answer: B.", "stop")])
        self.assertEqual(fake.call_count, 1)
        self.assertNotIn("truncation_retry", record)
        self.assertEqual(record["max_completion_tokens"], 32)

    def test_second_length_is_final_without_a_third_request(self):
        record, fake = self.process([
            completion("first", "length"),
            completion("second", "length"),
        ])
        self.assertEqual(fake.call_count, 2)
        self.assertEqual(record["content"], "second")
        self.assertTrue(record["truncated"])
        summary = qc.summarize([record])
        self.assertEqual(summary["truncation_retries"], 1)
        self.assertEqual(summary["truncation_retry_completed"], 0)
        self.assertEqual(summary["truncated"], 1)

    def test_retry_failure_is_an_error_and_initial_response_survives(self):
        record, fake = self.process([completion("partial", "length"), RuntimeError("boom")])
        self.assertEqual(fake.call_count, 2)
        self.assertEqual(record["error"], "RuntimeError('boom')")
        self.assertFalse(record["correct"])
        self.assertEqual(record["content"], "")
        self.assertEqual(record["truncation_retry"]["initial"]["content"], "partial")
        summary = qc.summarize([record])
        self.assertEqual(summary["truncation_retries"], 1)
        self.assertEqual(summary["truncation_retry_errors"], 1)
        self.assertEqual(summary["errors"], 1)

    def test_retry_failure_aborts_intolerant_mode(self):
        with self.assertRaisesRegex(RuntimeError, "boom"):
            self.process(
                [completion("partial", "length"), RuntimeError("boom")],
                tolerate_errors=False,
            )

    def test_interleaved_mode_retries_each_model_sequentially(self):
        calls = []

        def fake_request(base_url, model, case, **kwargs):
            calls.append((model, case["max_tokens"]))
            if case["max_tokens"] == 32:
                return completion("partial", "length")
            return completion("Answer: A.", "stop")

        outputs = {"a": io.StringIO(), "b": io.StringIO()}
        with mock.patch.object(qc, "request", side_effect=fake_request):
            records = qc.run_cases_interleaved(
                ["http://a", "http://b"],
                ["a", "b"],
                [dict(CASE)],
                outputs,
                timeout=1,
                retry_delay=0,
                tolerate_errors=True,
                skip_by_model={"a": frozenset(), "b": frozenset()},
                retry_truncated=True,
            )
        self.assertEqual(calls, [("a", 32), ("a", 64), ("b", 32), ("b", 64)])
        self.assertTrue(records["a"][0]["correct"])
        self.assertTrue(records["b"][0]["correct"])
        self.assertEqual(len(outputs["a"].getvalue().splitlines()), 1)

    def test_concurrent_retries_still_emit_one_row_per_case(self):
        cases = [{**CASE, "id": f"c{index}"} for index in range(3)]

        def fake_request(base_url, model, case, **kwargs):
            if case["max_tokens"] == 32:
                return completion("partial", "length")
            return completion("Answer: A.", "stop")

        output = io.StringIO()
        with mock.patch.object(qc, "request", side_effect=fake_request) as fake:
            records = qc.run_cases(
                "http://x", "m", cases, output, concurrency=2, retry_truncated=True
            )
        self.assertEqual(fake.call_count, 6)
        self.assertEqual(len(records), 3)
        self.assertEqual(len(output.getvalue().splitlines()), 3)
        self.assertTrue(all(record["correct"] for record in records))


class TruncationRetryCliTests(unittest.TestCase):
    def run_main(self, output_dir, *extra):
        argv = ["prog", "--model", "m", "--output-dir", str(output_dir), *extra]
        with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", io.StringIO()):
            qc.main(lambda: [dict(CASE)], timeout=1, retry_delay=0, tolerate_errors=True, description="test")

    def test_cli_writes_identity_and_resume_requires_the_same_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def fake_request(base_url, model, case, **kwargs):
                if case["max_tokens"] == 32:
                    return completion("partial", "length")
                return completion("Answer: A.", "stop")

            with mock.patch.object(qc, "request", side_effect=fake_request):
                self.run_main(root, "--retry-truncated")
            summary = json.loads((root / "summary-m.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["run_identity"]["request_options"]["retry_truncated"])
            self.assertEqual(summary["truncation_retries"], 1)
            record = json.loads((root / "results-m.jsonl").read_text(encoding="utf-8"))
            self.assertTrue(record["retry_truncated"])

            with mock.patch.object(qc, "request") as fake:
                with self.assertRaisesRegex(SystemExit, "retry-truncated"):
                    self.run_main(root, "--resume")
                fake.assert_not_called()
            with mock.patch.object(qc, "request") as fake:
                self.run_main(root, "--resume", "--retry-truncated")
                fake.assert_not_called()


class TruncationRetryComparisonTests(unittest.TestCase):
    def summary(self, retry_option=None):
        options = {"temperature": 0, "repeat": 1}
        if retry_option is not None:
            options["retry_truncated"] = retry_option
        return {
            "model": "m",
            "accuracy": 1.0,
            "accuracy_excluding_errors": 1.0,
            "correct": 1,
            "total": 1,
            "truncated": 0,
            "errors": 0,
            "truncation_retries": 1,
            "truncation_retry_completed": 1,
            "truncation_retry_errors": 0,
            "by_category": {},
            "run_identity": {
                "schema_version": 2,
                "profile": None,
                "fixtures_sha256": "f",
                "selection_sha256": "s",
                "case_ids": ["c1"],
                "probe_sha256": "p",
                "probe_selection_sha256": "p",
                "request_options": options,
            },
        }

    def test_legacy_default_and_explicit_false_are_compatible(self):
        self.assertEqual(cq.compatibility_issues(self.summary(), self.summary(False)), [])

    def test_different_retry_modes_are_incompatible(self):
        self.assertTrue(cq.compatibility_issues(self.summary(False), self.summary(True)))

    def test_text_and_json_comparisons_expose_retry_counts(self):
        rendered = cq.render("a", self.summary(False), "b", self.summary(False))
        self.assertIn("budget retries", rendered)
        self.assertIn("retry completed", rendered)
        report = cq.as_json("a", self.summary(False), "b", self.summary(False))
        self.assertEqual(report["a"]["truncation_retries"], 1)
        self.assertEqual(report["a"]["truncation_retry_completed"], 1)


if __name__ == "__main__":
    unittest.main()
