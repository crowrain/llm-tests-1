"""Offline regressions for the full coding and MATH-500 benchmark profile."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import benchmark_cases as bc
import benchmark_scoring as bs
import quality_common as qc


HUMANEVAL_ROW = {
    "task_id": "HumanEval/0",
    "prompt": "def add_one(x):\n    \"\"\"Return x plus one.\"\"\"\n",
    "canonical_solution": "    return x + 1\n",
    "entry_point": "add_one",
    "test": "def check(candidate):\n    assert candidate(1) == 2\n    assert candidate(-1) == 0\n",
}
MBPP_ROW = {
    "task_id": 11,
    "text": "Write a function to add one.",
    "code": "def add_one(x):\n    return x + 1\n",
    "test_list": ["assert add_one(1) == 2", "assert add_one(2) == 3"],
    "test_setup_code": "",
    "challenge_test_list": ["assert add_one(10) == 11"],
}
MATH_ROW = {
    "problem": "What is one half plus one half?",
    "solution": "The answer is $\\boxed{1}$.",
    "answer": "1",
    "subject": "Algebra",
    "level": 1,
    "unique_id": "test/algebra/0.json",
}


class BenchmarkCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        def fake_rows(dataset, config, split, offsets):
            row = (
                HUMANEVAL_ROW
                if "humaneval" in dataset
                else MBPP_ROW
                if "mbpp" in dataset
                else MATH_ROW
            )
            return [dict(row) for _ in offsets]

        with mock.patch.object(bc.qc, "get_rows", side_effect=fake_rows) as get_rows:
            cls.cases = bc.make_cases()
        cls.get_rows = get_rows

    def group(self, category):
        return [case for case in self.cases if case["category"] == category]

    def test_complete_standard_split_sizes(self):
        self.assertEqual(len(self.cases), 1164)
        self.assertEqual(len({case["id"] for case in self.cases}), 1164)
        self.assertEqual(len(self.group("humaneval")), 164)
        self.assertEqual(len(self.group("mbpp")), 500)
        self.assertEqual(len(self.group("math500")), 500)

    def test_full_splits_are_requested_in_stable_order(self):
        calls = {(call.args[0], call.args[1], call.args[2]): call.args[3] for call in self.get_rows.call_args_list}
        humaneval = calls[("openai/openai_humaneval", "openai_humaneval", "test")]
        mbpp = calls[("google-research-datasets/mbpp", "full", "test")]
        math500 = calls[("HuggingFaceH4/MATH-500", "default", "test")]
        self.assertEqual(humaneval, list(range(164)))
        self.assertEqual(mbpp, list(range(500)))
        self.assertEqual(math500, list(range(500)))

    def test_hidden_answers_and_tests_stay_out_of_prompts(self):
        humaneval = self.group("humaneval")[0]
        self.assertNotIn(humaneval["test"], humaneval["prompt"])
        self.assertNotIn("return x + 1", humaneval["prompt"])
        mbpp = self.group("mbpp")[0]
        self.assertIn(mbpp["test_list"][0], mbpp["prompt"])
        self.assertNotIn(mbpp["challenge_test_list"][0], mbpp["prompt"])
        math500 = self.group("math500")[0]
        self.assertNotIn("\\boxed{1}", math500["prompt"])
        self.assertNotIn(MATH_ROW["solution"], math500["prompt"])

    def test_metadata_token_budget_and_timeout_are_pinned(self):
        self.assertEqual({case["max_tokens"] for case in self.cases}, {8192})
        for case in self.group("humaneval") + self.group("mbpp"):
            self.assertEqual(case["test_timeout_seconds"], 5)
        math500 = self.group("math500")[0]
        self.assertEqual(math500["subject"], "Algebra")
        self.assertEqual(math500["level"], 1)
        self.assertEqual(math500["source_id"], MATH_ROW["unique_id"])

    def test_fixture_roundtrip_preserves_execution_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            qc.write_fixtures(path, self.cases, "benchmarks")
            self.assertEqual(qc.load_fixtures(path, "benchmarks"), self.cases)


class CodingScoringTests(unittest.TestCase):
    def setUp(self):
        self.humaneval = bc.humaneval_case(HUMANEVAL_ROW, 0)
        self.mbpp = bc.mbpp_case(MBPP_ROW, 0)

    def test_last_python_fence_is_used(self):
        content = "```python\ndef add_one(x):\n    return x\n```\n```python\ndef add_one(x):\n    return x + 1\n```"
        self.assertIn("return x + 1", bs.extract_code(content))
        self.assertNotIn("return x\n", bs.extract_code(content))

    def test_unfenced_code_keeps_constants_and_class_definitions(self):
        content = "LIMIT = 10\nclass Node:\n    pass\ndef add_one(x):\n    return x + 1\n"
        self.assertEqual(bs.extract_code(content), content)

    def test_humaneval_full_function_passes(self):
        correct, detail = qc.score(self.humaneval, "```python\ndef add_one(x):\n    return x + 1\n```")
        self.assertTrue(correct)
        self.assertEqual(detail, "passed")

    def test_humaneval_indented_body_completion_passes(self):
        self.assertTrue(qc.score(self.humaneval, "    return x + 1\n")[0])

    def test_humaneval_unindented_body_is_accepted(self):
        self.assertTrue(qc.score(self.humaneval, "return x + 1\n")[0])

    def test_humaneval_wrong_answer_fails_real_tests(self):
        correct, detail = qc.score(self.humaneval, "def add_one(x):\n    return x\n")
        self.assertFalse(correct)
        self.assertIn("AssertionError", detail)

    def test_mbpp_passes_public_and_challenge_tests(self):
        self.assertTrue(qc.score(self.mbpp, MBPP_ROW["code"])[0])

    def test_mbpp_challenge_test_can_fail_a_publicly_correct_answer(self):
        code = "def add_one(x):\n    return x + 1 if x < 10 else x\n"
        correct, detail = qc.score(self.mbpp, code)
        self.assertFalse(correct)
        self.assertIn("AssertionError", detail)

    def test_syntax_error_is_reported_without_raising(self):
        correct, detail = qc.score(self.mbpp, "def add_one(:\n")
        self.assertFalse(correct)
        self.assertIn("SyntaxError", detail)

    def test_empty_code_has_no_parsed_result(self):
        self.assertEqual(qc.score(self.mbpp, ""), (False, None))

    def test_infinite_loop_is_stopped_by_timeout(self):
        case = {**self.mbpp, "test_timeout_seconds": 0.1}
        correct, detail = qc.score(case, "while True:\n    pass\n")
        self.assertFalse(correct)
        self.assertIn("timeout", detail)

    def test_process_case_retains_execution_detail(self):
        response = {"choices": [{"message": {"content": MBPP_ROW["code"]}, "finish_reason": "stop"}]}
        with mock.patch.object(qc, "request", return_value=response):
            record = qc._process_case(
                "http://x", "m", self.mbpp, timeout=1, retry_delay=0,
                tolerate_errors=True, send_seed=True, send_reasoning_effort=True,
            )
        self.assertTrue(record["correct"])
        self.assertEqual(record["parsed"], "passed")
        self.assertFalse(record["answer_empty"])


class MathExtractionTests(unittest.TestCase):
    def test_last_balanced_boxed_answer_wins(self):
        content = "First $\\boxed{1}$, then $\\boxed{\\left(3,\\frac{\\pi}{2}\\right)}$."
        self.assertEqual(bs.extract_boxed(content), "\\left(3,\\frac{\\pi}{2}\\right)")

    def test_unclosed_or_missing_box_is_no_answer(self):
        for content in ("42", "\\boxed{42", "\\boxed42"):
            with self.subTest(content=content):
                self.assertIsNone(bs.extract_boxed(content))

    def test_score_requires_the_requested_marker(self):
        case = {"category": "math500", "expected": "42"}
        self.assertEqual(qc.score(case, "The answer is 42."), (False, None))
        self.assertEqual(qc.score(case, "The answer is $\\boxed{42}$."), (True, "42"))


class MathEquivalenceTests(unittest.TestCase):
    def test_fraction_decimal_and_thousands_compare_by_value(self):
        for actual, expected in (("0.5", "\\frac{1}{2}"), ("1,000", "1000"), ("50\\%", "0.5")):
            with self.subTest(actual=actual, expected=expected):
                self.assertTrue(bs.math_answers_equal(actual, expected))

    def test_roots_and_pi_tuples_compare_by_value(self):
        self.assertTrue(bs.math_answers_equal("2\\sqrt{2}", "\\sqrt{8}"))
        self.assertTrue(bs.math_answers_equal("\\left(3,\\frac{\\pi}{2}\\right)", "(3,pi/2)"))

    def test_formatting_only_latex_differences_match(self):
        self.assertTrue(bs.math_answers_equal("\\text{Monday}", "Monday"))
        self.assertTrue(bs.math_answers_equal("\\dfrac{3}{4}", "\\frac{3}{4}"))

    def test_different_numbers_or_tuple_order_fail(self):
        self.assertFalse(bs.math_answers_equal("\\frac{1}{3}", "0.5"))
        self.assertFalse(bs.math_answers_equal("(1,2)", "(2,1)"))

    def test_unknown_symbolic_algebra_is_not_guessed_equal(self):
        self.assertTrue(bs.math_answers_equal("x + 1", "x+1"))
        self.assertFalse(bs.math_answers_equal("x+x", "2x"))

    def test_expression_is_never_executed_as_python(self):
        payload = "__import__('pathlib').Path('pwned').touch()"
        self.assertFalse(bs.math_answers_equal(payload, "0"))


if __name__ == "__main__":
    unittest.main()
