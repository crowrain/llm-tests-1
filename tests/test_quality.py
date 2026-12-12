"""Regression tests for the shared harness logic in quality_common.py.

Run from the repository root with:  python3 -m unittest discover -v
"""

import io
import itertools
import json
import math
import re
import sys
import tempfile
import time
import unittest
from functools import partial
from pathlib import Path
from unittest import mock

import capability_cases as cc
import compare_quality as cq
import quality_common as qc
import render_results as rr


class AnswerKeyTests(unittest.TestCase):
    """Multiple-choice extraction, including the trailing-period cases that used to fail."""

    def test_trailing_period_counts(self):
        self.assertEqual(qc.ANSWER_CHOICE.findall("The reasoning is done. Answer: A.")[-1], "A")

    def test_no_period_still_counts(self):
        self.assertEqual(qc.ANSWER_CHOICE.findall("The reasoning is done. Answer: A")[-1], "A")

    def test_lowercase_key_with_period(self):
        self.assertEqual(qc.ANSWER_CHOICE.findall("The answer is b.")[-1].upper(), "B")

    def test_digit_key_with_period(self):
        self.assertEqual(qc.ANSWER_CHOICE.findall("option 3. Answer: 3.")[-1], "3")

    def test_last_key_wins(self):
        self.assertEqual(qc.ANSWER_CHOICE.findall("Answer: A. Wait, no. Answer: B.")[-1], "B")

    def test_word_after_letter_is_not_a_key(self):
        # "Apple" starts with a valid option letter but is a word, not a key.
        self.assertEqual(qc.ANSWER_CHOICE.findall("The answer is Apple."), [])

    def test_score_accepts_period_form(self):
        case = {"id": "a1", "category": "arc_challenge", "expected": "A"}
        correct, actual = qc.score(case, "Reasoning... Answer: A.")
        self.assertTrue(correct, msg="expected 'Answer: A.' to be correct")
        self.assertEqual(actual, "A")

    def test_needle_key_is_case_insensitive_marker(self):
        case = {"id": "n1", "category": "long_context_16k", "expected": "K00000001Z"}
        correct, actual = qc.score(case, "I found it. key: K00000001Z")
        self.assertTrue(correct)
        self.assertEqual(actual, "K00000001Z")


class JsonScoringTests(unittest.TestCase):
    """JSON answers compare by value: numeric strings match numbers."""

    def test_numeric_string_matches_number(self):
        case = {"id": "x", "category": "instruction_json", "expected": {"seconds": 8229}}
        self.assertTrue(qc.score(case, '{"seconds": "8229"}')[0])

    def test_numeric_strings_in_list_match(self):
        case = {"id": "x", "category": "instruction_json", "expected": {"values": [3, 7, 2, 5]}}
        self.assertTrue(qc.score(case, '{"values": ["3", "7", "2", "5"]}')[0])

    def test_float_string_matches_number(self):
        case = {"id": "x", "category": "instruction_json", "expected": {"mean": 7.5}}
        self.assertTrue(qc.score(case, '{"mean": "7.5"}')[0])

    def test_non_numeric_string_still_fails(self):
        case = {"id": "x", "category": "instruction_json", "expected": {"seconds": 8229}}
        self.assertFalse(qc.score(case, '{"seconds": "8229 seconds"}')[0])

    def test_wrong_structure_still_fails(self):
        case = {"id": "x", "category": "instruction_json", "expected": {"ordered": ["fig", "pear", "plum", "apple"]}}
        self.assertFalse(qc.score(case, '{"ordered": ["pear", "fig", "plum", "apple"]}')[0])


class CapabilityCaseTests(unittest.TestCase):
    """The opt-in capability profile extends coverage without moving the classic suites."""

    @classmethod
    def setUpClass(cls):
        cls.cases = cc.make_cases()

    def group(self, category):
        return [case for case in self.cases if case["category"] == category]

    def test_profile_has_twelve_cases_per_capability(self):
        self.assertEqual(len(self.cases), 36)
        self.assertEqual(len({case["id"] for case in self.cases}), 36)
        for category in ("instruction_json", "instruction_json_schema", "tool_call"):
            self.assertEqual(len(self.group(category)), 12)

    def test_free_and_schema_json_cases_are_paired(self):
        for free in self.group("instruction_json"):
            constrained = next(case for case in self.cases if case["id"] == free["id"].replace("if_", "if_schema_"))
            with self.subTest(case=free["id"]):
                self.assertEqual(constrained["prompt"], free["prompt"])
                self.assertEqual(constrained["expected"], free["expected"])
                self.assertNotIn("response_format", free)
                response_format = constrained["response_format"]
                self.assertEqual(response_format["type"], "json_schema")
                self.assertTrue(response_format["json_schema"]["strict"])

    def test_every_expected_json_answer_satisfies_its_strict_schema(self):
        for case in self.group("instruction_json_schema"):
            with self.subTest(case=case["id"]):
                schema = case["response_format"]["json_schema"]["schema"]
                self.assertTrue(qc.validate_json_schema(case["expected"], schema))
                self.assertTrue(qc.score(case, json.dumps(case["expected"]))[0])

    def test_tool_cases_offer_all_tools_and_expect_schema_valid_arguments(self):
        for case in self.group("tool_call"):
            with self.subTest(case=case["id"]):
                self.assertEqual(case["tools"], cc.TOOL_DEFINITIONS)
                self.assertEqual(case["tool_choice"], "auto")
                name = case["expected"]["name"]
                definition = next(tool["function"] for tool in case["tools"] if tool["function"]["name"] == name)
                self.assertTrue(
                    qc.validate_json_schema(case["expected"]["arguments"], definition["parameters"])
                )

    def test_capability_fixtures_roundtrip_without_losing_payload_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            qc.write_fixtures(path, self.cases, "capabilities")
            self.assertEqual(qc.load_fixtures(path, "capabilities"), self.cases)


class CapabilityPayloadTests(unittest.TestCase):
    def capture(self, case):
        captured = {}

        def fake_post(url, data, timeout=None, api_key=None):
            captured["data"] = data
            return b'{"choices": []}'

        with mock.patch.object(qc, "_post_json", side_effect=fake_post):
            qc.request("http://x", "m", case)
        return json.loads(captured["data"])

    def test_classic_case_has_no_capability_fields(self):
        payload = self.capture({"id": "c", "category": "gsm8k", "prompt": "q", "max_tokens": 32})
        self.assertNotIn("response_format", payload)
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)

    def test_schema_case_sends_only_its_response_format(self):
        case = next(case for case in cc.make_cases() if case["category"] == "instruction_json_schema")
        payload = self.capture(case)
        self.assertEqual(payload["response_format"], case["response_format"])
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)

    def test_tool_case_sends_tools_and_automatic_selection(self):
        case = next(case for case in cc.make_cases() if case["category"] == "tool_call")
        payload = self.capture(case)
        self.assertEqual(payload["tools"], case["tools"])
        self.assertEqual(payload["tool_choice"], "auto")
        self.assertNotIn("response_format", payload)


class JsonSchemaValidationTests(unittest.TestCase):
    def test_integer_and_number_reject_strings_and_booleans(self):
        self.assertTrue(qc.validate_json_schema(2, {"type": "integer"}))
        self.assertTrue(qc.validate_json_schema(2.0, {"type": "integer"}))
        self.assertFalse(qc.validate_json_schema(2.5, {"type": "integer"}))
        self.assertFalse(qc.validate_json_schema("2", {"type": "integer"}))
        self.assertFalse(qc.validate_json_schema(True, {"type": "number"}))

    def test_required_and_additional_properties_are_enforced(self):
        schema = {
            "type": "object",
            "properties": {"value": {"type": "integer"}},
            "required": ["value"],
            "additionalProperties": False,
        }
        self.assertTrue(qc.validate_json_schema({"value": 2}, schema))
        self.assertFalse(qc.validate_json_schema({}, schema))
        self.assertFalse(qc.validate_json_schema({"value": 2, "extra": 3}, schema))

    def test_array_items_and_enum_values_are_enforced(self):
        schema = {"type": "array", "items": {"type": "string", "enum": ["a", "b"]}}
        self.assertTrue(qc.validate_json_schema(["a", "b"], schema))
        self.assertFalse(qc.validate_json_schema(["a", 2], schema))
        self.assertFalse(qc.validate_json_schema(["c"], schema))

    def test_equality_is_type_strict_except_for_json_numbers(self):
        self.assertTrue(qc.json_values_equal(2, 2.0))
        self.assertFalse(qc.json_values_equal(True, 1))
        self.assertFalse(qc.json_values_equal("2", 2))
        self.assertFalse(qc.json_values_equal([1, 2], [1, 2, 3]))


class ToolCallScoringTests(unittest.TestCase):
    def setUp(self):
        self.case = next(case for case in cc.make_cases() if case["id"] == "tool_01")

    def calls(self, name="get_weather", arguments=None):
        if arguments is None:
            arguments = self.case["expected"]["arguments"]
        if not isinstance(arguments, str):
            arguments = json.dumps(arguments)
        return [{"type": "function", "function": {"name": name, "arguments": arguments}}]

    def test_correct_call_with_string_arguments(self):
        correct, parsed = qc.score(self.case, "", self.calls())
        self.assertTrue(correct)
        self.assertEqual(json.loads(parsed), self.case["expected"])

    def test_object_arguments_are_accepted_for_compatible_servers(self):
        arguments = self.case["expected"]["arguments"]
        self.assertTrue(qc.score(self.case, "", self.calls(arguments=arguments))[0])

    def test_wrong_function_name_fails(self):
        self.assertFalse(qc.score(self.case, "", self.calls(name="convert_temperature"))[0])

    def test_wrong_argument_value_fails(self):
        arguments = {"location": "London", "unit": "celsius"}
        self.assertFalse(qc.score(self.case, "", self.calls(arguments=arguments))[0])

    def test_numeric_string_does_not_pass_an_integer_tool_argument(self):
        case = next(case for case in cc.make_cases() if case["id"] == "tool_07")
        arguments = {**case["expected"]["arguments"], "top_k": "5"}
        calls = [{"function": {"name": case["expected"]["name"], "arguments": json.dumps(arguments)}}]
        self.assertFalse(qc.score(case, "", calls)[0])

    def test_missing_and_extra_arguments_fail(self):
        for arguments in ({"location": "Paris"}, {"location": "Paris", "unit": "celsius", "extra": 1}):
            with self.subTest(arguments=arguments):
                self.assertFalse(qc.score(self.case, "", self.calls(arguments=arguments))[0])

    def test_enum_violation_fails(self):
        arguments = {"location": "Paris", "unit": "kelvin"}
        self.assertFalse(qc.score(self.case, "", self.calls(arguments=arguments))[0])

    def test_malformed_and_non_object_arguments_fail(self):
        for arguments in ("{not json", "[]"):
            with self.subTest(arguments=arguments):
                self.assertEqual(qc.score(self.case, "", self.calls(arguments=arguments)), (False, None))

    def test_missing_or_multiple_calls_fail_even_with_text_content(self):
        for calls in (None, [], self.calls() + self.calls()):
            with self.subTest(calls=calls):
                self.assertFalse(qc.score(self.case, "get_weather for Paris", calls)[0])

    def test_process_case_scores_null_content_and_preserves_tool_calls(self):
        calls = self.calls()
        response = {
            "choices": [{
                "message": {"content": None, "tool_calls": calls},
                "finish_reason": "tool_calls",
            }],
            "timings": {},
        }
        with mock.patch.object(qc, "request", return_value=response):
            record = qc._process_case(
                "http://x", "m", self.case, timeout=1, retry_delay=0,
                tolerate_errors=True, send_seed=True, send_reasoning_effort=True,
            )
        self.assertTrue(record["correct"])
        self.assertFalse(record["answer_empty"])
        self.assertEqual(record["tool_calls"], calls)

    def test_non_array_tool_calls_is_an_infrastructure_error(self):
        response = {"choices": [{"message": {"content": None, "tool_calls": {}}}], "timings": {}}
        with mock.patch.object(qc, "request", return_value=response):
            record = qc._process_case(
                "http://x", "m", self.case, timeout=1, retry_delay=0,
                tolerate_errors=True, send_seed=True, send_reasoning_effort=True,
            )
        self.assertIsNotNone(record["error"])
        self.assertFalse(record["correct"])


class ExtractionTests(unittest.TestCase):
    """Existing extraction behaviour the README documents, pinned as regression guards."""

    def test_closed_think_keeps_the_tail(self):
        self.assertEqual(qc.strip_reasoning("<think>hmm 41</think>42"), "42")

    def test_unclosed_think_yields_nothing(self):
        self.assertEqual(qc.strip_reasoning("<think>hmm 42"), "")

    def test_last_balanced_object_wins(self):
        text = 'Thinking... Provide {"seconds": 1}. Real: {"seconds": 8229}'
        self.assertEqual(qc.parse_json_answer(text), {"seconds": 8229})

    def test_code_fence_is_ignored(self):
        self.assertEqual(qc.parse_json_answer('```json\n{"value": 44}\n```'), {"value": 44})

    def test_numbers_compare_by_value(self):
        self.assertTrue(qc.numbers_equal("6.00", "6"))
        self.assertTrue(qc.numbers_equal("1/2", "0.5"))
        self.assertFalse(qc.numbers_equal("5", "6"))

    def test_gsm_underscore_emphasis_does_not_expose_identifier_digits(self):
        case = {"category": "gsm8k", "expected": "42"}
        self.assertEqual(qc.score(case, "#### __42__"), (True, "42"))
        self.assertEqual(qc.score(case, "The value is stored in variable_42"), (False, None))


class GoldenResponseTests(unittest.TestCase):
    """Real archived responses pin extraction behavior and its recorded verdicts."""

    @classmethod
    def setUpClass(cls):
        cls.root = Path(__file__).resolve().parents[1]
        fixture = json.loads((cls.root / "tests/golden_responses.json").read_text(encoding="utf-8"))
        cls.fixture = fixture
        cls.cases = fixture["cases"]

    def test_real_responses_reproduce_verdicts(self):
        for case in self.cases:
            with self.subTest(case=case["name"]):
                scored_case = {"category": case["category"], "expected": case["expected"]}
                self.assertEqual(qc.score(scored_case, case["content"]), (case["correct"], case["parsed"]))

    def test_cases_match_their_archived_sources(self):
        for case in self.cases:
            with self.subTest(case=case["name"]):
                source = case["source"]
                lines = (self.root / source["path"]).read_text(encoding="utf-8").splitlines()
                record = json.loads(lines[source["line"] - 1])
                for field in ("category", "expected", "content", "correct", "parsed"):
                    self.assertEqual(case[field], record[field], field)

    def test_corpus_structure_and_category_coverage(self):
        self.assertEqual(self.fixture["version"], 1)
        self.assertGreaterEqual(len(self.cases), 23)
        names = [case["name"] for case in self.cases]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue({"gsm8k", "arc_challenge", "mmlu", "instruction_json"} <= {
            case["category"] for case in self.cases
        })
        self.assertTrue({f"long_context_{length}" for length in ("16k", "64k", "128k", "180k")} <= {
            case["category"] for case in self.cases
        })


class SummaryTests(unittest.TestCase):
    """A failed request is counted apart, not as a wrong or empty answer."""

    def make_records(self):
        return [
            {"id": "a", "category": "gsm8k", "correct": True, "truncated": False,
             "answer_empty": False, "timings": {}, "elapsed_seconds": 1.0},
            {"id": "b", "category": "gsm8k", "correct": False, "truncated": False,
             "answer_empty": False, "timings": {}, "elapsed_seconds": 2.0},
            {"id": "c", "category": "gsm8k", "correct": False, "truncated": False,
             "answer_empty": True, "timings": {}, "elapsed_seconds": 3.0,
             "error": "RuntimeError('boom')"},
        ]

    def test_failed_request_is_counted_apart(self):
        summary = qc.summarize(self.make_records())
        self.assertEqual(summary["total"], 3)
        self.assertAlmostEqual(summary["accuracy"], 1 / 3)
        self.assertEqual(summary["errors"], 1)
        self.assertAlmostEqual(summary["accuracy_excluding_errors"], 0.5)
        self.assertEqual(summary["answer_empty"], 0)
        self.assertEqual(summary["wrong_and_complete"], 1)
        self.assertEqual(summary["wrong_and_truncated"], 0)

    def test_no_errors_means_unchanged_semantics(self):
        records = self.make_records()[:2]
        summary = qc.summarize(records)
        self.assertEqual(summary["errors"], 0)
        self.assertAlmostEqual(summary["accuracy_excluding_errors"], 0.5)
        self.assertEqual(summary["answer_empty"], 0)

    def test_per_category_stats_present(self):
        summary = qc.summarize(self.make_records())
        stats = summary["by_category"]["gsm8k"]
        self.assertEqual(stats["total"], 3)
        self.assertEqual(stats["errors"], 1)
        self.assertEqual(stats["scored"], 2)
        self.assertAlmostEqual(stats["accuracy_excluding_errors"], 0.5)
        self.assertEqual(stats["truncated"], 0)
        self.assertAlmostEqual(stats["median_elapsed_seconds"], 2.0)
        self.assertNotIn("median_prefill_tps", stats)
        self.assertIsNone(stats["median_decode_tps"])

    def test_all_errors_have_no_quality_accuracy(self):
        summary = qc.summarize([self.make_records()[-1]])
        self.assertIsNone(summary["accuracy_excluding_errors"])
        self.assertIsNone(summary["by_category"]["gsm8k"]["accuracy_excluding_errors"])

    def test_no_global_prefill_median(self):
        self.assertNotIn("median_prefill_tps", qc.summarize(self.make_records()))


class PrefillTests(unittest.TestCase):
    def test_three_distinct_pairs_per_available_length(self):
        fixtures = [
            {"category": "gsm8k", "prompt": "short"},
            {"category": "long_context_16k", "prompt": "archive 16k"},
            {"category": "long_context_180k", "prompt": "archive 180k"},
        ]
        probes = qc.prefill_probes(fixtures, "expanded")
        self.assertEqual(len(probes), 18)
        for bucket in ("<512", "16K", "180K/262K"):
            rows = [probe for probe in probes if probe["bucket"] == bucket]
            self.assertEqual(len(rows), 6)
            self.assertEqual(len({probe["prompt"] for probe in rows}), 3)
            for index in range(0, 6, 2):
                self.assertEqual(rows[index]["prompt"], rows[index + 1]["prompt"])
                self.assertEqual((rows[index]["phase"], rows[index + 1]["phase"]), ("cold", "repeat"))

    def test_extracts_actual_tokens_cache_and_backend_time(self):
        probe = qc.prefill_probes([{"category": "gsm8k", "prompt": "q"}], "express")[0]
        response = {
            "choices": [{"message": {"content": "OK"}}],
            "usage": {"prompt_tokens": 120, "prompt_tokens_details": {"cached_tokens": 20}},
            "timings": {"prompt_n": 100, "cache_n": 20, "prompt_ms": 500},
        }
        with mock.patch.object(qc, "request", return_value=response), mock.patch.object(
            qc.time, "monotonic", side_effect=itertools.count(100.0, 0.25)
        ):
            record = qc._process_prefill_probe(
                "http://x", "m", probe, timeout=1, retry_delay=0,
                tolerate_errors=True, send_seed=True, send_reasoning_effort=True, api_key=None,
            )
        self.assertEqual((record["prompt_n"], record["cache_n"], record["read_n"]), (100, 20, 120))
        self.assertEqual(record["prompt_ms"], 500)
        self.assertEqual(record["observed_cache"], "mixed")
        self.assertGreater(record["wall_seconds"], 0)

    def test_sustained_rates_use_all_three_samples_in_each_state(self):
        probes = qc.prefill_probes([{"category": "gsm8k", "prompt": "q"}], "express")
        records = []
        for probe in probes:
            cached = probe["phase"] == "repeat"
            records.append({
                "id": probe["id"], "bucket": "<512", "phase": probe["phase"],
                "observed_cache": "cached" if cached else "cold", "error": None,
                "read_n": 100, "prompt_n": 10 if cached else 100,
                "cache_n": 90 if cached else 0,
                "prompt_ms": 100 if cached else 1000,
                "wall_seconds": 0.5 if cached else 2.0,
            })
        stats = qc.summarize_prefill(probes, records)["<512"]
        self.assertEqual(stats["planned_repetitions"], 3)
        self.assertEqual(stats["cold"]["samples"], 3)
        self.assertEqual(stats["cached"]["samples"], 3)
        self.assertAlmostEqual(stats["cold"]["wall_input_tps"], 50)
        self.assertAlmostEqual(stats["cached"]["wall_input_tps"], 200)
        self.assertAlmostEqual(stats["cold"]["backend_fresh_tps"], 100)
        self.assertAlmostEqual(stats["cached"]["backend_fresh_tps"], 100)

    def test_standard_usage_still_yields_wall_rate_without_cache_telemetry(self):
        probe = qc.prefill_probes([{"category": "gsm8k", "prompt": "q"}], "express")[0]
        response = {"choices": [{"message": {"content": "OK"}}], "usage": {"prompt_tokens": 100}}
        with mock.patch.object(qc, "request", return_value=response), mock.patch.object(
            qc.time, "monotonic", side_effect=itertools.count(100.0, 0.25)
        ):
            record = qc._process_prefill_probe(
                "http://x", "m", probe, timeout=1, retry_delay=0,
                tolerate_errors=True, send_seed=True, send_reasoning_effort=True, api_key=None,
            )
        stats = qc.summarize_prefill([probe], [record])["<512"]
        self.assertEqual(record["observed_cache"], "unknown")
        self.assertEqual(stats["cold"]["samples"], 0)
        self.assertEqual(stats["planned_cold"]["wall_samples"], 1)
        self.assertIsNone(stats["planned_cold"]["backend_fresh_tps"])

    def test_torn_probe_record_is_retried_on_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "prefill-m.jsonl"
            path.write_text('{"id":"p1","bucket":"<512","phase":"cold"}\n{"id":"p2"')
            rows = qc.resume_records(path, frozenset({"id", "bucket", "phase"}))
            self.assertEqual([row["id"] for row in rows], ["p1"])
            self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_malformed_probe_response_is_an_error_not_a_speed_sample(self):
        probe = qc.prefill_probes([{"category": "gsm8k", "prompt": "q"}], "express")[0]
        with mock.patch.object(qc, "request", return_value={"choices": [None], "usage": {"prompt_tokens": 100}}):
            record = qc._process_prefill_probe(
                "http://x", "m", probe, timeout=1, retry_delay=0,
                tolerate_errors=True, send_seed=True, send_reasoning_effort=True, api_key=None,
            )
        self.assertIsNotNone(record["error"])
        self.assertEqual(qc.summarize_prefill([probe], [record])["<512"]["errors"], 1)
        self.assertIsNone(qc.summarize_prefill([probe], [record])["<512"]["planned_cold"]["wall_input_tps"])


class FilenameTests(unittest.TestCase):
    def test_model_name_is_a_single_path_component(self):
        self.assertEqual(qc.model_filename("org/model q8-0"), "org_model_q8-0")
        self.assertEqual(qc.model_filename("plain-model"), "plain-model")


class RunCasesTests(unittest.TestCase):
    """The shared run loop, with the request layer mocked: no network needed."""

    CASES = [{"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32}]
    RESPONSE = {
        "choices": [
            {"message": {"content": "Answer: A.", "reasoning_content": "thinking"}, "finish_reason": "stop"}
        ],
        "usage": {"completion_tokens": 10},
        "timings": {"predicted_per_second": 50.0},
    }

    def test_ok_record_is_scored_and_streamed(self):
        output = io.StringIO()
        with mock.patch.object(qc, "request", return_value=self.RESPONSE):
            records = qc.run_cases("http://x", "model", self.CASES, output)
        self.assertTrue(records[0]["correct"])
        self.assertIsNone(records[0]["error"])
        self.assertFalse(records[0]["truncated"])
        self.assertFalse(records[0]["answer_empty"])
        line = json.loads(output.getvalue().strip())
        self.assertEqual(line["id"], "c1")
        self.assertEqual(line["finish_reason"], "stop")
        self.assertEqual(line["parsed"], "A")

    def test_failed_request_is_recorded(self):
        with mock.patch.object(qc, "request", side_effect=RuntimeError("boom")):
            records = qc.run_cases("http://x", "model", self.CASES, io.StringIO())
        self.assertEqual(records[0]["error"], "RuntimeError('boom')")
        self.assertFalse(records[0]["correct"])
        self.assertIsNone(records[0]["parsed"])

    def test_failed_request_aborts_when_intolerated(self):
        with mock.patch.object(qc, "request", side_effect=RuntimeError("boom")):
            with self.assertRaises(RuntimeError):
                qc.run_cases("http://x", "model", self.CASES, io.StringIO(), tolerate_errors=False)


class FixturesTests(unittest.TestCase):
    def fixtures(self):
        return [{"id": "gsm8k_00", "category": "gsm8k", "prompt": "q", "expected": "42", "max_tokens": 16}]

    def test_roundtrip_with_version_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            qc.write_fixtures(path, self.fixtures())
            data = json.loads(path.read_text())
            self.assertEqual(data["version"], qc.FIXTURES_VERSION)
            self.assertEqual(qc.load_fixtures(path), self.fixtures())

    def test_pre_versioning_bare_array_still_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            path.write_text(json.dumps(self.fixtures()) + "\n")
            self.assertEqual(qc.load_fixtures(path), self.fixtures())

    def test_unrecognized_format_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            path.write_text('{"version": 99}')
            with self.assertRaises(ValueError):
                qc.load_fixtures(path)


class ResumeTests(unittest.TestCase):
    def test_torn_final_line_is_dropped_and_file_truncated(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "results-model.jsonl"
            path.write_text('{"id": "a", "category": "gsm8k", "correct": true}\n{"id": "b", "correct": fa')
            records = qc.resume_records(path)
            self.assertEqual([r["id"] for r in records], ["a"])
            self.assertEqual(path.read_text(), '{"id": "a", "category": "gsm8k", "correct": true}\n')

    def test_missing_file_yields_no_records(self):
        self.assertEqual(qc.resume_records(Path("/nonexistent/results-model.jsonl")), [])

    def test_run_cases_skips_recorded_ids(self):
        cases = [
            {"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
            {"id": "c2", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
        ]
        with mock.patch.object(qc, "request", return_value=RunCasesTests.RESPONSE) as fake:
            records = qc.run_cases("http://x", "m", cases, io.StringIO(), skip=frozenset({"c1"}))
        self.assertEqual([r["id"] for r in records], ["c2"])
        self.assertEqual(fake.call_count, 1)

    def test_summarize_tolerates_records_without_elapsed_seconds(self):
        # --resume of a results file written before elapsed_seconds existed.
        record = {"id": "a", "category": "gsm8k", "correct": True, "truncated": False,
                  "answer_empty": False, "timings": {}}
        summary = qc.summarize([record])
        self.assertEqual(summary["by_category"]["gsm8k"]["median_elapsed_seconds"], None)


class CompareTests(unittest.TestCase):
    def make_summary(self, model: str, accuracy: float, decode_tps: float) -> dict:
        return {
            "model": model,
            "total": 10,
            "correct": int(round(accuracy * 10)),
            "accuracy": accuracy,
            "accuracy_excluding_errors": accuracy,
            "truncated": 1,
            "errors": 0,
            "median_prefill_tps": None,
            "median_decode_tps": decode_tps,
            "by_category": {
                "gsm8k": {
                    "total": 10,
                    "correct": int(round(accuracy * 10)),
                    "accuracy": accuracy,
                    "accuracy_excluding_errors": accuracy,
                    "truncated": 1,
                    "median_prefill_tps": None,
                    "median_decode_tps": decode_tps,
                    "median_elapsed_seconds": 1.0,
                }
            },
            "run_identity": {
                "schema_version": 1,
                "profile": "express",
                "fixtures_sha256": "fixtures",
                "selection_sha256": "selection",
                "case_ids": ["c1"],
                "request_options": {
                    "temperature": 0,
                    "top_p": 1,
                    "seed": 20260926,
                    "reasoning_effort": "medium",
                    "concurrency": 1,
                    "system_sha256": "system",
                },
            },
        }

    def test_render_reports_models_and_deltas(self):
        text = cq.render(
            "model-a", self.make_summary("model-a", 0.8, 50.0),
            "model-b", self.make_summary("model-b", 0.7, 40.0),
        )
        self.assertIn("model-a vs model-b", text)
        self.assertIn("-10.0 pp", text)  # gsm8k: 70% − 80%
        self.assertIn("-20.0%", text)  # decode: (40 − 50) / 50

    def test_resolve_single_directory_with_two_summaries(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            (tmp_path / "summary-model-a.json").write_text(json.dumps(self.make_summary("model-a", 0.8, 50.0)))
            (tmp_path / "summary-model-b.json").write_text(json.dumps(self.make_summary("model-b", 0.7, 40.0)))
            (a, b) = cq.resolve([tmp_path])
            self.assertEqual(a[0], "model-a")
            self.assertEqual(b[0], "model-b")

    def test_resolve_two_summary_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            file_a = tmp_path / "summary-model-a.json"
            file_b = tmp_path / "summary-model-b.json"
            file_a.write_text(json.dumps(self.make_summary("model-a", 0.8, 50.0)))
            file_b.write_text(json.dumps(self.make_summary("model-b", 0.7, 40.0)))
            (a, b) = cq.resolve([file_a, file_b])
            self.assertEqual((a[0], b[0]), ("model-a", "model-b"))

    def test_single_directory_with_one_summary_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "summary-model-a.json").write_text(json.dumps(self.make_summary("model-a", 0.8, 50.0)))
            with self.assertRaises(SystemExit):
                cq.resolve([Path(tmp)])

    def test_as_json_deltas(self):
        data = cq.as_json(
            "model-a", self.make_summary("model-a", 0.8, 50.0),
            "model-b", self.make_summary("model-b", 0.7, 40.0),
        )
        self.assertAlmostEqual(data["delta_accuracy"], -0.1)
        self.assertAlmostEqual(data["by_category"]["gsm8k"]["delta"], -0.1)
        self.assertEqual(data["a"]["model"], "model-a")

    def test_quality_delta_excludes_transport_errors(self):
        a = self.make_summary("a", 0.5, 10.0)
        b = self.make_summary("b", 0.5, 10.0)
        a["accuracy_excluding_errors"] = 0.8
        b["accuracy_excluding_errors"] = 0.9
        self.assertAlmostEqual(cq.as_json("a", a, "b", b)["delta_accuracy"], 0.1)

    def test_json_preserves_deployment_label_and_model(self):
        a = self.make_summary("shared-model", 0.5, 10.0)
        a["label"] = "engine-a"
        data = cq.as_json("engine-a", a, "engine-b", self.make_summary("shared-model", 0.5, 10.0))
        self.assertEqual(data["a"]["name"], "engine-a")
        self.assertEqual(data["a"]["label"], "engine-a")
        self.assertEqual(data["a"]["model"], "shared-model")

    def test_compatibility_rejects_different_selections(self):
        a = self.make_summary("a", 0.5, 10.0)
        b = self.make_summary("b", 0.5, 10.0)
        b["run_identity"]["selection_sha256"] = "other"
        self.assertTrue(cq.compatibility_issues(a, b))

    def test_compatibility_accepts_same_run_identity(self):
        a = self.make_summary("a", 0.5, 10.0)
        b = self.make_summary("b", 0.5, 10.0)
        self.assertEqual(cq.compatibility_issues(a, b), [])

    def test_compatibility_rejects_different_request_options(self):
        a = self.make_summary("a", 0.5, 10.0)
        b = self.make_summary("b", 0.5, 10.0)
        b["run_identity"]["request_options"]["concurrency"] = 2
        self.assertTrue(cq.compatibility_issues(a, b))

    def test_compatibility_rejects_missing_identity_fields(self):
        a = self.make_summary("a", 0.5, 10.0)
        b = self.make_summary("b", 0.5, 10.0)
        del b["run_identity"]["selection_sha256"]
        self.assertTrue(cq.compatibility_issues(a, b))

    def test_new_summaries_compare_probe_selection(self):
        a = self.make_summary("a", 0.5, 10.0)
        b = self.make_summary("b", 0.5, 10.0)
        for summary in (a, b):
            summary["run_identity"].update({
                "schema_version": 2,
                "probe_sha256": "probe-set",
                "probe_selection_sha256": "all-probes",
            })
        self.assertEqual(cq.compatibility_issues(a, b), [])
        b["run_identity"]["probe_selection_sha256"] = "incomplete"
        self.assertTrue(cq.compatibility_issues(a, b))

    def test_comparison_reports_bucket_rates_without_global_prefill(self):
        a = self.make_summary("a", 0.5, 10.0)
        b = self.make_summary("b", 0.5, 10.0)
        for summary, rate in ((a, 100.0), (b, 150.0)):
            summary["median_prefill_tps"] = 9999.0
            summary["prefill_by_length"] = {
                "16K": {"cold": {"samples": 3, "wall_input_tps": rate, "backend_fresh_tps": rate}}
            }
        report = cq.render("a", a, "b", b)
        self.assertIn("16K", report)
        self.assertIn("cold wall input t/s", report)
        self.assertNotIn("9999", report)
        data = cq.as_json("a", a, "b", b)
        self.assertAlmostEqual(data["delta_prefill_by_length"]["16K"]["cold"]["wall_input_tps"], 50)
        self.assertNotIn("median_prefill_tps", data["a"])
        a["prefill_by_length"]["16K"].update({"unknown": 3, "planned_repeat": {"wall_input_tps": 80.0}})
        b["prefill_by_length"]["16K"].update({"unknown": 3, "planned_repeat": {"wall_input_tps": 90.0}})
        self.assertIn("planned_repeat wall t/s", cq.render("a", a, "b", b))


class RequestPayloadTests(unittest.TestCase):
    """The optional sampler fields are sent by default and gateable for strict servers."""

    CASE = {"id": "c1", "category": "arc_challenge", "expected": "A", "prompt": "q", "max_tokens": 32}

    def capture_payload(self, **kwargs):
        captured = {}

        def fake_post(url, data, timeout=None, api_key=None):
            captured["data"] = data
            return b'{"choices": []}'

        with mock.patch.object(qc, "_post_json", side_effect=fake_post):
            qc.request("http://x", "m", self.CASE, **kwargs)
        return json.loads(captured["data"])

    def test_defaults_send_seed_and_reasoning_effort(self):
        payload = self.capture_payload()
        self.assertEqual(payload["seed"], 20260926)
        self.assertEqual(payload["reasoning_effort"], "medium")
        self.assertEqual(payload["temperature"], 0)
        self.assertEqual(payload["top_p"], 1)
        self.assertEqual(payload["max_completion_tokens"], 32)

    def test_seed_can_be_omitted(self):
        payload = self.capture_payload(send_seed=False)
        self.assertNotIn("seed", payload)
        self.assertEqual(payload["reasoning_effort"], "medium")

    def test_reasoning_effort_can_be_omitted(self):
        payload = self.capture_payload(send_reasoning_effort=False)
        self.assertNotIn("reasoning_effort", payload)
        self.assertEqual(payload["seed"], 20260926)

    def test_run_cases_passes_payload_flags(self):
        cases = [{"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32}]
        answer = {"choices": [{"message": {"content": "Answer: A."}, "finish_reason": "stop"}]}
        with mock.patch.object(qc, "request", return_value=answer) as fake:
            qc.run_cases(
                "http://x", "m", cases, io.StringIO(), send_seed=False, send_reasoning_effort=False
            )
        self.assertFalse(fake.call_args.kwargs["send_seed"])
        self.assertFalse(fake.call_args.kwargs["send_reasoning_effort"])


class KeepAliveTests(unittest.TestCase):
    """The HTTP layer reuses one keep-alive connection per endpoint, per thread."""

    CASE = {"id": "c1", "category": "arc_challenge", "expected": "A", "prompt": "q", "max_tokens": 32}
    BASE = "http://127.0.0.1:8080"

    class FakeResponse:
        def __init__(self, body=b'{"choices": []}', status=200):
            self.body = body
            self.status = status

        def read(self):
            return self.body

    class FakeConn:
        instances: list = []

        def __init__(self, host, port, timeout=None):
            self.failed = False
            self.sock = None  # not connected yet: _post_json sets conn.timeout
            self.response = KeepAliveTests.FakeResponse()
            KeepAliveTests.FakeConn.instances.append(self)

        def request(self, method, path, body=None, headers=None, timeout=None):
            if self.failed:
                raise ConnectionResetError("stale keep-alive connection")

        def getresponse(self):
            return self.response

        def close(self):
            pass

    def setUp(self):
        self.FakeConn.instances = []
        qc._LOCAL.conns = {}
        patcher = mock.patch.object(qc.http.client, "HTTPConnection", self.FakeConn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_connection_is_reused_across_requests(self):
        for _ in range(3):
            self.assertEqual(qc.request(self.BASE, "m", self.CASE, timeout=1, retry_delay=0.01), {"choices": []})
        self.assertEqual(len(self.FakeConn.instances), 1)

    def test_stale_connection_is_replaced_on_retry(self):
        qc.request(self.BASE, "m", self.CASE, timeout=1, retry_delay=0.01)
        self.FakeConn.instances[0].failed = True  # server closed the idle keep-alive
        self.assertEqual(qc.request(self.BASE, "m", self.CASE, timeout=1, retry_delay=0.01), {"choices": []})
        self.assertEqual(len(self.FakeConn.instances), 2)  # dropped and reconnected

    def test_http_error_is_reported_not_returned(self):
        class Fake400(KeepAliveTests.FakeConn):
            def __init__(self, host, port, timeout=None):
                super().__init__(host, port, timeout)
                self.response = KeepAliveTests.FakeResponse(b'{"error": "unknown field: seed"}', status=400)

        with mock.patch.object(qc.http.client, "HTTPConnection", Fake400):
            with self.assertRaises(RuntimeError) as ctx:
                qc.request(self.BASE, "m", self.CASE, timeout=1, retry_delay=0.01)
        self.assertIn("HTTP 400", str(ctx.exception))


class ConcurrencyTests(unittest.TestCase):
    def ok_response(self, case):
        return {
            "choices": [{"message": {"content": f"Answer: {case['expected']}."}, "finish_reason": "stop"}],
            "usage": None,
            "timings": {},
        }

    def test_all_cases_run_and_streamed(self):
        cases = [{"id": f"c{i}", "category": "arc_challenge", "expected": "A", "max_tokens": 32} for i in range(6)]

        def fake_request(base_url, model, case, **kwargs):
            time.sleep(0.01)
            return self.ok_response(case)

        output = io.StringIO()
        with mock.patch.object(qc, "request", side_effect=fake_request):
            records = qc.run_cases("http://x", "m", cases, output, concurrency=3)
        self.assertEqual({r["id"] for r in records}, {c["id"] for c in cases})
        self.assertEqual(len(output.getvalue().splitlines()), 6)
        self.assertTrue(all(json.loads(line)["correct"] for line in output.getvalue().splitlines()))

    def test_errors_are_recorded_under_concurrency(self):
        cases = [
            {"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
            {"id": "c2", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
        ]

        def fake_request(base_url, model, case, **kwargs):
            if case["id"] == "c2":
                raise RuntimeError("boom")
            return self.ok_response(case)

        with mock.patch.object(qc, "request", side_effect=fake_request):
            records = qc.run_cases("http://x", "m", cases, io.StringIO(), concurrency=2)
        by_id = {r["id"]: r for r in records}
        self.assertTrue(by_id["c1"]["correct"])
        self.assertEqual(by_id["c2"]["error"], "RuntimeError('boom')")


class InterleaveTests(unittest.TestCase):
    """Strict A/B interleave: each case goes to every model in turn, one request at a time."""

    CASES = [
        {"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
        {"id": "c2", "category": "arc_challenge", "expected": "B", "max_tokens": 32},
    ]
    MODELS = ["model-a", "model-b"]
    URLS = ["http://a", "http://b"]

    def fake_request(self, calls, base_url, model, case, **kwargs):
        calls.append((model, case["id"]))
        return {
            "choices": [{"message": {"content": f"Answer: {case['expected']}."}, "finish_reason": "stop"}],
            "usage": None,
            "timings": {},
        }

    def test_strict_alternation_and_per_model_outputs(self):
        calls: list = []
        outputs = {"model-a": io.StringIO(), "model-b": io.StringIO()}
        with mock.patch.object(qc, "request", side_effect=partial(self.fake_request, calls)):
            records = qc.run_cases_interleaved(
                self.URLS, self.MODELS, self.CASES, outputs,
                timeout=1, retry_delay=0.01, tolerate_errors=True,
                skip_by_model={"model-a": frozenset(), "model-b": frozenset()},
            )
        self.assertEqual(calls, [("model-a", "c1"), ("model-b", "c1"), ("model-a", "c2"), ("model-b", "c2")])
        self.assertEqual({r["id"] for r in records["model-a"]}, {"c1", "c2"})
        self.assertEqual({r["id"] for r in records["model-b"]}, {"c1", "c2"})
        self.assertTrue(all(r["correct"] for r in records["model-a"] + records["model-b"]))

    def test_skip_is_per_model(self):
        calls: list = []
        outputs = {model: io.StringIO() for model in self.MODELS}
        with mock.patch.object(qc, "request", side_effect=partial(self.fake_request, calls)):
            qc.run_cases_interleaved(
                self.URLS, self.MODELS, self.CASES, outputs,
                timeout=1, retry_delay=0.01, tolerate_errors=True,
                skip_by_model={"model-a": frozenset({"c1"}), "model-b": frozenset()},
            )
        self.assertEqual(calls, [("model-b", "c1"), ("model-a", "c2"), ("model-b", "c2")])

    def test_duplicate_labels_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "labels must be unique"):
            qc.run_cases_interleaved(
                self.URLS,
                self.MODELS,
                self.CASES,
                {"same": io.StringIO()},
                timeout=1,
                retry_delay=0.01,
                tolerate_errors=True,
                skip_by_model={"same": frozenset()},
                labels=["same", "same"],
            )

    def interleave(self, base_urls, api_keys=None):
        calls: list = []
        outputs = {model: io.StringIO() for model in self.MODELS}
        with mock.patch.object(qc, "request", side_effect=partial(self.fake_request, calls)):
            qc.run_cases_interleaved(
                base_urls, self.MODELS, self.CASES, outputs,
                timeout=1, retry_delay=0.01, tolerate_errors=True,
                skip_by_model={model: frozenset() for model in self.MODELS},
                api_keys=api_keys,
            )
        return calls

    def test_short_base_urls_are_rejected_not_truncated(self):
        # zip() would stop at the one URL and silently drop model-b from the run.
        with self.assertRaisesRegex(ValueError, "base_urls and models"):
            self.interleave(["http://a"])

    def test_short_api_keys_are_rejected_not_truncated(self):
        with self.assertRaisesRegex(ValueError, "api_keys and models"):
            self.interleave(self.URLS, api_keys=["only-one"])

    def test_matching_lists_run_every_model(self):
        calls = self.interleave(self.URLS, api_keys=[None, "k"])
        self.assertEqual({model for model, _ in calls}, {"model-a", "model-b"})


class SelectCasesTests(unittest.TestCase):
    def cases(self):
        return [
            {"id": f"g{i}", "category": "gsm8k"} for i in range(3)
        ] + [
            {"id": f"n_{label}", "category": f"long_context_{label}"} for label in ("16k", "64k")
        ] + [{"id": "if_01", "category": "instruction_json"}]

    def test_no_filters_returns_all_in_order(self):
        self.assertEqual(
            [c["id"] for c in qc.select_cases(self.cases())],
            ["g0", "g1", "g2", "n_16k", "n_64k", "if_01"],
        )

    def test_exact_category(self):
        self.assertEqual([c["id"] for c in qc.select_cases(self.cases(), categories="gsm8k")], ["g0", "g1", "g2"])

    def test_prefix_matches_all_needle_archives(self):
        self.assertEqual(
            [c["category"] for c in qc.select_cases(self.cases(), categories="long_context")],
            ["long_context_16k", "long_context_64k"],
        )

    def test_multiple_categories(self):
        self.assertEqual(len(qc.select_cases(self.cases(), categories="gsm8k, instruction_json")), 4)

    def test_unknown_category_is_an_error(self):
        with self.assertRaises(SystemExit):
            qc.select_cases(self.cases(), categories="gg")

    def test_empty_categories_is_an_error(self):
        with self.assertRaises(SystemExit):
            qc.select_cases(self.cases(), categories=" , ")

    def test_limit_caps_in_fixture_order(self):
        self.assertEqual([c["id"] for c in qc.select_cases(self.cases(), limit=2)], ["g0", "g1"])

    def test_limit_applies_after_categories(self):
        selected = qc.select_cases(self.cases(), categories="long_context,gsm8k", limit=2)
        self.assertEqual([c["id"] for c in selected], ["g0", "g1"])

    def test_zero_limit_is_an_error(self):
        with self.assertRaises(SystemExit):
            qc.select_cases(self.cases(), limit=0)


class SharedMainTests(unittest.TestCase):
    """The shared CLI (fixtures, resume, results + summary), fully offline."""

    def fixtures(self):
        return [
            {"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
            {"id": "c2", "category": "arc_challenge", "expected": "B", "max_tokens": 32},
        ]

    def test_resume_continues_and_summary_covers_all_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # First "run": c1 completed, then a crash left a torn line for c2.
            qc.write_fixtures(out_dir / "fixtures.json", self.fixtures())
            (out_dir / "results-m.jsonl").write_text(
                '{"id": "c1", "category": "arc_challenge", "correct": true, "truncated": false, '
                '"answer_empty": false, "timings": {}, "elapsed_seconds": 1.0}\n'
                '{"id": "c2", "correct": fa'
            )

            def fake_request(base_url, model, case, **kwargs):
                if case["id"] == "c1":
                    raise AssertionError("c1 must be skipped on resume")
                return {
                    "choices": [
                        {"message": {"content": "Answer: B.", "reasoning_content": None},
                         "finish_reason": "stop"}
                    ],
                    "usage": None,
                    "timings": {},
                }

            argv = ["prog", "--model", "m", "--output-dir", str(out_dir), "--resume"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                qc, "request", side_effect=fake_request
            ):
                qc.main(lambda: self.fixtures(), timeout=1, retry_delay=0.01, tolerate_errors=True, description="t")

            text = (out_dir / "results-m.jsonl").read_text()
            lines = [json.loads(line) for line in text.splitlines() if line.strip()]
            self.assertEqual([r["id"] for r in lines], ["c1", "c2"])
            summary = json.loads((out_dir / "summary-m.json").read_text())
            self.assertEqual(summary["total"], 2)
            self.assertEqual(summary["correct"], 2)

    def test_resume_rejects_make_fixtures(self):
        argv = ["prog", "--model", "m", "--output-dir", "/tmp/none", "--resume", "--make-fixtures"]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit):
                qc.main(lambda: [], timeout=1, retry_delay=0.01, tolerate_errors=True, description="t")

    def test_main_runs_only_selected_categories(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fixtures = [
                {"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
                {"id": "c2", "category": "long_context_16k", "expected": "K00000001Z", "max_tokens": 32},
            ]
            sent: list[str] = []

            def fake_request(base_url, model, case, **kwargs):
                sent.append(case["id"])
                return {
                    "choices": [
                        {"message": {"content": "Answer: A. Key: K00000001Z",
                                     "reasoning_content": None},
                         "finish_reason": "stop"}
                    ],
                    "usage": None,
                    "timings": {},
                }

            argv = ["prog", "--model", "m", "--output-dir", str(out_dir),
                    "--categories", "long_context"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                qc, "request", side_effect=fake_request
            ):
                qc.main(lambda: fixtures, timeout=1, retry_delay=0.01, tolerate_errors=True, description="t")
            self.assertEqual(sent, ["c2"])
            summary = json.loads((out_dir / "summary-m.json").read_text())
            self.assertEqual(summary["total"], 1)

    def test_resume_with_category_filter_keeps_prior_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            # c1 was already recorded in a previous run; resume restricted to arc_challenge.
            qc.write_fixtures(out_dir / "fixtures.json", self.fixtures())
            (out_dir / "results-m.jsonl").write_text(
                '{"id": "c1", "category": "arc_challenge", "correct": true, "truncated": false, '
                '"answer_empty": false, "timings": {}, "elapsed_seconds": 1.0}\n'
            )

            def fake_request(base_url, model, case, **kwargs):
                self.assertEqual(case["id"], "c2")
                return {
                    "choices": [
                        {"message": {"content": "Answer: B.", "reasoning_content": None},
                         "finish_reason": "stop"}
                    ],
                    "usage": None,
                    "timings": {},
                }

            argv = ["prog", "--model", "m", "--output-dir", str(out_dir),
                    "--resume", "--categories", "arc_challenge"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                qc, "request", side_effect=fake_request
            ):
                qc.main(lambda: self.fixtures(), timeout=1, retry_delay=0.01, tolerate_errors=True, description="t")

            text = (out_dir / "results-m.jsonl").read_text()
            lines = [json.loads(line) for line in text.splitlines() if line.strip()]
            self.assertEqual([r["id"] for r in lines], ["c1", "c2"])
            summary = json.loads((out_dir / "summary-m.json").read_text())
            self.assertEqual(summary["total"], 2)

    def test_main_interleaves_two_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fixtures = [
                {"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
                {"id": "c2", "category": "arc_challenge", "expected": "B", "max_tokens": 32},
            ]
            calls: list = []

            def fake_request(base_url, model, case, **kwargs):
                calls.append((base_url, model, case["id"]))
                return {
                    "choices": [{"message": {"content": f"Answer: {case['expected']}."}, "finish_reason": "stop"}],
                    "usage": None,
                    "timings": {},
                }

            argv = ["prog", "--model", "a,b", "--base-url", "http://a,http://b", "--output-dir", str(out_dir)]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=fake_request):
                qc.main(lambda: fixtures, timeout=1, retry_delay=0.01, tolerate_errors=True, description="t")
            # Strict alternation: case 1 to both, then case 2 to both, one request at a time.
            self.assertEqual(
                calls,
                [("http://a", "a", "c1"), ("http://b", "b", "c1"),
                 ("http://a", "a", "c2"), ("http://b", "b", "c2")],
            )
            for model in ("a", "b"):
                lines = (out_dir / f"results-{model}.jsonl").read_text().splitlines()
                self.assertEqual(len(lines), 2)
                summary = json.loads((out_dir / f"summary-{model}.json").read_text())
                self.assertEqual(summary["model"], model)
                self.assertEqual(summary["total"], 2)
                self.assertEqual(summary["correct"], 2)

    def test_single_model_progress_lines_show_the_label(self):
        """With --label the log names the deployment, as the interleave already did."""
        with tempfile.TemporaryDirectory() as tmp:
            argv = [
                "prog", "--model", "real-model-id", "--label", "engine-a",
                "--output-dir", str(tmp), "--categories", "arc_challenge",
            ]
            answer = {"choices": [{"message": {"content": "Answer: A."}, "finish_reason": "stop"}]}
            printed = io.StringIO()
            with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", return_value=answer), \
                    mock.patch("sys.stdout", printed):
                qc.main(
                    lambda: self.fixtures(), timeout=1, retry_delay=0,
                    tolerate_errors=True, description="t",
                )
            progress = [line for line in printed.getvalue().splitlines() if " 1/2 " in line]
            self.assertTrue(progress and progress[0].startswith("engine-a "), progress)

    def test_single_model_progress_lines_fall_back_to_the_model_id(self):
        record = {"choices": [{"message": {"content": "Answer: A."}, "finish_reason": "stop"}]}
        cases = [{"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32}]
        printed = io.StringIO()
        with mock.patch.object(qc, "request", return_value=record), mock.patch("sys.stdout", printed):
            qc.run_cases("http://x", "real-model-id", cases, io.StringIO())
        self.assertTrue(printed.getvalue().startswith("real-model-id 1/1 "))

    def test_labels_allow_same_model_id_on_two_deployments(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            calls = []

            def fake_request(base_url, model, case, **kwargs):
                calls.append((base_url, model))
                return {"choices": [{"message": {"content": "Answer: A."}, "finish_reason": "stop"}]}

            argv = [
                "prog", "--model", "same,same", "--label", "engine-a,engine-b",
                "--base-url", "http://a,http://b", "--output-dir", str(out_dir),
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=fake_request):
                qc.main(
                    lambda: self.fixtures()[:1], timeout=1, retry_delay=0,
                    tolerate_errors=True, description="t",
                )
            self.assertEqual(calls, [("http://a", "same"), ("http://b", "same")])
            self.assertTrue((out_dir / "results-engine-a.jsonl").exists())
            self.assertTrue((out_dir / "results-engine-b.jsonl").exists())
            self.assertEqual(json.loads((out_dir / "summary-engine-a.json").read_text())["model"], "same")

    def test_colliding_output_names_require_distinct_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["prog", "--model", "org/model,org_model", "--output-dir", str(tmp)]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    qc.main(lambda: [], timeout=1, retry_delay=0, tolerate_errors=True, description="t")

    def test_main_rejects_concurrency_with_multiple_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            argv = ["prog", "--model", "a,b", "--output-dir", str(tmp), "--concurrency", "2"]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    qc.main(lambda: [], timeout=1, retry_delay=0.01, tolerate_errors=True, description="t")

    def test_main_omits_optional_payload_fields_when_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            answer = {"choices": [{"message": {"content": "Answer: A."}, "finish_reason": "stop"}]}
            argv = ["prog", "--model", "m", "--output-dir", str(tmp),
                    "--no-seed", "--no-reasoning-effort"]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(
                qc, "request", return_value=answer
            ) as fake:
                qc.main(
                    lambda: self.fixtures(), timeout=1, retry_delay=0.01,
                    tolerate_errors=True, description="t",
                )
            self.assertFalse(fake.call_args.kwargs["send_seed"])
            self.assertFalse(fake.call_args.kwargs["send_reasoning_effort"])

    def test_resume_rejects_changed_fixtures(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            cases = self.fixtures()[:1]
            (out_dir / "fixtures.json").write_text(json.dumps({"version": qc.FIXTURES_VERSION, "cases": cases}))
            (out_dir / "results-m.jsonl").write_text('{"id": "old1", "category": "gsm8k", "correct": true}\n')
            with mock.patch.object(sys, "argv", ["prog", "--model", "m", "--output-dir", str(out_dir), "--resume"]):
                with self.assertRaises(SystemExit):
                    qc.main(lambda: cases, timeout=1, retry_delay=0.01, tolerate_errors=True, description="t")


class RepeatTests(unittest.TestCase):
    """Repeated attempts measure verdict noise without changing single-run behavior."""

    def fixtures(self):
        return [
            {"id": "c1", "category": "arc_challenge", "expected": "A", "max_tokens": 32},
            {"id": "c2", "category": "arc_challenge", "expected": "B", "max_tokens": 32},
        ]

    def answer(self, case):
        return {
            "choices": [{"message": {"content": f"Answer: {case['expected']}."}, "finish_reason": "stop"}],
            "usage": None,
            "timings": {},
        }

    def record(self, case_id, repeat, correct, count=3, error=None):
        return {
            "id": case_id,
            "category": "arc_challenge",
            "correct": correct,
            "error": error,
            "truncated": False,
            "answer_empty": False,
            "timings": {},
            "elapsed_seconds": 0.1,
            "repeat": repeat,
            "repeat_count": count,
        }

    def run_main(self, out_dir, fixtures, repeat, extra=()):
        argv = [
            "prog", "--model", "m", "--output-dir", str(out_dir), "--repeat", str(repeat), *extra,
        ]
        with mock.patch.object(sys, "argv", argv):
            qc.main(lambda: fixtures, timeout=1, retry_delay=0, tolerate_errors=True, description="t")

    def test_repeat_runs_in_rounds_and_marks_attempts(self):
        calls = []

        def fake_request(base_url, model, case, **kwargs):
            calls.append(case["id"])
            return self.answer(case)

        output = io.StringIO()
        with mock.patch.object(qc, "request", side_effect=fake_request):
            records = qc.run_cases("http://x", "m", self.fixtures(), output, repeat=2)
        self.assertEqual(calls, ["c1", "c2", "c1", "c2"])
        self.assertEqual([(r["id"], r["repeat"]) for r in records], [("c1", 1), ("c2", 1), ("c1", 2), ("c2", 2)])
        lines = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual({line["repeat_count"] for line in lines}, {2})

    def test_repeat_agreement_and_per_repeat_accuracy(self):
        records = [
            self.record("c1", index, True)
            for index in range(1, 4)
        ] + [
            self.record("c2", index, index != 2)
            for index in range(1, 4)
        ]
        repeat = qc.summarize_repeats(records, 3)
        self.assertEqual(repeat["evaluated_cases"], 2)
        self.assertEqual(repeat["agreement"], 0.5)
        self.assertEqual(repeat["stable_cases"], 1)
        self.assertEqual(repeat["unstable_case_ids"], ["c2"])
        self.assertEqual([row["correct"] for row in repeat["per_repeat"]], [2, 1, 2])
        self.assertEqual([row["accuracy"] for row in repeat["per_repeat"]], [1.0, 0.5, 1.0])

    def test_repeat_agreement_excludes_errors_and_incomplete_cases(self):
        records = [
            self.record("c1", 1, True),
            self.record("c1", 2, True, error="boom"),
            self.record("c1", 3, True),
            self.record("c2", 1, False),
            self.record("c2", 2, False),
        ]
        repeat = qc.summarize_repeats(records, 3)
        self.assertIsNone(repeat["agreement"])
        self.assertEqual(repeat["evaluated_cases"], 0)
        self.assertEqual(repeat["excluded"], {"error_cases": 1, "incomplete_cases": 1})

    def test_main_repeat_writes_attempts_and_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            calls = []
            counts = {"c1": 0, "c2": 0}

            def fake_request(base_url, model, case, **kwargs):
                calls.append(case["id"])
                counts[case["id"]] += 1
                response = self.answer(case)
                if case["id"] == "c2" and counts[case["id"]] == 2:
                    response["choices"][0]["message"]["content"] = "Answer: A."
                return response

            with mock.patch.object(qc, "request", side_effect=fake_request):
                self.run_main(out_dir, self.fixtures(), 3)
            self.assertEqual(calls, ["c1", "c2"] * 3)
            lines = [json.loads(line) for line in (out_dir / "results-m.jsonl").read_text().splitlines()]
            self.assertEqual(len(lines), 6)
            self.assertEqual({line["repeat_count"] for line in lines}, {3})
            summary = json.loads((out_dir / "summary-m.json").read_text())
            self.assertEqual(summary["total"], 6)
            self.assertEqual(summary["correct"], 5)
            self.assertEqual(summary["repeat"]["agreement"], 0.5)
            self.assertEqual(summary["run_identity"]["request_options"]["repeat"], 3)

    def test_resume_completes_only_missing_attempts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fixtures = self.fixtures()
            qc.write_fixtures(out_dir / "fixtures.json", fixtures)
            prior = [
                self.record("c1", 1, True, count=2),
                self.record("c1", 2, True, count=2),
                self.record("c2", 1, False, count=2),
            ]
            (out_dir / "results-m.jsonl").write_text("".join(json.dumps(row) + "\n" for row in prior))
            calls = []

            def fake_request(base_url, model, case, **kwargs):
                calls.append(case["id"])
                return self.answer(case)

            with mock.patch.object(qc, "request", side_effect=fake_request):
                self.run_main(out_dir, fixtures, 2, extra=("--resume",))
            self.assertEqual(calls, ["c2"])
            lines = [json.loads(line) for line in (out_dir / "results-m.jsonl").read_text().splitlines()]
            self.assertEqual(len(lines), 4)
            summary = json.loads((out_dir / "summary-m.json").read_text())
            self.assertEqual(summary["total"], 4)
            self.assertEqual(summary["repeat"]["agreement"], 0.5)

    def test_resume_rejects_a_different_repeat_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fixtures = self.fixtures()
            qc.write_fixtures(out_dir / "fixtures.json", fixtures)
            row = self.record("c1", 1, True, count=2)
            (out_dir / "results-m.jsonl").write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(SystemExit, "same --repeat value"):
                self.run_main(out_dir, fixtures, 3, extra=("--resume",))

    def test_interleaved_repeats_keep_ab_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            fixtures = self.fixtures()
            calls = []

            def fake_request(base_url, model, case, **kwargs):
                calls.append((model, case["id"]))
                return self.answer(case)

            argv = [
                "prog", "--model", "a,b", "--base-url", "http://a,http://b",
                "--output-dir", str(out_dir), "--repeat", "2",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=fake_request):
                qc.main(lambda: fixtures, timeout=1, retry_delay=0, tolerate_errors=True, description="t")
            self.assertEqual(calls, [("a", "c1"), ("b", "c1"), ("a", "c2"), ("b", "c2")] * 2)
            for model in ("a", "b"):
                summary = json.loads((out_dir / f"summary-{model}.json").read_text())
                self.assertEqual(summary["total"], 4)
                self.assertEqual(summary["repeat"]["agreement"], 1.0)

    def test_concurrent_repeats_keep_attempt_identity(self):
        with mock.patch.object(qc, "request", side_effect=lambda *args: self.answer(args[2])):
            records = qc.run_cases(
                "http://x", "m", self.fixtures(), io.StringIO(), repeat=3, concurrency=2,
            )
        self.assertEqual(len(records), 6)
        self.assertEqual(
            {(record["id"], record["repeat"]) for record in records},
            {(case_id, index) for case_id in ("c1", "c2") for index in (1, 2, 3)},
        )

    def test_zero_repeat_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(SystemExit, "--repeat must be at least 1"):
                self.run_main(Path(tmp), self.fixtures(), 0)


class MarkdownAroundAnswerTests(unittest.TestCase):
    """Emphasis and backticks between the marker and the value.

    Every case here used to score a *correct* answer as no answer at all, because each
    marker-based pattern demanded the value sit immediately after the separator. Models
    that format their output tripped all three extractors.
    """

    def test_gsm8k_bold_answer_with_trailing_period(self):
        for text in ("The answer is **42**.", "#### **42**.", "Final: (42).", "Result: \\(42\\)."):
            with self.subTest(text=text):
                self.assertEqual(qc.score({"category": "gsm8k", "expected": "42"}, text), (True, "42"))

    def test_gsm8k_punctuation_only_token_never_wins(self):
        # The bug: "." matched the fallback class and, being last, replaced the real number.
        self.assertEqual(qc.GSM_PATTERNS[2].findall("The answer is **42**."), ["42"])

    def test_gsm8k_plain_forms_still_score(self):
        for text, expected in (("#### 42", "42"), ("The answer is $42.", "42"), ("we get 42.", "42")):
            with self.subTest(text=text):
                self.assertEqual(qc.score({"category": "gsm8k", "expected": "42"}, text), (True, expected))

    def test_multiple_choice_emphasis(self):
        for text in ("Answer: **A**", "Answer: **A**.", "Answer: `A`", "Answer: __A__", 'Answer: "A"'):
            with self.subTest(text=text):
                self.assertEqual(qc.score({"category": "arc_challenge", "expected": "A"}, text), (True, "A"))

    def test_needle_key_emphasis(self):
        expected = "K12345678Z"
        for text in (f"Key: **{expected}**", f"Key: `{expected}`", f"label: **{expected}**."):
            with self.subTest(text=text):
                self.assertEqual(
                    qc.score({"category": "long_context_16k", "expected": expected}, text), (True, expected)
                )

    def test_needle_still_requires_the_colon(self):
        """An echoed archive record reads "storage label K...;" with no colon.

        The colon is what tells the model's own answer line apart from a record it copied
        back, so tolerating emphasis must not tolerate a missing separator.
        """
        echoed = "Record 000123: storage label K99999999Z; provenance cedar quartz."
        self.assertEqual(qc.score({"category": "long_context_16k", "expected": "K12345678Z"}, echoed), (False, None))


class NoUsableChoiceTests(unittest.TestCase):
    """A response that carries no choice is an infrastructure failure, not an empty answer."""

    def case(self):
        return {"id": "c1", "category": "gsm8k", "prompt": "q", "expected": "42", "max_tokens": 16}

    def process(self, response, *, tolerate_errors=True):
        with mock.patch.object(qc, "request", return_value=response):
            return qc._process_case(
                "http://x", "m", self.case(), timeout=1, retry_delay=0,
                tolerate_errors=tolerate_errors, send_seed=True, send_reasoning_effort=True,
            )

    def test_empty_choices_list_is_recorded_not_raised(self):
        # Used to raise IndexError from outside the try, aborting even a tolerant run.
        record = self.process({"choices": []})
        self.assertIsNotNone(record["error"])
        self.assertFalse(record["correct"])

    def test_missing_and_null_choices_are_recorded(self):
        for response in ({}, {"choices": None}, {"choices": [None]}, {"choices": "nope"}):
            with self.subTest(response=response):
                self.assertIsNotNone(self.process(response)["error"])

    def test_no_usable_choice_aborts_when_intolerated(self):
        with self.assertRaises(RuntimeError):
            self.process({"choices": []}, tolerate_errors=False)

    def test_null_message_is_recorded_as_a_failed_response(self):
        record = self.process({"choices": [{"message": None, "finish_reason": "stop"}], "timings": None})
        self.assertIsNotNone(record["error"])
        self.assertEqual(record["content"], "")
        self.assertEqual(record["timings"], {})

    def test_non_object_message_and_non_text_content_are_recorded(self):
        responses = (
            {"choices": [{"message": "not-an-object"}]},
            {"choices": [{"message": {"content": ["not", "text"]}}]},
            ["not-an-object"],
        )
        for response in responses:
            with self.subTest(response=response):
                self.assertIsNotNone(self.process(response)["error"])

    def test_summarize_tolerates_null_timings(self):
        # An older results file being resumed can carry the key explicitly null.
        records = [{"id": "a", "category": "gsm8k", "correct": True, "timings": None}]
        self.assertIsNone(qc.summarize(records)["median_decode_tps"])


class PrefillMainTests(unittest.TestCase):
    def test_probe_records_are_separate_and_resume_preserves_elapsed_time(self):
        fixtures = [{
            "id": "arc_00", "category": "arc_challenge", "prompt": "Choose A.",
            "expected": "A", "max_tokens": 32,
        }]
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            calls = []

            def fake_request(base_url, model, case, **kwargs):
                calls.append(case["id"])
                cached = case.get("phase") == "repeat"
                return {
                    "choices": [{"message": {"content": "Answer: A."}}],
                    "usage": {"prompt_tokens": 100, "prompt_tokens_details": {"cached_tokens": 90 if cached else 0}},
                    "timings": {"prompt_n": 10 if cached else 100, "cache_n": 90 if cached else 0,
                                "prompt_ms": 100 if cached else 1000},
                }

            argv = ["prog", "--model", "m", "--output-dir", str(out_dir)]
            # A fully mocked run finishes instantly; coarse platform clocks (Windows
            # 3.9) would record elapsed_seconds 0.0, so the clock is deterministic.
            with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=fake_request), \
                    mock.patch.object(qc.time, "monotonic", side_effect=itertools.count(100.0, 0.25)), \
                    mock.patch("sys.stdout", io.StringIO()):
                qc.main(lambda: fixtures, timeout=1, retry_delay=0, tolerate_errors=True,
                        description="t", profile="express")
            self.assertEqual(len(calls), 7)  # one scored case plus three cold/repeat pairs
            self.assertEqual(len((out_dir / "results-m.jsonl").read_text().splitlines()), 1)
            probes = [json.loads(line) for line in (out_dir / "prefill-m.jsonl").read_text().splitlines()]
            self.assertEqual(len(probes), 6)
            self.assertTrue(all(record["read_n"] == 100 for record in probes))
            self.assertTrue(all(record["prompt_sha256"] for record in probes))
            first_summary = json.loads((out_dir / "summary-m.json").read_text())
            self.assertEqual(first_summary["total"], 1)
            self.assertEqual(first_summary["prefill_by_length"]["<512"]["cached"]["samples"], 3)
            self.assertEqual(first_summary["run_identity"]["schema_version"], 2)
            self.assertGreater(first_summary["elapsed_seconds"], 0)

            with mock.patch.object(sys, "argv", argv + ["--resume"]), \
                    mock.patch.object(qc, "request", side_effect=AssertionError("already recorded")), \
                    mock.patch("sys.stdout", io.StringIO()):
                qc.main(lambda: fixtures, timeout=1, retry_delay=0, tolerate_errors=True,
                        description="t", profile="express")
            resumed = json.loads((out_dir / "summary-m.json").read_text())
            # A no-op resume must not lose accumulated active time; any new work only
            # adds on top. The 1e-9 slack covers float summation-order noise between
            # the whole-run subtraction and the per-record checkpoint sum.
            self.assertGreaterEqual(resumed["elapsed_seconds"], first_summary["elapsed_seconds"] - 1e-9)
            self.assertEqual(resumed["run_id"], first_summary["run_id"])
            self.assertEqual(len((out_dir / "prefill-m.jsonl").read_text().splitlines()), 6)

            probes[0]["prompt_sha256"] = "wrong-prompt"
            (out_dir / "prefill-m.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in probes)
            )
            with mock.patch.object(sys, "argv", argv + ["--resume"]), self.assertRaises(SystemExit):
                qc.main(lambda: fixtures, timeout=1, retry_delay=0, tolerate_errors=True,
                        description="t", profile="express")

    def test_elapsed_recovery_uses_legacy_request_time_and_new_checkpoints(self):
        with tempfile.TemporaryDirectory() as tmp:
            summary = Path(tmp) / "summary-m.json"
            records = [{"id": "a", "elapsed_seconds": 2.0}, {"id": "b", "elapsed_seconds": 3.0}]
            self.assertEqual(qc.resumed_elapsed_seconds(records, summary), 5.0)
            summary.write_text(json.dumps({
                "elapsed_seconds": 7.0,
                "run_identity": {"case_ids": ["a"]},
            }))
            self.assertEqual(qc.resumed_elapsed_seconds(records, summary), 10.0)
            records[-1]["run_elapsed_seconds"] = 11.0
            self.assertEqual(qc.resumed_elapsed_seconds(records, summary), 11.0)
            records[-1]["run_id"] = "new-run"
            self.assertEqual(qc.resumed_elapsed_seconds(records, summary, "new-run"), 11.0)
            del records[-1]["run_elapsed_seconds"]
            self.assertEqual(qc.resumed_elapsed_seconds(records, summary, "new-run"), 5.0)


class FixtureHeaderTests(unittest.TestCase):
    """The version and profile headers are enforced, not merely written."""

    def fixtures(self):
        return [{"id": "gsm8k_00", "category": "gsm8k", "prompt": "q", "expected": "42", "max_tokens": 16}]

    def write(self, path, **header):
        path.write_text(json.dumps({**header, "cases": self.fixtures()}))

    def test_profile_is_written_and_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            qc.write_fixtures(path, self.fixtures(), "expanded")
            self.assertEqual(json.loads(path.read_text())["profile"], "expanded")
            self.assertEqual(qc.load_fixtures(path, "expanded"), self.fixtures())

    def test_foreign_profile_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            qc.write_fixtures(path, self.fixtures(), "express")
            with self.assertRaises(SystemExit) as caught:
                qc.load_fixtures(path, "expanded")
            self.assertIn("express", str(caught.exception))

    def test_future_version_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            self.write(path, version=qc.FIXTURES_VERSION + 1, profile="expanded")
            with self.assertRaises(SystemExit):
                qc.load_fixtures(path, "expanded")

    def test_older_header_without_profile_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            self.write(path, version=1)
            with self.assertRaises(SystemExit):
                qc.load_fixtures(path, "expanded")

    def test_bare_array_is_refused_when_profile_is_required(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            path.write_text(json.dumps(self.fixtures()))
            with self.assertRaises(SystemExit):
                qc.load_fixtures(path, "expanded")

    def test_expanded_harness_refuses_an_express_fixture_directory(self):
        """The whole point: reusing the other profile's pinned cases must not be silent."""
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            qc.write_fixtures(out_dir / "fixtures.json", self.fixtures(), "express")
            argv = ["prog", "--model", "m", "--output-dir", str(out_dir)]
            with mock.patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit):
                    qc.main(
                        lambda: self.fixtures(), timeout=1, retry_delay=0,
                        tolerate_errors=True, description="t", profile="expanded",
                    )


class OverwriteGuardTests(unittest.TestCase):
    """A run that would discard recorded cases has to say so first.

    Without --resume the results file is opened "w". A narrower follow-up run into the
    directory of a finished run -- "let me just re-check the long-context cases" -- used to
    truncate that run's records and overwrite its summary with the subset, silently.
    """

    def fixtures(self):
        return [
            {"id": "c1", "category": "gsm8k", "prompt": "q", "expected": "1", "max_tokens": 16},
            {"id": "c2", "category": "long_context_16k", "prompt": "q", "expected": "K1", "max_tokens": 16},
        ]

    def answer(self, *args, **kwargs):
        return {"choices": [{"message": {"content": "#### 1"}, "finish_reason": "stop"}], "timings": {}}

    def run_main(self, out_dir, *extra):
        argv = ["prog", "--model", "m", "--output-dir", str(out_dir), *extra]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=self.answer):
            qc.main(
                lambda: self.fixtures(), timeout=1, retry_delay=0,
                tolerate_errors=True, description="t", profile="p",
            )

    def recorded(self, out_dir):
        text = (out_dir / "results-m.jsonl").read_text()
        return [json.loads(line)["id"] for line in text.splitlines() if line.strip()]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        qc.write_fixtures(self.out_dir / "fixtures.json", self.fixtures(), "p")

    def test_fresh_run_is_unaffected(self):
        self.run_main(self.out_dir)
        self.assertEqual(self.recorded(self.out_dir), ["c1", "c2"])

    def test_subset_rerun_is_refused_and_records_survive(self):
        self.run_main(self.out_dir)
        with self.assertRaises(SystemExit) as caught:
            self.run_main(self.out_dir, "--categories", "long_context")
        self.assertIn("--resume", str(caught.exception))
        self.assertIn("--overwrite", str(caught.exception))
        # The point of the guard: nothing was lost.
        self.assertEqual(self.recorded(self.out_dir), ["c1", "c2"])
        self.assertEqual(json.loads((self.out_dir / "summary-m.json").read_text())["total"], 2)

    def test_make_fixtures_cannot_replace_fixture_before_results_guard(self):
        self.run_main(self.out_dir)
        fixture_before = (self.out_dir / "fixtures.json").read_text()
        argv = ["prog", "--model", "m", "--output-dir", str(self.out_dir), "--make-fixtures"]
        make_cases = mock.Mock(side_effect=AssertionError("preflight must run before fixture construction"))
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit):
                qc.main(
                    make_cases, timeout=1, retry_delay=0,
                    tolerate_errors=True, description="t", profile="p",
                )
        make_cases.assert_not_called()
        self.assertEqual((self.out_dir / "fixtures.json").read_text(), fixture_before)

    def test_overwrite_replaces_deliberately(self):
        self.run_main(self.out_dir)
        self.run_main(self.out_dir, "--categories", "long_context", "--overwrite")
        self.assertEqual(self.recorded(self.out_dir), ["c2"])

    def test_resume_still_appends(self):
        self.run_main(self.out_dir, "--categories", "gsm8k")
        self.run_main(self.out_dir, "--resume")
        self.assertEqual(self.recorded(self.out_dir), ["c1", "c2"])

    def test_resume_and_overwrite_are_rejected_together(self):
        with self.assertRaises(SystemExit):
            self.run_main(self.out_dir, "--resume", "--overwrite")

    def test_an_empty_results_file_does_not_block(self):
        (self.out_dir / "results-m.jsonl").write_text("\n")
        self.run_main(self.out_dir)
        self.assertEqual(self.recorded(self.out_dir), ["c1", "c2"])

    def test_guard_is_per_model(self):
        self.run_main(self.out_dir)
        argv = ["prog", "--model", "other", "--output-dir", str(self.out_dir)]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=self.answer):
            qc.main(
                lambda: self.fixtures(), timeout=1, retry_delay=0,
                tolerate_errors=True, description="t", profile="p",
            )
        self.assertEqual(self.recorded(self.out_dir), ["c1", "c2"])


class ApiKeyTests(unittest.TestCase):
    """Bearer-token auth: sent when given, absent when not, and never echoed anywhere."""

    CASE = {"id": "c1", "category": "arc_challenge", "expected": "A", "prompt": "q", "max_tokens": 32}
    BASE = "http://127.0.0.1:8080"
    KEY = "sk-secret-value"

    class FakeConn:
        headers: list = []

        def __init__(self, host, port, timeout=None):
            self.sock = None

        def request(self, method, path, body=None, headers=None, timeout=None):
            ApiKeyTests.FakeConn.headers.append(dict(headers or {}))

        def getresponse(self):
            return ApiKeyTests.FakeResponse()

    class FakeResponse:
        status = 200

        def read(self):
            return b'{"choices": [{"message": {"content": "Answer: A."}, "finish_reason": "stop"}]}'

    def setUp(self):
        self.FakeConn.headers = []
        qc._LOCAL.conns = {}
        patcher = mock.patch.object(qc.http.client, "HTTPConnection", self.FakeConn)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_key_is_sent_as_a_bearer_token(self):
        qc.request(self.BASE, "m", self.CASE, timeout=1, retry_delay=0, api_key=self.KEY)
        self.assertEqual(self.FakeConn.headers[0]["Authorization"], f"Bearer {self.KEY}")

    def test_no_key_means_no_authorization_header(self):
        qc.request(self.BASE, "m", self.CASE, timeout=1, retry_delay=0)
        self.assertNotIn("Authorization", self.FakeConn.headers[0])
        self.assertEqual(self.FakeConn.headers[0]["Content-Type"], "application/json")

    def test_empty_key_is_treated_as_absent(self):
        qc.request(self.BASE, "m", self.CASE, timeout=1, retry_delay=0, api_key="")
        self.assertNotIn("Authorization", self.FakeConn.headers[0])

    def test_run_cases_forwards_the_key(self):
        answer = {"choices": [{"message": {"content": "Answer: A."}}]}
        with mock.patch.object(qc, "request", return_value=answer) as fake:
            qc.run_cases(self.BASE, "m", [dict(self.CASE)], io.StringIO(), api_key=self.KEY)
        self.assertEqual(fake.call_args.kwargs["api_key"], self.KEY)

    def test_key_never_reaches_the_record(self):
        """A key in a record would be copied into results-*.jsonl and shared with the run."""
        with mock.patch.object(qc, "request", return_value={"choices": [{"message": {"content": "Answer: A."}}]}):
            out = io.StringIO()
            qc.run_cases(self.BASE, "m", [dict(self.CASE)], out, api_key=self.KEY)
        self.assertNotIn(self.KEY, out.getvalue())


class PerModelFlagTests(unittest.TestCase):
    """--base-url and --api-key line up with --model the same way."""

    def test_single_entry_is_shared(self):
        self.assertEqual(qc.per_model("u", ["a", "b"], "--base-url", "URL"), ["u", "u"])

    def test_matching_count_is_kept_in_order(self):
        self.assertEqual(qc.per_model("u1,u2", ["a", "b"], "--base-url", "URL"), ["u1", "u2"])

    def test_mismatched_count_is_an_error(self):
        with self.assertRaises(SystemExit):
            qc.per_model("u1,u2,u3", ["a", "b"], "--base-url", "URL")

    def test_whitespace_is_trimmed(self):
        self.assertEqual(qc.per_model(" u1 , u2 ", ["a", "b"], "--api-key", "key"), ["u1", "u2"])

    def test_required_values_reject_empty_positions(self):
        with self.assertRaises(SystemExit):
            qc.per_model("u1,,u3", ["a", "b", "c"], "--base-url", "URL")

    def test_optional_values_preserve_empty_positions(self):
        self.assertEqual(
            qc.per_model_optional(",secret", ["a", "b"], "--api-key", "key"),
            [None, "secret"],
        )


class ApiKeyCliTests(unittest.TestCase):
    """The CLI resolves the key from --api-key, then $OPENAI_API_KEY, then not at all."""

    def fixtures(self):
        return [{"id": "c1", "category": "gsm8k", "prompt": "q", "expected": "1", "max_tokens": 16}]

    def run_main(self, out_dir, *extra, env=None):
        seen = {}

        def fake_request(base_url, model, case, **kwargs):
            seen["api_key"] = kwargs.get("api_key")
            return {"choices": [{"message": {"content": "#### 1"}, "finish_reason": "stop"}]}

        argv = ["prog", "--model", "m", "--output-dir", str(out_dir), *extra]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=fake_request), \
                mock.patch.dict(qc.os.environ, env or {}, clear=False):
            qc.main(
                lambda: self.fixtures(), timeout=1, retry_delay=0,
                tolerate_errors=True, description="t", profile="p",
            )
        return seen["api_key"]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out_dir = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(lambda: qc.os.environ.pop("OPENAI_API_KEY", None))
        qc.os.environ.pop("OPENAI_API_KEY", None)

    def test_flag_wins(self):
        key = self.run_main(self.out_dir, "--api-key", "sk-flag", env={"OPENAI_API_KEY": "sk-env"})
        self.assertEqual(key, "sk-flag")

    def test_environment_is_the_fallback(self):
        self.assertEqual(self.run_main(self.out_dir, env={"OPENAI_API_KEY": "sk-env"}), "sk-env")

    def test_no_key_configured_sends_none(self):
        self.assertIsNone(self.run_main(self.out_dir))

    def test_empty_environment_value_sends_none(self):
        self.assertIsNone(self.run_main(self.out_dir, env={"OPENAI_API_KEY": "   "}))

    def test_key_count_must_match_the_model_count(self):
        argv = ["prog", "--model", "a,b", "--output-dir", str(self.out_dir), "--api-key", "k1,k2,k3"]
        with mock.patch.object(sys, "argv", argv):
            with self.assertRaises(SystemExit):
                qc.main(
                    lambda: self.fixtures(), timeout=1, retry_delay=0,
                    tolerate_errors=True, description="t", profile="p",
                )

    def test_interleave_gives_each_model_its_own_key(self):
        qc.write_fixtures(self.out_dir / "fixtures.json", self.fixtures(), "p")
        seen = {}

        def fake_request(base_url, model, case, **kwargs):
            seen[model] = kwargs.get("api_key")
            return {"choices": [{"message": {"content": "#### 1"}, "finish_reason": "stop"}]}

        argv = [
            "prog", "--model", "a,b", "--base-url", "http://a,http://b",
            "--output-dir", str(self.out_dir), "--api-key", "k-a,k-b",
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=fake_request):
            qc.main(
                lambda: self.fixtures(), timeout=1, retry_delay=0,
                tolerate_errors=True, description="t", profile="p",
            )
        self.assertEqual(seen, {"a": "k-a", "b": "k-b"})

    def test_interleave_does_not_replicate_key_across_an_empty_slot(self):
        qc.write_fixtures(self.out_dir / "fixtures.json", self.fixtures(), "p")
        seen = {}

        def fake_request(base_url, model, case, **kwargs):
            seen[model] = kwargs.get("api_key")
            return {"choices": [{"message": {"content": "#### 1"}, "finish_reason": "stop"}]}

        argv = [
            "prog", "--model", "a,b", "--base-url", "http://a,http://b",
            "--output-dir", str(self.out_dir), "--api-key", ",k-b",
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(qc, "request", side_effect=fake_request):
            qc.main(
                lambda: self.fixtures(), timeout=1, retry_delay=0,
                tolerate_errors=True, description="t", profile="p",
            )
        self.assertEqual(seen, {"a": None, "b": "k-b"})


class SharedCaseBuilderTests(unittest.TestCase):
    """The wording of a question is one fact, shared by both profiles.

    It used to be copy-pasted into each entry point, so editing one copy would move that
    profile's cases and leave the other's alone: the two harnesses would stop being
    comparable while every test still passed.
    """

    GSM_ROW = {"question": "Janet has 3 apples and buys 4 more. How many?", "answer": "3+4=7\n#### 7"}
    ARC_ROW = {
        "question": "Which planet is largest?",
        "choices": {"label": ["A", "B", "C", "D"], "text": ["Mars", "Jupiter", "Venus", "Earth"]},
        "answerKey": "b",
    }
    MMLU_ROW = {"question": "What is 2+2?", "choices": ["3", "4", "5", "6"], "answer": 1}

    def fake_rows(self, dataset, config, split, offsets):
        row = self.GSM_ROW if "gsm8k" in dataset else self.ARC_ROW if "ai2_arc" in dataset else self.MMLU_ROW
        return [dict(row) for _ in offsets]

    def build(self):
        # The import sits *inside* the mock on purpose. Nothing else in the suite imports the
        # entry points, so this is the first import of them, and a dataset fetch that ever
        # moved to module level would run right here -- caught by the fake rather than
        # reaching the network from a test run.
        with mock.patch.object(qc, "get_rows", side_effect=self.fake_rows):
            import test_quality_expanded_1 as expanded
            import test_quality_express_1 as express

            return express.make_cases(), expanded.make_cases()

    def test_gsm8k_prompt_wording(self):
        self.assertEqual(qc.gsm8k_prompt("2+2?"), "2+2?\n\nEnd the final answer with `#### <number>`.")

    def test_gsm8k_expected_takes_the_marker_tail(self):
        self.assertEqual(qc.gsm8k_expected("a=1\nb=2\n#### 18"), "18")
        self.assertEqual(qc.gsm8k_expected("#### 1,000"), "1,000")

    def test_choice_prompt_renders_one_option_per_line(self):
        self.assertEqual(
            qc.choice_prompt("Which?", ["A", "B"], ["x", "y"]),
            "Which?\n\nA. x\nB. y\n\nChoose one option. End with `Answer: X`.",
        )

    def test_letter_labels_for_bare_choice_lists(self):
        self.assertEqual(qc.letter_labels(4), ["A", "B", "C", "D"])

    def test_the_instruction_suffixes_match_what_the_scorers_look_for(self):
        # The prompt asks for `#### n` and `Answer: X`; the scorer must accept exactly that.
        self.assertTrue(qc.score({"category": "gsm8k", "expected": "7"}, "#### 7")[0])
        self.assertTrue(qc.score({"category": "arc_challenge", "expected": "B"}, "Answer: B")[0])
        self.assertIn("#### <number>", qc.GSM8K_INSTRUCTION)
        self.assertIn("Answer: X", qc.CHOICE_INSTRUCTION)

    def test_both_profiles_ask_the_same_question_for_the_same_row(self):
        express_cases, expanded_cases = self.build()
        for category in ("gsm8k", "arc_challenge"):
            first = next(c for c in express_cases if c["category"] == category)
            second = next(c for c in expanded_cases if c["category"] == category)
            with self.subTest(category=category):
                self.assertEqual(first["prompt"], second["prompt"])
                self.assertEqual(first["expected"], second["expected"])

    def test_profile_sizes_stay_as_documented(self):
        express_cases, expanded_cases = self.build()
        self.assertEqual(len(express_cases), 72)
        self.assertEqual(len(expanded_cases), 266)

    def test_scored_cases_share_4096_token_budget(self):
        express_cases, expanded_cases = self.build()
        for profile, cases in (("express", express_cases), ("expanded", expanded_cases)):
            with self.subTest(profile=profile):
                self.assertEqual({case["max_tokens"] for case in cases}, {4096})

    def test_mmlu_options_are_lettered_from_a_bare_list(self):
        _, expanded_cases = self.build()
        mmlu = next(c for c in expanded_cases if c["category"] == "mmlu")
        self.assertIn("A. 3\nB. 4\nC. 5\nD. 6", mmlu["prompt"])
        self.assertEqual(mmlu["expected"], "B")


class PairedComparisonTests(unittest.TestCase):
    """McNemar and the paired CI answer whether an accuracy delta is real."""

    def records(self, correct_by_id: dict[str, bool], errors: tuple[str, ...] = ()) -> dict:
        return {
            case_id: {"id": case_id, "correct": correct, "error": "boom" if case_id in errors else None}
            for case_id, correct in correct_by_id.items()
        }

    def test_exact_binomial_known_value(self):
        # 4 discordant pairs, split 1 vs 3: two-sided exact p = 2 * (1 + 4) / 16.
        method, p_value = cq.mcnemar_pvalue(1, 3)
        self.assertEqual(method, "exact binomial")
        self.assertAlmostEqual(p_value, 0.625)

    def test_no_discordant_pairs_means_no_difference(self):
        method, p_value = cq.mcnemar_pvalue(0, 0)
        self.assertEqual(method, "no discordant pairs")
        self.assertEqual(p_value, 1.0)

    def test_chi_square_above_the_exact_threshold(self):
        # 40 discordant pairs, split 10 vs 30: chi2 = 19^2 / 40 = 9.025.
        method, p_value = cq.mcnemar_pvalue(10, 30)
        self.assertEqual(method, "chi-square, continuity-corrected")
        self.assertAlmostEqual(p_value, math.erfc(math.sqrt(9.025 / 2)))

    def test_exact_at_the_threshold_boundary(self):
        method, _ = cq.mcnemar_pvalue(12, 12)
        self.assertEqual(method, "exact binomial")
        method, _ = cq.mcnemar_pvalue(12, 13)
        self.assertEqual(method, "chi-square, continuity-corrected")

    def test_pairing_counts_and_delta(self):
        a = self.records({"c1": True, "c2": True, "c3": False, "c4": False})
        b = self.records({"c1": True, "c2": False, "c3": True, "c4": False})
        paired = cq.paired_analysis(a, b)
        self.assertEqual(paired["paired_cases"], 4)
        self.assertEqual(paired["both_correct"], 1)
        self.assertEqual(paired["only_a"], 1)
        self.assertEqual(paired["only_b"], 1)
        self.assertEqual(paired["both_wrong"], 1)
        self.assertEqual(paired["delta_accuracy"], 0.0)

    def test_error_records_and_unmatched_ids_are_excluded(self):
        a = self.records({"c1": True, "c2": True, "c3": True, "a-only": True}, errors=("c2",))
        b = self.records({"c1": True, "c2": False, "c3": False, "b-only": True})
        paired = cq.paired_analysis(a, b)
        self.assertEqual(paired["paired_cases"], 2)
        self.assertEqual(paired["excluded"], {"error_pairs": 1, "only_in_a": 1, "only_in_b": 1})
        # c3 flips from correct to wrong; the c2 error pair must not count as discordant.
        self.assertEqual(paired["only_b"], 0)
        self.assertEqual(paired["only_a"], 1)

    def test_paired_wald_interval(self):
        # Differences [+1, -1, 0, 0]: mean 0, sample variance 2/3, se = sqrt(1/6).
        a = self.records({"c1": False, "c2": True, "c3": True, "c4": True})
        b = self.records({"c1": True, "c2": False, "c3": True, "c4": True})
        paired = cq.paired_analysis(a, b)
        self.assertEqual(paired["delta_accuracy"], 0.0)
        half_width = 1.96 * math.sqrt(1 / 6)
        self.assertAlmostEqual(paired["ci95"][0], -half_width)
        self.assertAlmostEqual(paired["ci95"][1], half_width)

    def test_single_paired_case_has_no_interval(self):
        paired = cq.paired_analysis(self.records({"c1": True}), self.records({"c1": False}))
        self.assertEqual(paired["paired_cases"], 1)
        self.assertIsNone(paired["ci95"])
        self.assertEqual(paired["delta_accuracy"], -1.0)

    def test_no_common_cases(self):
        paired = cq.paired_analysis(self.records({"c1": True}), self.records({"c2": True}))
        self.assertEqual(paired["paired_cases"], 0)
        self.assertIsNone(paired["delta_accuracy"])
        self.assertIsNone(paired["ci95"])

    def write_run(self, directory: Path, label: str, correct_by_id: dict[str, bool]) -> None:
        summary = CompareTests.make_summary(self, label, 0.5, 10.0)
        summary["label"] = label
        (directory / f"summary-{label}.json").write_text(json.dumps(summary))
        lines = [json.dumps(record) for record in self.records(correct_by_id).values()]
        (directory / f"results-{label}.jsonl").write_text("\n".join(lines) + "\n")

    def test_load_paired_from_a_run_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            self.write_run(tmp_path, "a", {"c1": True, "c2": True, "c3": False})
            self.write_run(tmp_path, "b", {"c1": True, "c2": False, "c3": False})
            paired = cq.load_paired([tmp_path])
            self.assertEqual(paired["paired_cases"], 3)
            self.assertEqual(paired["only_a"], 1)
            self.assertEqual(paired["only_b"], 0)

    def test_load_paired_without_results_files_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            for label in ("a", "b"):
                summary = CompareTests.make_summary(self, label, 0.5, 10.0)
                (tmp_path / f"summary-{label}.json").write_text(json.dumps(summary))
            self.assertIsNone(cq.load_paired([tmp_path]))

    def test_render_reports_mcnemar_and_interval(self):
        a = self.records({"c1": True, "c2": True, "c3": True, "c4": False})
        b = self.records({"c1": True, "c2": False, "c3": False, "c4": False})
        paired = cq.paired_analysis(a, b)
        summary = CompareTests.make_summary(self, "m", 0.5, 10.0)
        text = cq.render("a", summary, "b", summary, paired=paired)
        self.assertIn("Paired comparison (4 cases scored by both)", text)
        self.assertIn("McNemar p = 0.5000 (exact binomial; discordant 2 vs 0)", text)
        self.assertIn("not significant at alpha 0.05", text)
        self.assertIn("95% CI", text)
        self.assertNotIn("Paired comparison", cq.render("a", summary, "b", summary))

    def test_as_json_embeds_paired(self):
        summary = CompareTests.make_summary(self, "m", 0.5, 10.0)
        paired = cq.paired_analysis(self.records({"c1": True}), self.records({"c1": False}))
        data = cq.as_json("a", summary, "b", summary, paired=paired)
        self.assertEqual(data["paired"]["only_a"], 1)
        self.assertIsNone(cq.as_json("a", summary, "b", summary)["paired"])


class RepeatComparisonTests(unittest.TestCase):
    """Repeated runs compare per-case means, not an inflated number of attempts."""

    def row(self, case_id, repeat, correct, error=None):
        return {
            "id": case_id,
            "repeat": repeat,
            "repeat_count": 2,
            "correct": correct,
            "error": error,
        }

    def write_results(self, path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def test_legacy_and_explicit_single_run_options_are_compatible(self):
        a = CompareTests.make_summary(self, "a", 0.5, 10.0)
        b = CompareTests.make_summary(self, "b", 0.5, 10.0)
        b["run_identity"]["request_options"]["repeat"] = 1
        self.assertEqual(cq.compatibility_issues(a, b), [])
        b["run_identity"]["request_options"]["repeat"] = 2
        self.assertTrue(cq.compatibility_issues(a, b))

    def test_repeated_records_are_averaged_and_errors_exclude_cases(self):
        with tempfile.TemporaryDirectory() as tmp:
            path_a = Path(tmp) / "results-a.jsonl"
            path_b = Path(tmp) / "results-b.jsonl"
            self.write_results(path_a, [
                self.row("c1", 1, True), self.row("c1", 2, True),
                self.row("c2", 1, True), self.row("c2", 2, False),
                self.row("c3", 1, True), self.row("c3", 2, False, error="boom"),
            ])
            self.write_results(path_b, [
                self.row("c1", 1, True), self.row("c1", 2, False),
                self.row("c2", 1, False), self.row("c2", 2, False),
                self.row("c3", 1, True), self.row("c3", 2, True),
            ])
            records_a = cq._read_records(path_a)
            records_b = cq._read_records(path_b)
            self.assertEqual(records_a["c1"]["correct"], 1.0)
            self.assertEqual(records_a["c2"]["correct"], 0.5)
            paired = cq.paired_analysis(records_a, records_b)
            self.assertEqual(paired["paired_cases"], 2)
            self.assertEqual(paired["repeated_cases"], 2)
            self.assertEqual(paired["excluded"]["error_pairs"], 1)
            self.assertEqual(paired["delta_accuracy"], -0.5)
            self.assertEqual(paired["ci95"], [-0.5, -0.5])
            self.assertIsNone(paired["mcnemar"])

    def test_render_and_json_include_repeat_agreement(self):
        summary = CompareTests.make_summary(self, "m", 0.5, 10.0)
        summary["repeat"] = {"agreement": 0.75}
        paired = cq.paired_analysis(
            {"c1": {"correct": 1.0, "attempts": 2, "error": None}},
            {"c1": {"correct": 0.5, "attempts": 2, "error": None}},
        )
        text = cq.render("a", summary, "b", summary, paired=paired)
        self.assertIn("repeat agreement", text)
        self.assertIn("75.0%", text)
        self.assertIn("averaged within each independent case", text)
        self.assertNotIn("McNemar p =", text)
        report = cq.as_json("a", summary, "b", summary, paired=paired)
        self.assertEqual(report["a"]["repeat"]["agreement"], 0.75)
        self.assertIsNone(report["paired"]["mcnemar"])


class LatencyPercentileTests(unittest.TestCase):
    """Percentiles show the tail a median hides; TTFT is the backend prompt time."""

    def timed_records(self, decode: list[float], prompt_ms: list[float]) -> list[dict]:
        return [
            {
                "id": f"c{i}", "category": "gsm8k", "correct": True, "truncated": False,
                "answer_empty": False, "elapsed_seconds": 1.0,
                "timings": {"predicted_per_second": d, "prompt_ms": p},
            }
            for i, (d, p) in enumerate(zip(decode, prompt_ms))
        ]

    def test_percentile_linear_interpolation(self):
        records = self.timed_records([1, 2, 3, 4], [1, 2, 3, 4])
        self.assertAlmostEqual(qc.percentile_timing(records, "predicted_per_second", 0.05), 1.15)
        self.assertAlmostEqual(qc.percentile_timing(records, "predicted_per_second", 0.95), 3.85)
        self.assertAlmostEqual(qc.percentile_timing(records, "predicted_per_second", 0.5), 2.5)

    def test_single_value_is_every_percentile(self):
        records = self.timed_records([42.0], [42.0])
        for q in (0.0, 0.05, 0.5, 0.95, 1.0):
            self.assertEqual(qc.percentile_timing(records, "predicted_per_second", q), 42.0)

    def test_degenerate_timings_are_ignored(self):
        records = [
            {"timings": None},
            {"timings": {}},
            {"timings": {"predicted_per_second": -5}},
            {"timings": {"predicted_per_second": "fast"}},
            {},
        ]
        self.assertIsNone(qc.percentile_timing(records, "predicted_per_second", 0.95))
        self.assertIsNone(qc.median_timing(records, "prompt_ms"))

    def test_summarize_reports_decode_percentiles_and_ttft(self):
        records = self.timed_records([10, 20, 30, 40], [100, 200, 300, 400])
        summary = qc.summarize(records)
        self.assertAlmostEqual(summary["median_decode_tps"], 25.0)
        self.assertAlmostEqual(summary["decode_tps_p5"], 11.5)
        self.assertAlmostEqual(summary["decode_tps_p95"], 38.5)
        self.assertAlmostEqual(summary["median_ttft_ms"], 250.0)
        self.assertAlmostEqual(summary["ttft_ms_p95"], 385.0)

    def test_summarize_without_timings_keeps_null_fields(self):
        summary = qc.summarize(SummaryTests.make_records(self))
        for key in ("decode_tps_p5", "decode_tps_p95", "median_ttft_ms", "ttft_ms_p95"):
            self.assertIsNone(summary[key])

    def test_compare_render_shows_latency_rows_only_when_present(self):
        a = CompareTests.make_summary(self, "a", 0.5, 10.0)
        b = CompareTests.make_summary(self, "b", 0.5, 10.0)
        self.assertNotIn("TTFT median ms", cq.render("a", a, "b", b))
        a.update({"decode_tps_p5": 8.0, "decode_tps_p95": 12.0, "median_ttft_ms": 200.0, "ttft_ms_p95": 400.0})
        b.update({"decode_tps_p5": 4.0, "decode_tps_p95": 12.0, "median_ttft_ms": 100.0, "ttft_ms_p95": 200.0})
        text = cq.render("a", a, "b", b)
        self.assertIn("decode p5", text)
        self.assertIn("-50.0%", text)  # decode p5: (4 − 8) / 8
        self.assertIn("TTFT median ms", text)
        self.assertIn("TTFT p95 ms", text)

    def test_compare_json_carries_latency_fields(self):
        a = CompareTests.make_summary(self, "a", 0.5, 10.0)
        a.update({"decode_tps_p5": 8.0, "decode_tps_p95": 12.0, "median_ttft_ms": 200.0, "ttft_ms_p95": 400.0})
        b = CompareTests.make_summary(self, "b", 0.5, 10.0)
        data = cq.as_json("a", a, "b", b)
        self.assertEqual(data["a"]["decode_tps_p5"], 8.0)
        self.assertEqual(data["a"]["median_ttft_ms"], 200.0)
        self.assertIsNone(data["b"]["decode_tps_p5"])


class Utf8IoTests(unittest.TestCase):
    """File I/O is UTF-8 regardless of the platform locale.

    Regression for the Windows cp1251 failure: writing fixtures with
    ensure_ascii=False but no encoding crashed on any non-ASCII case text.
    """

    def test_fixtures_roundtrip_non_ascii(self):
        cases = [
            {
                "id": "c1", "category": "gsm8k", "max_tokens": 16,
                "prompt": "Вычисли ≈ 42 — «тест» 🟩", "expected": "42",
            }
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            qc.write_fixtures(path, cases, profile="expanded")
            self.assertEqual(qc.load_fixtures(path, profile="expanded"), cases)


class ResultsTableTests(unittest.TestCase):
    """The published RESULTS.md numbers must match the linked summaries."""

    def make_run(self, root: Path, name: str = "2026-12-08-demo-expanded") -> Path:
        run_dir = root / "runs" / name
        run_dir.mkdir(parents=True)
        summary = {
            "model": "demo", "label": "demo", "total": 266, "correct": 258,
            "errors": 0, "truncated": 1, "median_decode_tps": 148.35,
            "elapsed_seconds": 686.0,
            "by_category": {
                "gsm8k": {"correct": 98, "total": 100},
                "arc_challenge": {"correct": 98, "total": 100},
                "mmlu": {"correct": 47, "total": 50},
                "instruction_json": {"correct": 11, "total": 12},
                "long_context_16k": {"correct": 1, "total": 1},
                "long_context_64k": {"correct": 1, "total": 1},
                "long_context_128k": {"correct": 1, "total": 1},
                "long_context_180k": {"correct": 0, "total": 1},
            },
            "prefill_by_length": {
                "16K": {"cold": {"backend_fresh_tps": 6016.34}},
                "64K": {"cold": {"backend_fresh_tps": 6278.21}},
            },
        }
        (run_dir / "summary-demo.json").write_text(json.dumps(summary), encoding="utf-8")
        return run_dir

    def test_format_ru_rounds_half_up(self):
        self.assertEqual(rr.format_ru(148.35), "148,4")
        self.assertEqual(rr.format_ru(96.99, 2), "96,99")

    def test_parsers_tolerate_table_conventions(self):
        self.assertEqual(rr.parse_ru_float("150,2"), 150.2)
        self.assertEqual(rr.parse_ru_float("62.5"), 62.5)
        self.assertEqual(rr.parse_ru_float("1 758,5"), 1758.5)
        self.assertEqual(rr.parse_issue_pair("🟩 0 / 🟥 18"), (0, 18))
        self.assertEqual(rr.parse_pair("🟩 260/266 (97,74%)²¹"), (260, 266))

    def test_row_for_run_fills_numbers_from_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = self.make_run(Path(tmp))
            row = rr.row_for_run(run_dir)
            self.assertIn("🟩 258/266 (96,99%)", row)
            self.assertIn("🟩 47/50", row)  # 94% MMLU is green
            self.assertIn("🟩 98/100", row)
            self.assertIn("🟨 3/4", row)  # long context: 75%
            self.assertIn("🟩 0 / 🟨 1", row)  # errors 0, truncated 1
            self.assertIn("148,4", row)  # decode rounded half up
            self.assertIn("6016,3 / 6278,2 / — / —", row)
            self.assertIn("11:26", row)
            self.assertIn("TODO: модель и квант", row)
            self.assertIn(f"[JSON](runs/{run_dir.name}/summary-demo.json)", row)

    def check_md(self, root: Path, rows: list[str]) -> int:
        results = root / "RESULTS.md"
        results.write_text("# Результаты\n\n" + "\n".join(rows) + "\n", encoding="utf-8")
        return rr.check(results)

    def test_check_accepts_a_generated_row(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = rr.row_for_run(self.make_run(root))
            self.assertEqual(self.check_md(root, [row]), 0)

    def test_check_flags_a_hand_edited_number(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = rr.row_for_run(self.make_run(root)).replace("258/266", "259/266")
            with io.StringIO() as buf, mock.patch("sys.stdout", buf):
                self.assertEqual(self.check_md(root, [row]), 1)
                self.assertIn("Верно", buf.getvalue())

    def test_check_skips_composite_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = self.make_run(root)
            row = rr.row_for_run(run_dir)
            composite = row + " [повтор](runs/2026-09-30-other/summary-x.json)"
            self.assertEqual(self.check_md(root, [composite]), 0)

    def test_check_flags_wrong_prefill_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = rr.row_for_run(self.make_run(root)).replace("6016,3", "5000,0")
            self.assertEqual(self.check_md(root, [row]), 1)

    def test_check_flags_a_row_without_summary_link(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = rr.row_for_run(self.make_run(root))
            row = re.sub(r"\[JSON\]\([^)]+\)", "[JSON](broken-link)", row)
            self.assertEqual(self.check_md(root, [row]), 1)


if __name__ == "__main__":
    unittest.main()
