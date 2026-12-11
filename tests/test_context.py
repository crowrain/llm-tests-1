"""Offline regressions for deterministic mini-RULER long-context cases."""

from __future__ import annotations

import json
import re
import tempfile
import unittest
from pathlib import Path

import context_cases as cc
import quality_common as qc


class ContextCaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = cc.make_cases()

    def group(self, kind):
        return [case for case in self.cases if case["category"].startswith(f"long_context_{kind}_")]

    def test_sixteen_cases_cover_four_types_and_lengths(self):
        self.assertEqual(len(self.cases), 16)
        self.assertEqual(len({case["id"] for case in self.cases}), 16)
        for kind in ("single", "multi", "distractor", "aggregate"):
            cases = self.group(kind)
            self.assertEqual(len(cases), 4)
            self.assertEqual({case["category"].rsplit("_", 1)[1] for case in cases}, set(cc.LENGTH_BUDGETS))

    def test_character_budgets_reach_the_documented_lengths(self):
        for case in self.group("single"):
            length = case["category"].rsplit("_", 1)[1]
            self.assertGreaterEqual(case["approx_chars"], cc.LENGTH_BUDGETS[length])
        largest = next(case for case in self.cases if case["id"] == "ruler_single_250k")
        self.assertGreaterEqual(largest["approx_chars"], 1_000_000)

    def test_all_cases_use_the_existing_completion_budget(self):
        self.assertEqual({case["max_tokens"] for case in self.cases}, {4096})
        self.assertTrue(all(case["approx_chars"] == len(case["prompt"]) for case in self.cases))

    def test_single_needle_is_unique_and_scores(self):
        for case in self.group("single"):
            with self.subTest(case=case["id"]):
                self.assertEqual(case["prompt"].count("needle=single"), 2)  # archive field + question
                archive, question = case["prompt"].split("ARCHIVE END.", 1)
                self.assertEqual(archive.count("needle=single"), 1)
                self.assertNotIn(case["expected"], question)
                self.assertTrue(qc.score(case, f"The label is Key: {case['expected']}")[0])

    def test_multi_needle_counts_and_expected_order_match_records(self):
        for case in self.group("multi"):
            with self.subTest(case=case["id"]):
                archive, question = case["prompt"].split("ARCHIVE END.", 1)
                self.assertEqual(archive.count("needle=multi"), len(case["expected"]))
                labels = cc.KEY.findall(archive)
                positioned = [label for label in labels if label in case["expected"]]
                self.assertEqual(positioned, case["expected"])
                for expected in case["expected"]:
                    self.assertNotIn(expected, question)
                content = "Keys: [" + ", ".join(case["expected"]) + "]"
                self.assertTrue(qc.score(case, content)[0])

    def test_multi_needle_rejects_missing_reversed_duplicate_and_extra_labels(self):
        case = self.group("multi")[1]
        expected = case["expected"]
        wrong_answers = (
            expected[:-1],
            list(reversed(expected)),
            [expected[0], *expected],
            [*expected, "K99999999Z"],
        )
        for values in wrong_answers:
            with self.subTest(values=values):
                self.assertFalse(qc.score(case, "Keys: [" + ", ".join(values) + "]")[0])

    def test_multi_needle_uses_only_the_last_answer_marker(self):
        case = self.group("multi")[0]
        expected = case["expected"]
        content = "Keys: [K00000000Z]. Correction: Keys: [" + ", ".join(expected) + "]"
        correct, parsed = qc.score(case, content)
        self.assertTrue(correct)
        self.assertEqual(json.loads(parsed), expected)
        self.assertEqual(qc.score(case, ", ".join(expected)), (False, None))

    def test_multi_needle_strips_reasoning_and_accepts_lowercase_labels(self):
        case = self.group("multi")[0]
        content = "<think>Keys: [K00000000Z]</think>Keys: [" + ", ".join(case["expected"]).lower() + "]"
        self.assertTrue(qc.score(case, content)[0])

    def test_distractors_are_unique_nearby_and_visually_similar(self):
        for case in self.group("distractor"):
            with self.subTest(case=case["id"]):
                archive, question = case["prompt"].split("ARCHIVE END.", 1)
                self.assertEqual(archive.count("target=PRIMARY"), 1)
                self.assertEqual(archive.count("target=DECOY"), 4)
                primary_line = next(line for line in archive.splitlines() if "target=PRIMARY" in line)
                self.assertIn(case["expected"], primary_line)
                self.assertNotIn(case["expected"], question)
                decoy_lines = [line for line in archive.splitlines() if "target=DECOY" in line]
                decoy_keys = [cc.KEY.search(line).group(0) for line in decoy_lines]
                self.assertEqual(len(set(decoy_keys)), 4)
                self.assertNotIn(case["expected"], decoy_keys)
                for decoy in decoy_keys:
                    self.assertEqual(decoy[:6], case["expected"][:6])
                self.assertTrue(qc.score(case, f"Key: {case['expected']}")[0])

    def test_every_archive_label_remains_unique(self):
        for case in self.cases:
            with self.subTest(case=case["id"]):
                archive = case["prompt"].split("ARCHIVE END.", 1)[0]
                labels = cc.KEY.findall(archive)
                self.assertEqual(len(labels), len(set(labels)))

    def test_aggregate_values_and_expected_totals_are_consistent(self):
        for case in self.group("aggregate"):
            with self.subTest(case=case["id"]):
                archive, question = case["prompt"].split("ARCHIVE END.", 1)
                found = [int(value) for value in re.findall(r"aggregate value=(\d+)", archive)]
                self.assertEqual(found, case["aggregate_values"])
                self.assertEqual(case["expected"], {"sum": sum(found), "count": len(found)})
                for value in found:
                    self.assertNotIn(f"aggregate value={value}", question)
                self.assertNotIn(str(case["expected"]["sum"]), question)

    def test_aggregate_scoring_requires_complete_json(self):
        case = self.group("aggregate")[0]
        expected = case["expected"]
        self.assertTrue(qc.score(case, json.dumps(expected))[0])
        numeric_strings = {key: str(value) for key, value in expected.items()}
        self.assertTrue(qc.score(case, json.dumps(numeric_strings))[0])
        for wrong in (
            {"sum": expected["sum"], "count": expected["count"] + 1},
            {"sum": expected["sum"]},
            {**expected, "values": case["aggregate_values"]},
        ):
            with self.subTest(wrong=wrong):
                self.assertFalse(qc.score(case, json.dumps(wrong))[0])

    def test_aggregate_does_not_fall_back_to_single_needle_scoring(self):
        case = self.group("aggregate")[0]
        self.assertFalse(qc.score(case, f"Key: {cc.KEY.search(case['prompt']).group(0)}")[0])

    def test_category_selection_can_isolate_new_task_types(self):
        multi = qc.select_cases(self.cases, "long_context_multi")
        aggregate = qc.select_cases(self.cases, "long_context_aggregate")
        self.assertEqual(len(multi), 4)
        self.assertEqual(len(aggregate), 4)

    def test_context_profile_adds_no_unscored_prefill_probes(self):
        self.assertEqual(qc.prefill_probes(self.cases, "context"), [])

    def test_fixture_header_and_task_metadata_roundtrip(self):
        case = self.group("multi")[0]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "fixtures.json"
            qc.write_fixtures(path, [case], "context")
            self.assertEqual(qc.load_fixtures(path, "context"), [case])

    def test_repeated_generation_is_identical_and_cached(self):
        self.assertIs(cc.archive_lines(64_000), cc.archive_lines(64_000))
        self.assertEqual(cc.make_cases(), self.cases)


if __name__ == "__main__":
    unittest.main()
