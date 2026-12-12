"""Offline regressions for like-for-like throughput summary comparisons."""

import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import compare_throughput as ct


def phase(multiplier=1.0):
    return {
        "aggregate_output_tps": 10.0 * multiplier,
        "request_throughput_per_second": 2.0 * multiplier,
        "latency_p50_seconds": 0.2 * multiplier,
        "latency_p95_seconds": 0.4 * multiplier,
        "queue_delay_p50_seconds": 0.01 * multiplier,
        "queue_delay_p95_seconds": 0.02 * multiplier,
        "backend_decode_tps_p50": 40.0 * multiplier,
        "backend_decode_tps_p95": 60.0 * multiplier,
        "backend_prompt_ms_p50": 100.0 * multiplier,
        "backend_prompt_ms_p95": 200.0 * multiplier,
        "ttfb_p50_seconds": 0.1 * multiplier,
        "ttfb_p95_seconds": 0.2 * multiplier,
        "ttft_p50_seconds": 0.12 * multiplier,
        "ttft_p95_seconds": 0.24 * multiplier,
        "wall_decode_tps_p50": 30.0 * multiplier,
        "wall_decode_tps_p95": 50.0 * multiplier,
        "content_delta_gap_p50_seconds": 0.03 * multiplier,
        "content_delta_gap_p95_seconds": 0.06 * multiplier,
        "requests": 4,
        "successful": 4,
        "errors": 0,
        "truncated": 1,
        "streaming_requests": 0,
        "token_measurement_coverage": 1.0,
    }


def summary(label="A", *, baseline=True):
    return {
        "label": label,
        "model": f"model-{label.lower()}",
        "configuration_sha256": "configuration-hash",
        "configuration": {
            "schema_version": 1,
            "profile": "throughput",
            "fixtures_sha256": "fixtures-hash",
            "baseline_enabled": baseline,
            "load_concurrency": 4,
            "request_options": {"max_tokens": 32, "streaming": False},
        },
        "baseline": phase() if baseline else None,
        "load": phase(),
        "load_vs_baseline": {
            "aggregate_output_tps_ratio": 4.0,
            "latency_p50_ratio": 2.0,
            "backend_decode_tps_ratio": 0.5,
            "backend_decode_degradation_percent": 50.0,
            "ttft_p50_ratio": 2.0,
            "wall_decode_tps_ratio": 0.75,
            "wall_decode_degradation_percent": 25.0,
        } if baseline else None,
    }


class CompareThroughputTests(unittest.TestCase):
    def test_numeric_deltas_ratios_and_missing_metrics(self):
        first, second = summary("A"), summary("B")
        second["load"]["aggregate_output_tps"] = 15.0
        second["load"]["latency_p50_seconds"] = 0.1
        second["load"]["backend_prompt_ms_p50"] = None
        second["load_vs_baseline"]["backend_decode_degradation_percent"] = 60.0

        report = ct.compare(first, second)

        throughput = report["phases"]["load"]["metrics"]["aggregate_output_tps"]
        self.assertEqual((throughput["delta"], throughput["ratio"]), (5.0, 1.5))
        latency = report["phases"]["load"]["metrics"]["latency_p50_seconds"]
        self.assertAlmostEqual(latency["delta"], -0.1)
        self.assertEqual(latency["ratio"], 0.5)
        missing = report["phases"]["load"]["metrics"]["backend_prompt_ms_p50"]
        self.assertEqual(missing, {"a": 100.0, "b": None, "delta": None, "ratio": None})
        self.assertEqual(report["scaling"]["backend_decode_degradation_percent"]["delta"], 10.0)

    def test_rejects_incompatible_workloads_and_missing_configuration_hashes(self):
        cases = (
            ("fixtures_sha256", "other-fixtures", "fixtures differs"),
            ("load_concurrency", 8, "load concurrency differs"),
            ("schema_version", 2, "configuration schema differs"),
        )
        for key, value, message in cases:
            with self.subTest(key=key):
                first, second = summary(), summary("B")
                second["configuration"][key] = value
                with self.assertRaisesRegex(ValueError, message):
                    ct.compare(first, second)
        first, second = summary(), summary("B")
        second["configuration"]["request_options"]["streaming"] = True
        with self.assertRaisesRegex(ValueError, "request options differs"):
            ct.compare(first, second)
        for target in (first, second):
            with self.subTest(missing_hash=target["label"]):
                target.pop("configuration_sha256")
                with self.assertRaisesRegex(ValueError, "has no configuration hash"):
                    ct.compare(first, second)
                target["configuration_sha256"] = "configuration-hash"

    def test_load_only_summaries_do_not_invent_baseline_or_scaling(self):
        report = ct.compare(summary(baseline=False), summary("B", baseline=False))

        self.assertEqual(list(report["phases"]), ["load"])
        self.assertTrue(all(values["a"] is None for values in report["scaling"].values()))
        self.assertTrue(all(values["b"] is None for values in report["scaling"].values()))

    def test_markdown_shows_labels_units_coverage_missing_data_and_no_winner(self):
        first, second = summary("Alpha"), summary("Beta")
        second["load"]["backend_prompt_ms_p50"] = None
        second["load"]["token_measurement_coverage"] = 0.5

        markdown = ct.render_markdown(ct.compare(first, second))

        self.assertIn("**A:** Alpha", markdown)
        self.assertIn("**B:** Beta", markdown)
        self.assertIn("| Aggregate output | 10.000 | 10.000 | 0.000 | 1.000× |", markdown)
        self.assertIn("| Active latency p50 | 200.00 ms | 200.00 ms | 0.00 ms | 1.000× |", markdown)
        self.assertIn("| Token measurement coverage | 100.00% | 50.00% |", markdown)
        self.assertIn("| Backend prompt p50 | 100.00 ms | — | — | — |", markdown)
        self.assertIn("No overall winner is inferred", markdown)
        self.assertNotIn("Overall winner:", markdown)

    def test_cli_writes_markdown_and_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, value in (("a", summary("Alpha")), ("b", summary("Beta"))):
                (root / f"throughput-summary-{name}.json").write_text(json.dumps(value), encoding="utf-8")
            markdown_path, json_path = root / "comparison.md", root / "comparison.json"
            argv = [
                "compare_throughput.py",
                str(root / "throughput-summary-a.json"),
                str(root / "throughput-summary-b.json"),
                "--markdown", str(markdown_path),
                "--json", str(json_path),
            ]
            stdout = io.StringIO()
            with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", stdout):
                ct.main()

            self.assertEqual(markdown_path.read_text(encoding="utf-8"), stdout.getvalue())
            report = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertEqual((report["a"]["label"], report["b"]["label"]), ("Alpha", "Beta"))
            self.assertEqual(report["phases"]["load"]["metrics"]["aggregate_output_tps"]["ratio"], 1.0)

    def test_resolve_single_directory_uses_stable_filename_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, label in (("z", "Second"), ("a", "First")):
                (root / f"throughput-summary-{name}.json").write_text(
                    json.dumps(summary(label)), encoding="utf-8"
                )

            (name_a, _), (name_b, _) = ct.resolve([root])

            self.assertEqual((name_a, name_b), ("First", "Second"))

    def test_resolve_rejects_empty_or_ambiguous_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(SystemExit, "found 0"):
                ct.resolve([root])
            for name in ("a", "b", "c"):
                (root / f"throughput-summary-{name}.json").write_text(json.dumps(summary()), encoding="utf-8")
            with self.assertRaisesRegex(SystemExit, "found 3"):
                ct.resolve([root])

    def test_rejects_missing_load_or_required_baseline_phase(self):
        for phase_name in ("load", "baseline"):
            with self.subTest(phase=phase_name):
                first, second = summary(), summary("B")
                second[phase_name] = None
                message = "no load phase" if phase_name == "load" else "baseline is enabled but missing"
                with self.assertRaisesRegex(ValueError, message):
                    ct.compare(first, second)


if __name__ == "__main__":
    unittest.main()
