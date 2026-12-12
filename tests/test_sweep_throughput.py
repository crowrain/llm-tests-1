"""Offline regressions for multi-level throughput sweep orchestration and reports."""

import io
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import sweep_throughput as st
from tests.test_throughput import running_server


def phase(multiplier=1.0):
    return {
        "aggregate_output_tps": 10.0 * multiplier,
        "request_throughput_per_second": 2.0 * multiplier,
        "latency_p50_seconds": 0.2 * multiplier,
        "latency_p95_seconds": 0.4 * multiplier,
        "ttft_p50_seconds": 0.1 * multiplier,
        "wall_decode_tps_p50": 30.0 * multiplier,
        "requests": 4,
        "successful": 4,
        "errors": 0,
        "token_measurement_coverage": 1.0,
    }


def summary(level, *, baseline=True, streaming=False):
    return {
        "label": "m",
        "model": "m",
        "configuration_sha256": f"configuration-{level}",
        "configuration": {
            "schema_version": 1,
            "profile": "throughput",
            "fixtures_sha256": "fixtures-hash",
            "baseline_enabled": baseline,
            "load_concurrency": level,
            "request_options": {"max_tokens": 32, "streaming": streaming},
        },
        "baseline": phase() if baseline else None,
        "load": phase(float(level)),
        "load_vs_baseline": {"aggregate_output_tps_ratio": float(level)} if baseline else None,
    }


class SweepThroughputTests(unittest.TestCase):
    def test_parse_levels_sorts_and_rejects_invalid_values(self):
        self.assertEqual(st.parse_levels("8,1,4,2"), (1, 2, 4, 8))
        for value in ("1", "1,1", "0,2", "1,x", "1,,2"):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                st.parse_levels(value)

    def test_compatibility_rejects_changed_workload_model_hash_and_phases(self):
        mutations = (
            ("fixtures", lambda item: item["configuration"].update(fixtures_sha256="other"), "fixtures_sha256"),
            ("model", lambda item: item.update(model="other"), "model or label"),
            ("concurrency", lambda item: item["configuration"].update(load_concurrency=3), "declares 3"),
            ("hash", lambda item: item.pop("configuration_sha256"), "no configuration hash"),
            ("baseline", lambda item: item.update(baseline=None), "baseline is enabled but missing"),
        )
        for name, mutate, message in mutations:
            with self.subTest(name=name):
                second = summary(2)
                mutate(second)
                with self.assertRaisesRegex(ValueError, message):
                    st.build_report([(1, summary(1)), (2, second)])

    def test_transitions_report_numeric_deltas_ratios_and_missing_telemetry(self):
        first, second = summary(1), summary(2)
        second["load"]["errors"] = 2
        second["load"]["ttft_p50_seconds"] = None
        first["load"]["wall_decode_tps_p50"] = 0.0

        report = st.build_report([(2, second), (1, first)])

        transition = report["transitions"][0]
        self.assertEqual((transition["from_concurrency"], transition["to_concurrency"]), (1, 2))
        aggregate = transition["metrics"]["aggregate_output_tps"]
        self.assertEqual((aggregate["delta"], aggregate["ratio"]), (10.0, 2.0))
        self.assertEqual(transition["errors"]["delta"], 2.0)
        self.assertIsNone(transition["metrics"]["ttft_p50_seconds"]["ratio"])
        self.assertIsNone(transition["metrics"]["wall_decode_tps_p50"]["ratio"])

    def test_markdown_has_units_coverage_scaling_and_no_automatic_optimum(self):
        second = summary(2)
        second["load"]["ttft_p50_seconds"] = None
        second["load"]["token_measurement_coverage"] = 0.5

        markdown = st.render_markdown(st.build_report([(1, summary(1)), (2, second)]))

        self.assertIn("# Throughput concurrency sweep", markdown)
        self.assertIn("**Model:** m", markdown)
        self.assertIn(
            "| 1 | 10.000 | 2.000 | 200.00 ms | 400.00 ms | 100.00 ms | 30.000 | 0 | 100.00% | 1.000× |",
            markdown,
        )
        self.assertIn(
            "| 2 | 20.000 | 4.000 | 400.00 ms | 800.00 ms | — | 60.000 | 0 | 50.00% | 2.000× |",
            markdown,
        )
        self.assertIn(
            "| 1 → 2 | 10.000 | 2.000× | 2.000× | 2.000× | 2.000× | — | 2.000× | 0 |", markdown
        )
        self.assertIn("No optimal concurrency is selected automatically", markdown)

    def test_cli_isolates_levels_forwards_options_and_writes_reports(self):
        commands = []

        def fake_run(command, check):
            self.assertTrue(check)
            commands.append(command)
            directory = Path(command[command.index("--output-dir") + 1])
            level = int(command[command.index("--concurrency") + 1])
            directory.mkdir(parents=True, exist_ok=True)
            value = summary(level, streaming="--streaming" in command)
            (directory / "throughput-summary-m.json").write_text(json.dumps(value), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "sweep"
            argv = [
                "sweep_throughput.py",
                "--model", "m",
                "--output-dir", str(root),
                "--concurrency", "2,1",
                "--streaming",
                "--resume",
                "--requests-per-length", "1",
            ]
            stdout = io.StringIO()
            with mock.patch("subprocess.run", side_effect=fake_run), mock.patch.object(sys, "argv", argv), mock.patch(
                "sys.stdout", stdout
            ):
                st.main()

            self.assertEqual(len(commands), 2)
            self.assertEqual(
                [Path(command[command.index("--output-dir") + 1]).name for command in commands],
                ["concurrency-1", "concurrency-2"],
            )
            for command, level in zip(commands, (1, 2)):
                self.assertIn("--streaming", command)
                self.assertIn("--resume", command)
                self.assertEqual(command[command.index("--concurrency") + 1], str(level))
            report = json.loads((root / "throughput-sweep.json").read_text(encoding="utf-8"))
            self.assertEqual([level["concurrency"] for level in report["levels"]], [1, 2])
            self.assertTrue(report["configuration"]["request_options"]["streaming"])
            self.assertEqual((root / "throughput-sweep.md").read_text(encoding="utf-8"), stdout.getvalue())

    def test_failed_level_stops_sweep_without_final_report(self):
        calls = []

        def fake_run(command, check):
            level = int(command[command.index("--concurrency") + 1])
            calls.append(level)
            if level == 2:
                raise subprocess.CalledProcessError(1, command)
            directory = Path(command[command.index("--output-dir") + 1])
            directory.mkdir(parents=True, exist_ok=True)
            (directory / "throughput-summary-m.json").write_text(json.dumps(summary(level)), encoding="utf-8")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            argv = ["sweep_throughput.py", "--model", "m", "--output-dir", str(root), "--concurrency", "1,2,4"]
            with mock.patch("subprocess.run", side_effect=fake_run), mock.patch.object(sys, "argv", argv):
                with self.assertRaisesRegex(SystemExit, "concurrency 2"):
                    st.main()
            self.assertEqual(calls, [1, 2])
            self.assertFalse((root / "throughput-sweep.json").exists())

    def test_load_only_sweep_preserves_absent_baselines_and_scaling(self):
        report = st.build_report([(1, summary(1, baseline=False)), (2, summary(2, baseline=False))])

        self.assertFalse(report["configuration"]["baseline_enabled"])
        self.assertTrue(all(level["baseline"] is None for level in report["levels"]))
        self.assertTrue(all(level["load_vs_baseline"] is None for level in report["levels"]))
        self.assertIn(
            "| 1 | 10.000 | 2.000 | 200.00 ms | 400.00 ms | 100.00 ms | 30.000 | 0 | 100.00% | — |",
            st.render_markdown(report),
        )

    def test_real_loopback_sweep_runs_two_isolated_load_only_levels(self):
        with tempfile.TemporaryDirectory() as tmp, running_server() as (server, url):
            root = Path(tmp)
            argv = [
                "sweep_throughput.py",
                "--model", "m",
                "--output-dir", str(root),
                "--concurrency", "1,2",
                "--base-url", url,
                "--prompt-chars", "64",
                "--requests-per-length", "1",
                "--max-tokens", "8",
                "--timeout", "1",
                "--retry-delay", "0",
                "--no-baseline",
            ]
            with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", io.StringIO()):
                st.main()
            report = json.loads((root / "throughput-sweep.json").read_text(encoding="utf-8"))

            self.assertEqual([level["concurrency"] for level in report["levels"]], [1, 2])
            self.assertTrue(all(level["load"]["successful"] == 1 for level in report["levels"]))
            self.assertTrue(all(level["baseline"] is None for level in report["levels"]))
            self.assertEqual(len(report["transitions"]), 1)
            self.assertEqual(len(server.requests), 2)
            self.assertTrue((root / "concurrency-1" / "throughput-fixtures.json").exists())
            self.assertTrue((root / "concurrency-2" / "throughput-fixtures.json").exists())


if __name__ == "__main__":
    unittest.main()
