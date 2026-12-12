"""Offline regressions for the unscored baseline/load throughput profile."""

import io
import json
import sys
import tempfile
import threading
import time
import unittest
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import quality_common as qc
import throughput_common as tc


class LoadServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, *, delay=0.02, empty_choices=False):
        super().__init__(("127.0.0.1", 0), LoadHandler)
        self.delay = delay
        self.empty_choices = empty_choices
        self.requests = []
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()


class LoadHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        with self.server.lock:
            self.server.requests.append(payload)
            self.server.active += 1
            self.server.max_active = max(self.server.max_active, self.server.active)
        try:
            time.sleep(self.server.delay)
            choices = [] if self.server.empty_choices else [
                {"message": {"content": "load response"}, "finish_reason": "stop"}
            ]
            body = json.dumps(
                {
                    "choices": choices,
                    "usage": {"prompt_tokens": 16, "completion_tokens": 8},
                    "timings": {"predicted_per_second": 40.0, "prompt_ms": 5.0},
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        finally:
            with self.server.lock:
                self.server.active -= 1

    def log_message(self, format, *args):
        pass


@contextmanager
def running_server(**kwargs):
    server = LoadServer(**kwargs)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def invoke(root, url, *, concurrency=2, extra=()):
    argv = [
        "test_throughput_1.py",
        "--model", "m",
        "--output-dir", str(root),
        "--base-url", url,
        "--prompt-chars", "64",
        "--requests-per-length", "2",
        "--max-tokens", "8",
        "--concurrency", str(concurrency),
        "--timeout", "1",
        "--retry-delay", "0",
        *extra,
    ]
    with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", io.StringIO()):
        tc.main()


class ThroughputTests(unittest.TestCase):
    def tearDown(self):
        for connection in qc._connections().values():
            connection.close()
        qc._connections().clear()

    def test_fixtures_are_deterministic_unique_and_exact_length(self):
        first = tc.make_cases((32, 64), requests_per_length=2, max_tokens=16)
        second = tc.make_cases((32, 64), requests_per_length=2, max_tokens=16)
        self.assertEqual(first, second)
        self.assertEqual(len(first), 4)
        self.assertEqual(len({case["id"] for case in first}), 4)
        self.assertTrue(all(len(case["prompt"]) == case["prompt_chars"] for case in first))
        self.assertTrue(all(case["max_tokens"] == 16 for case in first))

    def test_phase_summary_separates_wall_tokens_latency_and_backend_metrics(self):
        records = [
            {
                "error": None,
                "elapsed_seconds": 1.0,
                "phase_elapsed_seconds": 1.0,
                "queue_delay_seconds": 0.0,
                "completion_tokens": 10,
                "finish_reason": "stop",
                "timings": {"predicted_per_second": 20.0, "prompt_ms": 100.0},
            },
            {
                "error": None,
                "elapsed_seconds": 3.0,
                "phase_elapsed_seconds": 3.0,
                "queue_delay_seconds": 1.0,
                "completion_tokens": 30,
                "finish_reason": "length",
                "timings": {"predicted_per_second": 40.0, "prompt_ms": 300.0},
            },
            {
                "error": "boom",
                "elapsed_seconds": 2.0,
                "phase_elapsed_seconds": 4.0,
                "queue_delay_seconds": 2.0,
                "completion_tokens": None,
                "finish_reason": None,
                "timings": {},
            },
        ]
        summary = tc.summarize_phase(records)
        self.assertEqual((summary["requests"], summary["successful"], summary["errors"]), (3, 2, 1))
        self.assertEqual(summary["truncated"], 1)
        self.assertEqual(summary["wall_seconds"], 4.0)
        self.assertEqual(summary["request_throughput_per_second"], 0.5)
        self.assertEqual(summary["aggregate_output_tps"], 10.0)
        self.assertEqual(summary["latency_p50_seconds"], 2.0)
        self.assertAlmostEqual(summary["latency_p95_seconds"], 2.9)
        self.assertEqual(summary["backend_decode_tps_p50"], 30.0)
        self.assertEqual(summary["backend_prompt_ms_p50"], 200.0)
        records[1]["completion_tokens"] = None
        partial = tc.summarize_phase(records)
        self.assertIsNone(partial["aggregate_output_tps"])
        self.assertEqual(partial["token_measurement_coverage"], 0.5)
        self.assertEqual(partial["measured_completion_tokens"], 10.0)

    def test_load_comparison_reports_scaling_and_decode_degradation(self):
        baseline = {
            "aggregate_output_tps": 10.0,
            "latency_p50_seconds": 1.0,
            "backend_decode_tps_p50": 40.0,
        }
        load = {
            "aggregate_output_tps": 40.0,
            "latency_p50_seconds": 2.0,
            "backend_decode_tps_p50": 20.0,
        }
        comparison = tc.compare_phases(baseline, load)
        self.assertEqual(comparison["aggregate_output_tps_ratio"], 4.0)
        self.assertEqual(comparison["latency_p50_ratio"], 2.0)
        self.assertEqual(comparison["backend_decode_tps_ratio"], 0.5)
        self.assertEqual(comparison["backend_decode_degradation_percent"], 50.0)

    def test_cli_runs_baseline_and_real_parallel_load_without_saving_answers(self):
        with tempfile.TemporaryDirectory() as tmp, running_server() as (server, url):
            root = Path(tmp)
            invoke(root, url)
            records = [json.loads(line) for line in (root / "throughput-m.jsonl").read_text().splitlines()]
            summary = json.loads((root / "throughput-summary-m.json").read_text())
            self.assertTrue((root / "throughput-fixtures.json").exists())
        self.assertEqual(len(records), 4)
        phase_counts = [sum(record["phase"] == phase for record in records) for phase in ("baseline", "load")]
        self.assertEqual(phase_counts, [2, 2])
        self.assertEqual(server.max_active, 2)
        self.assertTrue(all("content" not in record for record in records))
        self.assertEqual((summary["baseline"]["successful"], summary["load"]["successful"]), (2, 2))
        self.assertIsNotNone(summary["load_vs_baseline"]["aggregate_output_tps_ratio"])

    def test_resume_truncates_torn_line_and_requests_only_missing_case(self):
        with tempfile.TemporaryDirectory() as tmp, running_server() as (server, url):
            root = Path(tmp)
            invoke(root, url)
            path = root / "throughput-m.jsonl"
            lines = path.read_text(encoding="utf-8").splitlines()
            removed = json.loads(lines[-1])
            path.write_text("\n".join(lines[:-1]) + '\n{"case_id":"torn",', encoding="utf-8")
            before = len(server.requests)
            invoke(root, url, extra=("--resume",))
            records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
            summary = json.loads((root / "throughput-summary-m.json").read_text())
        self.assertEqual(len(server.requests) - before, 1)
        self.assertEqual(len(records), 4)
        self.assertIn(removed["id"], {record["id"] for record in records})
        self.assertEqual((summary["baseline"]["requests"], summary["load"]["requests"]), (2, 2))

    def test_resume_rejects_changed_concurrency_before_sending_requests(self):
        with tempfile.TemporaryDirectory() as tmp, running_server() as (server, url):
            root = Path(tmp)
            invoke(root, url)
            before = len(server.requests)
            with self.assertRaisesRegex(SystemExit, "different workload or request options"):
                invoke(root, url, concurrency=3, extra=("--resume",))
        self.assertEqual(len(server.requests), before)

    def test_no_baseline_writes_only_the_load_phase(self):
        with tempfile.TemporaryDirectory() as tmp, running_server() as (server, url):
            root = Path(tmp)
            invoke(root, url, extra=("--no-baseline",))
            records = [json.loads(line) for line in (root / "throughput-m.jsonl").read_text().splitlines()]
            summary = json.loads((root / "throughput-summary-m.json").read_text())
        self.assertEqual({record["phase"] for record in records}, {"load"})
        self.assertEqual(len(server.requests), 2)
        self.assertIsNone(summary["baseline"])
        self.assertIsNone(summary["load_vs_baseline"]["backend_decode_tps_ratio"])

    def test_completed_but_unusable_response_is_an_error_not_a_token_measurement(self):
        with tempfile.TemporaryDirectory() as tmp, running_server(empty_choices=True) as (server, url):
            root = Path(tmp)
            invoke(root, url)
            summary = json.loads((root / "throughput-summary-m.json").read_text())
        self.assertEqual(len(server.requests), 4)
        self.assertEqual((summary["baseline"]["errors"], summary["load"]["errors"]), (2, 2))
        self.assertIsNone(summary["load"]["aggregate_output_tps"])
        self.assertEqual(summary["load"]["measured_completion_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
