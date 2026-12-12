"""Real loopback SSE regressions for streaming throughput telemetry."""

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


def data_event(value):
    return f"data: {json.dumps(value)}\n\n"


def sse_body(action):
    if action.get("multiline"):
        return (
            b": comment before a multiline event\n\n"
            b'data: {"choices":[\n'
            b'data: {"delta":{"content":"A"},"finish_reason":null}]}\n\n'
            b'data: {"choices":[{"delta":{},"finish_reason":"stop"}]}\n\n'
            b'data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":1}}\n\n'
            b"data: [DONE]\n\n"
        )
    if action.get("malformed"):
        return b"data: {not valid json}\n\ndata: [DONE]\n\n"
    chunks = [": stream comment\n\n"]
    reasoning = action.get("reasoning", True)
    content = action.get("content", ("Hel", "lo"))
    if reasoning:
        chunks.append(data_event({"choices": [{"delta": {"reasoning_content": "thinking"}}]}))
    for part in content:
        chunks.append(data_event({"choices": [{"delta": {"content": part}, "finish_reason": None}]}))
    chunks.append(data_event({"choices": [{"delta": {}, "finish_reason": "stop"}]}))
    if action.get("usage", True):
        chunks.append(
            data_event(
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 4, "completion_tokens": max(1, len(content))},
                    "timings": {"predicted_per_second": 30.0, "prompt_ms": 4.0},
                }
            )
        )
    if not action.get("missing_done"):
        chunks.append("data: [DONE]\n\n")
    return "".join(chunks).encode()


class SSEServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, actions, delay):
        super().__init__(("127.0.0.1", 0), SSEHandler)
        self.actions = actions
        self.delay = delay
        self.requests = []
        self.request_connections = []
        self.connection_count = 0
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def finish_request(self, request, client_address):
        with self.lock:
            self.connection_count += 1
        super().finish_request(request, client_address)

    def handle_error(self, request, client_address):
        if sys.exc_info()[0] is ConnectionResetError:
            return
        super().handle_error(request, client_address)


class SSEHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        with self.server.lock:
            index = len(self.server.requests)
            self.server.requests.append(payload)
            self.server.request_connections.append(self.server.connection_count)
            action = self.server.actions[min(index, len(self.server.actions) - 1)]
            self.server.active += 1
            self.server.max_active = max(self.server.max_active, self.server.active)
        try:
            status = action.get("status", 200)
            body = json.dumps({"error": "boom"}).encode() if status >= 400 else sse_body(action)
            self.send_response(status)
            self.send_header("Content-Type", "text/event-stream" if status < 400 else "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                for chunk in body.split(b"\n\n"):
                    if not chunk:
                        continue
                    self.wfile.write(chunk + b"\n\n")
                    self.wfile.flush()
                    time.sleep(self.server.delay)
            except (BrokenPipeError, ConnectionResetError):
                pass
        finally:
            with self.server.lock:
                self.server.active -= 1

    def log_message(self, format, *args):
        pass


@contextmanager
def running_server(actions=None, delay=0.005):
    server = SSEServer(actions or [{}], delay)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


def invoke(root, url, *, streaming=True, extra=()):
    argv = [
        "test_throughput_1.py",
        "--model", "m",
        "--output-dir", str(root),
        "--base-url", url,
        "--prompt-chars", "64",
        "--requests-per-length", "1",
        "--max-tokens", "8",
        "--concurrency", "2",
        "--timeout", "1",
        "--retry-delay", "0",
        "--no-baseline",
        *(("--streaming",) if streaming else ()),
        *extra,
    ]
    with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", io.StringIO()):
        tc.main()


class StreamingThroughputTests(unittest.TestCase):
    def tearDown(self):
        for connection in qc._connections().values():
            connection.close()
        qc._connections().clear()

    def test_streaming_cli_measures_ttfb_ttft_delta_gaps_and_wall_decode(self):
        with tempfile.TemporaryDirectory() as tmp, running_server() as (server, url):
            root = Path(tmp)
            invoke(root, url)
            records = [json.loads(line) for line in (root / "throughput-m.jsonl").read_text().splitlines()]
            summary = json.loads((root / "throughput-summary-m.json").read_text())
        self.assertEqual(len(records), 1)
        record = records[0]
        self.assertIsNone(record["error"])
        self.assertTrue(record["streaming"])
        self.assertEqual((record["content_deltas"], record["reasoning_deltas"]), (2, 1))
        self.assertLessEqual(record["ttfb_seconds"], record["ttft_seconds"])
        self.assertGreater(record["wall_decode_tps"], 0)
        self.assertIsNotNone(record["content_delta_gap_p50_seconds"])
        self.assertNotIn("content", record)
        self.assertEqual(summary["load"]["streaming_requests"], 1)
        self.assertIsNotNone(summary["load"]["ttfb_p50_seconds"])
        self.assertIsNotNone(summary["load"]["ttft_p95_seconds"])
        self.assertIsNotNone(summary["load"]["wall_decode_tps_p50"])
        self.assertTrue(all(request["stream"] for request in server.requests))
        self.assertEqual(server.requests[0]["stream_options"], {"include_usage": True})

    def test_missing_stream_usage_leaves_token_rates_null_but_keeps_ttft(self):
        with tempfile.TemporaryDirectory() as tmp, running_server([{"usage": False}]) as (server, url):
            root = Path(tmp)
            invoke(root, url)
            record = json.loads((root / "throughput-m.jsonl").read_text().strip())
            summary = json.loads((root / "throughput-summary-m.json").read_text())
        self.assertIsNone(record["error"])
        self.assertIsNotNone(record["ttft_seconds"])
        self.assertIsNone(record["completion_tokens"])
        self.assertIsNone(record["wall_decode_tps"])
        self.assertIsNone(summary["load"]["aggregate_output_tps"])
        self.assertIsNone(summary["load"]["wall_decode_tps_p50"])

    def test_reasoning_only_stream_succeeds_without_inventing_content_ttft(self):
        with tempfile.TemporaryDirectory() as tmp, running_server([{"content": ()}]) as (server, url):
            root = Path(tmp)
            invoke(root, url)
            record = json.loads((root / "throughput-m.jsonl").read_text().strip())
        self.assertIsNone(record["error"])
        self.assertEqual((record["content_deltas"], record["reasoning_deltas"]), (0, 1))
        self.assertIsNotNone(record["ttfb_seconds"])
        self.assertIsNone(record["ttft_seconds"])
        self.assertGreater(record["wall_decode_tps"], 0)
        self.assertIsNone(record["content_delta_gap_p50_seconds"])

    def test_malformed_sse_json_is_retried_on_a_new_connection(self):
        with tempfile.TemporaryDirectory() as tmp, running_server([{"malformed": True}, {}]) as (server, url):
            root = Path(tmp)
            invoke(root, url)
            record = json.loads((root / "throughput-m.jsonl").read_text().strip())
        self.assertIsNone(record["error"])
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.request_connections, [1, 2])

    def test_stream_without_done_is_retried_on_a_new_connection(self):
        with tempfile.TemporaryDirectory() as tmp, running_server([{"missing_done": True}, {}]) as (server, url):
            root = Path(tmp)
            invoke(root, url)
            record = json.loads((root / "throughput-m.jsonl").read_text().strip())
        self.assertIsNone(record["error"])
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.request_connections, [1, 2])

    def test_multiline_sse_data_and_comments_are_supported(self):
        with tempfile.TemporaryDirectory() as tmp, running_server([{"multiline": True}]) as (server, url):
            root = Path(tmp)
            invoke(root, url)
            record = json.loads((root / "throughput-m.jsonl").read_text().strip())
        self.assertIsNone(record["error"])
        self.assertEqual(record["content_deltas"], 1)
        self.assertEqual(record["completion_tokens"], 1.0)

    def test_resume_rejects_switching_between_streaming_and_non_streaming(self):
        with tempfile.TemporaryDirectory() as tmp, running_server() as (server, url):
            root = Path(tmp)
            invoke(root, url)
            before = len(server.requests)
            with self.assertRaisesRegex(SystemExit, "different workload or request options"):
                invoke(root, url, streaming=False, extra=("--resume",))
        self.assertEqual(len(server.requests), before)

    def test_streaming_http_500_reconnects_and_succeeds(self):
        with tempfile.TemporaryDirectory() as tmp, running_server([{"status": 500}, {}]) as (server, url):
            root = Path(tmp)
            invoke(root, url)
            record = json.loads((root / "throughput-m.jsonl").read_text().strip())
        self.assertIsNone(record["error"])
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.request_connections, [1, 2])


if __name__ == "__main__":
    unittest.main()
