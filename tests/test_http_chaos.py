"""End-to-end HTTP chaos tests on a real loopback socket, never an external network."""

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


CASE = {
    "id": "c1",
    "category": "arc_challenge",
    "expected": "A",
    "prompt": "q1",
    "max_tokens": 32,
}


def success_response():
    return {
        "choices": [{"message": {"content": "Answer: A."}, "finish_reason": "stop"}],
        "usage": {"completion_tokens": 3},
        "timings": {"predicted_per_second": 50.0},
    }


class ChaosServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, actions):
        super().__init__(("127.0.0.1", 0), ChaosHandler)
        self.actions = actions
        self.requests = []
        self.request_connections = []
        self.connection_count = 0
        self.lock = threading.Lock()

    def finish_request(self, request, client_address):
        with self.lock:
            self.connection_count += 1
        super().finish_request(request, client_address)

    def handle_error(self, request, client_address):
        if sys.exc_info()[0] is ConnectionResetError:
            return
        super().handle_error(request, client_address)


class ChaosHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404)
            return
        length = int(self.headers.get("Content-Length", "0"))
        payload = json.loads(self.rfile.read(length))
        with self.server.lock:
            index = len(self.server.requests)
            self.server.requests.append(payload)
            self.server.request_connections.append(self.server.connection_count)
            action = self.server.actions[min(index, len(self.server.actions) - 1)]
        if action.get("delay"):
            time.sleep(action["delay"])
        body = action.get("body", success_response())
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        try:
            self.send_response(action.get("status", 200))
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(action.get("content_length", len(body))))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        if action.get("drop"):
            self.close_connection = True

    def log_message(self, format, *args):
        pass


@contextmanager
def running_server(actions):
    server = ChaosServer(actions)
    thread = threading.Thread(target=lambda: server.serve_forever(poll_interval=0.01), daemon=True)
    thread.start()
    try:
        yield server, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        thread.join(timeout=2)
        server.server_close()


class HttpChaosTests(unittest.TestCase):
    def tearDown(self):
        for connection in qc._connections().values():
            connection.close()
        qc._connections().clear()

    def request(self, url, **kwargs):
        options = {"timeout": 1, "retry_delay": 0, **kwargs}
        return qc.request(url, "m", dict(CASE), **options)

    def test_keep_alive_reuses_one_connection_for_successful_requests(self):
        with running_server([{"body": success_response()}]) as (server, url):
            self.request(url)
            self.request(url)
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.request_connections, [1, 1])

    def test_http_500_retries_on_a_new_connection_then_succeeds(self):
        actions = [{"status": 500, "body": {"error": "boom"}}, {"body": success_response()}]
        with running_server(actions) as (server, url), mock.patch.object(qc.time, "sleep") as sleep:
            response = self.request(url, retry_delay=0.25)
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.request_connections, [1, 2])
        sleep.assert_called_once_with(0.25)

    def test_persistent_500_stops_after_three_attempts(self):
        with running_server([{"status": 500, "body": {"error": "boom"}}]) as (server, url), \
                mock.patch.object(qc.time, "sleep") as sleep:
            with self.assertRaisesRegex(RuntimeError, "inference request failed"):
                self.request(url, retry_delay=0.1)
        self.assertEqual(len(server.requests), 3)
        self.assertEqual(server.request_connections, [1, 2, 3])
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [0.1, 0.2])

    def test_slow_response_times_out_and_next_attempt_succeeds(self):
        actions = [{"delay": 0.3, "body": success_response()}, {"body": success_response()}]
        with running_server(actions) as (server, url):
            response = self.request(url, timeout=0.05)
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.request_connections, [1, 2])

    def test_connection_drop_mid_body_reconnects_and_succeeds(self):
        actions = [
            {"body": '{"choices":[', "content_length": 200, "drop": True},
            {"body": success_response()},
        ]
        with running_server(actions) as (server, url):
            response = self.request(url)
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(server.requests), 2)
        self.assertEqual(server.request_connections, [1, 2])

    def test_malformed_json_is_retried_then_succeeds(self):
        actions = [{"body": '{"choices":['}, {"body": success_response()}]
        with running_server(actions) as (server, url):
            response = self.request(url)
        self.assertEqual(response["choices"][0]["finish_reason"], "stop")
        self.assertEqual(len(server.requests), 2)

    def test_valid_json_without_choice_is_one_infrastructure_error(self):
        actions = [{"body": {"choices": []}}, {"body": success_response()}]
        with running_server(actions) as (server, url):
            record = qc._process_case(
                url,
                "m",
                dict(CASE),
                timeout=1,
                retry_delay=0,
                tolerate_errors=True,
                send_seed=True,
                send_reasoning_effort=True,
            )
        self.assertIn("no usable choice", record["error"])
        self.assertFalse(record["correct"])
        self.assertEqual(len(server.requests), 1, "a completed HTTP exchange is not a transport retry")

    def test_resume_truncates_torn_jsonl_and_requests_only_missing_case(self):
        second = {**CASE, "id": "c2", "prompt": "q2"}
        with tempfile.TemporaryDirectory() as tmp, running_server([{"body": success_response()}]) as (server, url):
            root = Path(tmp)
            qc.write_fixtures(root / "fixtures.json", [dict(CASE), second])
            completed = {
                "id": "c1",
                "category": "arc_challenge",
                "expected": "A",
                "parsed": "A",
                "correct": True,
                "content": "Answer: A.",
                "finish_reason": "stop",
                "truncated": False,
                "answer_empty": False,
                "usage": None,
                "timings": {},
                "elapsed_seconds": 0.1,
                "error": None,
            }
            results_path = root / "results-m.jsonl"
            results_path.write_text(
                json.dumps(completed) + '\n{"id":"c2","category":', encoding="utf-8"
            )
            argv = ["prog", "--model", "m", "--output-dir", str(root), "--base-url", url, "--resume"]
            with mock.patch.object(sys, "argv", argv), mock.patch("sys.stdout", io.StringIO()):
                qc.main(lambda: self.fail("existing fixtures must be reused"), timeout=1, retry_delay=0,
                        tolerate_errors=True, description="chaos test")
            records = [json.loads(line) for line in results_path.read_text(encoding="utf-8").splitlines()]
            summary = json.loads((root / "summary-m.json").read_text(encoding="utf-8"))
        self.assertEqual([record["id"] for record in records], ["c1", "c2"])
        self.assertEqual((summary["total"], summary["correct"]), (2, 2))
        prompts = [request["messages"][1]["content"] for request in server.requests]
        self.assertEqual(prompts, ["q2"])


if __name__ == "__main__":
    unittest.main()
