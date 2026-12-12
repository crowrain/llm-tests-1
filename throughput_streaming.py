"""Streaming HTTP transport for the unscored throughput profile.

Only telemetry is returned: generated content and reasoning are inspected for timing
but never retained. The parser follows SSE data framing and requires a final [DONE].
"""

from __future__ import annotations

import http.client
import json
import math
import time
import urllib.parse
from typing import Any

import quality_common as qc


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _completion_tokens(usage: dict[str, Any]) -> float | None:
    value = usage.get("completion_tokens")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _payload(model: str, case: dict[str, Any], send_seed: bool, send_reasoning_effort: bool) -> bytes:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": qc.SYSTEM},
            {"role": "user", "content": case["prompt"]},
        ],
        "temperature": 0,
        "top_p": 1,
        "max_completion_tokens": case["max_tokens"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if send_seed:
        payload["seed"] = 20260926
    if send_reasoning_effort:
        payload["reasoning_effort"] = "medium"
    return json.dumps(payload).encode()


def _consume_sse(response: http.client.HTTPResponse, request_started: float, ttfb: float) -> dict[str, Any]:
    data_lines: list[str] = []
    content_arrivals: list[float] = []
    first_output = None
    reasoning_deltas = 0
    finish_reason = None
    saw_choice = False
    done = False
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    while True:
        raw = response.readline()
        if not raw:
            break
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if not data_lines:
                continue
            data = "\n".join(data_lines)
            data_lines = []
        elif line.startswith("data:"):
            data_lines.append(line[5:].removeprefix(" "))
            continue
        else:
            # Comments and event/id/retry fields do not carry completion content.
            continue
        if data == "[DONE]":
            done = True
            continue
        event = json.loads(data)
        if not isinstance(event, dict):
            raise ValueError("SSE data is not a JSON object")
        event_usage = event.get("usage")
        if isinstance(event_usage, dict):
            usage = event_usage
        event_timings = event.get("timings")
        if isinstance(event_timings, dict):
            timings.update(event_timings)
        choices = event.get("choices")
        if not isinstance(choices, list) or not choices:
            continue
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ValueError("SSE choice is not an object")
        saw_choice = True
        delta = choice.get("delta", {})
        if not isinstance(delta, dict):
            raise ValueError("SSE delta is not an object")
        content = delta.get("content")
        if content is not None and not isinstance(content, str):
            raise ValueError("SSE content delta is not a string")
        reasoning = delta.get("reasoning_content")
        if reasoning is None:
            reasoning = delta.get("reasoning")
        if reasoning is not None and not isinstance(reasoning, str):
            raise ValueError("SSE reasoning delta is not a string")
        if content or reasoning:
            arrived = time.monotonic()
            if first_output is None:
                first_output = arrived
            if content:
                content_arrivals.append(arrived)
            if reasoning:
                reasoning_deltas += 1
        if choice.get("finish_reason") is not None:
            finish_reason = choice["finish_reason"]
    if not done:
        raise ValueError("stream ended without [DONE]")
    if not saw_choice:
        raise ValueError("no usable choice in completion stream")
    finished = time.monotonic()
    gaps = [current - previous for previous, current in zip(content_arrivals, content_arrivals[1:])]
    first_content = content_arrivals[0] if content_arrivals else None
    # All output tokens, including reasoning, share the generation interval that starts at
    # the first output delta. Content TTFT remains a separate user-visible latency metric.
    decode_wall = finished - first_output if first_output is not None else None
    completion_tokens = _completion_tokens(usage)
    wall_decode = (
        completion_tokens / decode_wall
        if completion_tokens is not None and decode_wall is not None and decode_wall > 0
        else None
    )
    return {
        "choices": [{"finish_reason": finish_reason}],
        "usage": usage or None,
        "timings": timings,
        "stream_metrics": {
            "ttfb_seconds": ttfb - request_started,
            "ttft_seconds": first_content - request_started if first_content is not None else None,
            "decode_wall_seconds": decode_wall,
            "wall_decode_tps": wall_decode,
            "content_deltas": len(content_arrivals),
            "reasoning_deltas": reasoning_deltas,
            "content_delta_gap_p50_seconds": _percentile(gaps, 0.50),
            "content_delta_gap_p95_seconds": _percentile(gaps, 0.95),
        },
    }


def _post_stream(
    url: str,
    data: bytes,
    *,
    timeout: float,
    api_key: str | None,
) -> dict[str, Any]:
    parts = urllib.parse.urlsplit(url)
    key = (parts.scheme, parts.hostname, parts.port)
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    conn = qc._connections().get(key)
    if conn is None:
        if parts.scheme == "https":
            conn = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout)
        else:
            conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
        qc._connections()[key] = conn
    if conn.sock is None:
        conn.timeout = timeout
    else:
        conn.sock.settimeout(timeout)
    headers = {"Content-Type": "application/json", "Accept": "text/event-stream"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request_started = time.monotonic()
    try:
        conn.request("POST", path, body=data, headers=headers)
        response = conn.getresponse()
        ttfb = time.monotonic()
        if response.status >= 400:
            body = response.read()
            raise RuntimeError(f"HTTP {response.status} from {url}: {body[:500]!r}")
        result = _consume_sse(response, request_started, ttfb)
        # The parser normally reaches EOF; consume any padding after [DONE] before reuse.
        response.read()
        return result
    except Exception:
        qc._connections().pop(key, None)
        conn.close()
        raise


def request(
    base_url: str,
    model: str,
    case: dict[str, Any],
    *,
    timeout: float,
    retry_delay: float,
    send_seed: bool,
    send_reasoning_effort: bool,
    api_key: str | None,
) -> dict[str, Any]:
    """POST one streaming completion with the shared three-attempt retry policy."""
    data = _payload(model, case, send_seed, send_reasoning_effort)
    error: Exception | None = None
    for attempt in range(3):
        try:
            return _post_stream(
                f"{base_url.rstrip('/')}/v1/chat/completions",
                data,
                timeout=timeout,
                api_key=api_key,
            )
        except Exception as exc:
            error = exc
            if attempt == 2:
                raise RuntimeError(f"inference stream failed: {error}") from exc
            time.sleep(retry_delay * (attempt + 1))
    raise AssertionError("unreachable")
