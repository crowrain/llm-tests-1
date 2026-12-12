#!/usr/bin/env python3
"""Shared logic for the llm-tests-1 quality harnesses.

Dataset fetching, answer extraction, scoring, the HTTP layer and summary
reporting live here so the two entry points (express and expanded) stay thin
and cannot drift apart. They differ only in which cases they select, their
timeout/retry budget, and whether a failed request aborts the run.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import json
import math
import os
import re
import statistics
import threading
import time
import urllib.parse
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, TextIO


API_BASE = "https://datasets-server.huggingface.co/rows"
SYSTEM = (
    "Follow the user instruction exactly. Think carefully, then give a concise final answer. "
    "Do not mention this evaluation."
)

INSTRUCTION_CASES: list[dict[str, Any]] = [
    {
        "id": "if_01",
        "prompt": (
            "Return only valid JSON, with no Markdown: an object whose keys are `largest`, "
            "`smallest`, and `sum`, for the integers [17, -4, 29, 0]."
        ),
        "expected": {"largest": 29, "smallest": -4, "sum": 42},
    },
    {
        "id": "if_02",
        "prompt": (
            "Return only valid JSON, with no Markdown: sort these strings by length ascending and "
            "then alphabetically: [\"pear\", \"fig\", \"apple\", \"plum\"]. Use key `ordered`."
        ),
        "expected": {"ordered": ["fig", "pear", "plum", "apple"]},
    },
    {
        "id": "if_03",
        "prompt": (
            "Return only valid JSON, with no Markdown: from [3, 3, 7, 2, 7, 7, 5], return the "
            "distinct values in first-appearance order under key `values` and their count under key "
            "`count`."
        ),
        "expected": {"values": [3, 7, 2, 5], "count": 4},
    },
    {
        "id": "if_04",
        "prompt": (
            "Return only valid JSON, with no Markdown: convert 2 hours, 17 minutes, and 9 seconds to "
            "seconds. Use exactly one numeric key named `seconds`."
        ),
        "expected": {"seconds": 8229},
    },
    {
        "id": "if_05",
        "prompt": (
            "Return only valid JSON, with no Markdown: extract the unique uppercase letters from "
            "`aBcdEFBaG`, sorted alphabetically, under key `letters`."
        ),
        "expected": {"letters": ["B", "E", "F", "G"]},
    },
    {
        "id": "if_06",
        "prompt": (
            "Return only valid JSON, with no Markdown: a rectangle has width 13 and height 8. Return "
            "its area and perimeter with exactly the keys `area` and `perimeter`."
        ),
        "expected": {"area": 104, "perimeter": 42},
    },
    {
        "id": "if_07",
        "prompt": (
            "Return only valid JSON, with no Markdown: for the word `mississippi`, count each "
            "character. Use an object under key `counts` with keys m, i, s, p."
        ),
        "expected": {"counts": {"m": 1, "i": 4, "s": 4, "p": 2}},
    },
    {
        "id": "if_08",
        "prompt": (
            "Return only valid JSON, with no Markdown: calculate the median and arithmetic mean of "
            "[2, 5, 9, 12]. Use exactly keys `median` and `mean`."
        ),
        "expected": {"median": 7, "mean": 7},
    },
    {
        "id": "if_09",
        "prompt": (
            "Return only valid JSON, with no Markdown: a price of 250 is discounted by 12% and then "
            "taxed by 10%. Return the final price under key `final_price`."
        ),
        "expected": {"final_price": 242},
    },
    {
        "id": "if_10",
        "prompt": (
            "Return only valid JSON, with no Markdown: reverse the words in `red green blue yellow` "
            "and return them as an array under key `words`."
        ),
        "expected": {"words": ["yellow", "blue", "green", "red"]},
    },
    {
        "id": "if_11",
        "prompt": (
            "Return only valid JSON, with no Markdown: list the prime numbers from 10 through 25 "
            "inclusive under key `primes`."
        ),
        "expected": {"primes": [11, 13, 17, 19, 23]},
    },
    {
        "id": "if_12",
        "prompt": (
            "Return only valid JSON, with no Markdown: convert the Roman numeral XLIV to an integer "
            "under key `value`."
        ),
        "expected": {"value": 44},
    },
]


# --- Dataset fetching -------------------------------------------------------


def fetch_rows(dataset: str, config: str, split: str, offset: int, length: int) -> list[dict[str, Any]]:
    query = urllib.parse.urlencode(
        {"dataset": dataset, "config": config, "split": split, "offset": offset, "length": length}
    )
    last_error: Exception | None = None
    for attempt in range(6):
        try:
            with urllib.request.urlopen(f"{API_BASE}?{query}", timeout=45) as response:
                return [item["row"] for item in json.load(response)["rows"]]
        except Exception as error:
            last_error = error
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"dataset request failed after retries: {last_error}")


def get_rows(dataset: str, config: str, split: str, offsets: list[int]) -> list[dict[str, Any]]:
    chunks: dict[int, list[dict[str, Any]]] = {}
    for start in sorted({offset // 100 * 100 for offset in offsets}):
        chunks[start] = fetch_rows(dataset, config, split, start, 100)
    return [chunks[offset // 100 * 100][offset % 100] for offset in offsets]


# --- Case construction ------------------------------------------------------

# Both profiles ask the same questions, so the wording lives here rather than in each entry
# point. Duplicated, an edit to one copy would move that profile's cases and leave the
# other's alone -- the two harnesses would quietly stop being comparable while every test
# still passed. The suffixes are also what the scorers look for, so they are one fact.
GSM8K_INSTRUCTION = "\n\nEnd the final answer with `#### <number>`."
CHOICE_INSTRUCTION = "\n\nChoose one option. End with `Answer: X`."


def gsm8k_prompt(question: str) -> str:
    """Ask a GSM8K question, requesting the `#### n` marker the scorer prefers."""
    return question + GSM8K_INSTRUCTION


def gsm8k_expected(answer: str) -> str:
    """GSM8K ships its reference answer as worked steps followed by `#### n`."""
    return answer.rsplit("####", 1)[-1].strip()


def letter_labels(count: int) -> list[str]:
    """A, B, C, ... for datasets that ship choices as a bare list (MMLU)."""
    return [chr(65 + index) for index in range(count)]


def choice_prompt(question: str, labels: list[str], texts: list[str]) -> str:
    """Render a multiple-choice question with its options, one `label. text` per line."""
    rendered = "\n".join(f"{label}. {text}" for label, text in zip(labels, texts))
    return question + "\n\n" + rendered + CHOICE_INSTRUCTION


# --- Answer extraction ------------------------------------------------------

# Some builds do not split reasoning into `reasoning_content` and instead close it inline
# with a model-specific tag: `</think>`, `</ifm|think>`, `</ifm|think_fast>`.
THINK_CLOSE = re.compile(r"</[^<>]*think[^<>]*>", re.I)
THINK_OPEN = re.compile(r"<[^<>/]*think[^<>]*>", re.I)
FENCE = re.compile(r"```[a-zA-Z0-9_+-]*[ \t]*\n?|\n?```")
# Markdown emphasis and backticks routinely wrap the value a model was told to end with
# ("Answer: **A**", "Key: `K...`"). They carry no meaning here, so every marker-based pattern
# tolerates them on either side of the value; without that the answer reads as absent.
EMPHASIS = r"""[\s*_`"']*"""
# ARC/MMLU answer keys are letters in most rows and digits in some, so accept both. A trailing
# sentence period is common ("Answer: A.") and must not disqualify the match.
ANSWER_CHOICE = re.compile(
    rf"(?:answer|option)\s*(?:is\s*)?[:\-]?\s*{EMPHASIS}\(?([A-E]|[1-5])\)?{EMPHASIS}\.?(?!\w)", re.I
)
# The colon is required on purpose: archive records read "storage label K...;" with no colon,
# so it is what separates the model's own answer line from a record it merely echoed back.
NEEDLE_KEY = re.compile(rf"(?:key|label)\s*:\s*{EMPHASIS}(K\d{{8}}Z)", re.I)
ANY_NEEDLE_KEY = re.compile(r"K\d{8}Z", re.I)
MULTI_NEEDLE_MARKER = re.compile(r"(?:keys|labels)\s*:", re.I)
# Tried in order: the requested `#### n` marker, then an explicitly stated answer, then any
# trailing number. Each fallback is looser, so a marked answer always beats a stray digit.
GSM_PATTERNS = (
    re.compile(r"####\s*([-+]?[$\d,.]+(?:/\d+)?)"),
    re.compile(r"(?:answer|total)\s*(?:is|:)\s*\$?\s*([-+]?[\d,.]+(?:/\d+)?)", re.I),
    # The lookahead forces at least one digit into the match. Without it the character class
    # also matches a punctuation-only token — the "." closing "**42**." — which, being the
    # last match, won and discarded the real number, scoring a right answer as no answer.
    # Underscore wrappers are consumed outside the capture so "__42__" is Markdown emphasis,
    # while "variable_42" remains an identifier rather than a trailing numeric answer.
    re.compile(r"(?<![\w.])_*([-+]?(?=[$,.]*\d)[$\d,.]+(?:/\d+)?)_*(?![\w.])"),
)


def strip_reasoning(text: str) -> str:
    """Drop chain-of-thought the model emitted into `content` and keep the answer after it."""
    closes = list(THINK_CLOSE.finditer(text))
    if closes:
        return text[closes[-1].end() :]
    if THINK_OPEN.search(text):
        # Thinking opened and never closed: the answer was never reached.
        return ""
    return text


def iter_balanced_objects(text: str) -> list[str]:
    """Return every brace-balanced `{...}` span, ignoring braces inside string literals."""
    spans: list[str] = []
    depth = 0
    start = -1
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0:
                spans.append(text[start : index + 1])
    return spans


def parse_json_answer(text: str) -> Any:
    """Return the last brace-balanced JSON object in `text`.

    Scanning for balance and taking the newest candidate keeps a JSON snippet quoted inside
    the reasoning ("Provide {...}") from being glued onto the real answer, which a plain
    first-`{`-to-last-`}` slice would do.
    """
    text = FENCE.sub("", strip_reasoning(text)).strip()
    for candidate in reversed(iter_balanced_objects(text)):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue
    return json.loads(text)


def normalize_number(value: str) -> str:
    return value.replace(",", "").replace("$", "").strip().rstrip(".")


def numbers_equal(actual: str, expected: str) -> bool:
    """Compare numerically so `6.00` matches `6` and `1/2` matches `0.5`."""
    if actual == expected:
        return True
    try:
        return Fraction(actual) == Fraction(expected)
    except (ValueError, ZeroDivisionError):
        return False


# A JSON answer that carries a number as a string ({"seconds": "8229"}) is still the right
# value, so numeric strings are converted before comparing.
_INT_RE = re.compile(r"[-+]?\d+")
_FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[eE][-+]?\d+)?")


def normalize_json_values(value: Any) -> Any:
    """Recursively convert numeric strings to numbers so `42` and `"42"` compare equal."""
    if isinstance(value, str):
        text = value.strip()
        if _INT_RE.fullmatch(text):
            return int(text)
        if _FLOAT_RE.fullmatch(text):
            return float(text)
        return value
    if isinstance(value, list):
        return [normalize_json_values(item) for item in value]
    if isinstance(value, dict):
        return {key: normalize_json_values(item) for key, item in value.items()}
    return value


# --- Scoring -----------------------------------------------------------------


def json_values_equal(actual: Any, expected: Any) -> bool:
    """Compare JSON values without Python's bool/int equivalence or numeric-string coercion."""
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            json_values_equal(left, right) for left, right in zip(actual, expected)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            json_values_equal(actual[key], expected[key]) for key in actual
        )
    return type(actual) is type(expected) and actual == expected


def json_type_matches(value: Any, type_name: str) -> bool:
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool) or (
            isinstance(value, float) and value.is_integer()
        )
    if type_name == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_name == "null":
        return value is None
    return False


def validate_json_schema(value: Any, schema: dict[str, Any]) -> bool:
    """Validate the deterministic JSON Schema subset used by the capability fixtures."""
    if not schema:
        return True
    type_name = schema.get("type")
    if type_name is not None and not json_type_matches(value, type_name):
        return False
    if "enum" in schema and not any(json_values_equal(value, candidate) for candidate in schema["enum"]):
        return False
    if isinstance(value, dict):
        if any(key not in value for key in schema.get("required", [])):
            return False
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False and any(key not in properties for key in value):
            return False
        if any(key in value and not validate_json_schema(value[key], item) for key, item in properties.items()):
            return False
    if isinstance(value, list) and "items" in schema:
        if any(not validate_json_schema(item, schema["items"]) for item in value):
            return False
    return True


def score_tool_call(case: dict[str, Any], tool_calls: Any) -> tuple[bool, str | None]:
    """Require exactly one call with the expected name, arguments and schema-valid types."""
    if not isinstance(tool_calls, list) or len(tool_calls) != 1 or not isinstance(tool_calls[0], dict):
        return False, None
    function = tool_calls[0].get("function")
    if not isinstance(function, dict):
        return False, None
    name = function.get("name")
    raw_arguments = function.get("arguments")
    if not isinstance(name, str) or not isinstance(raw_arguments, (str, dict)):
        return False, None
    try:
        arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
    except (json.JSONDecodeError, TypeError):
        return False, None
    if not isinstance(arguments, dict):
        return False, None
    parsed = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False, sort_keys=True)
    definition = next(
        (
            tool.get("function", {})
            for tool in case.get("tools", [])
            if isinstance(tool, dict) and tool.get("function", {}).get("name") == name
        ),
        {},
    )
    schema = definition.get("parameters", {})
    expected = case["expected"]
    correct = (
        name == expected["name"]
        and validate_json_schema(arguments, schema)
        and json_values_equal(arguments, expected["arguments"])
    )
    return correct, parsed


def score(case: dict[str, Any], content: str, tool_calls: Any = None) -> tuple[bool, str | None]:
    """Score one case; return (correct, parsed-answer-or-None).

    Reasoning is stripped for every category: a label or digit the model weighed mid-thought
    must not outrank the answer it settled on.
    """
    content = strip_reasoning(content)
    category = case["category"]
    if category == "tool_call":
        return score_tool_call(case, tool_calls)
    if category in {"humaneval", "mbpp"}:
        from benchmark_scoring import score_code

        return score_code(case, content)
    if category == "math500":
        from benchmark_scoring import score_math

        return score_math(case, content)
    if category == "gsm8k":
        actual = ""
        for pattern in GSM_PATTERNS:
            matches = pattern.findall(content)
            if matches:
                actual = normalize_number(matches[-1])
                break
        return numbers_equal(actual, normalize_number(str(case["expected"]))), actual or None
    if category in {"arc_challenge", "mmlu"}:
        matches = ANSWER_CHOICE.findall(content)
        actual = matches[-1].upper() if matches else ""
        return actual == str(case["expected"]).strip().upper(), actual or None
    if category.startswith("long_context_multi_"):
        markers = list(MULTI_NEEDLE_MARKER.finditer(content))
        actual = (
            [value.upper() for value in ANY_NEEDLE_KEY.findall(content[markers[-1].end() :])]
            if markers else []
        )
        parsed = json.dumps(actual, ensure_ascii=False) if markers else None
        return actual == case["expected"], parsed
    if category.startswith("long_context_") and not category.startswith("long_context_aggregate_"):
        matches = NEEDLE_KEY.findall(content)
        actual = matches[-1].upper() if matches else ""
        return actual == case["expected"], actual or None
    try:
        actual_json = parse_json_answer(content)
    except Exception:
        return False, None
    return (
        normalize_json_values(actual_json) == normalize_json_values(case["expected"]),
        json.dumps(actual_json, ensure_ascii=False, sort_keys=True),
    )


# --- HTTP layer ----------------------------------------------------------------

# Keep-alive connections are reused across requests so a 266-case run pays the TCP
# handshake once per endpoint instead of 266 times. They live in thread-local storage:
# http.client is not thread-safe, so --concurrency workers each own their own pool.
_LOCAL = threading.local()


def _connections() -> dict[tuple, http.client.HTTPConnection]:
    if not hasattr(_LOCAL, "conns"):
        _LOCAL.conns = {}
    return _LOCAL.conns


def _post_json(url: str, data: bytes, *, timeout: float, api_key: str | None = None) -> bytes:
    """POST ``data`` to ``url`` and return the response body, reusing the keep-alive
    connection for (scheme, host, port). A failed exchange drops the connection so the
    caller's next attempt reconnects. HTTP errors (status >= 400) are raised, not
    returned: the body is not a completion.

    ``api_key`` is sent as a bearer token. It is never written to a record, a summary or a
    log line: only the URL and the response body appear in the error raised below."""
    parts = urllib.parse.urlsplit(url)
    key = (parts.scheme, parts.hostname, parts.port)
    path = parts.path or "/"
    if parts.query:
        path = f"{path}?{parts.query}"
    conn = _connections().get(key)
    if conn is None:
        if parts.scheme == "https":
            conn = http.client.HTTPSConnection(parts.hostname, parts.port, timeout=timeout)
        else:
            conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout)
        _connections()[key] = conn
    # The socket timeout is fixed at connect time, so apply the per-request bound to the
    # live socket (reuse) or to the connection's default (first connect).
    if conn.sock is None:
        conn.timeout = timeout
    else:
        conn.sock.settimeout(timeout)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    try:
        conn.request("POST", path, body=data, headers=headers)
        response = conn.getresponse()
        body = response.read()
    except Exception:
        _connections().pop(key, None)
        conn.close()
        raise
    if response.status >= 400:
        _connections().pop(key, None)
        conn.close()
        raise RuntimeError(f"HTTP {response.status} from {url}: {body[:500]!r}")
    return body


def request(
    base_url: str,
    model: str,
    case: dict[str, Any],
    *,
    timeout: int = 1800,
    retry_delay: float = 5.0,
    send_seed: bool = True,
    send_reasoning_effort: bool = True,
    api_key: str | None = None,
) -> dict[str, Any]:
    """POST one case to /v1/chat/completions, retrying on any failure.

    ``timeout`` bounds each attempt in seconds; ``retry_delay`` is multiplied by the
    attempt number (1, 2) before sleeping. ``send_seed`` / ``send_reasoning_effort``
    gate the optional sampler fields for servers that reject unknown payload keys
    (some llama.cpp / vLLM builds answer 400 to them). ``api_key`` authenticates the
    request as a bearer token, for endpoints that require one (vLLM started with
    ``--api-key``, a hosted provider, a proxy in front of llama.cpp).
    """
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": case["prompt"]},
        ],
        "temperature": 0,
        "top_p": 1,
        "max_completion_tokens": case["max_tokens"],
    }
    if send_seed:
        payload["seed"] = 20260926
    if send_reasoning_effort:
        payload["reasoning_effort"] = "medium"
    if "response_format" in case:
        payload["response_format"] = case["response_format"]
    if "tools" in case:
        payload["tools"] = case["tools"]
        payload["tool_choice"] = case.get("tool_choice", "auto")
    data = json.dumps(payload).encode()
    error: Exception | None = None
    for attempt in range(3):
        try:
            return json.loads(
                _post_json(
                    f"{base_url.rstrip('/')}/v1/chat/completions", data, timeout=timeout, api_key=api_key
                )
            )
        except Exception as exc:
            error = exc
            if attempt == 2:
                raise RuntimeError(f"inference request failed: {error}") from exc
            time.sleep(retry_delay * (attempt + 1))
    raise AssertionError("unreachable")


# --- Reporting ------------------------------------------------------------------


def model_filename(model: str) -> str:
    """Keep output names to a single path component: model ids may contain '/' or spaces."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", model)


def timing_values(records: list[dict[str, Any]], key: str) -> list[float]:
    # A get() default only covers a *missing* key: a server (or an older results file being
    # resumed) may carry "timings" as an explicit null, which the default would let through.
    # When a truncation was retried, include both real completions in speed distributions;
    # reporting only the successful second response would hide the cost of the first one.
    values = []
    for record in records:
        attempts = [record]
        retry = record.get("truncation_retry")
        if isinstance(retry, dict) and isinstance(retry.get("initial"), dict):
            attempts.append(retry["initial"])
        values.extend(
            attempt["timings"].get(key) for attempt in attempts if isinstance(attempt.get("timings"), dict)
        )
    return [value for value in values if isinstance(value, (int, float)) and value > 0]


def median_timing(records: list[dict[str, Any]], key: str) -> float | None:
    values = timing_values(records, key)
    return statistics.median(values) if values else None


def percentile_timing(records: list[dict[str, Any]], key: str, q: float) -> float | None:
    """Linear-interpolation percentile over positive backend timing values, q in [0, 1].

    A median alone hides the slow tail; p5/p95 show the spread of a run.
    """
    values = sorted(timing_values(records, key))
    if not values:
        return None
    position = (len(values) - 1) * q
    low = int(position)
    high = min(low + 1, len(values) - 1)
    return values[low] + (values[high] - values[low]) * (position - low)


def _truncation_retry_stats(records: list[dict[str, Any]]) -> dict[str, int]:
    retried = [record for record in records if isinstance(record.get("truncation_retry"), dict)]
    return {
        "truncation_retries": len(retried),
        "truncation_retry_completed": sum(
            not record.get("error") and not record.get("truncated") for record in retried
        ),
        "truncation_retry_errors": sum(bool(record.get("error")) for record in retried),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "total": len(records),
        "correct": sum(r["correct"] for r in records),
        "by_category": {},
    }
    result["accuracy"] = result["correct"] / result["total"] if result["total"] else 0
    for category in sorted({r["category"] for r in records}):
        rows = [r for r in records if r["category"] == category]
        clean_rows = [r for r in rows if not r.get("error")]
        # Records from runs older than this field may lack it (e.g. a --resume of an old
        # results file); a missing median is not an error.
        elapsed = [r["elapsed_seconds"] for r in rows if isinstance(r.get("elapsed_seconds"), (int, float))]
        result["by_category"][category] = {
            "total": len(rows),
            "correct": sum(r["correct"] for r in rows),
            "accuracy": sum(r["correct"] for r in rows) / len(rows),
            "errors": len(rows) - len(clean_rows),
            "scored": len(clean_rows),
            "accuracy_excluding_errors": (
                sum(r["correct"] for r in clean_rows) / len(clean_rows) if clean_rows else None
            ),
            "truncated": sum(1 for r in rows if r.get("truncated")),
            **_truncation_retry_stats(rows),
            "median_decode_tps": median_timing(rows, "predicted_per_second"),
            "median_elapsed_seconds": statistics.median(elapsed) if elapsed else None,
        }
    # Separate "ran out of tokens before answering" from "answered wrongly": the first is a
    # budget setting, the second is the model. A request that failed after retries is neither,
    # so it is counted apart instead of dragging accuracy down silently.
    result["errors"] = sum(1 for r in records if r.get("error"))
    clean = [r for r in records if not r.get("error")]
    result["scored"] = len(clean)
    result["accuracy_excluding_errors"] = sum(r["correct"] for r in clean) / len(clean) if clean else None
    result["truncated"] = sum(1 for r in records if r.get("truncated"))
    result.update(_truncation_retry_stats(records))
    result["answer_empty"] = sum(1 for r in clean if r.get("answer_empty"))
    result["wrong_and_truncated"] = sum(1 for r in clean if r.get("truncated") and not r["correct"])
    result["wrong_and_complete"] = sum(1 for r in clean if not r.get("truncated") and not r["correct"])
    result["median_decode_tps"] = median_timing(records, "predicted_per_second")
    result["decode_tps_p5"] = percentile_timing(records, "predicted_per_second", 0.05)
    result["decode_tps_p95"] = percentile_timing(records, "predicted_per_second", 0.95)
    # TTFT without streaming is the backend prompt-processing time: everything before the
    # first token. A wall-clock TTFT would need streaming responses, which the harness
    # does not use; prompt_ms is available in every backend timings block seen so far.
    result["median_ttft_ms"] = median_timing(records, "prompt_ms")
    result["ttft_ms_p95"] = percentile_timing(records, "prompt_ms", 0.95)
    return result


def _repeat_index(record: dict[str, Any]) -> int:
    value = record.get("repeat", 1)
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"invalid repeat index {value!r} for case {record.get('id')!r}")
    return value


def summarize_repeats(records: list[dict[str, Any]], repeat_count: int) -> dict[str, Any]:
    """Measure verdict stability without counting attempts as independent cases.

    Agreement is the fraction of cases whose correctness verdict is identical in all
    ``repeat_count`` attempts. A case with an infrastructure error or a missing attempt
    is excluded rather than silently treated as stable or unstable. The per-repeat
    accuracy rows make systematic drift visible alongside that case-level agreement.
    """
    if repeat_count < 2:
        raise ValueError("repeat_count must be at least 2")
    by_case: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_case.setdefault(record["id"], []).append(record)
    expected_indices = set(range(1, repeat_count + 1))
    stable = 0
    unstable_ids: list[str] = []
    error_cases = incomplete_cases = 0
    for case_id, attempts in by_case.items():
        if len(attempts) != repeat_count or {_repeat_index(record) for record in attempts} != expected_indices:
            incomplete_cases += 1
            continue
        if any(record.get("error") for record in attempts):
            error_cases += 1
            continue
        if len({bool(record["correct"]) for record in attempts}) == 1:
            stable += 1
        else:
            unstable_ids.append(case_id)
    evaluated = stable + len(unstable_ids)
    per_repeat = []
    for index in range(1, repeat_count + 1):
        attempts = [record for record in records if _repeat_index(record) == index]
        summary = summarize(attempts)
        per_repeat.append({
            "repeat": index,
            **{
                key: summary[key]
                for key in (
                    "total", "correct", "accuracy", "errors", "scored",
                    "accuracy_excluding_errors", "truncated",
                )
            },
        })
    return {
        "count": repeat_count,
        "cases": len(by_case),
        "evaluated_cases": evaluated,
        "agreement": stable / evaluated if evaluated else None,
        "stable_cases": stable,
        "unstable_cases": len(unstable_ids),
        "unstable_case_ids": sorted(unstable_ids),
        "excluded": {"error_cases": error_cases, "incomplete_cases": incomplete_cases},
        "per_repeat": per_repeat,
    }


# --- Run loop ---------------------------------------------------------------------


def _completion_fields(response: Any) -> dict[str, Any]:
    """Validate a completion response and extract the fields retained in a result record."""
    if not isinstance(response, dict):
        raise RuntimeError(f"response is not a JSON object: {type(response).__name__}")
    # A response carrying no usable choice holds no answer, so it is a failed request rather
    # than an empty one. Reaching for [0] outside validation crashed even a tolerant run.
    choices = response.get("choices")
    if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
        raise RuntimeError(f"response carried no usable choice: {json.dumps(response)[:300]}")
    choice = choices[0]
    message = choice.get("message")
    if not isinstance(message, dict):
        raise RuntimeError(f"response choice carried no usable message: {json.dumps(choice)[:300]}")
    raw_content = message.get("content")
    if raw_content is not None and not isinstance(raw_content, str):
        raise RuntimeError(f"response message content is not text or null: {type(raw_content).__name__}")
    raw_tool_calls = message.get("tool_calls")
    if raw_tool_calls is not None and not isinstance(raw_tool_calls, list):
        raise RuntimeError(
            f"response message tool_calls is not an array or null: {type(raw_tool_calls).__name__}"
        )
    return {
        "content": raw_content or "",
        "tool_calls": raw_tool_calls,
        "reasoning_content": message.get("reasoning_content"),
        "finish_reason": choice.get("finish_reason"),
        "usage": response.get("usage"),
        "timings": response.get("timings") or {},
    }


def _empty_completion_fields() -> dict[str, Any]:
    return {
        "content": "",
        "tool_calls": None,
        "reasoning_content": None,
        "finish_reason": None,
        "usage": None,
        "timings": {},
    }


def _process_case(
    base_url: str,
    model: str,
    case: dict[str, Any],
    *,
    timeout: int,
    retry_delay: float,
    tolerate_errors: bool,
    send_seed: bool,
    send_reasoning_effort: bool,
    api_key: str | None = None,
    retry_truncated: bool = False,
) -> dict[str, Any]:
    """Request one case and score the answer. Pure worker: no file I/O, safe to run in threads.

    With ``retry_truncated``, a valid completion ending in ``finish_reason == "length"`` is
    requested once more from scratch with twice the completion budget. Only the final response
    is scored; the initial response and both budgets remain auditable under ``truncation_retry``.
    """
    began = time.monotonic()
    correct = False
    parsed: Any = None
    error: str | None = None
    budget = case["max_tokens"]
    attempts: list[dict[str, Any]] = []
    for attempt in range(2 if retry_truncated else 1):
        attempt_began = time.monotonic()
        request_case = case if attempt == 0 else {**case, "max_tokens": budget}
        try:
            response = request(
                base_url,
                model,
                request_case,
                timeout=timeout,
                retry_delay=retry_delay,
                send_seed=send_seed,
                send_reasoning_effort=send_reasoning_effort,
                api_key=api_key,
            )
            fields = _completion_fields(response)
        except Exception as exc:
            if not tolerate_errors:
                raise
            error = repr(exc)
            fields = _empty_completion_fields()
        fields["max_completion_tokens"] = budget
        fields["elapsed_seconds"] = time.monotonic() - attempt_began
        attempts.append(fields)
        if error is not None or fields["finish_reason"] != "length" or attempt == 1:
            break
        budget *= 2

    final = attempts[-1]
    if error is None:
        # A request failure must not be scored: there is no final answer to misread.
        correct, parsed = score(case, final["content"], final["tool_calls"])
    # A reasoning model can burn the whole budget before it states an answer; that is a
    # different failure from answering wrongly, so record it apart.
    record = {
        "id": case["id"],
        "category": case["category"],
        "subject": case.get("subject"),
        "expected": case["expected"],
        "parsed": parsed,
        "correct": correct,
        **final,
        "truncated": final["finish_reason"] == "length",
        "answer_empty": not strip_reasoning(final["content"]).strip() and not final["tool_calls"],
        "elapsed_seconds": time.monotonic() - began,
        "error": error,
        "approx_chars": case.get("approx_chars"),
        "retry_truncated": retry_truncated,
    }
    if len(attempts) == 2:
        record["truncation_retry"] = {"initial": attempts[0]}
    return record


def _emit(
    output: TextIO,
    model: str,
    done: int,
    total: int,
    case: dict[str, Any],
    record: dict[str, Any],
    started: float,
    elapsed_offset: float = 0.0,
    run_id: str | None = None,
) -> None:
    """Stream one record and a progress line. Crash-safe: each record lands on its own
    flushed line, which is what makes --resume possible."""
    record["run_elapsed_seconds"] = elapsed_offset + time.monotonic() - started
    if run_id is not None:
        record["run_id"] = run_id
    output.write(json.dumps(record, ensure_ascii=False) + "\n")
    output.flush()
    repeat = f"r{record['repeat']}/{record['repeat_count']} " if "repeat" in record else ""
    retry = record.get("truncation_retry")
    budget_note = ""
    if isinstance(retry, dict):
        initial = retry["initial"]
        budget_note = f" budget={initial['max_completion_tokens']}->{record['max_completion_tokens']}"
    print(
        f"{model} {repeat}{done}/{total} {case['category']} "
        f"{'OK' if record['correct'] else 'FAIL'}{budget_note} elapsed={time.monotonic() - started:.0f}s",
        flush=True,
    )


def run_cases(
    base_url: str,
    model: str,
    cases: list[dict[str, Any]],
    output: TextIO,
    *,
    timeout: int = 1800,
    retry_delay: float = 5.0,
    tolerate_errors: bool = True,
    skip: frozenset[str] = frozenset(),
    skip_attempts: frozenset[tuple[str, int]] = frozenset(),
    repeat: int = 1,
    send_seed: bool = True,
    send_reasoning_effort: bool = True,
    retry_truncated: bool = False,
    concurrency: int = 1,
    api_key: str | None = None,
    label: str | None = None,
    started_at: float | None = None,
    elapsed_offset: float = 0.0,
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Send each case to the endpoint, score the answer and stream one JSONL record per
    case attempt to ``output``. Returns the records of the attempts actually sent.

    ``label`` names the deployment in progress lines (the model id is still what gets
    requested), matching the interleave, so two runs of one model id on two deployments
    stay distinguishable in their logs.

    With ``tolerate_errors`` a request that fails after retries is recorded with ``error``
    and the run continues; otherwise the first such failure aborts the run. Cases whose id
    is in ``skip`` are not sent; ``skip_attempts`` skips individual (case id, repeat index)
    pairs when a repeated run resumes. Repeats run in rounds, not N copies back to back.
    With ``concurrency`` greater than one, attempts are sent by parallel worker threads and
    records stream in completion order; per-case wall-clock (elapsed_seconds) then
    overlaps, so the run measures throughput under load, not per-case latency.
    ``retry_truncated`` permits one immediate re-request with twice the token budget after
    a length-limited response; it does not add another results row or count as another repeat.
    """
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    name = label or model
    pending = [
        (case, repeat_index)
        for repeat_index in range(1, repeat + 1)
        for case in cases
        if case["id"] not in skip and (case["id"], repeat_index) not in skip_attempts
    ]
    skipped = len(cases) * repeat - len(pending)
    if skipped:
        unit = "cases" if repeat == 1 else "case attempts"
        print(f"{name} resuming: {skipped} of {len(cases) * repeat} {unit} already recorded, skipping them", flush=True)
    if concurrency > 1:
        print(
            f"{name} concurrency={concurrency}: requests overlap, per-case elapsed_seconds "
            f"is a load number, not a latency",
            flush=True,
        )
    records: list[dict[str, Any]] = []
    started = started_at if started_at is not None else time.monotonic()
    worker_kwargs = dict(
        timeout=timeout,
        retry_delay=retry_delay,
        tolerate_errors=tolerate_errors,
        send_seed=send_seed,
        send_reasoning_effort=send_reasoning_effort,
        retry_truncated=retry_truncated,
        api_key=api_key,
    )

    def stamp(record: dict[str, Any], repeat_index: int) -> None:
        if repeat > 1:
            record["repeat"] = repeat_index
            record["repeat_count"] = repeat

    if concurrency <= 1:
        for case, repeat_index in pending:
            record = _process_case(base_url, model, case, **worker_kwargs)
            stamp(record, repeat_index)
            _emit(output, name, len(records) + 1, len(pending), case, record, started, elapsed_offset, run_id)
            records.append(record)
    else:
        pool = ThreadPoolExecutor(max_workers=concurrency)
        futures = {
            pool.submit(_process_case, base_url, model, case, **worker_kwargs): (case, repeat_index)
            for case, repeat_index in pending
        }
        try:
            for future in as_completed(futures):
                case, repeat_index = futures[future]
                record = future.result()  # propagates worker exceptions (abort mode)
                stamp(record, repeat_index)
                _emit(output, name, len(records) + 1, len(pending), case, record, started, elapsed_offset, run_id)
                records.append(record)
        finally:
            # Do not wait for in-flight requests on the way out (abort mode would hang).
            pool.shutdown(wait=False, cancel_futures=True)
    return records


def run_cases_interleaved(
    base_urls: list[str],
    models: list[str],
    cases: list[dict[str, Any]],
    outputs: dict[str, TextIO],
    *,
    timeout: int,
    retry_delay: float,
    tolerate_errors: bool,
    skip_by_model: dict[str, frozenset[str]],
    skip_attempts_by_model: dict[str, frozenset[tuple[str, int]]] | None = None,
    repeat: int = 1,
    send_seed: bool = True,
    send_reasoning_effort: bool = True,
    retry_truncated: bool = False,
    api_keys: list[str | None] | None = None,
    labels: list[str] | None = None,
    started_at: float | None = None,
    elapsed_offsets: dict[str, float] | None = None,
    run_ids: dict[str, str] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Strict A/B interleave: for every case, ask each model in turn, one request in
    flight at a time. Each model's answers thus span the same time window, so machine
    drift (heat, cache) cannot systematically favour one side, and no run distorts the
    other's throughput. Repeats add an outer round-robin loop and retain the same
    per-case A/B order. Records stream to each model's own output in request order.
    A truncation retry is part of the current model's logical case and remains sequential.
    """
    if repeat < 1:
        raise ValueError("repeat must be at least 1")
    run_labels = labels if labels is not None else models
    if len(run_labels) != len(models):
        raise ValueError("labels and models must have the same length")
    if len(set(run_labels)) != len(run_labels):
        raise ValueError("labels must be unique")
    # zip() below stops at the shortest list, so a short one would silently drop models
    # from the run and leave their results files empty.
    if len(base_urls) != len(models):
        raise ValueError("base_urls and models must have the same length")
    if api_keys is not None and len(api_keys) != len(models):
        raise ValueError("api_keys and models must have the same length")
    attempt_skips = skip_attempts_by_model or {}
    records_by_model: dict[str, list[dict[str, Any]]] = {label: [] for label in run_labels}
    pending_by_model = {
        label: [
            (case, repeat_index)
            for repeat_index in range(1, repeat + 1)
            for case in cases
            if case["id"] not in skip_by_model[label]
            and (case["id"], repeat_index) not in attempt_skips.get(label, frozenset())
        ]
        for label in run_labels
    }
    for label in run_labels:
        skipped = len(cases) * repeat - len(pending_by_model[label])
        if skipped:
            unit = "cases" if repeat == 1 else "case attempts"
            print(
                f"{label} resuming: {skipped} of {len(cases) * repeat} {unit} "
                f"already recorded, skipping them",
                flush=True,
            )
    keys = api_keys if api_keys is not None else [None] * len(models)
    started = started_at if started_at is not None else time.monotonic()
    for repeat_index in range(1, repeat + 1):
        for case in cases:
            for label, model, base_url, api_key in zip(run_labels, models, base_urls, keys):
                if case["id"] in skip_by_model[label] or (case["id"], repeat_index) in attempt_skips.get(
                    label, frozenset()
                ):
                    continue
                record = _process_case(
                    base_url,
                    model,
                    case,
                    timeout=timeout,
                    retry_delay=retry_delay,
                    tolerate_errors=tolerate_errors,
                    send_seed=send_seed,
                    send_reasoning_effort=send_reasoning_effort,
                    retry_truncated=retry_truncated,
                    api_key=api_key,
                )
                if repeat > 1:
                    record["repeat"] = repeat_index
                    record["repeat_count"] = repeat
                _emit(
                    outputs[label],
                    label,
                    len(records_by_model[label]) + 1,
                    len(pending_by_model[label]),
                    case,
                    record,
                    started,
                    (elapsed_offsets or {}).get(label, 0.0),
                    (run_ids or {}).get(label),
                )
                records_by_model[label].append(record)
    return records_by_model


# --- CLI ------------------------------------------------------------------------

# Bumped if the fixture file layout changes; old runs keep their own files, so pinned cases
# (and their needle labels) stay comparable. Version 2 added the `profile` header.
FIXTURES_VERSION = 2


def cases_sha256(cases: list[dict[str, Any]]) -> str:
    """Stable identity for an ordered case list, independent of JSON whitespace."""
    encoded = json.dumps(cases, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


PREFILL_REPETITIONS = 3
PREFILL_BUCKETS = ("<512", "16K", "64K", "128K", "180K/262K")


def prefill_probes(fixtures: list[dict[str, Any]], profile: str | None) -> list[dict[str, Any]]:
    """Three distinct cold candidates, each followed by an identical cache candidate.

    These requests are separate from the scored fixtures. A nonce at the start of each
    prompt prevents one repetition from reusing another's long prefix; actual cache use
    is determined from response counters, never assumed from this planned order.
    """
    if profile not in {"express", "expanded"}:
        return []
    bases: dict[str, str] = {}
    if any(not case["category"].startswith("long_context_") for case in fixtures):
        bases["<512"] = "Reply with OK."
    categories = {
        "long_context_16k": "16K",
        "long_context_64k": "64K",
        "long_context_128k": "128K",
        "long_context_180k": "180K/262K",
        "long_context_262k": "180K/262K",
    }
    for case in fixtures:
        bucket = categories.get(case["category"])
        if bucket and bucket not in bases:
            bases[bucket] = case["prompt"]
    probes = []
    for bucket in PREFILL_BUCKETS:
        if bucket not in bases:
            continue
        for repetition in range(1, PREFILL_REPETITIONS + 1):
            nonce = hashlib.sha256(f"prefill:{bucket}:{repetition}".encode()).hexdigest()[:16]
            prompt = f"Benchmark nonce {nonce}.\n{bases[bucket]}"
            stem = "lt512" if bucket == "<512" else bucket.lower().replace("/", "_")
            for phase in ("cold", "repeat"):
                probes.append({
                    "id": f"prefill_{stem}_{repetition}_{phase}",
                    "bucket": bucket,
                    "repetition": repetition,
                    "phase": phase,
                    "prompt": prompt,
                    "max_tokens": 1,
                })
    return probes


def _nonnegative_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _positive_number(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0:
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _process_prefill_probe(
    base_url: str,
    model: str,
    probe: dict[str, Any],
    *,
    timeout: int,
    retry_delay: float,
    tolerate_errors: bool,
    send_seed: bool,
    send_reasoning_effort: bool,
    api_key: str | None,
) -> dict[str, Any]:
    began = time.monotonic()
    error = None
    try:
        response = request(
            base_url, model, probe, timeout=timeout, retry_delay=retry_delay,
            send_seed=send_seed, send_reasoning_effort=send_reasoning_effort, api_key=api_key,
        )
        if not isinstance(response, dict) or not isinstance(response.get("choices"), list) or not response["choices"]:
            raise RuntimeError("prefill probe returned no usable completion")
        choice = response["choices"][0]
        if not isinstance(choice, dict) or not isinstance(choice.get("message"), dict):
            raise RuntimeError("prefill probe returned a malformed completion")
    except Exception as exc:
        if not tolerate_errors:
            raise
        response = {}
        error = repr(exc)
    wall_seconds = time.monotonic() - began
    usage = response.get("usage") if isinstance(response.get("usage"), dict) else {}
    timings = response.get("timings") if isinstance(response.get("timings"), dict) else {}
    prompt_n = _nonnegative_int(timings.get("prompt_n"))
    cache_n = _nonnegative_int(timings.get("cache_n"))
    details = usage.get("prompt_tokens_details")
    if cache_n is None and isinstance(details, dict):
        cache_n = _nonnegative_int(details.get("cached_tokens"))
    read_n = _nonnegative_int(usage.get("prompt_tokens"))
    if read_n is None and prompt_n is not None and cache_n is not None:
        read_n = prompt_n + cache_n
    prompt_ms = _positive_number(timings.get("prompt_ms"))
    observed_cache = "unknown"
    if not error and read_n and cache_n is not None and cache_n <= read_n:
        fraction = cache_n / read_n
        if fraction <= 0.1:
            observed_cache = "cold"
        elif fraction >= 0.5:
            observed_cache = "cached"
        else:
            observed_cache = "mixed"
    return {
        "id": probe["id"],
        "prompt_sha256": hashlib.sha256(probe["prompt"].encode()).hexdigest(),
        "bucket": probe["bucket"],
        "repetition": probe["repetition"],
        "phase": probe["phase"],
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "read_n": read_n,
        "prompt_ms": prompt_ms,
        "wall_seconds": wall_seconds,
        "observed_cache": observed_cache,
        "usage": response.get("usage"),
        "timings": response.get("timings"),
        "error": error,
    }


def summarize_prefill(probes: list[dict[str, Any]], records: list[dict[str, Any]]) -> dict[str, Any]:
    """Report sustained rates per length and observed cache state, with sample coverage.

    Backend rate uses only fresh tokens and backend prompt_ms. Wall input rate uses
    the full tokenized prompt and request time, including transport and one output token.
    """
    def rates(selected: list[dict[str, Any]]) -> dict[str, Any]:
        selected = [row for row in selected if not row.get("error")]
        wall = [
            row for row in selected
            if _nonnegative_int(row.get("read_n")) and _positive_number(row.get("wall_seconds"))
        ]
        backend = [
            row for row in selected
            if _nonnegative_int(row.get("prompt_n")) and _positive_number(row.get("prompt_ms"))
        ]
        wall_seconds = sum(row["wall_seconds"] for row in wall)
        prompt_ms = sum(row["prompt_ms"] for row in backend)
        cache_counts = [row["cache_n"] for row in selected if row.get("cache_n") is not None]
        return {
            "samples": len(selected),
            "wall_samples": len(wall),
            "backend_samples": len(backend),
            "wall_input_tps": sum(row["read_n"] for row in wall) / wall_seconds if wall_seconds else None,
            "backend_fresh_tps": 1000 * sum(row["prompt_n"] for row in backend) / prompt_ms if prompt_ms else None,
            "median_read_n": statistics.median(row["read_n"] for row in wall) if wall else None,
            "median_cache_n": statistics.median(cache_counts) if cache_counts else None,
            "wall_seconds": wall_seconds,
            "prompt_ms": prompt_ms,
        }

    report: dict[str, Any] = {}
    for bucket in PREFILL_BUCKETS:
        planned = [probe for probe in probes if probe["bucket"] == bucket]
        if not planned:
            continue
        rows = [record for record in records if record.get("bucket") == bucket]
        item: dict[str, Any] = {
            "planned_repetitions": len(planned) // 2,
            "completed_requests": len(rows),
            "errors": sum(bool(row.get("error")) for row in rows),
            "mixed": sum(row.get("observed_cache") == "mixed" and not row.get("error") for row in rows),
            "unknown": sum(row.get("observed_cache") == "unknown" and not row.get("error") for row in rows),
        }
        for state in ("cold", "cached"):
            item[state] = rates([row for row in rows if row.get("observed_cache") == state])
        item["planned_cold"] = rates([row for row in rows if row.get("phase") == "cold"])
        item["planned_repeat"] = rates([row for row in rows if row.get("phase") == "repeat"])
        report[bucket] = item
    return report


def write_fixtures(
    fixture_path: Path, fixtures: list[dict[str, Any]], profile: str | None = None
) -> None:
    """Write the pinned cases behind a version and profile header, so a stale or foreign cache
    is refused on the next read instead of being reused as if it were ours."""
    header: dict[str, Any] = {"version": FIXTURES_VERSION}
    if profile:
        header["profile"] = profile
    fixture_path.write_text(
        json.dumps({**header, "cases": fixtures}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def load_fixtures(fixture_path: Path, profile: str | None = None) -> list[dict[str, Any]]:
    """Read pinned cases, refusing a file this build cannot honestly interpret.

    Both headers are now checked rather than merely written. The version must be one this
    build knows: a newer file may lay its cases out differently, and reading it anyway would
    compare the wrong work. The profile must match the harness asking, because both profiles
    cache under the same `fixtures.json` name — without this check, running the expanded
    harness in a directory an express run had created silently re-ran the 72 express cases
    and wrote them out as an expanded result. Pre-versioning files were bare case arrays and
    still load only for callers that do not request a profile. A real harness always requests
    one and refuses legacy files: without a profile there is no safe way to tell 72 express
    cases from 266 expanded cases.
    """
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        if profile:
            raise SystemExit(
                f"{fixture_path} is a legacy bare-array fixture file with no profile identity; "
                f"refusing to assume it belongs to {profile!r}. Rebuild it with --make-fixtures "
                "or use a different --output-dir"
            )
        return data
    if not isinstance(data, dict) or not isinstance(data.get("cases"), list):
        raise ValueError(f"unrecognized fixtures.json format: {fixture_path}")
    version = data.get("version")
    if version is not None and (not isinstance(version, int) or version > FIXTURES_VERSION):
        raise SystemExit(
            f"{fixture_path} declares fixtures version {version!r}, but this build understands "
            f"at most {FIXTURES_VERSION}; update the harness or use a different --output-dir"
        )
    found = data.get("profile")
    if profile and isinstance(found, str) and found != profile:
        raise SystemExit(
            f"{fixture_path} holds {found!r} fixtures but this is the {profile!r} harness; the "
            f"two profiles pin different cases, so give each profile its own --output-dir (or "
            f"--make-fixtures to rebuild, discarding the {found!r} comparison)"
        )
    if profile and found is None:
        raise SystemExit(
            f"{fixture_path} carries no profile header, so it cannot be verified as {profile!r}; "
            "rebuild it with --make-fixtures or use a different --output-dir"
        )
    return data["cases"]


def resume_records(
    results_path: Path, required: frozenset[str] = frozenset({"id", "category", "correct"})
) -> list[dict[str, Any]]:
    """Load records from a previous (possibly interrupted) run, safe for appending.

    A torn line left by a crash mid-write is dropped and the file truncated to the last
    complete record, so appending starts on a line boundary; the torn case simply runs
    again. Lines that parse but miss the fields the summary needs are treated the same
    way, so their cases are re-run instead of crashing the summary.
    """
    if not results_path.exists():
        return []
    lines = results_path.read_text(encoding="utf-8").splitlines(keepends=True)
    records: list[dict[str, Any]] = []
    kept: list[str] = []
    for line in lines:
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict) and required <= record.keys():
            records.append(record)
            kept.append(line)
    if len(kept) != len(lines):
        results_path.write_text("".join(kept), encoding="utf-8")
    return records


def resumed_elapsed_seconds(records: list[dict[str, Any]], summary_path: Path, run_id: str | None = None) -> float:
    """Recover active time from checkpoints, then an older summary or request durations.

    Old records have no cumulative checkpoint. Their summed request durations are the
    closest recoverable estimate after a crash; new records preserve active wall time.
    """
    checkpoints = [
        value for record in records
        if (value := _positive_number(record.get("run_elapsed_seconds"))) is not None
    ]
    prior: dict[str, Any] = {}
    if summary_path.exists():
        try:
            loaded = json.loads(summary_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                prior = loaded
        except (OSError, ValueError):
            pass
    if prior.get("run_id") != run_id and (prior.get("run_id") is not None or any(r.get("run_id") for r in records)):
        prior = {}
    prior_elapsed = _positive_number(prior.get("elapsed_seconds")) or 0.0
    if checkpoints:
        return max(max(checkpoints), prior_elapsed)
    request_seconds = sum(_positive_number(record.get("elapsed_seconds")) or 0.0 for record in records)
    identity = prior.get("run_identity")
    prior_ids = set(identity.get("case_ids", [])) if isinstance(identity, dict) else set()
    if prior_elapsed and prior_ids:
        extra = sum(
            _positive_number(record.get("elapsed_seconds")) or 0.0
            for record in records if record.get("id") not in prior_ids
        )
        return max(request_seconds, prior_elapsed + extra)
    return max(request_seconds, prior_elapsed)


def select_cases(
    cases: list[dict[str, Any]],
    categories: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Filter cases by category (exact name or prefix) and/or cap the count, keeping order.

    ``categories`` is a comma-separated list, e.g. ``long_context`` selects all four
    needle archives; a token that matches no fixture category is an error so a typo
    cannot silently run an empty or wrong subset.
    """
    selected = cases
    if categories:
        tokens = [token.strip() for token in categories.split(",") if token.strip()]
        if not tokens:
            raise SystemExit("--categories is empty")
        present = {case["category"] for case in cases}
        for token in tokens:
            if not any(category == token or category.startswith(token) for category in present):
                raise SystemExit(f"no fixture category matches {token!r}; known: {', '.join(sorted(present))}")
        selected = [
            case
            for case in cases
            if any(case["category"] == token or case["category"].startswith(token) for token in tokens)
        ]
    if limit is not None:
        if limit < 1:
            raise SystemExit("--limit must be at least 1")
        selected = selected[:limit]
    if not selected:
        raise SystemExit("the selected subset is empty")
    return selected


def per_model(value: str, models: list[str], flag: str, what: str) -> list[str]:
    """Split a comma-separated flag into one entry per model; a single entry is shared by all.

    Used for --base-url and --api-key, which must line up with --model in interleave mode.
    """
    entries = [item.strip() for item in value.split(",")]
    if any(not item for item in entries):
        raise SystemExit(f"{flag} contains an empty {what}")
    if len(entries) == 1 and len(models) > 1:
        entries = entries * len(models)
    if len(entries) != len(models):
        raise SystemExit(
            f"comma-separated {flag} entries must match the --model count (or be a single shared {what})"
        )
    return entries


def per_model_optional(value: str, models: list[str], flag: str, what: str) -> list[str | None]:
    """Resolve an optional comma-separated value without losing empty positions.

    An empty API-key slot is meaningful: `,secret` means no key for the first endpoint and
    `secret` for the second. Dropping the empty slot would replicate the secret to both.
    """
    entries = [item.strip() for item in value.split(",")]
    if len(entries) == 1 and len(models) > 1:
        entries = entries * len(models)
    if len(entries) != len(models):
        raise SystemExit(
            f"comma-separated {flag} entries must match the --model count "
            f"(or be a single shared {what})"
        )
    return [item or None for item in entries]


def main(
    make_cases: Callable[[], list[dict[str, Any]]],
    *,
    timeout: int,
    retry_delay: float,
    tolerate_errors: bool,
    description: str,
    profile: str | None = None,
) -> None:
    """Shared entry point: build or reuse fixtures, run the cases, write results + summary.

    ``profile`` names the calling harness and is stamped into (and checked against)
    ``fixtures.json``, so one profile cannot reuse the other's pinned cases.

    ``--model`` may list several comma-separated model ids (with matching ``--base-url``
    entries) for a strict A/B interleave; a single model is the classic run.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--model", required=True, help="model id, or comma-separated ids for an A/B interleave")
    parser.add_argument(
        "--label",
        help=(
            "output label, or comma-separated labels matching --model. Required when two deployments "
            "use the same model id or their filename-safe ids collide"
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8080",
        help="endpoint, or comma-separated endpoints matching --model",
    )
    parser.add_argument("--make-fixtures", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip cases already recorded in results-<model>.jsonl and append to that file",
    )
    parser.add_argument(
        "--api-key",
        help=(
            "bearer token for endpoints that require one (vLLM --api-key, a hosted provider, a "
            "proxy in front of llama.cpp). Defaults to $OPENAI_API_KEY. Comma-separated entries "
            "must match the --model count, or one key is shared by all. Prefer the environment "
            "variable: a command line is visible to other users via ps"
        ),
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="discard an existing results file for this model instead of refusing to run",
    )
    parser.add_argument(
        "--categories",
        help="comma-separated fixture categories (exact name or prefix) to run, e.g. 'long_context,mmlu'",
    )
    parser.add_argument("--limit", type=int, help="run at most this many of the selected cases")
    parser.add_argument(
        "--repeat",
        type=int,
        default=1,
        metavar="N",
        help="run every selected case N times and report run-to-run verdict agreement",
    )
    parser.add_argument(
        "--retry-truncated",
        action="store_true",
        help=(
            "re-request a finish_reason=length response once with twice the completion token budget; "
            "keep the initial response in the record"
        ),
    )
    parser.add_argument(
        "--no-reasoning-effort",
        action="store_true",
        help="do not send reasoning_effort (for servers that reject unknown payload fields)",
    )
    parser.add_argument(
        "--no-seed",
        action="store_true",
        help="do not send seed (for servers that reject unknown payload fields)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="parallel requests for a single-model run (overlaps per-case latency)",
    )
    args = parser.parse_args()
    if args.resume and args.make_fixtures:
        raise SystemExit("--resume cannot be combined with --make-fixtures")
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite are opposites: one continues a run, the other replaces it")
    if args.concurrency < 1:
        raise SystemExit("--concurrency must be at least 1")
    if args.repeat < 1:
        raise SystemExit("--repeat must be at least 1")
    models = [model.strip() for model in args.model.split(",")]
    if any(not model for model in models):
        raise SystemExit("--model contains an empty model id")
    labels = per_model(args.label, models, "--label", "label") if args.label else list(models)
    safe_labels = [model_filename(label) for label in labels]
    if len(set(safe_labels)) != len(safe_labels):
        raise SystemExit(
            "output labels are not unique after filename sanitization; pass distinct --label entries "
            "for each deployment"
        )
    base_urls = per_model(args.base_url, models, "--base-url", "URL")
    # The key is never echoed: not into the log, the records or the summary.
    raw_key = args.api_key if args.api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    api_keys = per_model_optional(raw_key, models, "--api-key", "key")
    if len(models) > 1 and args.concurrency > 1:
        raise SystemExit("--concurrency is not supported with multiple models: the interleave is sequential by design")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Preflight every destructive output before touching fixtures.json. In particular,
    # --make-fixtures must not replace a finished run's case definitions and then stop on
    # the results-file guard, leaving old answers paired with new questions.
    result_paths = {
        label: args.output_dir / f"results-{safe_label}.jsonl"
        for label, safe_label in zip(labels, safe_labels)
    }
    probe_paths = {
        label: args.output_dir / f"prefill-{safe_label}.jsonl"
        for label, safe_label in zip(labels, safe_labels)
    }
    for label in labels:
        for path in (result_paths[label], probe_paths[label]):
            if not args.resume and not args.overwrite and path.exists():
                recorded = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
                if recorded:
                    raise SystemExit(
                        f"{path.name} already holds {recorded} recorded case(s); running without "
                        f"--resume would discard them. Pass --resume to continue that run, --overwrite to "
                        f"replace it, or use a different --output-dir"
                    )

    fixture_path = args.output_dir / "fixtures.json"
    if args.make_fixtures or not fixture_path.exists():
        all_fixtures = make_cases()
        write_fixtures(fixture_path, all_fixtures, profile)
    else:
        all_fixtures = load_fixtures(fixture_path, profile)
    all_case_ids = [case["id"] for case in all_fixtures]
    if len(set(all_case_ids)) != len(all_case_ids):
        raise SystemExit("fixtures.json contains duplicate case ids")
    fixtures = select_cases(all_fixtures, categories=args.categories, limit=args.limit)
    full_probes = prefill_probes(all_fixtures, profile)
    active_probes = prefill_probes(fixtures, profile)
    if len(fixtures) != len(all_fixtures):
        parts = [f"running {len(fixtures)} of {len(all_fixtures)} fixtures"]
        if args.categories:
            parts.append(f"categories={args.categories}")
        if args.limit:
            parts.append(f"limit={args.limit}")
        print(f"{' / '.join(labels)} {' '.join(parts)}", flush=True)

    # Per-model resume state. The guard compares against the FULL fixture set, so a
    # --categories subset is a narrower view of the same fixtures, not a fixture change.
    states: dict[str, dict[str, Any]] = {}
    for label, model in zip(labels, models):
        results_path = result_paths[label]
        records = resume_records(results_path) if args.resume else []
        probe_records = (
            resume_records(probe_paths[label], frozenset({"id", "bucket", "phase"}))
            if args.resume else []
        )
        seen_ids = {record["id"] for record in records}
        seen_attempts: set[tuple[str, int]] = set()
        for record in records:
            try:
                repeat_index = _repeat_index(record)
            except ValueError as error:
                raise SystemExit(f"{results_path.name}: {error}") from error
            repeat_count = record.get("repeat_count", 1)
            if (
                isinstance(repeat_count, bool)
                or not isinstance(repeat_count, int)
                or repeat_count != args.repeat
                or repeat_index > args.repeat
            ):
                raise SystemExit(
                    f"{results_path.name} was recorded with --repeat {repeat_count!r}; "
                    f"resume with the same --repeat value or use another --output-dir"
                )
            key = (record["id"], repeat_index)
            if key in seen_attempts:
                raise SystemExit(
                    f"{results_path.name} contains duplicate case/repeat {key!r}; refusing an ambiguous resume"
                )
            seen_attempts.add(key)
            recorded_retry = record.get("retry_truncated", False)
            if recorded_retry != args.retry_truncated:
                recorded_mode = "with" if recorded_retry else "without"
                requested_mode = "with" if args.retry_truncated else "without"
                raise SystemExit(
                    f"{results_path.name} was recorded {recorded_mode} --retry-truncated but resume was "
                    f"requested {requested_mode} it; use the same mode or another --output-dir"
                )
        unknown = sorted(seen_ids - {case["id"] for case in all_fixtures})
        if unknown:
            raise SystemExit(
                f"{results_path.name} contains {len(unknown)} case(s) not in the current fixtures "
                f"(e.g. {', '.join(unknown[:3])}); the fixtures changed — run without --resume "
                f"or delete the results file"
            )
        probe_ids = {record["id"] for record in probe_records}
        if len(probe_ids) != len(probe_records):
            raise SystemExit(f"{probe_paths[label].name} contains duplicate probe ids")
        unknown_probes = probe_ids - {probe["id"] for probe in full_probes}
        if unknown_probes:
            raise SystemExit(f"{probe_paths[label].name} contains probes absent from the current fixtures")
        probe_prompts = {
            probe["id"]: hashlib.sha256(probe["prompt"].encode()).hexdigest()
            for probe in full_probes
        }
        if any(record.get("prompt_sha256") != probe_prompts[record["id"]] for record in probe_records):
            raise SystemExit(
                f"{probe_paths[label].name} was recorded with different probe prompts; "
                "use a different --output-dir or --overwrite"
            )
        summary_path = args.output_dir / f"summary-{model_filename(label)}.json"
        existing_run_ids = {record["run_id"] for record in records + probe_records if record.get("run_id")}
        if len(existing_run_ids) > 1:
            raise SystemExit(f"{label} has records from multiple run ids; refusing an ambiguous resume")
        run_id = next(iter(existing_run_ids), None)
        if run_id is None and args.resume and summary_path.exists():
            try:
                previous_summary = json.loads(summary_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                previous_summary = {}
            if isinstance(previous_summary, dict):
                previous_identity = previous_summary.get("run_identity")
                previous_ids = previous_identity.get("case_ids") if isinstance(previous_identity, dict) else None
                if previous_ids and set(previous_ids) <= seen_ids:
                    run_id = previous_summary.get("run_id")
        if run_id is None:
            run_id = str(uuid.uuid4())
        states[label] = {
            "path": results_path,
            "records": records,
            "seen": frozenset(seen_ids),
            "seen_attempts": frozenset(seen_attempts),
            "probe_records": probe_records,
            "probe_seen": frozenset(probe_ids),
            "elapsed_offset": (
                resumed_elapsed_seconds(records + probe_records, summary_path, run_id)
                if args.resume else 0.0
            ),
            "run_id": run_id,
            "model": model,
        }
    mode = "a" if args.resume else "w"
    started = time.monotonic()
    with contextlib.ExitStack() as stack:
        outputs = {
            label: stack.enter_context(states[label]["path"].open(mode, encoding="utf-8")) for label in labels
        }
        probe_outputs = {
            label: stack.enter_context(probe_paths[label].open(mode, encoding="utf-8")) for label in labels
        } if full_probes else {}
        if len(models) == 1:
            model = models[0]
            label = labels[0]
            states[label]["records"] = states[label]["records"] + run_cases(
                base_urls[0],
                model,
                fixtures,
                outputs[label],
                timeout=timeout,
                retry_delay=retry_delay,
                tolerate_errors=tolerate_errors,
                skip_attempts=states[label]["seen_attempts"],
                repeat=args.repeat,
                send_seed=not args.no_seed,
                send_reasoning_effort=not args.no_reasoning_effort,
                retry_truncated=args.retry_truncated,
                concurrency=args.concurrency,
                api_key=api_keys[0],
                label=label,
                started_at=started,
                elapsed_offset=states[label]["elapsed_offset"],
                run_id=states[label]["run_id"],
            )
        else:
            print(
                f"interleaving {len(models)} models: each case goes to every model in turn, "
                f"one request at a time",
                flush=True,
            )
            new_records = run_cases_interleaved(
                base_urls,
                models,
                fixtures,
                outputs,
                timeout=timeout,
                retry_delay=retry_delay,
                tolerate_errors=tolerate_errors,
                skip_by_model={label: frozenset() for label in labels},
                skip_attempts_by_model={label: states[label]["seen_attempts"] for label in labels},
                repeat=args.repeat,
                send_seed=not args.no_seed,
                send_reasoning_effort=not args.no_reasoning_effort,
                retry_truncated=args.retry_truncated,
                api_keys=api_keys,
                labels=labels,
                started_at=started,
                elapsed_offsets={label: states[label]["elapsed_offset"] for label in labels},
                run_ids={label: states[label]["run_id"] for label in labels},
            )
            for label in labels:
                states[label]["records"] = states[label]["records"] + new_records[label]
        # Each pair is adjacent for one deployment, even during an A/B interleave.
        # A resumed record is skipped, while a missing partner is requested again.
        for index in range(0, len(active_probes), 2):
            pair = active_probes[index:index + 2]
            for label, model, base_url, api_key in zip(labels, models, base_urls, api_keys):
                for probe in pair:
                    if probe["id"] in states[label]["probe_seen"]:
                        continue
                    record = _process_prefill_probe(
                        base_url, model, probe, timeout=timeout, retry_delay=retry_delay,
                        tolerate_errors=tolerate_errors, send_seed=not args.no_seed,
                        send_reasoning_effort=not args.no_reasoning_effort, api_key=api_key,
                    )
                    record["run_elapsed_seconds"] = states[label]["elapsed_offset"] + time.monotonic() - started
                    record["run_id"] = states[label]["run_id"]
                    probe_outputs[label].write(json.dumps(record, ensure_ascii=False) + "\n")
                    probe_outputs[label].flush()
                    states[label]["probe_records"].append(record)
                    print(
                        f"{label} prefill {probe['bucket']} {probe['repetition']}/{PREFILL_REPETITIONS} "
                        f"{probe['phase']} observed={record['observed_cache']}", flush=True,
                    )
    # The summary covers every record, resumed ones included.
    full_fixtures_sha256 = cases_sha256(all_fixtures)
    for label in labels:
        model = states[label]["model"]
        records = states[label]["records"]
        recorded_ids = {record["id"] for record in records}
        recorded_cases = [case for case in all_fixtures if case["id"] in recorded_ids]
        recorded_probe_ids = {record["id"] for record in states[label]["probe_records"]}
        recorded_probes = [probe for probe in full_probes if probe["id"] in recorded_probe_ids]
        summary = summarize(records)
        summary["prefill_by_length"] = summarize_prefill(
            prefill_probes(recorded_cases, profile), states[label]["probe_records"]
        )
        if args.repeat > 1:
            summary["repeat"] = summarize_repeats(records, args.repeat)
        summary.update(
            {
                "model": model,
                "label": label,
                "run_id": states[label]["run_id"],
                "elapsed_seconds": states[label]["elapsed_offset"] + time.monotonic() - started,
                "run_identity": {
                    "schema_version": 2,
                    "profile": profile,
                    "fixtures_sha256": full_fixtures_sha256,
                    "selection_sha256": cases_sha256(recorded_cases),
                    "case_ids": [case["id"] for case in recorded_cases],
                    "probe_sha256": cases_sha256(full_probes),
                    "probe_selection_sha256": cases_sha256(recorded_probes),
                    "request_options": {
                        "temperature": 0,
                        "top_p": 1,
                        "seed": None if args.no_seed else 20260926,
                        "reasoning_effort": None if args.no_reasoning_effort else "medium",
                        "concurrency": args.concurrency,
                        "repeat": args.repeat,
                        "retry_truncated": args.retry_truncated,
                        "system_sha256": hashlib.sha256(SYSTEM.encode()).hexdigest(),
                    },
                },
            }
        )
        (args.output_dir / f"summary-{model_filename(label)}.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps(summary, ensure_ascii=False), flush=True)
