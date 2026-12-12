"""Unscored, reproducible throughput measurements for OpenAI-compatible endpoints.

The same pinned workload runs sequentially (baseline) and with N parallel clients
(load). Results contain timing and token telemetry only, never generated answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import random
import threading
import time
import uuid
from pathlib import Path
from typing import Any, TextIO

import quality_common as qc
import throughput_streaming as ts


PROFILE = "throughput"
SEED = 20260926
REQUIRED_RECORD_FIELDS = frozenset(
    {"id", "case_id", "phase", "configuration_sha256", "elapsed_seconds", "error"}
)
WORDS = (
    "amber", "bridge", "cobalt", "delta", "ember", "forest", "granite", "harbor",
    "island", "juniper", "kernel", "lantern", "meadow", "nebula", "onyx", "prairie",
)


def make_cases(
    prompt_lengths: tuple[int, ...] = (256, 4096, 16384),
    requests_per_length: int = 4,
    max_tokens: int = 256,
) -> list[dict[str, Any]]:
    """Build an exact-character, deterministic workload without external datasets."""
    if not prompt_lengths or any(isinstance(value, bool) or value < 32 for value in prompt_lengths):
        raise ValueError("prompt lengths must be at least 32 characters")
    if len(set(prompt_lengths)) != len(prompt_lengths):
        raise ValueError("prompt lengths must be unique")
    if requests_per_length < 1 or max_tokens < 1:
        raise ValueError("requests per length and max tokens must be at least 1")
    cases = []
    for length in prompt_lengths:
        for index in range(requests_per_length):
            case_id = f"p{length:05d}_{index:02d}"
            rng = random.Random(f"{SEED}:{case_id}")
            prefix = f"Throughput workload {case_id}. "
            words = []
            while len(prefix) + len(" ".join(words)) < length:
                words.append(rng.choice(WORDS))
            prompt = (prefix + " ".join(words))[:length]
            cases.append(
                {
                    "id": case_id,
                    "category": f"prompt_{length:05d}_chars",
                    "prompt": prompt,
                    "prompt_chars": length,
                    "max_tokens": max_tokens,
                }
            )
    return cases


def configuration(
    cases: list[dict[str, Any]],
    *,
    concurrency: int,
    baseline: bool,
    send_seed: bool,
    send_reasoning_effort: bool,
    streaming: bool = False,
) -> dict[str, Any]:
    request_options = {
        "temperature": 0,
        "top_p": 1,
        "seed": SEED if send_seed else None,
        "reasoning_effort": "medium" if send_reasoning_effort else None,
        "system_sha256": hashlib.sha256(qc.SYSTEM.encode()).hexdigest(),
    }
    # Keep the original non-streaming configuration hash so existing runs remain resumable.
    if streaming:
        request_options["streaming"] = True
    return {
        "schema_version": 1,
        "profile": PROFILE,
        "fixtures_sha256": qc.cases_sha256(cases),
        "baseline_enabled": baseline,
        "load_concurrency": concurrency,
        "request_options": request_options,
    }


def configuration_sha256(config: dict[str, Any]) -> str:
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _number(value: Any, *, positive: bool = False) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    if value < 0 or (positive and value <= 0):
        return None
    return float(value)


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def _request_record(
    base_url: str,
    model: str,
    case: dict[str, Any],
    *,
    phase: str,
    concurrency: int,
    baseline_enabled: bool,
    config_sha256: str,
    phase_started: float,
    phase_elapsed_offset: float,
    run_started: float,
    run_elapsed_offset: float,
    run_id: str,
    timeout: float,
    retry_delay: float,
    send_seed: bool,
    send_reasoning_effort: bool,
    api_key: str | None,
    streaming: bool,
) -> dict[str, Any]:
    request_started = time.monotonic()
    record = {
        "id": f"{phase}:{case['id']}",
        "case_id": case["id"],
        "category": case["category"],
        "phase": phase,
        "concurrency": concurrency,
        "baseline_enabled": baseline_enabled,
        "configuration_sha256": config_sha256,
        "prompt_sha256": hashlib.sha256(case["prompt"].encode()).hexdigest(),
        "prompt_chars": case["prompt_chars"],
        "max_tokens": case["max_tokens"],
        "queue_delay_seconds": request_started - phase_started,
        "run_id": run_id,
        "streaming": streaming,
        "error": None,
    }
    try:
        requester = ts.request if streaming else qc.request
        response = requester(
            base_url,
            model,
            case,
            timeout=timeout,
            retry_delay=retry_delay,
            send_seed=send_seed,
            send_reasoning_effort=send_reasoning_effort,
            api_key=api_key,
        )
        if streaming:
            record.update(response.pop("stream_metrics"))
        choices = response.get("choices") if isinstance(response, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("no usable choice in completion response")
        usage = response.get("usage")
        timings = response.get("timings")
        usage = usage if isinstance(usage, dict) else {}
        timings = timings if isinstance(timings, dict) else {}
        record.update(
            {
                "finish_reason": choices[0].get("finish_reason"),
                "usage": usage or None,
                "timings": timings,
                "prompt_tokens": _number(usage.get("prompt_tokens")),
                "completion_tokens": _number(usage.get("completion_tokens")),
            }
        )
    except Exception as exc:
        record.update(
            {
                "error": str(exc),
                "finish_reason": None,
                "usage": None,
                "timings": {},
                "prompt_tokens": None,
                "completion_tokens": None,
            }
        )
    finished = time.monotonic()
    record.update(
        {
            "elapsed_seconds": finished - request_started,
            "phase_elapsed_seconds": phase_elapsed_offset + finished - phase_started,
            "run_elapsed_seconds": run_elapsed_offset + finished - run_started,
        }
    )
    return record


def run_phase(
    base_url: str,
    model: str,
    cases: list[dict[str, Any]],
    output: TextIO,
    *,
    phase: str,
    concurrency: int,
    baseline_enabled: bool,
    config_sha256: str,
    phase_elapsed_offset: float = 0.0,
    run_started: float | None = None,
    run_elapsed_offset: float = 0.0,
    run_id: str,
    timeout: float = 900,
    retry_delay: float = 4.0,
    send_seed: bool = True,
    send_reasoning_effort: bool = True,
    api_key: str | None = None,
    streaming: bool = False,
) -> list[dict[str, Any]]:
    """Run pending cases, streaming records in completion order and flushing each one."""
    if phase not in {"baseline", "load"}:
        raise ValueError("phase must be baseline or load")
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    if not cases:
        return []
    phase_started = time.monotonic()
    active_run_started = run_started if run_started is not None else phase_started
    work: queue.Queue = queue.Queue()
    completed: queue.Queue = queue.Queue()
    for case in cases:
        work.put(case)
    worker_count = min(concurrency, len(cases))
    for _ in range(worker_count):
        work.put(None)

    def worker() -> None:
        try:
            while True:
                case = work.get()
                if case is None:
                    return
                completed.put(
                    _request_record(
                        base_url,
                        model,
                        case,
                        phase=phase,
                        concurrency=concurrency,
                        baseline_enabled=baseline_enabled,
                        config_sha256=config_sha256,
                        phase_started=phase_started,
                        phase_elapsed_offset=phase_elapsed_offset,
                        run_started=active_run_started,
                        run_elapsed_offset=run_elapsed_offset,
                        run_id=run_id,
                        timeout=timeout,
                        retry_delay=retry_delay,
                        send_seed=send_seed,
                        send_reasoning_effort=send_reasoning_effort,
                        api_key=api_key,
                        streaming=streaming,
                    )
                )
        finally:
            # Keep-alive lives for the whole client lifetime, not just one request.
            for connection in qc._connections().values():
                connection.close()
            qc._connections().clear()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(worker_count)]
    for thread in threads:
        thread.start()
    records = []
    finished = False
    try:
        for index in range(1, len(cases) + 1):
            record = completed.get()
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            output.flush()
            records.append(record)
            status = "ERROR" if record["error"] else "OK"
            print(
                f"{model} {phase} {index}/{len(cases)} {record['case_id']} {status} "
                f"elapsed={record['elapsed_seconds']:.3f}s",
                flush=True,
            )
        finished = True
    finally:
        if finished:
            for thread in threads:
                thread.join()
    return records


def _metric_values(records: list[dict[str, Any]], key: str, *, positive: bool = False) -> list[float]:
    return [
        value
        for record in records
        if (value := _number(record.get(key), positive=positive)) is not None
    ]


def summarize_phase(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate one phase; aggregate token rate requires complete usage coverage."""
    successful = [record for record in records if not record.get("error")]
    wall = max(
        (value for record in records if (value := _number(record.get("phase_elapsed_seconds"))) is not None),
        default=0.0,
    )
    latencies = [value for record in successful if (value := _number(record.get("elapsed_seconds"))) is not None]
    queue_delays = [
        value for record in successful if (value := _number(record.get("queue_delay_seconds"))) is not None
    ]
    decode_rates = [
        value
        for record in successful
        if isinstance(record.get("timings"), dict)
        if (value := _number(record["timings"].get("predicted_per_second"), positive=True)) is not None
    ]
    prompt_ms = [
        value
        for record in successful
        if isinstance(record.get("timings"), dict)
        if (value := _number(record["timings"].get("prompt_ms"), positive=True)) is not None
    ]
    measured_tokens = [
        value for record in successful if (value := _number(record.get("completion_tokens"))) is not None
    ]
    ttfb_values = _metric_values(successful, "ttfb_seconds")
    ttft_values = _metric_values(successful, "ttft_seconds")
    wall_decode_values = _metric_values(successful, "wall_decode_tps", positive=True)
    delta_gap_p50_values = _metric_values(successful, "content_delta_gap_p50_seconds")
    delta_gap_p95_values = _metric_values(successful, "content_delta_gap_p95_seconds")
    complete_token_coverage = bool(successful) and len(measured_tokens) == len(successful)
    return {
        "requests": len(records),
        "successful": len(successful),
        "errors": len(records) - len(successful),
        "truncated": sum(record.get("finish_reason") == "length" for record in successful),
        "streaming_requests": sum(bool(record.get("streaming")) for record in records),
        "wall_seconds": wall if records else None,
        "request_throughput_per_second": len(successful) / wall if wall > 0 else None,
        "aggregate_output_tps": sum(measured_tokens) / wall if complete_token_coverage and wall > 0 else None,
        "measured_completion_tokens": sum(measured_tokens),
        "token_measurement_coverage": len(measured_tokens) / len(successful) if successful else None,
        "latency_p50_seconds": _percentile(latencies, 0.50),
        "latency_p95_seconds": _percentile(latencies, 0.95),
        "queue_delay_p50_seconds": _percentile(queue_delays, 0.50),
        "queue_delay_p95_seconds": _percentile(queue_delays, 0.95),
        "backend_decode_tps_p50": _percentile(decode_rates, 0.50),
        "backend_decode_tps_p95": _percentile(decode_rates, 0.95),
        "backend_prompt_ms_p50": _percentile(prompt_ms, 0.50),
        "backend_prompt_ms_p95": _percentile(prompt_ms, 0.95),
        "ttfb_p50_seconds": _percentile(ttfb_values, 0.50),
        "ttfb_p95_seconds": _percentile(ttfb_values, 0.95),
        "ttft_p50_seconds": _percentile(ttft_values, 0.50),
        "ttft_p95_seconds": _percentile(ttft_values, 0.95),
        "wall_decode_tps_p50": _percentile(wall_decode_values, 0.50),
        "wall_decode_tps_p95": _percentile(wall_decode_values, 0.95),
        "content_delta_gap_p50_seconds": _percentile(delta_gap_p50_values, 0.50),
        "content_delta_gap_p95_seconds": _percentile(delta_gap_p95_values, 0.95),
    }


def _ratio(numerator: float | None, denominator: float | None) -> float | None:
    return numerator / denominator if numerator is not None and denominator else None


def compare_phases(baseline: dict[str, Any] | None, load: dict[str, Any]) -> dict[str, Any]:
    """Compare baseline and load while keeping wall-clock and backend metrics distinct."""
    if baseline is None:
        return {
            "aggregate_output_tps_ratio": None,
            "latency_p50_ratio": None,
            "backend_decode_tps_ratio": None,
            "backend_decode_degradation_percent": None,
            "ttft_p50_ratio": None,
            "wall_decode_tps_ratio": None,
            "wall_decode_degradation_percent": None,
        }
    decode_ratio = _ratio(load["backend_decode_tps_p50"], baseline["backend_decode_tps_p50"])
    wall_decode_ratio = _ratio(load.get("wall_decode_tps_p50"), baseline.get("wall_decode_tps_p50"))
    return {
        "aggregate_output_tps_ratio": _ratio(load["aggregate_output_tps"], baseline["aggregate_output_tps"]),
        "latency_p50_ratio": _ratio(load["latency_p50_seconds"], baseline["latency_p50_seconds"]),
        "backend_decode_tps_ratio": decode_ratio,
        "backend_decode_degradation_percent": (1 - decode_ratio) * 100 if decode_ratio is not None else None,
        "ttft_p50_ratio": _ratio(load.get("ttft_p50_seconds"), baseline.get("ttft_p50_seconds")),
        "wall_decode_tps_ratio": wall_decode_ratio,
        "wall_decode_degradation_percent": (
            (1 - wall_decode_ratio) * 100 if wall_decode_ratio is not None else None
        ),
    }


def summarize_records(records: list[dict[str, Any]], *, baseline_enabled: bool) -> dict[str, Any]:
    baseline_records = [record for record in records if record["phase"] == "baseline"]
    load_records = [record for record in records if record["phase"] == "load"]
    baseline = summarize_phase(baseline_records) if baseline_enabled else None
    load = summarize_phase(load_records)
    return {
        "baseline": baseline,
        "load": load,
        "load_vs_baseline": compare_phases(baseline, load),
    }


def _parse_prompt_lengths(value: str) -> tuple[int, ...]:
    try:
        lengths = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise SystemExit("--prompt-chars must be a comma-separated list of integers") from exc
    if any(length < 32 for length in lengths) or len(set(lengths)) != len(lengths):
        raise SystemExit("--prompt-chars values must be unique integers of at least 32")
    return lengths


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unscored baseline/load throughput profile with deterministic local fixtures."
    )
    parser.add_argument("--model", required=True, help="model id to request")
    parser.add_argument("--label", help="output label; defaults to --model")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080")
    parser.add_argument("--api-key", help="bearer token; defaults to $OPENAI_API_KEY")
    parser.add_argument("--concurrency", type=int, default=4, metavar="N", help="parallel clients in the load phase")
    parser.add_argument("--no-baseline", action="store_true", help="skip the sequential baseline phase")
    parser.add_argument("--prompt-chars", default="256,4096,16384", help="comma-separated exact prompt lengths")
    parser.add_argument("--requests-per-length", type=int, default=4, metavar="N")
    parser.add_argument("--max-tokens", type=int, default=256, metavar="N")
    parser.add_argument("--timeout", type=float, default=900, metavar="SECONDS")
    parser.add_argument("--retry-delay", type=float, default=4.0, metavar="SECONDS")
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="use SSE and measure wall-clock TTFB, content TTFT and decode timing",
    )
    parser.add_argument("--make-fixtures", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--no-seed", action="store_true")
    parser.add_argument("--no-reasoning-effort", action="store_true")
    return parser


def _validate_fixtures(cases: list[dict[str, Any]]) -> None:
    ids = [case.get("id") for case in cases]
    if not cases or len(set(ids)) != len(ids):
        raise SystemExit("throughput fixtures must be non-empty and have unique case ids")
    for case in cases:
        if (
            not isinstance(case.get("prompt"), str)
            or case.get("prompt_chars") != len(case["prompt"])
            or not isinstance(case.get("max_tokens"), int)
            or case["max_tokens"] < 1
        ):
            raise SystemExit("throughput fixtures contain an invalid prompt or token budget")


def _resume_state(
    results_path: Path,
    summary_path: Path,
    cases: list[dict[str, Any]],
    config_sha256: str,
    *,
    concurrency: int,
    baseline_enabled: bool,
) -> tuple[list[dict[str, Any]], str]:
    records = qc.resume_records(results_path, REQUIRED_RECORD_FIELDS)
    expected_phases = {"load"} | ({"baseline"} if baseline_enabled else set())
    prompts = {case["id"]: hashlib.sha256(case["prompt"].encode()).hexdigest() for case in cases}
    seen = set()
    run_ids = set()
    for record in records:
        if record["configuration_sha256"] != config_sha256:
            raise SystemExit(
                f"{results_path.name} uses a different workload or request options; "
                "resume with the same options or use another --output-dir"
            )
        phase = record["phase"]
        case_id = record["case_id"]
        expected_concurrency = 1 if phase == "baseline" else concurrency
        if phase not in expected_phases or record.get("concurrency") != expected_concurrency:
            raise SystemExit(f"{results_path.name} contains an incompatible phase or concurrency")
        if case_id not in prompts or record.get("prompt_sha256") != prompts[case_id]:
            raise SystemExit(f"{results_path.name} contains a case absent from the pinned workload")
        key = (phase, case_id)
        if key in seen:
            raise SystemExit(f"{results_path.name} contains duplicate {key!r}; refusing an ambiguous resume")
        seen.add(key)
        if record.get("baseline_enabled") != baseline_enabled:
            raise SystemExit(f"{results_path.name} uses a different baseline mode")
        if record.get("run_id"):
            run_ids.add(record["run_id"])
    if len(run_ids) > 1:
        raise SystemExit(f"{results_path.name} contains multiple run ids")
    run_id = next(iter(run_ids), None)
    if run_id is None and summary_path.exists():
        try:
            previous = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            previous = {}
        if isinstance(previous, dict) and previous.get("configuration_sha256") == config_sha256:
            run_id = previous.get("run_id")
    return records, run_id or str(uuid.uuid4())


def main() -> None:
    args = _parser().parse_args()
    if args.concurrency < 1 or args.requests_per_length < 1 or args.max_tokens < 1:
        raise SystemExit("--concurrency, --requests-per-length and --max-tokens must be at least 1")
    if args.timeout <= 0 or args.retry_delay < 0:
        raise SystemExit("--timeout must be positive and --retry-delay cannot be negative")
    if args.resume and args.make_fixtures:
        raise SystemExit("--resume cannot be combined with --make-fixtures")
    if args.resume and args.overwrite:
        raise SystemExit("--resume and --overwrite are opposites")
    if not args.model.strip() or not (args.label or args.model).strip():
        raise SystemExit("model and label cannot be empty")
    prompt_lengths = _parse_prompt_lengths(args.prompt_chars)
    label = args.label or args.model
    safe_label = qc.model_filename(label)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    fixture_path = args.output_dir / "throughput-fixtures.json"
    results_path = args.output_dir / f"throughput-{safe_label}.jsonl"
    summary_path = args.output_dir / f"throughput-summary-{safe_label}.json"
    if not args.resume and not args.overwrite and results_path.exists() and results_path.stat().st_size:
        raise SystemExit(
            f"{results_path.name} already holds records; pass --resume to continue, "
            "--overwrite to replace it, or use another --output-dir"
        )
    if args.make_fixtures or not fixture_path.exists():
        cases = make_cases(prompt_lengths, args.requests_per_length, args.max_tokens)
        qc.write_fixtures(fixture_path, cases, PROFILE)
    else:
        cases = qc.load_fixtures(fixture_path, PROFILE)
    _validate_fixtures(cases)
    baseline_enabled = not args.no_baseline
    config = configuration(
        cases,
        concurrency=args.concurrency,
        baseline=baseline_enabled,
        send_seed=not args.no_seed,
        send_reasoning_effort=not args.no_reasoning_effort,
        streaming=args.streaming,
    )
    config_sha256 = configuration_sha256(config)
    if args.resume:
        records, run_id = _resume_state(
            results_path,
            summary_path,
            cases,
            config_sha256,
            concurrency=args.concurrency,
            baseline_enabled=baseline_enabled,
        )
    else:
        records, run_id = [], str(uuid.uuid4())
    elapsed_offset = qc.resumed_elapsed_seconds(records, summary_path, run_id) if args.resume else 0.0
    seen = {(record["phase"], record["case_id"]) for record in records}
    phases = (["baseline"] if baseline_enabled else []) + ["load"]
    pending = {
        phase: [case for case in cases if (phase, case["id"]) not in seen]
        for phase in phases
    }
    for phase in phases:
        skipped = len(cases) - len(pending[phase])
        if skipped:
            print(f"{label} {phase}: {skipped} of {len(cases)} requests already recorded, skipping them")
    has_pending = any(pending.values())
    started = time.monotonic()
    api_key = args.api_key if args.api_key is not None else os.environ.get("OPENAI_API_KEY", "")
    with results_path.open("a" if args.resume else "w", encoding="utf-8") as output:
        for phase in phases:
            phase_records = [record for record in records if record["phase"] == phase]
            phase_offset = max(
                (record.get("phase_elapsed_seconds", 0.0) for record in phase_records),
                default=0.0,
            )
            records.extend(
                run_phase(
                    args.base_url,
                    args.model,
                    pending[phase],
                    output,
                    phase=phase,
                    concurrency=1 if phase == "baseline" else args.concurrency,
                    baseline_enabled=baseline_enabled,
                    config_sha256=config_sha256,
                    phase_elapsed_offset=phase_offset,
                    run_started=started,
                    run_elapsed_offset=elapsed_offset,
                    run_id=run_id,
                    timeout=args.timeout,
                    retry_delay=args.retry_delay,
                    send_seed=not args.no_seed,
                    send_reasoning_effort=not args.no_reasoning_effort,
                    api_key=api_key or None,
                    streaming=args.streaming,
                )
            )
    summary = {
        "profile": PROFILE,
        "model": args.model,
        "label": label,
        "run_id": run_id,
        "elapsed_seconds": elapsed_offset + (time.monotonic() - started if has_pending else 0.0),
        "configuration_sha256": config_sha256,
        "configuration": config,
        **summarize_records(records, baseline_enabled=baseline_enabled),
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
