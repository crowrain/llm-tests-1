#!/usr/bin/env python3
"""Run one throughput profile at several concurrency levels and summarize the curve.

Usage:
  python3 sweep_throughput.py --model my-model --output-dir runs/sweep \
    --concurrency 1,2,4,8 --streaming

Other arguments are forwarded to test_throughput_1.py. Each level gets its own
concurrency-N subdirectory and therefore an independent configuration/resume identity.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any


WORKLOAD_KEYS = ("schema_version", "profile", "fixtures_sha256", "baseline_enabled", "request_options")
LEVEL_METRICS = {
    "aggregate_output_tps": ("Aggregate tok/s", "rate"),
    "request_throughput_per_second": ("Requests/s", "rate"),
    "latency_p50_seconds": ("Latency p50", "seconds"),
    "latency_p95_seconds": ("Latency p95", "seconds"),
    "ttft_p50_seconds": ("Content TTFT p50", "seconds"),
    "wall_decode_tps_p50": ("Wall decode p50", "rate"),
}
TRANSITION_METRICS = {
    "aggregate_output_tps": ("Aggregate tok/s", "rate"),
    "request_throughput_per_second": ("Requests/s", "rate"),
    "latency_p50_seconds": ("Latency p50", "seconds"),
    "latency_p95_seconds": ("Latency p95", "seconds"),
    "ttft_p50_seconds": ("Content TTFT p50", "seconds"),
    "wall_decode_tps_p50": ("Wall decode p50", "rate"),
}


def parse_levels(value: str) -> tuple[int, ...]:
    try:
        levels = tuple(int(item.strip()) for item in value.split(","))
    except ValueError as exc:
        raise SystemExit("--concurrency must be a comma-separated list of integers") from exc
    if len(levels) < 2:
        raise SystemExit("a sweep requires at least two concurrency levels")
    if any(level < 1 for level in levels):
        raise SystemExit("concurrency levels must be at least 1")
    if len(set(levels)) != len(levels):
        raise SystemExit("concurrency levels must be unique")
    return tuple(sorted(levels))


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _comparison(a: Any, b: Any) -> dict[str, Any]:
    number_a, number_b = _number(a), _number(b)
    return {
        "from": number_a,
        "to": number_b,
        "delta": number_b - number_a if number_a is not None and number_b is not None else None,
        "ratio": number_b / number_a if number_a not in (None, 0) and number_b is not None else None,
    }


def compatibility_issues(entries: list[tuple[int, dict[str, Any]]]) -> list[str]:
    """Reject accidental cross-model, cross-workload or malformed sweep summaries."""
    if len(entries) < 2:
        return ["a sweep requires at least two summaries"]
    levels = [level for level, _ in entries]
    if len(set(levels)) != len(levels):
        return ["concurrency levels must be unique"]
    first = entries[0][1]
    reference = first.get("configuration")
    if not isinstance(reference, dict):
        return ["the first summary has no configuration metadata"]
    issues = []
    for level, summary in entries:
        config = summary.get("configuration")
        if not isinstance(config, dict):
            issues.append(f"concurrency {level}: no configuration metadata")
            continue
        if config.get("load_concurrency") != level:
            issues.append(f"concurrency {level}: summary declares {config.get('load_concurrency')!r}")
        for key in WORKLOAD_KEYS:
            if config.get(key) != reference.get(key):
                issues.append(f"concurrency {level}: {key} differs from the first summary")
        if config.get("profile") != "throughput":
            issues.append(f"concurrency {level}: profile is not throughput")
        if not isinstance(summary.get("configuration_sha256"), str) or not summary["configuration_sha256"]:
            issues.append(f"concurrency {level}: no configuration hash")
        if summary.get("model") != first.get("model") or summary.get("label") != first.get("label"):
            issues.append(f"concurrency {level}: model or label differs from the first summary")
        if not isinstance(summary.get("load"), dict):
            issues.append(f"concurrency {level}: no load phase")
        baseline_expected = config.get("baseline_enabled", True)
        if baseline_expected and not isinstance(summary.get("baseline"), dict):
            issues.append(f"concurrency {level}: baseline is enabled but missing")
        if not baseline_expected and summary.get("baseline") is not None:
            issues.append(f"concurrency {level}: load-only summary unexpectedly contains a baseline")
    return issues


def build_report(entries: list[tuple[int, dict[str, Any]]]) -> dict[str, Any]:
    entries = sorted(entries, key=lambda entry: entry[0])
    issues = compatibility_issues(entries)
    if issues:
        raise ValueError("; ".join(issues))
    first = entries[0][1]
    levels = [
        {
            "concurrency": concurrency,
            "source_dir": f"concurrency-{concurrency}",
            "label": summary.get("label"),
            "model": summary.get("model"),
            "configuration_sha256": summary["configuration_sha256"],
            "baseline": summary.get("baseline"),
            "load": summary["load"],
            "load_vs_baseline": summary.get("load_vs_baseline"),
        }
        for concurrency, summary in entries
    ]
    transitions = []
    for previous, current in zip(levels, levels[1:]):
        transitions.append(
            {
                "from_concurrency": previous["concurrency"],
                "to_concurrency": current["concurrency"],
                "metrics": {
                    key: _comparison(previous["load"].get(key), current["load"].get(key))
                    for key in TRANSITION_METRICS
                },
                "errors": _comparison(previous["load"].get("errors"), current["load"].get("errors")),
            }
        )
    config = first["configuration"]
    return {
        "schema_version": 1,
        "label": first.get("label"),
        "model": first.get("model"),
        "configuration": {key: config.get(key) for key in WORKLOAD_KEYS},
        "levels": levels,
        "transitions": transitions,
    }


def _format(value: Any, kind: str) -> str:
    number = _number(value)
    if number is None:
        return "—"
    if kind == "seconds":
        return f"{number * 1000:.2f} ms"
    if kind == "fraction":
        return f"{number * 100:.2f}%"
    if kind == "ratio":
        return f"{number:.3f}×"
    if kind == "count":
        return f"{number:g}"
    return f"{number:.3f}"


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def render_markdown(report: dict[str, Any]) -> str:
    config = report["configuration"]
    streaming = config.get("request_options", {}).get("streaming", False)
    lines = [
        "# Throughput concurrency sweep",
        "",
        f"- **Model:** {_escape(report['model'])} (`{_escape(report['label'])}`)",
        f"- Fixtures: `{config['fixtures_sha256']}`",
        f"- Baseline per level: {str(config['baseline_enabled']).lower()}; streaming: {str(streaming).lower()}",
        "- Missing telemetry is shown as —. No optimal concurrency is selected automatically.",
        "",
        "## Levels",
        "",
        "| Concurrency | Aggregate tok/s | Requests/s | Latency p50 | Latency p95 | Content TTFT p50 | "
        "Wall decode p50 | Errors | Token coverage | Load/baseline tok/s |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for level in report["levels"]:
        load = level["load"]
        scaling = level.get("load_vs_baseline") or {}
        values = [_format(load.get(key), kind) for key, (_, kind) in LEVEL_METRICS.items()]
        values.extend(
            [
                _format(load.get("errors"), "count"),
                _format(load.get("token_measurement_coverage"), "fraction"),
                _format(scaling.get("aggregate_output_tps_ratio"), "ratio"),
            ]
        )
        lines.append(f"| {level['concurrency']} | " + " | ".join(values) + " |")
    lines.extend(
        [
            "",
            "## Adjacent-level transitions",
            "",
            "Ratios are **higher / lower concurrency**. Throughput ratios above 1 are improvements; "
            "latency ratios above 1 are regressions.",
            "",
            "| Change | Aggregate Δ | Aggregate × | Requests/s × | Latency p50 × | Latency p95 × | "
            "Content TTFT p50 × | Wall decode p50 × | Errors Δ |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for transition in report["transitions"]:
        metrics = transition["metrics"]
        values = [
            _format(metrics["aggregate_output_tps"]["delta"], "rate"),
            *[
                _format(metrics[key]["ratio"], "ratio")
                for key in (
                    "aggregate_output_tps",
                    "request_throughput_per_second",
                    "latency_p50_seconds",
                    "latency_p95_seconds",
                    "ttft_p50_seconds",
                    "wall_decode_tps_p50",
                )
            ],
            _format(transition["errors"]["delta"], "count"),
        ]
        change = f"{transition['from_concurrency']} → {transition['to_concurrency']}"
        lines.append(f"| {change} | " + " | ".join(values) + " |")
    lines.append("")
    return "\n".join(lines)


def _load_summary(directory: Path) -> dict[str, Any]:
    files = sorted(directory.glob("throughput-summary-*.json"))
    if len(files) != 1:
        raise SystemExit(f"{directory} must contain exactly one throughput summary; found {len(files)}")
    try:
        summary = json.loads(files[0].read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SystemExit(f"cannot read throughput summary {files[0]}: {exc}") from exc
    if not isinstance(summary, dict):
        raise SystemExit(f"{files[0]} is not a JSON object")
    return summary


def run_sweep(levels: tuple[int, ...], root: Path, forwarded: list[str]) -> dict[str, Any]:
    root.mkdir(parents=True, exist_ok=True)
    entries = []
    script = Path(__file__).resolve().with_name("test_throughput_1.py")
    for level in levels:
        directory = root / f"concurrency-{level}"
        command = [
            sys.executable,
            str(script),
            "--output-dir",
            str(directory),
            "--concurrency",
            str(level),
            *forwarded,
        ]
        try:
            subprocess.run(command, check=True)
        except subprocess.CalledProcessError as exc:
            raise SystemExit(f"throughput run failed at concurrency {level} with exit code {exc.returncode}") from exc
        entries.append((level, _load_summary(directory)))
    return build_report(entries)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run isolated throughput measurements at several concurrency levels.",
        epilog="All other arguments are forwarded to test_throughput_1.py.",
    )
    parser.add_argument("--concurrency", required=True, metavar="N,N,...", help="at least two unique levels")
    parser.add_argument("--output-dir", type=Path, required=True, help="root directory for level runs and reports")
    parser.add_argument("--markdown", type=Path, help="Markdown path; default: OUTPUT_DIR/throughput-sweep.md")
    parser.add_argument(
        "--json", dest="json_path", type=Path, help="JSON path; default: OUTPUT_DIR/throughput-sweep.json"
    )
    args, forwarded = parser.parse_known_args()
    levels = parse_levels(args.concurrency)
    try:
        report = run_sweep(levels, args.output_dir, forwarded)
    except ValueError as exc:
        raise SystemExit(f"cannot build throughput sweep: {exc}") from exc
    markdown = render_markdown(report)
    markdown_path = args.markdown or args.output_dir / "throughput-sweep.md"
    json_path = args.json_path or args.output_dir / "throughput-sweep.json"
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(markdown, end="", flush=True)


if __name__ == "__main__":
    main()
