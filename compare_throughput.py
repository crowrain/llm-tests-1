#!/usr/bin/env python3
"""Compare two compatible unscored throughput summaries, second minus first.

Usage:
  python3 compare_throughput.py runs/throughput-a runs/throughput-b
  python3 compare_throughput.py runs/with-two-throughput-summaries
  python3 compare_throughput.py A B --markdown comparison.md --json comparison.json
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


METRICS = {
    "aggregate_output_tps": ("Aggregate output", "rate"),
    "request_throughput_per_second": ("Completed requests", "rate"),
    "latency_p50_seconds": ("Active latency p50", "seconds"),
    "latency_p95_seconds": ("Active latency p95", "seconds"),
    "queue_delay_p50_seconds": ("Queue delay p50", "seconds"),
    "queue_delay_p95_seconds": ("Queue delay p95", "seconds"),
    "backend_decode_tps_p50": ("Backend decode p50", "rate"),
    "backend_decode_tps_p95": ("Backend decode p95", "rate"),
    "backend_prompt_ms_p50": ("Backend prompt p50", "milliseconds"),
    "backend_prompt_ms_p95": ("Backend prompt p95", "milliseconds"),
    "ttfb_p50_seconds": ("Wall TTFB p50", "seconds"),
    "ttfb_p95_seconds": ("Wall TTFB p95", "seconds"),
    "ttft_p50_seconds": ("Content TTFT p50", "seconds"),
    "ttft_p95_seconds": ("Content TTFT p95", "seconds"),
    "wall_decode_tps_p50": ("Wall decode p50", "rate"),
    "wall_decode_tps_p95": ("Wall decode p95", "rate"),
    "content_delta_gap_p50_seconds": ("Content-delta gap p50", "seconds"),
    "content_delta_gap_p95_seconds": ("Content-delta gap p95", "seconds"),
}
SCALING_METRICS = {
    "aggregate_output_tps_ratio": ("Aggregate throughput scaling", "ratio"),
    "latency_p50_ratio": ("Latency ratio", "ratio"),
    "backend_decode_tps_ratio": ("Backend decode ratio", "ratio"),
    "backend_decode_degradation_percent": ("Backend decode degradation", "percent"),
    "ttft_p50_ratio": ("Content TTFT ratio", "ratio"),
    "wall_decode_tps_ratio": ("Wall decode ratio", "ratio"),
    "wall_decode_degradation_percent": ("Wall decode degradation", "percent"),
}


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _comparison(a: Any, b: Any) -> dict[str, Any]:
    number_a, number_b = _number(a), _number(b)
    return {
        "a": number_a,
        "b": number_b,
        "delta": number_b - number_a if number_a is not None and number_b is not None else None,
        "ratio": number_b / number_a if number_a not in (None, 0) and number_b is not None else None,
    }


def compatibility_issues(s_a: dict[str, Any], s_b: dict[str, Any]) -> list[str]:
    """Explain why two throughput summaries cannot be compared like-for-like."""
    issues = []
    config_a, config_b = s_a.get("configuration"), s_b.get("configuration")
    if not isinstance(config_a, dict) or not isinstance(config_b, dict):
        return ["one or both summaries have no configuration metadata"]
    for key, description in (
        ("schema_version", "configuration schema"),
        ("profile", "profile"),
        ("fixtures_sha256", "fixtures"),
        ("baseline_enabled", "baseline mode"),
        ("load_concurrency", "load concurrency"),
        ("request_options", "request options"),
    ):
        if config_a.get(key) != config_b.get(key):
            issues.append(f"{description} differs ({config_a.get(key)!r} != {config_b.get(key)!r})")
    if config_a.get("profile") != "throughput":
        issues.append("profile is not throughput")
    hashes = s_a.get("configuration_sha256"), s_b.get("configuration_sha256")
    for label, value in zip(("A", "B"), hashes):
        if not isinstance(value, str) or not value:
            issues.append(f"{label} summary has no configuration hash")
    if all(isinstance(value, str) and value for value in hashes) and hashes[0] != hashes[1]:
        issues.append("configuration hashes differ")
    if not isinstance(s_a.get("load"), dict) or not isinstance(s_b.get("load"), dict):
        issues.append("one or both summaries have no load phase")
    baseline_expected = config_a.get("baseline_enabled", True)
    if baseline_expected and (not isinstance(s_a.get("baseline"), dict) or not isinstance(s_b.get("baseline"), dict)):
        issues.append("baseline is enabled but missing from one or both summaries")
    if not baseline_expected and (s_a.get("baseline") is not None or s_b.get("baseline") is not None):
        issues.append("load-only summary unexpectedly contains a baseline")
    return issues


def _coverage(phase: dict[str, Any]) -> dict[str, Any]:
    return {
        key: phase.get(key)
        for key in (
            "requests",
            "successful",
            "errors",
            "truncated",
            "streaming_requests",
            "token_measurement_coverage",
        )
    }


def compare(
    s_a: dict[str, Any],
    s_b: dict[str, Any],
    *,
    name_a: str | None = None,
    name_b: str | None = None,
) -> dict[str, Any]:
    issues = compatibility_issues(s_a, s_b)
    if issues:
        raise ValueError("; ".join(issues))
    phases = {}
    for phase_name in ("baseline", "load"):
        phase_a, phase_b = s_a.get(phase_name), s_b.get(phase_name)
        if phase_a is None and phase_b is None:
            continue
        phases[phase_name] = {
            "metrics": {
                key: _comparison(phase_a.get(key), phase_b.get(key))
                for key in METRICS
            },
            "coverage": {"a": _coverage(phase_a), "b": _coverage(phase_b)},
        }
    scaling_a = s_a.get("load_vs_baseline") or {}
    scaling_b = s_b.get("load_vs_baseline") or {}
    return {
        "schema_version": 1,
        "a": {
            "label": name_a or s_a.get("label") or s_a.get("model") or "A",
            "model": s_a.get("model"),
        },
        "b": {
            "label": name_b or s_b.get("label") or s_b.get("model") or "B",
            "model": s_b.get("model"),
        },
        "configuration": s_a["configuration"],
        "phases": phases,
        "scaling": {
            key: {
                "a": _number(scaling_a.get(key)),
                "b": _number(scaling_b.get(key)),
                "delta": _comparison(scaling_a.get(key), scaling_b.get(key))["delta"],
            }
            for key in SCALING_METRICS
        },
    }


def _format(value: Any, kind: str) -> str:
    number = _number(value)
    if number is None:
        return "—"
    if kind == "seconds":
        return f"{number * 1000:.2f} ms"
    if kind == "milliseconds":
        return f"{number:.2f} ms"
    if kind == "fraction":
        return f"{number * 100:.2f}%"
    if kind == "percent":
        return f"{number:.2f}%"
    if kind == "ratio":
        return f"{number:.3f}×"
    return f"{number:.3f}"


def _escape(value: Any) -> str:
    return str(value).replace("|", "\\|")


def render_markdown(report: dict[str, Any]) -> str:
    config = report["configuration"]
    streaming = config.get("request_options", {}).get("streaming", False)
    lines = [
        "# Throughput comparison",
        "",
        f"- **A:** {_escape(report['a']['label'])} (`{_escape(report['a']['model'])}`)",
        f"- **B:** {_escape(report['b']['label'])} (`{_escape(report['b']['model'])}`)",
        f"- Fixtures: `{config['fixtures_sha256']}`",
        f"- Load concurrency: {config['load_concurrency']}; streaming: {str(streaming).lower()}",
        "- Deltas are **B − A**; ratios are **B / A**. Missing telemetry is shown as —.",
        "",
    ]
    for phase_name in ("baseline", "load"):
        phase = report["phases"].get(phase_name)
        if phase is None:
            continue
        lines.extend(
            [
                f"## {phase_name.capitalize()}",
                "",
                f"| Metric | {_escape(report['a']['label'])} | {_escape(report['b']['label'])} | Δ | B/A |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for key, (label, kind) in METRICS.items():
            values = phase["metrics"][key]
            lines.append(
                f"| {label} | {_format(values['a'], kind)} | {_format(values['b'], kind)} | "
                f"{_format(values['delta'], kind)} | {_format(values['ratio'], 'ratio')} |"
            )
        coverage = phase["coverage"]
        lines.extend(
            [
                "",
                "| Coverage | A | B |",
                "|---|---:|---:|",
            ]
        )
        for key in ("requests", "successful", "errors", "truncated"):
            lines.append(f"| {key.capitalize()} | {coverage['a'][key]} | {coverage['b'][key]} |")
        lines.append(
            "| Token measurement coverage | "
            f"{_format(coverage['a']['token_measurement_coverage'], 'fraction')} | "
            f"{_format(coverage['b']['token_measurement_coverage'], 'fraction')} |"
        )
        lines.append("")
    lines.extend(
        [
            "## Load vs baseline scaling",
            "",
            f"| Metric | {_escape(report['a']['label'])} | {_escape(report['b']['label'])} | Δ |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, (label, kind) in SCALING_METRICS.items():
        values = report["scaling"][key]
        lines.append(
            f"| {label} | {_format(values['a'], kind)} | {_format(values['b'], kind)} | "
            f"{_format(values['delta'], kind)} |"
        )
    lines.extend(
        [
            "",
            "Higher throughput is better; lower latency and degradation are better. "
            "No overall winner is inferred from incomplete or differently missing telemetry.",
            "",
        ]
    )
    return "\n".join(lines)


def _summaries_in(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    return sorted(path.glob("throughput-summary-*.json"))


def resolve(paths: list[Path]) -> tuple[tuple[str, dict[str, Any]], tuple[str, dict[str, Any]]]:
    if len(paths) == 1:
        files = _summaries_in(paths[0])
        if len(files) != 2:
            raise SystemExit(
                f"{paths[0]} must contain exactly two throughput-summary-*.json files; found {len(files)}"
            )
    elif len(paths) == 2:
        files = []
        for path in paths:
            matches = _summaries_in(path)
            if len(matches) != 1:
                raise SystemExit(f"{path} must be one summary or a directory with exactly one; found {len(matches)}")
            files.extend(matches)
    else:
        raise SystemExit("pass one directory with two summaries or exactly two summary files/directories")
    resolved = []
    for path in files:
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise SystemExit(f"cannot read throughput summary {path}: {exc}") from exc
        if not isinstance(summary, dict):
            raise SystemExit(f"{path} is not a JSON object")
        name = summary.get("label") or summary.get("model") or path.stem
        resolved.append((name, summary))
    return resolved[0], resolved[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two compatible throughput summaries, second minus first.")
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--markdown", type=Path, help="also write the Markdown report here")
    parser.add_argument("--json", dest="json_path", type=Path, help="also write raw comparison JSON here")
    args = parser.parse_args()
    (name_a, s_a), (name_b, s_b) = resolve(args.paths)
    issues = compatibility_issues(s_a, s_b)
    if issues:
        raise SystemExit(f"refusing a non-like-for-like comparison: {'; '.join(issues)}")
    report = compare(s_a, s_b, name_a=name_a, name_b=name_b)
    markdown = render_markdown(report)
    print(markdown, end="", flush=True)
    if args.markdown:
        args.markdown.write_text(markdown, encoding="utf-8")
    if args.json_path:
        args.json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
