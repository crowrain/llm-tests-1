#!/usr/bin/env python3
"""Side-by-side A/B comparison of two llm-tests-1 summaries.

Reads the summary-<model>.json files the harnesses write and answers the
question the harnesses exist for: which deployment answered better, and how
fast? It first verifies that profile, fixtures, recorded selection and request options match,
then prints accuracy over scored responses alongside request accuracy, truncation,
errors, decode speed, and separate prefill rates by input length and cache state.

When the results-<label>.jsonl files sit next to the summaries, the comparison
also runs a paired per-case analysis: a McNemar test over the discordant cases
and a 95% confidence interval for the accuracy delta. Repeated attempts are
averaged within each case, so they do not inflate the independent sample size;
McNemar is omitted for those fractional per-case means. Error records and cases
missing on either side are excluded from the pairing, matching the
accuracy_excluding_errors convention; --no-paired skips this step.

Usage:
  python3 compare_quality.py runs/2026-09-27
  python3 compare_quality.py runs/day-a runs/day-b
  python3 compare_quality.py runs/a/summary-model-a.json runs/b/summary-model-b.json
  python3 compare_quality.py runs/2026-09-27 --output comparison.json

With one argument it must be an output directory containing exactly two
summaries (compared in file-name order); with two, each is a summary file or
a directory with exactly one summary. Deltas are second minus first.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


Pair = tuple[str, dict[str, Any]]


def _load_summary(path: Path) -> Pair:
    summary = json.loads(path.read_text(encoding="utf-8"))
    name = summary.get("label") or summary.get("model") or path.name.removeprefix("summary-").removesuffix(".json")
    return name, summary


def compatibility_issues(s_a: dict[str, Any], s_b: dict[str, Any]) -> list[str]:
    """Explain why two summaries are not proven to cover the same work."""
    identity_a = s_a.get("run_identity")
    identity_b = s_b.get("run_identity")
    if not isinstance(identity_a, dict) or not isinstance(identity_b, dict):
        return ["one or both summaries have no run_identity (they predate compatibility metadata)"]
    issues = []
    required = {
        "schema_version",
        "profile",
        "fixtures_sha256",
        "selection_sha256",
        "case_ids",
        "request_options",
    }
    for side, identity in (("first", identity_a), ("second", identity_b)):
        missing = sorted(required - identity.keys())
        if missing:
            issues.append(f"{side} run_identity is missing {', '.join(missing)}")
    if issues:
        return issues
    versions = (identity_a["schema_version"], identity_b["schema_version"])
    if versions[0] != versions[1] or versions[0] not in (1, 2):
        issues.append(
            "unsupported run_identity schema "
            f"({versions[0]!r}, {versions[1]!r})"
        )
    if versions == (2, 2):
        for side, identity in (("first", identity_a), ("second", identity_b)):
            missing = sorted({"probe_sha256", "probe_selection_sha256"} - identity.keys())
            if missing:
                issues.append(f"{side} run_identity is missing {', '.join(missing)}")
    for key, description in (
        ("profile", "harness profile"),
        ("fixtures_sha256", "full fixture set"),
        ("selection_sha256", "scored case selection"),
        ("request_options", "request and concurrency options"),
        ("probe_sha256", "full prefill probe set"),
        ("probe_selection_sha256", "recorded prefill probes"),
    ):
        value_a, value_b = identity_a.get(key), identity_b.get(key)
        if key == "request_options" and isinstance(value_a, dict) and isinstance(value_b, dict):
            # Older summaries implicitly used one repeat and no automatic truncation retry.
            defaults = {"repeat": 1, "retry_truncated": False}
            value_a, value_b = {**defaults, **value_a}, {**defaults, **value_b}
        if value_a != value_b:
            issues.append(f"{description} differs ({value_a!r} != {value_b!r})")
    return issues


def quality_accuracy(summary: dict[str, Any]) -> Any:
    """Accuracy over actual model responses; transport failures are availability, not quality."""
    if "accuracy_excluding_errors" in summary:
        return summary.get("accuracy_excluding_errors")
    return summary.get("accuracy")


def mcnemar_pvalue(only_a: int, only_b: int) -> tuple[str, float]:
    """Two-sided McNemar p-value over the discordant pairs.

    Exact binomial below 25 discordant pairs, chi-square with continuity
    correction above; no discordant pairs means no evidence of a difference.
    """
    discordant = only_a + only_b
    if discordant == 0:
        return "no discordant pairs", 1.0
    if discordant < 25:
        tail = sum(math.comb(discordant, i) for i in range(min(only_a, only_b) + 1))
        p_value = min(1.0, 2 * tail / 2**discordant)
        return "exact binomial", p_value
    chi2 = (abs(only_a - only_b) - 1) ** 2 / discordant
    return "chi-square, continuity-corrected", math.erfc(math.sqrt(chi2 / 2))


def paired_analysis(records_a: dict[str, dict], records_b: dict[str, dict]) -> dict[str, Any]:
    """Pair two runs case by case and quantify the accuracy difference.

    Only cases scored on both sides count: error records are infrastructure,
    not quality, and unmatched ids are not common work. The confidence
    interval is a paired Wald interval over per-case correctness differences,
    second minus first. Repeated attempts are averaged within each case, so they
    do not inflate the sample size; McNemar remains limited to binary single runs.
    """
    ids_a, ids_b = set(records_a), set(records_b)
    both_correct = only_a = only_b = both_wrong = error_pairs = repeated_cases = 0
    differences: list[float] = []
    for case_id in sorted(ids_a & ids_b):
        rec_a, rec_b = records_a[case_id], records_b[case_id]
        if rec_a.get("error") or rec_b.get("error"):
            error_pairs += 1
            continue
        repeated = rec_a.get("attempts", 1) > 1 or rec_b.get("attempts", 1) > 1
        correct_a = float(rec_a.get("correct", False)) if repeated else float(bool(rec_a.get("correct")))
        correct_b = float(rec_b.get("correct", False)) if repeated else float(bool(rec_b.get("correct")))
        differences.append(correct_b - correct_a)
        if repeated:
            repeated_cases += 1
        elif correct_a and correct_b:
            both_correct += 1
        elif correct_a:
            only_a += 1
        elif correct_b:
            only_b += 1
        else:
            both_wrong += 1
    n = len(differences)
    delta = sum(differences) / n if n else None
    ci95 = None
    if n >= 2:
        variance = sum((d - delta) ** 2 for d in differences) / (n - 1)
        half_width = 1.96 * math.sqrt(variance / n)
        ci95 = [delta - half_width, delta + half_width]
    mcnemar = None
    if not repeated_cases:
        method, p_value = mcnemar_pvalue(only_a, only_b)
        mcnemar = {"method": method, "p_value": p_value}
    return {
        "paired_cases": n,
        "repeated_cases": repeated_cases,
        "both_correct": both_correct,
        "only_a": only_a,
        "only_b": only_b,
        "both_wrong": both_wrong,
        "excluded": {
            "error_pairs": error_pairs,
            "only_in_a": len(ids_a - ids_b),
            "only_in_b": len(ids_b - ids_a),
        },
        "delta_accuracy": delta,
        "ci95": ci95,
        "mcnemar": mcnemar,
    }


def _results_path(path: Path) -> Path | None:
    """Locate the results-<label>.jsonl that belongs to a summary path."""
    if path.is_dir():
        summaries = sorted(path.glob("summary-*.json"))
        if len(summaries) != 1:
            return None
        path = summaries[0]
    if not path.name.startswith("summary-"):
        return None
    candidate = path.with_name("results-" + path.name.removeprefix("summary-")).with_suffix(".jsonl")
    return candidate if candidate.is_file() else None


def _read_records(path: Path) -> dict[str, dict]:
    grouped: dict[str, list[dict]] = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            record = json.loads(line)
            if isinstance(record, dict) and isinstance(record.get("id"), str):
                grouped.setdefault(record["id"], []).append(record)
    records: dict[str, dict] = {}
    for case_id, attempts in grouped.items():
        if len(attempts) == 1 or not any("repeat" in record for record in attempts):
            records[case_id] = attempts[-1]
            continue
        # Cases, not attempts, are the independent units in a paired comparison.
        # An infrastructure error in any repeat excludes the whole case on that side.
        records[case_id] = {
            "id": case_id,
            "correct": sum(bool(record.get("correct")) for record in attempts) / len(attempts),
            "error": (
                "one or more repeated requests failed" if any(record.get("error") for record in attempts) else None
            ),
            "attempts": len(attempts),
        }
    return records


def load_paired(paths: list[Path]) -> dict[str, Any] | None:
    """Run the paired analysis when both runs' results files are available."""
    if len(paths) == 1:
        if not paths[0].is_dir():
            return None
        sources = sorted(paths[0].glob("summary-*.json"))
    else:
        sources = paths
    results = [_results_path(path) for path in sources]
    if len(results) != 2 or not all(results):
        return None
    return paired_analysis(_read_records(results[0]), _read_records(results[1]))


def resolve(paths: list[Path]) -> tuple[Pair, Pair]:
    """Resolve one or two paths into exactly two (model, summary) pairs."""
    if len(paths) == 1:
        directory = paths[0]
        if not directory.is_dir():
            raise SystemExit("a single argument must be an output directory containing two summaries")
        summaries = sorted(directory.glob("summary-*.json"))
        if len(summaries) != 2:
            raise SystemExit(f"expected exactly two summary-*.json files in {directory}, found {len(summaries)}")
        return _load_summary(summaries[0]), _load_summary(summaries[1])
    pairs: list[Pair] = []
    for path in paths:
        if path.is_file():
            pairs.append(_load_summary(path))
        elif path.is_dir():
            summaries = sorted(path.glob("summary-*.json"))
            if len(summaries) != 1:
                raise SystemExit(f"expected exactly one summary-*.json file in {path}, found {len(summaries)}")
            pairs.append(_load_summary(summaries[0]))
        else:
            raise SystemExit(f"no such file or directory: {path}")
    return pairs[0], pairs[1]


def _pct(value: Any) -> str:
    return "–" if not isinstance(value, (int, float)) else f"{100 * value:.1f}%"


def _pp(a: Any, b: Any) -> str:
    """Delta in percentage points (second minus first)."""
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
        return "–"
    return f"{100 * (b - a):+.1f} pp"


def _rel(a: Any, b: Any) -> str:
    """Relative delta in percent (second minus first, relative to the first)."""
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or a <= 0:
        return "–"
    return f"{100 * (b - a) / a:+.1f}%"


def _num(value: Any, digits: int = 1) -> str:
    return "–" if not isinstance(value, (int, float)) else f"{value:.{digits}f}"


def _count(value: Any) -> str:
    return "–" if not isinstance(value, int) else str(value)


def _signed(a: Any, b: Any) -> str:
    if not isinstance(a, int) or not isinstance(b, int):
        return "–"
    return f"{b - a:+d}"


def render(
    name_a: str, s_a: dict[str, Any], name_b: str, s_b: dict[str, Any], paired: dict[str, Any] | None = None
) -> str:
    width = max(len(name_a), len(name_b))
    lines = [f"{name_a} vs {name_b}", ""]

    def row(label: str, a: str, b: str, delta: str = "–") -> str:
        return f"  {label:<16} {a:<{width}} {b:<{width}} {delta}"

    lines.append("Overall")
    acc_a, acc_b = quality_accuracy(s_a), quality_accuracy(s_b)
    lines.append(row("scored accuracy", _pct(acc_a), _pct(acc_b), _pp(acc_a, acc_b)))
    raw_a, raw_b = s_a.get("accuracy"), s_b.get("accuracy")
    lines.append(row("request accuracy", _pct(raw_a), _pct(raw_b), _pp(raw_a, raw_b)))
    lines.append(
        row(
            "correct",
            f"{_count(s_a.get('correct'))}/{_count(s_a.get('total'))}",
            f"{_count(s_b.get('correct'))}/{_count(s_b.get('total'))}",
        )
    )
    trunc_a, trunc_b = s_a.get("truncated"), s_b.get("truncated")
    lines.append(row("truncated", _count(trunc_a), _count(trunc_b), _signed(trunc_a, trunc_b)))
    err_a, err_b = s_a.get("errors"), s_b.get("errors")
    lines.append(row("errors", _count(err_a), _count(err_b), _signed(err_a, err_b)))
    if s_a.get("truncation_retries") or s_b.get("truncation_retries"):
        for label, key in (
            ("budget retries", "truncation_retries"),
            ("retry completed", "truncation_retry_completed"),
            ("retry errors", "truncation_retry_errors"),
        ):
            value_a, value_b = s_a.get(key), s_b.get(key)
            lines.append(row(label, _count(value_a), _count(value_b), _signed(value_a, value_b)))
    if s_a.get("repeat") or s_b.get("repeat"):
        repeat_a = (s_a.get("repeat") or {}).get("agreement")
        repeat_b = (s_b.get("repeat") or {}).get("agreement")
        lines.append(row("repeat agreement", _pct(repeat_a), _pct(repeat_b)))
    lines.append("")
    lines.append("By category (accuracy, Δ = second − first)")
    categories = sorted(set(s_a.get("by_category", {})) | set(s_b.get("by_category", {})))
    for category in categories:
        cat_a = s_a.get("by_category", {}).get(category)
        cat_b = s_b.get("by_category", {}).get(category)
        cat_acc_a = quality_accuracy(cat_a) if isinstance(cat_a, dict) else None
        cat_acc_b = quality_accuracy(cat_b) if isinstance(cat_b, dict) else None
        lines.append(row(category, _pct(cat_acc_a), _pct(cat_acc_b), _pp(cat_acc_a, cat_acc_b)))
    lines.append("")
    lines.append("Decode speed (backend) and TTFT (prompt processing)")
    dec_a, dec_b = s_a.get("median_decode_tps"), s_b.get("median_decode_tps")
    lines.append(row("decode tps", _num(dec_a), _num(dec_b), _rel(dec_a, dec_b)))
    for label, key in (
        ("decode p5", "decode_tps_p5"),
        ("decode p95", "decode_tps_p95"),
        ("TTFT median ms", "median_ttft_ms"),
        ("TTFT p95 ms", "ttft_ms_p95"),
    ):
        value_a, value_b = s_a.get(key), s_b.get(key)
        if value_a is None and value_b is None:
            continue
        lines.append(row(label, _num(value_a), _num(value_b), _rel(value_a, value_b)))
    buckets = ("<512", "16K", "64K", "128K", "180K/262K")
    if s_a.get("prefill_by_length") or s_b.get("prefill_by_length"):
        lines.extend(("", "Prefill by input length (one output token; observed cache state)"))
        for bucket in buckets:
            a_bucket = s_a.get("prefill_by_length", {}).get(bucket)
            b_bucket = s_b.get("prefill_by_length", {}).get(bucket)
            if not a_bucket and not b_bucket:
                continue
            lines.append(bucket)
            for state in ("cold", "cached"):
                a_state = (a_bucket or {}).get(state, {})
                b_state = (b_bucket or {}).get(state, {})
                lines.append(row(f"{state} samples", _count(a_state.get("samples")), _count(b_state.get("samples"))))
                for label, key in (("wall input t/s", "wall_input_tps"), ("backend fresh t/s", "backend_fresh_tps")):
                    a_value, b_value = a_state.get(key), b_state.get(key)
                    lines.append(row(f"{state} {label}", _num(a_value), _num(b_value), _rel(a_value, b_value)))
            if (a_bucket or {}).get("unknown") or (b_bucket or {}).get("unknown"):
                for phase in ("planned_cold", "planned_repeat"):
                    a_value = (a_bucket or {}).get(phase, {}).get("wall_input_tps")
                    b_value = (b_bucket or {}).get(phase, {}).get("wall_input_tps")
                    lines.append(row(f"{phase} wall t/s", _num(a_value), _num(b_value), _rel(a_value, b_value)))
    if paired:
        excluded = paired["excluded"]
        lines.extend(("", f"Paired comparison ({paired['paired_cases']} cases scored by both)"))
        if paired.get("repeated_cases"):
            lines.append("  repeated attempts are averaged within each independent case")
        else:
            lines.append(
                f"  both correct {paired['both_correct']}, only {name_a} {paired['only_a']}, "
                f"only {name_b} {paired['only_b']}, both wrong {paired['both_wrong']}"
            )
        lines.append(
            f"  excluded: {excluded['error_pairs']} error pairs, "
            f"{excluded['only_in_a']} only in {name_a}, {excluded['only_in_b']} only in {name_b}"
        )
        if paired["delta_accuracy"] is not None:
            delta_pp = 100 * paired["delta_accuracy"]
            ci = paired["ci95"]
            interval = f", 95% CI [{100 * ci[0]:+.2f}, {100 * ci[1]:+.2f}] pp" if ci else ""
            lines.append(f"  accuracy delta {delta_pp:+.2f} pp{interval}")
        mcnemar = paired["mcnemar"]
        if mcnemar is None:
            lines.append("  McNemar is not applicable to fractional per-case repeat means")
        else:
            p_value = mcnemar["p_value"]
            verdict = "not significant" if p_value >= 0.05 else "significant"
            lines.append(
                f"  McNemar p = {p_value:.4f} ({mcnemar['method']}; discordant "
                f"{paired['only_a']} vs {paired['only_b']}) — {verdict} at alpha 0.05"
            )
    return "\n".join(lines)


def as_json(
    name_a: str, s_a: dict[str, Any], name_b: str, s_b: dict[str, Any], paired: dict[str, Any] | None = None
) -> dict[str, Any]:
    def subset(summary: dict[str, Any]) -> dict[str, Any]:
        return {
            key: summary.get(key)
            for key in (
                "accuracy",
                "accuracy_excluding_errors",
                "correct",
                "total",
                "truncated",
                "truncation_retries",
                "truncation_retry_completed",
                "truncation_retry_errors",
                "errors",
                "answer_empty",
                "repeat",
                "median_decode_tps",
                "decode_tps_p5",
                "decode_tps_p95",
                "median_ttft_ms",
                "ttft_ms_p95",
            )
        }

    def delta(a: Any, b: Any) -> Any:
        return (b - a) if isinstance(a, (int, float)) and isinstance(b, (int, float)) else None

    def side(name: str, summary: dict[str, Any]) -> dict[str, Any]:
        return {
            "name": name,
            "model": summary.get("model") or name,
            "label": summary.get("label") or name,
            "prefill_by_length": summary.get("prefill_by_length", {}),
            **subset(summary),
        }

    by_category: dict[str, Any] = {}
    categories = sorted(set(s_a.get("by_category", {})) | set(s_b.get("by_category", {})))
    for category in categories:
        cat_a = s_a.get("by_category", {}).get(category, {})
        cat_b = s_b.get("by_category", {}).get(category, {})
        acc_a = quality_accuracy(cat_a)
        acc_b = quality_accuracy(cat_b)
        by_category[category] = {"a": acc_a, "b": acc_b, "delta": delta(acc_a, acc_b)}
    prefill_deltas: dict[str, Any] = {}
    for bucket in sorted(set(s_a.get("prefill_by_length", {})) | set(s_b.get("prefill_by_length", {}))):
        a_bucket = s_a.get("prefill_by_length", {}).get(bucket, {})
        b_bucket = s_b.get("prefill_by_length", {}).get(bucket, {})
        prefill_deltas[bucket] = {}
        for state in ("cold", "cached", "planned_cold", "planned_repeat"):
            a_state, b_state = a_bucket.get(state, {}), b_bucket.get(state, {})
            prefill_deltas[bucket][state] = {
                key: delta(a_state.get(key), b_state.get(key))
                for key in ("wall_input_tps", "backend_fresh_tps")
            }
    return {
        "a": side(name_a, s_a),
        "b": side(name_b, s_b),
        "delta_accuracy": delta(quality_accuracy(s_a), quality_accuracy(s_b)),
        "delta_request_accuracy": delta(s_a.get("accuracy"), s_b.get("accuracy")),
        "by_category": by_category,
        "delta_prefill_by_length": prefill_deltas,
        "paired": paired,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two llm-tests-1 summaries side by side.")
    parser.add_argument(
        "paths",
        nargs="+",
        type=Path,
        help="one output directory with two summaries, or two summary files / directories",
    )
    parser.add_argument("--output", type=Path, help="also write the comparison as JSON to this path")
    parser.add_argument(
        "--allow-incompatible",
        action="store_true",
        help="compare even when profile/fixture/selection/request identity is missing or differs",
    )
    parser.add_argument(
        "--no-paired",
        action="store_true",
        help="skip the paired per-case analysis even when results files are available",
    )
    args = parser.parse_args()
    if not 1 <= len(args.paths) <= 2:
        raise SystemExit("pass one output directory or exactly two summaries")
    (name_a, s_a), (name_b, s_b) = resolve(args.paths)
    issues = compatibility_issues(s_a, s_b)
    if issues and not args.allow_incompatible:
        details = "; ".join(issues)
        raise SystemExit(
            f"refusing a non-like-for-like comparison: {details}. "
            "Use --allow-incompatible only if this difference is intentional"
        )
    paired = None if args.no_paired else load_paired(args.paths)
    print(render(name_a, s_a, name_b, s_b, paired=paired), flush=True)
    if args.output:
        report = as_json(name_a, s_a, name_b, s_b, paired=paired)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
