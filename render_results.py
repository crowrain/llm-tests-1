#!/usr/bin/env python3
"""Render RESULTS.md benchmark rows from harness summaries and verify the table.

The results tables are prose curated by hand, but every number in them comes
from a summary-<label>.json. This tool keeps the two in sync:

  python3 render_results.py row runs/2026-12-08-some-run
      print a Markdown row for a new run; the model/backend cells are TODO
      placeholders, every numeric cell is filled from the summary.

  python3 render_results.py --check
      verify every published row against the summary it links: correct/total
      and the accuracy percent, per-category scores, error/truncation counts,
      backend decode median and cold backend prefill by length. Composite rows
      that merge several runs (more than one linked run directory) are reported
      and skipped. Exits non-zero on any mismatch.

Only stdlib is used. The check runs in CI, so a hand edit that disagrees with
the machine-readable summary fails the push instead of silently drifting.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any


BUCKETS = ("16K", "64K", "128K", "180K/262K")
CATEGORIES = ("gsm8k", "arc_challenge", "mmlu", "instruction_json")


def format_ru(value: float, digits: int = 1) -> str:
    # The published tables round half up; Python's float formatting rounds half
    # to even, which would print 148.35 as "148,3" instead of the expected "148,4".
    quantum = Decimal(1).scaleb(-digits)
    rounded = Decimal(repr(float(value))).quantize(quantum, rounding=ROUND_HALF_UP)
    return str(rounded).replace(".", ",")


def emoji_accuracy(correct: int, total: int) -> str:
    if not total:
        return "🟥"
    fraction = correct / total
    if fraction >= 0.9:
        return "🟩"
    return "🟨" if fraction >= 0.75 else "🟥"


def emoji_issues(count: int) -> str:
    if count == 0:
        return "🟩"
    return "🟨" if count <= 8 else "🟥"


def find_summary(run_dir: Path) -> Path:
    summaries = sorted(run_dir.glob("summary-*.json"))
    if len(summaries) != 1:
        raise SystemExit(f"expected exactly one summary-*.json in {run_dir}, found {len(summaries)}")
    return summaries[0]


def elapsed_cell(seconds: Any) -> str:
    if not isinstance(seconds, (int, float)):
        return "TODO"
    total = round(seconds)
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def row_for_run(run_dir: Path) -> str:
    """A ready-to-paste row; only the curated prose cells are left as TODO."""
    summary_path = find_summary(run_dir)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    total, correct = summary["total"], summary["correct"]
    cells = [
        run_dir.name[:10],
        "TODO: модель и квант",
        "TODO: GPU / backend",
        f"{emoji_accuracy(correct, total)} {correct}/{total} ({format_ru(100 * correct / total, 2)}%)",
    ]
    for category in CATEGORIES:
        stats = summary["by_category"].get(category, {})
        cat_correct, cat_total = stats.get("correct", 0), stats.get("total", 0)
        cells.append(f"{emoji_accuracy(cat_correct, cat_total)} {cat_correct}/{cat_total}")
    long_correct = sum(v["correct"] for k, v in summary["by_category"].items() if k.startswith("long_context"))
    long_total = sum(v["total"] for k, v in summary["by_category"].items() if k.startswith("long_context"))
    cells.append(f"{emoji_accuracy(long_correct, long_total)} {long_correct}/{long_total}")
    errors, truncated = summary.get("errors", 0), summary.get("truncated", 0)
    cells.append(f"{emoji_issues(errors)} {errors} / {emoji_issues(truncated)} {truncated}")
    decode = summary.get("median_decode_tps")
    cells.append(format_ru(decode) if isinstance(decode, (int, float)) else "нет данных")
    prefill = summary.get("prefill_by_length", {})
    rates = []
    for bucket in BUCKETS:
        cold = prefill.get(bucket, {}).get("cold", {})
        rate = cold.get("backend_fresh_tps")
        rates.append(format_ru(rate) if isinstance(rate, (int, float)) else "—")
    cells.append(" / ".join(rates) if prefill else "нет данных")
    cells.append(elapsed_cell(summary.get("elapsed_seconds")))
    label = summary_path.name.removeprefix("summary-").removesuffix(".json")
    links = [f"[JSON](runs/{run_dir.name}/{summary_path.name})"]
    prefill_path = run_dir / f"prefill-{label}.jsonl"
    if prefill_path.is_file():
        links.append(f"[prefill](runs/{run_dir.name}/{prefill_path.name})")
    cells.append(" · ".join(links))
    return "| " + " | ".join(cells) + " |"


def parse_pair(cell: str) -> tuple[int, int] | None:
    match = re.search(r"(\d+)\s*/\s*(\d+)", cell)
    return (int(match.group(1)), int(match.group(2))) if match else None


def parse_issue_pair(cell: str) -> tuple[int, int] | None:
    # The errors/truncations cell interleaves emoji: "🟩 0 / 🟥 18".
    numbers = re.findall(r"\d+", cell)
    return (int(numbers[0]), int(numbers[1])) if len(numbers) >= 2 else None


def parse_ru_float(text: str) -> float | None:
    # Tables mix "150,2", "62.5" and space-grouped "1 758,5".
    text = re.sub(r"(?<=\d) (?=\d)", "", text)
    match = re.search(r"\d+(?:[.,]\d+)?", text)
    return float(match.group(0).replace(",", ".")) if match else None


def check_row(cells: list[str], summary: dict[str, Any]) -> list[str]:
    """Compare one published row with its summary; return human-readable problems."""
    problems: list[str] = []

    def expect(condition: bool, message: str) -> None:
        if not condition:
            problems.append(message)

    pair = parse_pair(cells[3])
    expect(pair == (summary["correct"], summary["total"]),
           f"Верно: table {pair}, summary {(summary['correct'], summary['total'])}")
    percent = re.search(r"\((\d+(?:,\d+)?)%\)", cells[3])
    if percent and pair:
        shown = float(percent.group(1).replace(",", "."))
        computed = 100 * summary["correct"] / summary["total"]
        expect(abs(shown - computed) <= 0.011, f"percent: table {shown}, computed {computed:.2f}")
    for index, category in enumerate(CATEGORIES, start=4):
        pair = parse_pair(cells[index])
        stats = summary["by_category"].get(category, {})
        expect(pair == (stats.get("correct"), stats.get("total")),
               f"{category}: table {pair}, summary {(stats.get('correct'), stats.get('total'))}")
    pair = parse_pair(cells[8])
    long_correct = sum(v["correct"] for k, v in summary["by_category"].items() if k.startswith("long_context"))
    long_total = sum(v["total"] for k, v in summary["by_category"].items() if k.startswith("long_context"))
    expect(pair == (long_correct, long_total), f"long_context: table {pair}, summary {(long_correct, long_total)}")
    pair = parse_issue_pair(cells[9])
    expect(pair == (summary.get("errors"), summary.get("truncated")),
           f"errors/truncated: table {pair}, summary {(summary.get('errors'), summary.get('truncated'))}")
    decode = parse_ru_float(cells[10])
    if decode is not None and isinstance(summary.get("median_decode_tps"), (int, float)):
        expect(abs(decode - summary["median_decode_tps"]) <= 0.051,
               f"decode: table {decode}, summary {summary['median_decode_tps']:.2f}")
    if "нет данных" not in cells[11]:
        prefill = summary.get("prefill_by_length", {})
        for segment, bucket in zip(cells[11].split("/"), BUCKETS):
            if "—" in segment:
                continue
            rate = parse_ru_float(segment)
            if rate is None:
                continue
            cold = prefill.get(bucket, {}).get("cold", {})
            actual = cold.get("backend_fresh_tps")
            expect(isinstance(actual, (int, float)) and abs(rate - actual) <= 0.11,
                   f"prefill {bucket}: table {rate}, summary {actual}")
    return problems


def check(results_path: Path) -> int:
    rows = skipped = 0
    failures = 0
    for line_no, line in enumerate(results_path.read_text(encoding="utf-8").splitlines(), 1):
        if not re.match(r"\| 20\d\d-", line):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        run_dirs = sorted(set(re.findall(r"\(runs/([^/)]+)/summary-[^)]+\.json\)", line)))
        if not run_dirs:
            print(f"line {line_no}: no summary link found; the row cannot be verified")
            failures += 1
            continue
        if len(run_dirs) > 1:
            print(f"line {line_no}: skipped (composite row, {len(run_dirs)} runs linked)")
            skipped += 1
            continue
        summary_links = sorted(set(re.findall(r"\((runs/[^/)]+/summary-[^)]+\.json)\)", line)))
        if len(summary_links) != 1:
            print(f"line {line_no}: skipped (composite row, {len(summary_links)} summaries linked)")
            skipped += 1
            continue
        summary = json.loads((results_path.parent / summary_links[0]).read_text(encoding="utf-8"))
        problems = check_row(cells, summary)
        rows += 1
        if problems:
            failures += 1
            for problem in problems:
                print(f"line {line_no} ({run_dirs[0]}): {problem}")
        else:
            print(f"line {line_no}: OK ({run_dirs[0]})")
    print(f"\n{rows} rows checked, {skipped} composite skipped, {failures} with mismatches")
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", nargs="?", choices=["row"], help="render a row for one run directory")
    parser.add_argument("run_dir", nargs="?", type=Path, help="run directory for the row command")
    parser.add_argument("--check", action="store_true", help="verify RESULTS.md against the linked summaries")
    parser.add_argument("--results", type=Path, default=Path("RESULTS.md"), help="path to RESULTS.md")
    args = parser.parse_args()
    if args.check:
        sys.exit(check(args.results))
    if args.command == "row" and args.run_dir:
        print(row_for_run(args.run_dir))
        return
    parser.error("pass --check, or 'row <run-dir>'")


if __name__ == "__main__":
    main()
