"""Deterministic mini-RULER cases: retrieval, distractors and aggregation."""

from __future__ import annotations

import hashlib
import re
from functools import lru_cache
from typing import Any


LENGTH_BUDGETS = {"16k": 64_000, "64k": 256_000, "128k": 512_000, "250k": 1_000_000}
SINGLE_FRACTIONS = {"16k": 0.19, "64k": 0.51, "128k": 0.73, "250k": 0.91}
MULTI_COUNTS = {"16k": 3, "64k": 4, "128k": 5, "250k": 3}
TARGET_FRACTIONS = (0.11, 0.29, 0.47, 0.65, 0.83)
NEEDLE_SALT = "ninfer-mini-ruler-v1"
MAX_TOKENS = 4096
PREFIX = (
    "ARCHIVE START. Each record is independent; labels are opaque and must be copied exactly. "
    "Search the full archive, including its beginning and end.\n"
)
FILLER = " provenance cedar quartz lantern delta meadow orbit ember cobalt harbor."
KEY = re.compile(r"K\d{8}Z")


def needle_key(char_budget: int, index: int, bump: int = 0) -> str:
    seed = f"{NEEDLE_SALT}:{char_budget}:{index}:{bump}".encode()
    return f"K{int.from_bytes(hashlib.sha256(seed).digest()[:5], 'big') % 100_000_000:08d}Z"


@lru_cache(maxsize=4)
def archive_lines(char_budget: int) -> tuple[str, ...]:
    """Build a reusable immutable skeleton; task-specific fields are added per case."""
    lines: list[str] = []
    seen: set[str] = set()
    length = len(PREFIX)
    while length < char_budget:
        index = len(lines)
        bump = 0
        key = needle_key(char_budget, index, bump)
        while key in seen:
            bump += 1
            key = needle_key(char_budget, index, bump)
        seen.add(key)
        line = f"Record {index:06d}: storage label {key};" + FILLER * 3 + "\n"
        lines.append(line)
        length += len(line)
    return tuple(lines)


def target_indexes(line_count: int, fractions: tuple[float, ...]) -> list[int]:
    return [min(line_count - 1, max(0, int(line_count * fraction))) for fraction in fractions]


def record_key(lines: tuple[str, ...], index: int) -> str:
    return KEY.search(lines[index]).group(0)


def with_field(line: str, field: str) -> str:
    return line.replace(";", f"; {field};", 1)


def render_archive(
    lines: tuple[str, ...],
    fields: dict[int, str],
    replacement_keys: dict[int, str] | None = None,
) -> str:
    replacements = replacement_keys or {}
    rendered = []
    for index, line in enumerate(lines):
        if index in replacements:
            line = re.sub(r"K\d{8}Z", replacements[index], line, count=1)
        if index in fields:
            line = with_field(line, fields[index])
        rendered.append(line)
    return PREFIX + "".join(rendered) + "ARCHIVE END.\n\n"


def near_key(actual: str, char_budget: int, index: int, existing: set[str]) -> str:
    """Keep the first five digits, making decoys visually close but still unique."""
    bump = 0
    while True:
        seed = f"{NEEDLE_SALT}:decoy:{char_budget}:{index}:{bump}".encode()
        suffix = int.from_bytes(hashlib.sha256(seed).digest()[:4], "big") % 1000
        candidate = f"{actual[:6]}{suffix:03d}Z"
        if candidate != actual and candidate not in existing:
            return candidate
        bump += 1


def case_base(case_id: str, category: str, prompt: str, expected: Any) -> dict[str, Any]:
    return {
        "id": case_id,
        "category": category,
        "prompt": prompt,
        "expected": expected,
        "max_tokens": MAX_TOKENS,
        "approx_chars": len(prompt),
    }


def single_case(length: str, char_budget: int) -> dict[str, Any]:
    lines = archive_lines(char_budget)
    target = target_indexes(len(lines), (SINGLE_FRACTIONS[length],))[0]
    expected = record_key(lines, target)
    archive = render_archive(lines, {target: "needle=single"})
    question = (
        "Exactly one record contains the field `needle=single`. Find that record and copy its "
        "storage label. End with exactly `Key: <label>` and no alternative label."
    )
    case = case_base(f"ruler_single_{length}", f"long_context_single_{length}", archive + question, expected)
    case["target_records"] = [target]
    return case


def multi_case(length: str, char_budget: int) -> dict[str, Any]:
    lines = archive_lines(char_budget)
    count = MULTI_COUNTS[length]
    targets = target_indexes(len(lines), TARGET_FRACTIONS[:count])
    expected = [record_key(lines, target) for target in targets]
    archive = render_archive(lines, {target: "needle=multi" for target in targets})
    question = (
        f"Exactly {count} records contain the field `needle=multi`. Find all of them and copy "
        "their storage labels in record order, earliest first. End with one line: "
        "`Keys: [<label>, <label>, ...]`. Do not include any other labels."
    )
    case = case_base(f"ruler_multi_{length}", f"long_context_multi_{length}", archive + question, expected)
    case["target_records"] = targets
    return case


def distractor_case(length: str, char_budget: int) -> dict[str, Any]:
    lines = archive_lines(char_budget)
    target = target_indexes(len(lines), (SINGLE_FRACTIONS[length],))[0]
    expected = record_key(lines, target)
    existing = {record_key(lines, index) for index in range(len(lines))}
    decoys = [index for index in (target - 2, target - 1, target + 1, target + 2) if 0 <= index < len(lines)]
    fields = {target: "target=PRIMARY", **{index: "target=DECOY" for index in decoys}}
    replacements = {}
    for index in decoys:
        replacements[index] = near_key(expected, char_budget, index, existing)
        existing.add(replacements[index])
    archive = render_archive(lines, fields, replacements)
    question = (
        "One record contains `target=PRIMARY`; nearby records contain `target=DECOY` and visually "
        "similar labels. Copy only the PRIMARY record's storage label. End with exactly "
        "`Key: <label>` and no alternative label."
    )
    case = case_base(
        f"ruler_distractor_{length}", f"long_context_distractor_{length}", archive + question, expected
    )
    case["target_records"] = [target]
    case["decoy_records"] = decoys
    return case


def aggregate_value(char_budget: int, index: int) -> int:
    seed = f"{NEEDLE_SALT}:value:{char_budget}:{index}".encode()
    return 3 + int.from_bytes(hashlib.sha256(seed).digest()[:4], "big") % 95


def aggregate_case(length: str, char_budget: int) -> dict[str, Any]:
    lines = archive_lines(char_budget)
    targets = target_indexes(len(lines), TARGET_FRACTIONS)
    values = [aggregate_value(char_budget, target) for target in targets]
    fields = {target: f"aggregate value={value}" for target, value in zip(targets, values)}
    archive = render_archive(lines, fields)
    question = (
        "Find every record containing an `aggregate value=<integer>` field. Return only valid JSON "
        "with exactly two numeric keys: `sum` (the sum of every such value) and `count` (how many "
        "records contributed). Do not guess the count and do not include the values array."
    )
    expected = {"sum": sum(values), "count": len(values)}
    case = case_base(
        f"ruler_aggregate_{length}", f"long_context_aggregate_{length}", archive + question, expected
    )
    case["target_records"] = targets
    case["aggregate_values"] = values
    return case


def make_cases() -> list[dict[str, Any]]:
    """Return four task types at each of four lengths, with no external dataset fetch."""
    builders = (single_case, multi_case, distractor_case, aggregate_case)
    return [
        builder(length, char_budget)
        for builder in builders
        for length, char_budget in LENGTH_BUDGETS.items()
    ]
