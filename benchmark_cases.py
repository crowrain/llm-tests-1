"""Full HumanEval, MBPP and MATH-500 fixtures for the benchmark harness."""

from __future__ import annotations

from typing import Any

import quality_common as qc


HUMANEVAL_COUNT = 164
MBPP_COUNT = 500
MATH500_COUNT = 500
BENCHMARK_MAX_TOKENS = 8192
CODE_TEST_TIMEOUT_SECONDS = 5

HUMANEVAL_INSTRUCTION = (
    "Complete the following Python code. Return only executable Python: either the complete "
    "function (with imports it needs) or an indented continuation of its body. Do not include "
    "tests or explanations.\n\n"
)
MBPP_INSTRUCTION = (
    "Write a Python function for the task below. Return only executable Python code, without "
    "tests or explanations. The function must pass the shown examples and additional hidden tests."
)
MATH500_INSTRUCTION = (
    "Solve the problem carefully. End the response with exactly one final answer in the form "
    "`\\boxed{...}`. Do not add alternative final answers after it.\n\n"
)


def _all_rows(dataset: str, config: str, split: str, count: int) -> list[dict[str, Any]]:
    """Fetch a complete split in stable dataset order and reject a truncated response."""
    rows = qc.get_rows(dataset, config, split, list(range(count)))
    if len(rows) != count:
        raise RuntimeError(f"{dataset} returned {len(rows)} rows instead of {count}")
    return rows


def humaneval_case(row: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "id": f"humaneval_{index:03d}",
        "source_id": row["task_id"],
        "category": "humaneval",
        "prompt": HUMANEVAL_INSTRUCTION + row["prompt"],
        "expected": row["entry_point"],
        "starter_code": row["prompt"],
        "entry_point": row["entry_point"],
        "test": row["test"],
        "test_timeout_seconds": CODE_TEST_TIMEOUT_SECONDS,
        "max_tokens": BENCHMARK_MAX_TOKENS,
    }


def mbpp_case(row: dict[str, Any], index: int) -> dict[str, Any]:
    public_tests = row["test_list"][:3]
    prompt = (
        f"{MBPP_INSTRUCTION}\n\n{row['text']}\n\nExamples:\n" + "\n".join(public_tests)
    )
    return {
        "id": f"mbpp_{index:03d}",
        "source_id": row["task_id"],
        "category": "mbpp",
        "prompt": prompt,
        "expected": "all tests pass",
        "test_setup_code": row.get("test_setup_code", ""),
        "test_list": list(row["test_list"]),
        "challenge_test_list": list(row.get("challenge_test_list", [])),
        "test_timeout_seconds": CODE_TEST_TIMEOUT_SECONDS,
        "max_tokens": BENCHMARK_MAX_TOKENS,
    }


def math500_case(row: dict[str, Any], index: int) -> dict[str, Any]:
    return {
        "id": f"math500_{index:03d}",
        "source_id": row["unique_id"],
        "category": "math500",
        "subject": row["subject"],
        "level": row["level"],
        "prompt": MATH500_INSTRUCTION + row["problem"],
        "expected": row["answer"],
        "max_tokens": BENCHMARK_MAX_TOKENS,
    }


def make_cases() -> list[dict[str, Any]]:
    """Return the complete standard splits: 164 + 500 + 500 scored cases."""
    humaneval = _all_rows("openai/openai_humaneval", "openai_humaneval", "test", HUMANEVAL_COUNT)
    mbpp = _all_rows("google-research-datasets/mbpp", "full", "test", MBPP_COUNT)
    math500 = _all_rows("HuggingFaceH4/MATH-500", "default", "test", MATH500_COUNT)
    return [
        *(humaneval_case(row, index) for index, row in enumerate(humaneval)),
        *(mbpp_case(row, index) for index, row in enumerate(mbpp)),
        *(math500_case(row, index) for index, row in enumerate(math500)),
    ]
