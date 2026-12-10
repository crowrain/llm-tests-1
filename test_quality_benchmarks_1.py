#!/usr/bin/env python3
"""Execution-based coding and MATH-500 evaluation: 1,164 scored cases."""

from __future__ import annotations

import benchmark_cases
import quality_common as qc


if __name__ == "__main__":
    qc.main(
        benchmark_cases.make_cases,
        timeout=1200,
        retry_delay=5.0,
        tolerate_errors=True,
        profile="benchmarks",
        description=(
            "Benchmark profile: 164 HumanEval, 500 MBPP and 500 MATH-500 cases; "
            "coding answers execute locally in a child process."
        ),
    )
