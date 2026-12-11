#!/usr/bin/env python3
"""Mini-RULER long-context profile: 16 deterministic scored cases."""

from __future__ import annotations

import context_cases
import quality_common as qc


if __name__ == "__main__":
    qc.main(
        context_cases.make_cases,
        timeout=1800,
        retry_delay=5.0,
        tolerate_errors=True,
        profile="context",
        description=(
            "Context profile: single/multi-needle, near-label distractors and whole-archive "
            "aggregation at 16K, 64K, 128K and approximately 250K tokens."
        ),
    )
