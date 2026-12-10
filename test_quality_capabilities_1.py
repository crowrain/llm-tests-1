#!/usr/bin/env python3
"""Structured-output and tool-calling evaluation: 36 scored capability cases.

The classic JSON prompts run twice, once as free generation and once with a strict
JSON Schema, followed by twelve automatic tool-selection calls. The express and
expanded profiles remain unchanged; use this separate profile to measure the
additional OpenAI-compatible capabilities explicitly.
"""

from __future__ import annotations

import capability_cases
import quality_common as qc


if __name__ == "__main__":
    qc.main(
        capability_cases.make_cases,
        timeout=900,
        retry_delay=4.0,
        tolerate_errors=True,
        profile="capabilities",
        description=(
            "Capability profile: 12 free JSON, 12 JSON Schema and 12 tool-calling cases; "
            "unsupported requests are recorded as errors."
        ),
    )
