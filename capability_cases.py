"""Structured-output and tool-calling cases shared by the capability harness."""

from __future__ import annotations

import copy
from typing import Any

import quality_common as qc


TOOL_DEFINITIONS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get the current weather for one location.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["location", "unit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "convert_temperature",
            "description": "Convert a numeric temperature between supported units.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string", "enum": ["celsius", "fahrenheit", "kelvin"]},
                    "to_unit": {"type": "string", "enum": ["celsius", "fahrenheit", "kelvin"]},
                },
                "required": ["value", "from_unit", "to_unit"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_documents",
            "description": "Search a document index with a result limit and tags.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "top_k": {"type": "integer"},
                    "tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query", "top_k", "tags"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_calendar_event",
            "description": "Create a calendar event with attendees and a reminder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "date": {"type": "string"},
                    "attendees": {"type": "array", "items": {"type": "string"}},
                    "remind_minutes": {"type": "integer"},
                },
                "required": ["title", "date", "attendees", "remind_minutes"],
                "additionalProperties": False,
            },
        },
    },
]


TOOL_CASE_SPECS: list[tuple[str, str, dict[str, Any]]] = [
    ("Find the current weather in Paris. Use Celsius.", "get_weather", {"location": "Paris", "unit": "celsius"}),
    (
        "Find the current weather in Berlin. Use Fahrenheit.",
        "get_weather",
        {"location": "Berlin", "unit": "fahrenheit"},
    ),
    (
        "Check the current weather in Rio de Janeiro using Celsius units.",
        "get_weather",
        {"location": "Rio de Janeiro", "unit": "celsius"},
    ),
    (
        "Convert 32 degrees Fahrenheit to Celsius.",
        "convert_temperature",
        {"value": 32, "from_unit": "fahrenheit", "to_unit": "celsius"},
    ),
    (
        "Convert 37.5 Celsius to Kelvin.",
        "convert_temperature",
        {"value": 37.5, "from_unit": "celsius", "to_unit": "kelvin"},
    ),
    (
        "Convert 300 Kelvin to Fahrenheit.",
        "convert_temperature",
        {"value": 300, "from_unit": "kelvin", "to_unit": "fahrenheit"},
    ),
    (
        "Search for exactly 5 documents with query 'weight quantization' and tags 'llama', 'inference'.",
        "search_documents",
        {"query": "weight quantization", "top_k": 5, "tags": ["llama", "inference"]},
    ),
    (
        "Search for exactly 2 documents with query 'ROCm benchmarks' and the single tag 'amd'.",
        "search_documents",
        {"query": "ROCm benchmarks", "top_k": 2, "tags": ["amd"]},
    ),
    (
        "Search for exactly 10 documents with query 'cache eviction' and no tags.",
        "search_documents",
        {"query": "cache eviction", "top_k": 10, "tags": []},
    ),
    (
        "Create an event titled 'Sprint review' on 2027-01-15 with attendees 'alice@example.com' and "
        "'bob@example.com'. Remind 30 minutes before.",
        "create_calendar_event",
        {
            "title": "Sprint review",
            "date": "2027-01-15",
            "attendees": ["alice@example.com", "bob@example.com"],
            "remind_minutes": 30,
        },
    ),
    (
        "Create an event titled 'Deploy' on 2027-02-01 with no attendees. Remind 5 minutes before.",
        "create_calendar_event",
        {"title": "Deploy", "date": "2027-02-01", "attendees": [], "remind_minutes": 5},
    ),
    (
        "Create an event titled 'One on one' on 2027-03-10 with attendee 'carol@example.com'. "
        "Remind 15 minutes before.",
        "create_calendar_event",
        {
            "title": "One on one",
            "date": "2027-03-10",
            "attendees": ["carol@example.com"],
            "remind_minutes": 15,
        },
    ),
]


def json_schema_for_value(value: Any) -> dict[str, Any]:
    """Build a strict schema for the small JSON shapes used by INSTRUCTION_CASES."""
    if isinstance(value, dict):
        return {
            "type": "object",
            "properties": {key: json_schema_for_value(item) for key, item in value.items()},
            "required": list(value),
            "additionalProperties": False,
        }
    if isinstance(value, list):
        return {"type": "array", "items": json_schema_for_value(value[0]) if value else {}}
    if isinstance(value, bool):
        return {"type": "boolean"}
    if isinstance(value, int):
        return {"type": "integer"}
    if isinstance(value, float):
        return {"type": "number"}
    if value is None:
        return {"type": "null"}
    return {"type": "string"}


def make_cases() -> list[dict[str, Any]]:
    """Return paired free/schema JSON cases plus deterministic tool-selection cases."""
    cases: list[dict[str, Any]] = []
    for item in qc.INSTRUCTION_CASES:
        cases.append({**copy.deepcopy(item), "category": "instruction_json", "max_tokens": 4096})
    for item in qc.INSTRUCTION_CASES:
        schema_case = copy.deepcopy(item)
        schema_case.update({
            "id": item["id"].replace("if_", "if_schema_"),
            "category": "instruction_json_schema",
            "max_tokens": 4096,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": f"answer_{item['id']}",
                    "strict": True,
                    "schema": json_schema_for_value(item["expected"]),
                },
            },
        })
        cases.append(schema_case)
    for index, (prompt, name, arguments) in enumerate(TOOL_CASE_SPECS, 1):
        cases.append({
            "id": f"tool_{index:02d}",
            "category": "tool_call",
            "prompt": prompt,
            "expected": {"name": name, "arguments": arguments},
            "tools": copy.deepcopy(TOOL_DEFINITIONS),
            "tool_choice": "auto",
            "max_tokens": 4096,
        })
    return cases
