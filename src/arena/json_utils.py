from __future__ import annotations

import json
import re
from typing import Any


THINK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL)


def strip_think_tags(text: str) -> str:
    return THINK_PATTERN.sub("", text).strip()


def extract_json_object(text: str) -> str | None:
    cleaned = strip_think_tags(text)

    start = cleaned.find("{")
    if start == -1:
        return None

    brace_depth = 0
    in_string = False
    escape = False
    for i in range(start, len(cleaned)):
        ch = cleaned[i]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_string:
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{":
            brace_depth += 1
        elif ch == "}":
            brace_depth -= 1
            if brace_depth == 0:
                return cleaned[start : i + 1]
    return None


def parse_json(text: str) -> dict[str, Any] | None:
    obj = extract_json_object(text)
    if obj is None:
        return None
    try:
        return json.loads(obj)
    except json.JSONDecodeError:
        return None


def build_repair_prompt(raw_text: str, schema_text: str) -> str:
    return (
        "The following text was supposed to be valid JSON matching a schema. "
        "It is not valid. Please extract or fix it. "
        "Return ONLY valid JSON and nothing else.\n\n"
        f"Schema:\n{schema_text}\n\n"
        f"Raw text:\n{raw_text}"
    )
