from __future__ import annotations

from arena.json_utils import (
    build_repair_prompt,
    extract_json_object,
    parse_json,
    strip_think_tags,
)


def test_strip_think_tags_simple():
    text = "Some preamble <think>thinking content</think> here"
    result = strip_think_tags(text)
    assert result == "Some preamble  here"


def test_strip_think_tags_multiple():
    text = "<think>first</think>middle<think>second</think>end"
    result = strip_think_tags(text)
    assert result == "middleend"


def test_strip_think_tags_none():
    text = "No think tags here"
    result = strip_think_tags(text)
    assert result == text


def test_extract_json_simple():
    text = 'Some text {"key": "value"} more text'
    result = extract_json_object(text)
    assert result == '{"key": "value"}'


def test_extract_json_nested():
    text = 'outer {"a": {"b": [1, 2]}} end'
    result = extract_json_object(text)
    assert result == '{"a": {"b": [1, 2]}}'


def test_extract_json_no_brace():
    result = extract_json_object("no braces here")
    assert result is None


def test_extract_json_with_think_tags():
    text = "<think>I should respond</think>{\"model\": \"test\"}"
    result = extract_json_object(text)
    assert result == '{"model": "test"}'


def test_parse_json_valid():
    text = '{"a": 1, "b": "two"}'
    result = parse_json(text)
    assert result == {"a": 1, "b": "two"}


def test_parse_json_with_preamble():
    text = "Here is my response {\"model\": \"test\", \"argument\": \"content\"}"
    result = parse_json(text)
    assert result is not None
    assert result["model"] == "test"


def test_parse_json_invalid():
    text = "Not json at all"
    result = parse_json(text)
    assert result is None


def test_parse_json_think_and_json():
    text = "<think>I am thinking</think>{\"model\": \"test\"}"
    result = parse_json(text)
    assert result == {"model": "test"}


def test_build_repair_prompt():
    schema = '{"type": "object", "properties": {"x": {"type": "integer"}}}'
    raw = "some bad text"
    prompt = build_repair_prompt(raw, schema)
    assert schema in prompt
    assert raw in prompt
    assert "Return ONLY valid JSON" in prompt


def test_extract_json_with_braces_in_string():
    text = '{"key": "some {nested} braces"}'
    result = extract_json_object(text)
    assert result == text


def test_extract_json_incomplete_braces():
    text = '{"key": "value"'
    result = extract_json_object(text)
    assert result is None
