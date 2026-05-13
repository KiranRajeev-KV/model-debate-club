from __future__ import annotations

from arena.runner import ARGUMENT_SCHEMA, JUDGMENT_SCHEMA
from arena.schemas import (
    ArgumentRecord,
    JudgmentBatch,
    JudgmentItem,
    make_ollama_schema,
)


def test_make_ollama_schema_argument_record():
    schema = make_ollama_schema(ArgumentRecord)
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == [
        "model", "topic", "position", "argument",
        "key_claims", "assumptions", "weaknesses",
    ]
    assert schema["properties"]["model"] == {"type": "string"}
    assert schema["properties"]["key_claims"]["type"] == "array"
    assert schema["properties"]["key_claims"]["minItems"] == 3
    assert schema["properties"]["key_claims"]["maxItems"] == 7
    assert schema["properties"]["assumptions"]["minItems"] == 1
    assert schema["properties"]["weaknesses"]["minItems"] == 1
    # No $schema, title, or $defs leaked
    assert "$schema" not in schema
    assert "title" not in schema
    assert "$defs" not in schema


def test_make_ollama_schema_judgment_batch():
    schema = make_ollama_schema(JudgmentBatch)
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert schema["required"] == ["judge_model", "topic", "judgments"]
    assert schema["properties"]["judge_model"] == {"type": "string"}
    items = schema["properties"]["judgments"]
    assert items["type"] == "array"
    assert items["minItems"] == 1
    item_schema = items["items"]
    assert item_schema["type"] == "object"
    assert item_schema["additionalProperties"] is False
    assert item_schema["required"] == [
        "target_model", "score", "reason", "strongest_point", "weakest_point",
    ]
    # Score should be an integer with enum constraint from Literal
    assert item_schema["properties"]["score"]["type"] == "integer"
    assert set(item_schema["properties"]["score"]["enum"]) == {-1, 0, 1}
    # No $defs or $ref references
    assert "$defs" not in schema
    assert "$ref" not in str(schema)


def test_make_ollama_schema_judgment_item():
    schema = make_ollama_schema(JudgmentItem)
    assert schema["type"] == "object"
    assert schema["additionalProperties"] is False
    assert "target_model" in schema["required"]
    assert "score" in schema["required"]
    assert schema["properties"]["score"]["type"] == "integer"
    assert set(schema["properties"]["score"]["enum"]) == {-1, 0, 1}
    assert "$schema" not in schema
    assert "title" not in schema


def test_make_ollama_schema_matches_expected_shape():
    """Verify generated schema has the expected field structure."""
    arg_schema = make_ollama_schema(ArgumentRecord)
    assert arg_schema["type"] == "object"
    assert len(arg_schema["required"]) == 7
    for prop in ("model", "topic", "position", "argument", "key_claims", "assumptions", "weaknesses"):
        assert prop in arg_schema["properties"]

    judge_schema = make_ollama_schema(JudgmentBatch)
    assert judge_schema["type"] == "object"
    assert judge_schema["required"] == ["judge_model", "topic", "judgments"]
    items = judge_schema["properties"]["judgments"]["items"]
    assert items["type"] == "object"
    assert items["additionalProperties"] is False
    for prop in ("target_model", "score", "reason", "strongest_point", "weakest_point"):
        assert prop in items["properties"]


def test_runner_module_schemas_match_generated():
    """Verify runner.py's ARGUMENT_SCHEMA and JUDGMENT_SCHEMA are the
    output of make_ollama_schema, not stale hand-written dicts.
    
    If this test fails, someone likely reverted lines 32-33 in runner.py
    to hand-written schemas that may not match the Pydantic models.
    """
    assert ARGUMENT_SCHEMA == make_ollama_schema(ArgumentRecord), (
        "runner.py ARGUMENT_SCHEMA does not match make_ollama_schema(ArgumentRecord). "
        "It may have been replaced with a hand-written schema."
    )
    assert JUDGMENT_SCHEMA == make_ollama_schema(JudgmentBatch), (
        "runner.py JUDGMENT_SCHEMA does not match make_ollama_schema(JudgmentBatch). "
        "It may have been replaced with a hand-written schema."
    )
