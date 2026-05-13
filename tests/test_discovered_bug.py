"""Discovered bug: raw_response metadata does not reflect schema-free retry.

When the initial format-schema call returns empty and the schema-free retry
(resp2) provides the winning response, the raw_response metadata still
records the first empty response, and raw_request.format_schema is always
True — even when resp2 was called without format_schema.
"""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from arena.config import build_run_config, make_output_dir
from arena.ollama_client import GenerateResponse
from arena.runner import run_experiment

_ARG_SENTENCE = (
    "This is a test argument with sufficient length to meet the requirements "
    "of this field and to pass the word count validation that the parser now "
    "enforces against the three hundred to six hundred word range specified "
    "in the prompt constraints for this experiment. "
)


def test_raw_response_from_schema_free_retry(tmp_path: Path):
    """When the first format-schema call returns empty and the schema-free retry
    provides the actual content, the raw file should reflect the retry call,
    not the first empty call."""
    # First call returns empty; second (schema-free) returns valid content
    call_index = [0]

    def mock_generate(self, model, system, prompt, format_schema=None, **kwargs):
        call_index[0] += 1
        if call_index[0] == 1:
            # First call: empty response with format_schema
            assert format_schema is not None, "First call should have format_schema"
            return GenerateResponse(
                model=model, response="", done=True,
                total_duration=1000000000,
                load_duration=500000000,
                prompt_eval_count=50,
                eval_count=0,
            )
        if call_index[0] == 2:
            # Second call: schema-free retry with actual content
            assert format_schema is None, "Second call should NOT have format_schema"
            return GenerateResponse(
                model=model,
                response=json.dumps({
                    "model": model,
                    "topic": "test topic",
                    "position": "For",
                    "argument": _ARG_SENTENCE * 12,
                    "key_claims": ["c1", "c2", "c3"],
                    "assumptions": ["a1"],
                    "weaknesses": ["w1"],
                }),
                done=True,
                total_duration=2000000000,
                load_duration=1000000000,
                prompt_eval_count=100,
                eval_count=200,
            )
        # Third+ call: repair, always valid
        return GenerateResponse(
            model=model,
            response=json.dumps({
                "model": model,
                "topic": "test topic",
                "position": "For",
                "argument": _ARG_SENTENCE * 12,
                "key_claims": ["c1", "c2", "c3"],
                "assumptions": ["a1"],
                "weaknesses": ["w1"],
            }),
            done=True,
        )

    config = build_run_config(
        topic="test topic",
        models=["model_a"],
        base_url="http://localhost:11434",
        out_dir=str(tmp_path),
        num_ctx=4096,
        argument_temperature=0.7,
        judge_temperature=0.0,
        max_retries=0,
        timeout=600,
        resume=False,
    )
    out_dir = make_output_dir(str(tmp_path))

    with patch("arena.ollama_client.OllamaClient.generate", mock_generate):
        output = run_experiment(config, out_dir)

    assert output.arguments[0].success, "Argument should succeed"

    # Read the raw file
    raw_dir = out_dir / "raw"
    raw_files = list(raw_dir.glob("*.json"))
    assert len(raw_files) >= 1
    raw_file = raw_files[0]
    data = json.loads(raw_file.read_text(encoding="utf-8"))

    # THE BUG: raw_response should contain the second call's response (non-empty),
    # not the first call's response (empty)
    raw_resp = data["raw_response"]
    assert "response" in raw_resp
    # The response text in raw_response should be non-empty since we succeeded
    # via the schema-free retry
    print(f"raw_response.response = {repr(raw_resp['response'][:100])}")
    print(f"raw_response eval_count = {raw_resp.get('eval_count')}")

    # BUG CHECK: the response in raw_response should be from the winning call
    assert len(raw_resp["response"]) > 0, (
        f"BUG: raw_response.response is empty ({repr(raw_resp['response'])}). "
        "The schema-free retry's actual content was not recorded."
    )
    assert raw_resp.get("eval_count") == 200, (
        f"BUG: raw_response eval_count={raw_resp.get('eval_count')} (expected 200 from resp2). "
        "Shows first call metadata instead of second call."
    )

    # BUG CHECK: format_schema in raw_request should reflect actual call used
    req = data["raw_request"]
    # Since resp2 was the winning call (format_schema=None), format_schema
    # should accurately reflect this
    assert req.get("format_schema") is False, (
        "format_schema should record that the winning retry call was schema-free"
    )
