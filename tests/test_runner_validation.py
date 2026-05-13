from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from arena.ollama_client import GenerateResponse
from arena.runner import (
    _parse_argument_response,
    _parse_judgment_response,
    _word_count,
    run_experiment,
)
from arena.config import build_run_config, make_output_dir

# ---------------------------------------------------------------------------
# Word count helper (Bug 7)
# ---------------------------------------------------------------------------

def test_word_count_empty():
    assert _word_count("") == 0


def test_word_count_simple():
    assert _word_count("hello world") == 2


def test_word_count_unicode():
    assert _word_count("café au lait") == 3


# ---------------------------------------------------------------------------
# _parse_argument_response — semantic validation (Bug 3)
# ---------------------------------------------------------------------------

def _make_arg_dict(model="m1", topic="t1", position="For",
                   argument=None, claims=None,
                   assumptions=None, weaknesses=None):
    if argument is None:
        argument = "word " * 350
    return {
        "model": model,
        "topic": topic,
        "position": position,
        "argument": argument,
        "key_claims": claims or ["c1", "c2", "c3"],
        "assumptions": assumptions or ["a1"],
        "weaknesses": weaknesses or ["w1"],
    }


def test_parse_argument_ok():
    d = _make_arg_dict()
    result = _parse_argument_response(json.dumps(d), "m1", "t1")
    assert result is not None
    assert result.model == "m1"
    assert result.topic == "t1"


def test_parse_argument_wrong_model():
    d = _make_arg_dict()
    result = _parse_argument_response(json.dumps(d), "WRONG", "t1")
    assert result is None


def test_parse_argument_wrong_topic():
    d = _make_arg_dict()
    result = _parse_argument_response(json.dumps(d), "m1", "WRONG")
    assert result is None


def test_parse_argument_too_short():
    short_text = "short " * 50  # 100 words, below 300
    d = _make_arg_dict(argument=short_text)
    result = _parse_argument_response(json.dumps(d), "m1", "t1")
    assert result is None


def test_parse_argument_too_long():
    long_text = "longword " * 700  # 700 words, above 600
    d = _make_arg_dict(argument=long_text)
    result = _parse_argument_response(json.dumps(d), "m1", "t1")
    assert result is None


def test_parse_argument_boundary_low():
    text = "word " * 300
    d = _make_arg_dict(argument=text)
    result = _parse_argument_response(json.dumps(d), "m1", "t1")
    assert result is not None


def test_parse_argument_boundary_high():
    text = "word " * 600
    d = _make_arg_dict(argument=text)
    result = _parse_argument_response(json.dumps(d), "m1", "t1")
    assert result is not None


# ---------------------------------------------------------------------------
# _parse_judgment_response — semantic validation (Bug 3)
# ---------------------------------------------------------------------------

GOOD_JUDGMENT = {
    "judge_model": "judge_a",
    "topic": "t1",
    "judgments": [
        {"target_model": "target_b", "score": 1, "reason": "r",
         "strongest_point": "sp", "weakest_point": "wp"},
    ],
}


def test_parse_judgment_ok():
    result = _parse_judgment_response(
        json.dumps(GOOD_JUDGMENT), "judge_a", "t1"
    )
    assert result is not None
    assert result.judge_model == "judge_a"


def test_parse_judgment_wrong_judge():
    result = _parse_judgment_response(
        json.dumps(GOOD_JUDGMENT), "WRONG_JUDGE", "t1"
    )
    assert result is None


def test_parse_judgment_wrong_topic():
    result = _parse_judgment_response(
        json.dumps(GOOD_JUDGMENT), "judge_a", "WRONG_TOPIC"
    )
    assert result is None


def test_parse_judgment_self_judgment():
    data = {
        "judge_model": "judge_a",
        "topic": "t1",
        "judgments": [
            {"target_model": "judge_a", "score": 1, "reason": "r",
             "strongest_point": "sp", "weakest_point": "wp"},
        ],
    }
    result = _parse_judgment_response(json.dumps(data), "judge_a", "t1")
    assert result is None


def test_parse_judgment_duplicate_target():
    data = {
        "judge_model": "judge_a",
        "topic": "t1",
        "judgments": [
            {"target_model": "target_b", "score": 1, "reason": "r",
             "strongest_point": "sp", "weakest_point": "wp"},
            {"target_model": "target_b", "score": -1, "reason": "r2",
             "strongest_point": "sp2", "weakest_point": "wp2"},
        ],
    }
    result = _parse_judgment_response(json.dumps(data), "judge_a", "t1")
    assert result is None


def test_parse_judgment_unknown_target():
    data = {
        "judge_model": "judge_a",
        "topic": "t1",
        "judgments": [
            {"target_model": "unknown_model", "score": 1, "reason": "r",
             "strongest_point": "sp", "weakest_point": "wp"},
        ],
    }
    result = _parse_judgment_response(
        json.dumps(data), "judge_a", "t1", valid_models={"target_b", "target_c"}
    )
    assert result is None


def test_parse_judgment_all_required_targets_present():
    data = {
        "judge_model": "judge_a",
        "topic": "t1",
        "judgments": [
            {"target_model": "target_b", "score": 1, "reason": "r",
             "strongest_point": "sp", "weakest_point": "wp"},
            {"target_model": "target_c", "score": 0, "reason": "r2",
             "strongest_point": "sp2", "weakest_point": "wp2"},
        ],
    }
    result = _parse_judgment_response(
        json.dumps(data),
        "judge_a",
        "t1",
        valid_models={"judge_a", "target_b", "target_c"},
    )
    assert result is not None


def test_parse_judgment_missing_target_rejected():
    data = {
        "judge_model": "judge_a",
        "topic": "t1",
        "judgments": [
            {"target_model": "target_b", "score": 1, "reason": "r",
             "strongest_point": "sp", "weakest_point": "wp"},
        ],
    }
    result = _parse_judgment_response(
        json.dumps(data),
        "judge_a",
        "t1",
        valid_models={"judge_a", "target_b", "target_c"},
    )
    assert result is None


def test_parse_judgment_extra_target_rejected():
    data = {
        "judge_model": "judge_a",
        "topic": "t1",
        "judgments": [
            {"target_model": "target_b", "score": 1, "reason": "r",
             "strongest_point": "sp", "weakest_point": "wp"},
            {"target_model": "target_c", "score": 0, "reason": "r2",
             "strongest_point": "sp2", "weakest_point": "wp2"},
            {"target_model": "target_d", "score": -1, "reason": "r3",
             "strongest_point": "sp3", "weakest_point": "wp3"},
        ],
    }
    result = _parse_judgment_response(
        json.dumps(data),
        "judge_a",
        "t1",
        valid_models={"judge_a", "target_b", "target_c"},
    )
    assert result is None


def test_parse_judgment_excludes_judge_from_required_targets():
    data = {
        "judge_model": "judge_a",
        "topic": "t1",
        "judgments": [
            {"target_model": "target_b", "score": 1, "reason": "r",
             "strongest_point": "sp", "weakest_point": "wp"},
        ],
    }
    result = _parse_judgment_response(
        json.dumps(data),
        None,
        "t1",
        valid_models={"judge_a", "target_b"},
    )
    assert result is not None


# ---------------------------------------------------------------------------
# Repair uses latest raw text, not first empty response (Bug 2)
# ---------------------------------------------------------------------------

_ARG_SENTENCE = (
    "This is a test argument with sufficient length to meet the requirements "
    "of this field and to pass the word count validation that the parser now "
    "enforces against the three hundred to six hundred word range specified "
    "in the prompt constraints for this experiment. "
)

def _mock_repair_fixture(temp_path: Path):
    """Create a config and out_dir for Bug 2 integration test."""
    config = build_run_config(
        topic="test topic",
        models=["model_a"],
        base_url="http://localhost:11434",
        out_dir=str(temp_path),
        num_ctx=4096,
        argument_temperature=0.7,
        judge_temperature=0.0,
        max_retries=1,
        timeout=600,
        resume=False,
    )
    out_dir = make_output_dir(str(temp_path))
    return config, out_dir


def test_repair_uses_second_response_when_first_empty(tmp_path: Path):
    """Bug 2: when first response is empty and second is malformed but
    repairable, the repair loop should use the second response text."""
    config, out_dir = _mock_repair_fixture(tmp_path)

    call_index = [0]
    captured_raw_texts: list[str] = []

    from arena.runner import _attempt_repair_argument as original_repair

    def tracking_repair(client, model, raw_text, *a, **kw):
        captured_raw_texts.append(raw_text)
        return original_repair(client, model, raw_text, *a, **kw)

    def mock_generate(self, model, system, prompt, **kwargs):
        call_index[0] += 1
        if call_index[0] == 1:
            return GenerateResponse(
                model=model, response="", done=True, error=None,
            )
        # Second call (without format_schema) returns malformed-but-fixable
        if call_index[0] == 2:
            return GenerateResponse(
                model=model,
                response='{"model": "model_a", "topic": "test topic", '
                         '"position": "For", "argument": "' + _ARG_SENTENCE * 12 + '", '
                         '"key_claims": ["c1", "c2", "c3"], '
                         '"assumptions": ["a1"], "weaknesses": ["w1"]',
                done=True, error=None,
            )
        # Repair attempt
        return GenerateResponse(
            model=model,
            response=json.dumps({
                "model": "model_a",
                "topic": "test topic",
                "position": "For",
                "argument": _ARG_SENTENCE * 12,
                "key_claims": ["c1", "c2", "c3"],
                "assumptions": ["a1"],
                "weaknesses": ["w1"],
            }),
            done=True, error=None,
        )

    with patch("arena.runner._attempt_repair_argument", tracking_repair):
        with patch(
            "arena.ollama_client.OllamaClient.generate", mock_generate
        ):
            output = run_experiment(config, out_dir)

    assert len(captured_raw_texts) == 1, "Repair should be called once"
    repair_text = captured_raw_texts[0]
    assert len(repair_text) > 0, "Repair text should not be empty"
    assert "model_a" in repair_text, "Repair text should contain model name from second response"
    assert output.arguments[0].success, "Argument should succeed after repair"


# ---------------------------------------------------------------------------
# Raw request/response populated in metadata (Bug 5)
# ---------------------------------------------------------------------------

def test_raw_files_contain_request_response(temp_output):
    models = ["model_a"]

    def mock_generate(self, model, system, prompt, **kwargs):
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
            prompt_eval_count=50,
            eval_count=100,
        )

    config = build_run_config(
        topic="test topic",
        models=models,
        base_url="http://localhost:11434",
        out_dir=str(temp_output),
        num_ctx=4096,
        argument_temperature=0.7,
        judge_temperature=0.0,
        max_retries=1,
        timeout=600,
        resume=False,
    )
    out_dir = make_output_dir(str(temp_output))

    with patch("arena.ollama_client.OllamaClient.generate", mock_generate):
        output = run_experiment(config, out_dir)

    raw_dir = out_dir / "raw"
    raw_files = list(raw_dir.glob("*.json"))
    assert len(raw_files) >= 1

    for rf in raw_files:
        data = json.loads(rf.read_text(encoding="utf-8"))
        assert "raw_request" in data, f"{rf.name} missing raw_request"
        assert "raw_response" in data, f"{rf.name} missing raw_response"
        req = data["raw_request"]
        assert "model" in req
        assert "prompt" in req
        assert "system" in req
        assert "format_schema" in req
        assert "keep_alive" in req
        assert "stream" in req
        res = data["raw_response"]
        assert "response" in res
        assert "done" in res
        assert "total_duration" in res


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def temp_output(tmp_path: Path):
    return tmp_path / "runs"
