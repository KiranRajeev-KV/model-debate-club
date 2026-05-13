from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest

from arena.config import build_run_config, make_output_dir
from arena.ollama_client import GenerateResponse, OllamaClient
from arena.runner import run_experiment

# Reusable argument text in the 300-600 word range.
_ARG_SENTENCE = (
    "This is a test argument with sufficient length to meet the requirements "
    "of this field and to pass the word count validation that the parser now "
    "enforces against the three hundred to six hundred word range specified "
    "in the prompt constraints for this experiment. "
)
assert len(_ARG_SENTENCE.split()) >= 10
_ARG_TEXT = _ARG_SENTENCE * 12  # ~336 words, safely within 300-600

GOOD_ARGUMENT_RESPONSE = {
    "model": "deepseek-r1:8b",
    "response": json.dumps(
        {
            "model": "deepseek-r1:8b",
            "topic": "test topic",
            "position": "For",
            "argument": _ARG_TEXT,
            "key_claims": ["claim 1", "claim 2", "claim 3"],
            "assumptions": ["assumption 1"],
            "weaknesses": ["weakness 1"],
        }
    ),
    "done": True,
    "total_duration": 1000000000,
    "load_duration": 500000000,
    "prompt_eval_count": 100,
    "eval_count": 200,
}

GOOD_JUDGMENT_RESPONSE = {
    "model": "deepseek-r1:8b",
    "response": json.dumps(
        {
            "judge_model": "deepseek-r1:8b",
            "topic": "test topic",
            "judgments": [
                {
                    "target_model": "qwen3:8b-q4_K_M",
                    "score": 1,
                    "reason": "good argument",
                    "strongest_point": "clear thesis",
                    "weakest_point": "lacks examples",
                }
            ],
        }
    ),
    "done": True,
    "total_duration": 1000000000,
    "load_duration": 500000000,
    "prompt_eval_count": 100,
    "eval_count": 200,
}

INVALID_JSON_RESPONSE = {
    "model": "deepseek-r1:8b",
    "response": "Here is my response {invalid json",
    "done": True,
}

REPAIRED_ARGUMENT_RESPONSE = {
    "model": "deepseek-r1:8b",
    "response": json.dumps(
        {
            "model": "deepseek-r1:8b",
            "topic": "test topic",
            "position": "Against",
            "argument": "After repair, this argument has sufficient length to meet the requirements. " * 15,
            "key_claims": ["claim 1", "claim 2", "claim 3"],
            "assumptions": ["assumption 1"],
            "weaknesses": ["weakness 1"],
        }
    ),
    "done": True,
}

MODEL_NOT_FOUND = {
    "error": 'model "nonexistent" not found, try pulling it first',
}

OLLAMA_UNAVAILABLE = None  # will raise ConnectError


def _mock_generate_always_good(
    self, model, system, prompt, format_schema=None, options=None, keep_alive=0
):
    resp = json.loads(json.dumps(GOOD_ARGUMENT_RESPONSE))
    resp["model"] = model
    resp["response"] = json.dumps(
        {
            "model": model,
            "topic": "test topic",
            "position": "For",
            "argument": _ARG_TEXT,
            "key_claims": ["claim 1", "claim 2", "claim 3"],
            "assumptions": ["assumption 1"],
            "weaknesses": ["weakness 1"],
        }
    )
    return GenerateResponse(**resp)


def _mock_generate_judgment(
    self, model, system, prompt, format_schema=None, options=None, keep_alive=0
):
    resp = json.loads(json.dumps(GOOD_JUDGMENT_RESPONSE))
    resp["model"] = model
    return GenerateResponse(**resp)


@pytest.fixture
def temp_output(tmp_path: Path):
    return tmp_path / "runs"


@pytest.mark.parametrize("phase", ["argument", "judgment"])
def test_success_path(phase, temp_output):
    models = ["deepseek-r1:8b", "qwen3:8b-q4_K_M"]

    config = build_run_config(
        topic="test topic",
        models=models,
        base_url="http://localhost:11434",
        out_dir=str(temp_output),
        num_ctx=4096,
        argument_temperature=0.7,
        judge_temperature=0.0,
        max_retries=2,
        timeout=600,
        resume=False,
    )
    out_dir = make_output_dir(str(temp_output))
    config.resume = False

    if phase == "argument":
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_generate_always_good,
        ):
            output = run_experiment(config, out_dir)
            assert len(output.arguments) == 2
            assert all(a.success for a in output.arguments)
    else:
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_generate_judgment,
        ):
            output = run_experiment(config, out_dir)
            assert len(output.arguments) == 2


def test_one_model_fails_does_not_crash(temp_output):
    models = ["deepseek-r1:8b", "qwen3:8b-q4_K_M"]
    call_count = [0]

    def mock_generate(self, model, system, prompt, **kwargs):
        call_count[0] += 1
        if model == "deepseek-r1:8b":
            return GenerateResponse(
                model=model,
                response="",
                done=False,
                error='model "deepseek-r1:8b" not found',
            )
        resp = json.loads(json.dumps(GOOD_ARGUMENT_RESPONSE))
        resp["model"] = model
        resp["response"] = json.dumps(
            {
                "model": model,
                "topic": "test topic",
                "position": "For",
                "argument": _ARG_TEXT,
                "key_claims": ["claim 1", "claim 2", "claim 3"],
                "assumptions": ["assumption 1"],
                "weaknesses": ["weakness 1"],
            }
        )
        return GenerateResponse(**resp)

    config = build_run_config(
        topic="test topic",
        models=models,
        base_url="http://localhost:11434",
        out_dir=str(temp_output),
        num_ctx=4096,
        argument_temperature=0.7,
        judge_temperature=0.0,
        max_retries=2,
        timeout=600,
        resume=False,
    )
    out_dir = make_output_dir(str(temp_output))

    with patch(
        "arena.ollama_client.OllamaClient.generate", mock_generate
    ):
        output = run_experiment(config, out_dir)

    assert not output.arguments[0].success
    assert output.arguments[1].success
    assert call_count[0] > 0


def test_resume_behavior(temp_output):
    models = ["deepseek-r1:8b", "qwen3:8b-q4_K_M"]
    call_count = [0]

    def smart_mock(self, model, system, prompt, **kwargs):
        call_count[0] += 1
        if "judge" in system.lower():
            resp = json.loads(json.dumps(GOOD_JUDGMENT_RESPONSE))
            resp["model"] = model
            resp["response"] = json.dumps(
                {
                    "judge_model": model,
                    "topic": "test topic",
                    "judgments": [
                        {
                            "target_model": "qwen3:8b-q4_K_M" if model == "deepseek-r1:8b" else "deepseek-r1:8b",
                            "score": 1,
                            "reason": "good argument",
                            "strongest_point": "clear thesis",
                            "weakest_point": "lacks examples",
                        }
                    ],
                }
            )
            return GenerateResponse(**resp)
        return _mock_generate_always_good(self, model, system, prompt, **kwargs)

    config = build_run_config(
        topic="test topic",
        models=models,
        base_url="http://localhost:11434",
        out_dir=str(temp_output),
        num_ctx=4096,
        argument_temperature=0.7,
        judge_temperature=0.0,
        max_retries=2,
        timeout=600,
        resume=False,
    )
    out_dir = make_output_dir(str(temp_output))

    with patch(
        "arena.ollama_client.OllamaClient.generate", smart_mock,
    ):
        output = run_experiment(config, out_dir)
        assert len(output.arguments) == 2

    first_call_count = call_count[0]
    call_count_second = [0]

    def mock_second(self, model, system, prompt, **kwargs):
        call_count_second[0] += 1
        if "judge" in system.lower():
            resp = json.loads(json.dumps(GOOD_JUDGMENT_RESPONSE))
            resp["model"] = model
            return GenerateResponse(**resp)
        return _mock_generate_always_good(self, model, system, prompt, **kwargs)

    config.resume = True
    with patch(
        "arena.ollama_client.OllamaClient.generate", mock_second
    ):
        output2 = run_experiment(config, out_dir)

    assert len(output2.arguments) == 2
    assert call_count_second[0] == 0, f"Expected 0 calls on resume, got {call_count_second[0]}"


def test_output_files_created(temp_output):
    models = ["deepseek-r1:8b"]

    def smart_mock(self, model, system, prompt, **kwargs):
        if "judge" in system.lower():
            resp = json.loads(json.dumps(GOOD_JUDGMENT_RESPONSE))
            resp["model"] = model
            return GenerateResponse(**resp)
        return _mock_generate_always_good(self, model, system, prompt, **kwargs)

    config = build_run_config(
        topic="test topic",
        models=models,
        base_url="http://localhost:11434",
        out_dir=str(temp_output),
        num_ctx=4096,
        argument_temperature=0.7,
        judge_temperature=0.0,
        max_retries=2,
        timeout=600,
        resume=False,
    )
    out_dir = make_output_dir(str(temp_output))

    with patch(
        "arena.ollama_client.OllamaClient.generate",
        smart_mock,
    ):
        output = run_experiment(config, out_dir)

    assert (out_dir / "topic.txt").exists()
    assert (out_dir / "config.json").exists()
    assert (out_dir / "arguments.json").exists()
    assert (out_dir / "judgments.json").exists()
    assert (out_dir / "scores.json").exists()
    assert (out_dir / "report.md").exists()
    assert (out_dir / "raw").exists()


def test_ollama_client_handles_non_200():
    client = OllamaClient(base_url="http://localhost:1", timeout=2)
    with pytest.raises(ConnectionError):
        client.generate(model="test", system="", prompt="test")


def test_ollama_client_handles_non_json_response():
    def mock_post(self, url, **kwargs):
        class MockResponse:
            status_code = 200
            text = "not json at all"
            headers = {"content-type": "text/plain"}

            def json(self):
                raise json.decoder.JSONDecodeError("msg", "doc", 0)

            def raise_for_status(self):
                pass

        return MockResponse()

    with patch.object(httpx.Client, "post", mock_post):
        client = OllamaClient(base_url="http://localhost:11434", timeout=2)
        resp = client.generate(model="test", system="", prompt="test")
        assert resp.error is not None
        assert "Non-JSON response" in resp.error
        assert not resp.done
        assert resp.response == ""


def test_ollama_client_handles_http_500():
    def mock_post(self, url, **kwargs):
        class MockResponse:
            status_code = 500
            text = "Internal Server Error"
            headers = {"content-type": "text/html"}

            def json(self):
                raise json.decoder.JSONDecodeError("msg", "doc", 0)

            def raise_for_status(self):
                raise httpx.HTTPStatusError(
                    "500 Error", request=None, response=self
                )

        return MockResponse()

    with patch.object(httpx.Client, "post", mock_post):
        client = OllamaClient(base_url="http://localhost:11434", timeout=2)
        resp = client.generate(model="test", system="", prompt="test")
        assert resp.error is not None
        assert "HTTP 500" in resp.error
        assert not resp.done
        assert resp.response == ""
