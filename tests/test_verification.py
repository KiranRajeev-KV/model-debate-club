"""Tests with unique coverage not duplicated elsewhere in the suite."""
from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from arena.cli import app
from arena.config import build_run_config, make_output_dir
from arena.ollama_client import GenerateResponse
from arena.runner import (
    _attempt_repair_argument,
    run_experiment,
)
from arena.schemas import (
    ArgumentPhaseResult,
    ArgumentRecord,
    FullRunOutput,
    JudgmentBatch,
    JudgmentItem,
    JudgmentPhaseResult,
    RunConfig,
    ScoreSummary,
)
from arena.scoring import compute_scores
from arena.reporting import write_report
import arena.reporting as reporting
from typer.testing import CliRunner

cli_runner = CliRunner()

_ARG_SENTENCE = (
    "This is a test argument with sufficient length to meet the requirements "
    "of this field and to pass the word count validation that the parser now "
    "enforces against the three hundred to six hundred word range specified "
    "in the prompt constraints for this experiment. "
)
_ARG_TEXT = _ARG_SENTENCE * 12


def _make_good_arg_raw(model: str = "m1", topic: str = "test topic") -> str:
    return json.dumps({
        "model": model,
        "topic": topic,
        "position": "For",
        "argument": _ARG_TEXT,
        "key_claims": ["c1", "c2", "c3"],
        "assumptions": ["a1"],
        "weaknesses": ["w1"],
    })


def _make_good_judgment_raw(
    judge: str = "judge_a",
    topic: str = "t1",
    targets: list[tuple[str, int]] | None = None,
) -> str:
    if targets is None:
        targets = [("target_b", 1)]
    return json.dumps({
        "judge_model": judge,
        "topic": topic,
        "judgments": [
            {"target_model": t, "score": s, "reason": "r",
             "strongest_point": "sp", "weakest_point": "wp"}
            for t, s in targets
        ],
    })


def _make_config(
    models: list[str],
    out_dir: str,
    max_retries: int = 2,
    resume: bool = False,
    topic: str = "test topic",
    base_url: str = "http://localhost:11434",
    timeout: int = 600,
) -> RunConfig:
    return build_run_config(
        topic=topic,
        models=models,
        base_url=base_url,
        out_dir=out_dir,
        num_ctx=4096,
        argument_temperature=0.7,
        judge_temperature=0.0,
        max_retries=max_retries,
        timeout=timeout,
        resume=resume,
    )


# ---------------------------------------------------------------------------
# Resume behavior — exercises run_experiment with resume=True
# (CLI-only resume tests are in test_cli.py)
# ---------------------------------------------------------------------------

class TestResumeBehavior:
    def test_runner_loads_existing_arguments_on_resume(self, tmp_path: Path):
        """When resume=True, runner reads existing arguments.json and skips done models."""
        config = _make_config(
            models=["m1", "m2"],
            out_dir=str(tmp_path),
            resume=True,
        )
        out_dir = tmp_path
        (out_dir / "raw").mkdir(parents=True)
        (out_dir / "arguments.json").write_text(json.dumps([
            ArgumentPhaseResult(
                model="m1", success=True,
                argument=ArgumentRecord(
                    model="m1", topic="test topic", position="For",
                    argument=_ARG_TEXT,
                    key_claims=["c1", "c2", "c3"],
                    assumptions=["a1"], weaknesses=["w1"],
                ),
            ).model_dump()
        ]), encoding="utf-8")
        (out_dir / "judgments.json").write_text("[]", encoding="utf-8")

        arg_calls: list[str] = []

        def mock_gen(self, model, system, prompt, **kwargs):
            if "judge" in (system or "").lower():
                return GenerateResponse(
                    model=model,
                    response=_make_good_judgment_raw(judge=model, topic="test topic"),
                    done=True,
                )
            arg_calls.append(model)
            return GenerateResponse(
                model=model,
                response=_make_good_arg_raw(model, "test topic"),
                done=True,
            )

        with patch("arena.ollama_client.OllamaClient.generate", mock_gen):
            output = run_experiment(config, out_dir)

        assert len(arg_calls) == 1, f"Expected 1 argument call (m2), got {len(arg_calls)}: {arg_calls}"
        assert arg_calls[0] == "m2"
        assert output.arguments[0].success
        assert output.arguments[1].success

    def test_runner_resume_appends_not_overwrites(self, tmp_path: Path):
        """When resuming, new results are appended to existing arguments.json."""
        config = _make_config(
            models=["m1", "m2"],
            out_dir=str(tmp_path),
            resume=True,
        )
        out_dir = tmp_path
        (out_dir / "raw").mkdir(parents=True)
        (out_dir / "arguments.json").write_text(json.dumps([
            ArgumentPhaseResult(
                model="m1", success=True,
                argument=ArgumentRecord(
                    model="m1", topic="test topic", position="For",
                    argument=_ARG_TEXT,
                    key_claims=["c1", "c2", "c3"],
                    assumptions=["a1"], weaknesses=["w1"],
                ),
            ).model_dump()
        ]), encoding="utf-8")

        def mock_gen(self, model, system, prompt, **kwargs):
            return GenerateResponse(
                model=model,
                response=_make_good_arg_raw(model, "test topic"),
                done=True,
            )

        with patch("arena.ollama_client.OllamaClient.generate", mock_gen):
            run_experiment(config, out_dir)

        saved = json.loads((out_dir / "arguments.json").read_text(encoding="utf-8"))
        assert len(saved) == 2
        assert saved[0]["model"] == "m1"
        assert saved[1]["model"] == "m2"

    def test_runner_resume_judgment_phase(self, tmp_path: Path):
        """Resume should also skip done judges."""
        config = _make_config(
            models=["m1", "m2"],
            out_dir=str(tmp_path),
            resume=True,
        )
        out_dir = tmp_path
        (out_dir / "raw").mkdir(parents=True)

        args = [
            ArgumentPhaseResult(
                model="m1", success=True,
                argument=ArgumentRecord(
                    model="m1", topic="test topic", position="For",
                    argument=_ARG_TEXT,
                    key_claims=["c1", "c2", "c3"],
                    assumptions=["a1"], weaknesses=["w1"],
                ),
            ),
            ArgumentPhaseResult(
                model="m2", success=True,
                argument=ArgumentRecord(
                    model="m2", topic="test topic", position="Against",
                    argument=_ARG_TEXT,
                    key_claims=["c1", "c2", "c3"],
                    assumptions=["a1"], weaknesses=["w1"],
                ),
            ),
        ]
        (out_dir / "arguments.json").write_text(
            json.dumps([a.model_dump() for a in args]),
            encoding="utf-8",
        )
        (out_dir / "judgments.json").write_text(json.dumps([
            JudgmentPhaseResult(
                judge_model="m1", success=True,
                batch=JudgmentBatch(
                    judge_model="m1", topic="test topic",
                    judgments=[
                        JudgmentItem(target_model="m2", score=1, reason="r",
                                      strongest_point="sp", weakest_point="wp"),
                    ],
                ),
            ).model_dump()
        ]), encoding="utf-8")

        judge_calls: list[str] = []

        def mock_gen(self, model, system, prompt, **kwargs):
            if "judge" in (system or "").lower():
                judge_calls.append(model)
                return GenerateResponse(
                    model=model,
                    response=_make_good_judgment_raw(
                        judge=model, topic="test topic",
                        targets=[("m1" if model == "m2" else "m2", 1)],
                    ),
                    done=True,
                )
            return GenerateResponse(
                model=model,
                response=_make_good_arg_raw(model, "test topic"),
                done=True,
            )

        with patch("arena.ollama_client.OllamaClient.generate", mock_gen):
            output = run_experiment(config, out_dir)

        assert output.arguments[0].success
        assert output.arguments[1].success
        assert len(judge_calls) == 1, f"Expected 1 judge call (m2), got {len(judge_calls)}: {judge_calls}"
        assert judge_calls[0] == "m2"

        saved_judgments = json.loads((out_dir / "judgments.json").read_text(encoding="utf-8"))
        assert len(saved_judgments) == 2
        assert saved_judgments[0]["judge_model"] == "m1"
        assert saved_judgments[1]["judge_model"] == "m2"


# ---------------------------------------------------------------------------
# Retry budget — counts actual Ollama calls per max_retries value
# ---------------------------------------------------------------------------

class TestRetryBudget:
    def count_calls(self, tmp_path: Path, max_retries: int) -> int:
        config = _make_config(
            models=["model_a"],
            out_dir=str(tmp_path),
            max_retries=max_retries,
        )
        out_dir = tmp_path / "run"
        out_dir.mkdir(parents=True)
        (out_dir / "raw").mkdir(exist_ok=True)

        call_count: list[int] = [0]

        def mock_gen(self, model, system, prompt, **kwargs):
            call_count[0] += 1
            return GenerateResponse(
                model=model, response="this is not valid json", done=True,
            )

        with patch("arena.ollama_client.OllamaClient.generate", mock_gen):
            run_experiment(config, out_dir)

        return call_count[0]

    def test_max_retries_0(self, tmp_path: Path):
        assert self.count_calls(tmp_path, 0) == 1

    def test_max_retries_1(self, tmp_path: Path):
        assert self.count_calls(tmp_path, 1) == 3

    def test_max_retries_2(self, tmp_path: Path):
        assert self.count_calls(tmp_path, 2) == 5


# ---------------------------------------------------------------------------
# Raw file for error response — unique coverage not in test_runner_validation
# ---------------------------------------------------------------------------

def test_raw_file_error_response(tmp_path: Path):
    """Even failed calls should persist raw data."""
    config = _make_config(
        models=["model_a"],
        out_dir=str(tmp_path),
        max_retries=0,
    )
    out_dir = make_output_dir(str(tmp_path))

    def mock_gen(self, model, system, prompt, **kwargs):
        return GenerateResponse(
            model=model, response="", done=False,
            error="HTTP 500: Internal Server Error",
        )

    with patch("arena.ollama_client.OllamaClient.generate", mock_gen):
        run_experiment(config, out_dir)

    raw_dir = out_dir / "raw"
    raw_files = list(raw_dir.glob("*.json"))
    assert len(raw_files) >= 1
    data = json.loads(raw_files[0].read_text(encoding="utf-8"))
    assert "raw_response" in data
    assert data.get("error") is not None or data["raw_response"].get("error") is not None


# ---------------------------------------------------------------------------
# Word count violation triggers retry — integration test
# ---------------------------------------------------------------------------

def test_word_count_violation_triggers_retry(tmp_path: Path):
    """When argument word count is out of range, repair is triggered via runner."""
    config = _make_config(
        models=["model_a"],
        out_dir=str(tmp_path),
        max_retries=1,
    )
    out_dir = tmp_path / "run"
    out_dir.mkdir(parents=True)
    (out_dir / "raw").mkdir(exist_ok=True)

    call_counter: list[int] = [0]
    repair_called: list[bool] = [False]

    original_repair = _attempt_repair_argument

    def logging_repair(client, model, raw_text, *a, **kw):
        repair_called[0] = True
        return original_repair(client, model, raw_text, *a, **kw)

    def mock_gen(self, model, system, prompt, **kwargs):
        call_counter[0] += 1
        if call_counter[0] == 1:
            return GenerateResponse(
                model=model,
                response=json.dumps({
                    "model": "model_a", "topic": "test topic",
                    "position": "For",
                    "argument": "short " * 10,
                    "key_claims": ["c1", "c2", "c3"],
                    "assumptions": ["a1"], "weaknesses": ["w1"],
                }),
                done=True,
            )
        return GenerateResponse(
            model=model,
            response=_make_good_arg_raw("model_a", "test topic"),
            done=True,
        )

    with patch("arena.runner._attempt_repair_argument", logging_repair), \
         patch("arena.ollama_client.OllamaClient.generate", mock_gen):
        output = run_experiment(config, out_dir)

    assert repair_called[0], "Repair should have been triggered by word count violation"


# ---------------------------------------------------------------------------
# Report shows missing vs received judgments distinctly
# ---------------------------------------------------------------------------

class TestMissingJudgments:
    def test_report_shows_missing_judgments(self, tmp_path: Path):
        """Report markdown shows actual/expected with missing count."""
        MODELS = ["m1", "m2"]
        judgments = [
            JudgmentPhaseResult(
                judge_model="m1", success=True,
                batch=JudgmentBatch(
                    judge_model="m1", topic="t",
                    judgments=[
                        JudgmentItem(target_model="m2", score=0, reason="r",
                                      strongest_point="sp", weakest_point="wp"),
                    ],
                ),
            ),
            JudgmentPhaseResult(
                judge_model="m2", success=True,
                batch=JudgmentBatch(
                    judge_model="m2", topic="t",
                    judgments=[
                        JudgmentItem(target_model="m1", score=1, reason="r",
                                      strongest_point="sp", weakest_point="wp"),
                    ],
                ),
            ),
        ]
        arguments = [
            ArgumentPhaseResult(model="m1", success=True),
            ArgumentPhaseResult(model="m2", success=True),
        ]

        output = FullRunOutput(
            config=RunConfig(topic="t", models=MODELS, base_url="http://localhost:1", output_dir=str(tmp_path)),
            arguments=arguments,
            judgments=judgments,
        )
        write_report(tmp_path, output)
        report = (tmp_path / "report.md").read_text(encoding="utf-8")

        assert "Judgments (actual/expected)" in report
        assert "1/1" in report
        assert "missing" not in report, (
            "No judgments should be missing when all models judged each other"
        )

    def test_report_shows_missing_judgments_when_skipped(self, tmp_path: Path):
        """When a model is skipped, report shows missing count."""
        MODELS = ["m1", "m2", "m3"]
        judgments = [
            JudgmentPhaseResult(
                judge_model="m1", success=True,
                batch=JudgmentBatch(
                    judge_model="m1", topic="t",
                    judgments=[
                        JudgmentItem(target_model="m2", score=1, reason="r",
                                      strongest_point="sp", weakest_point="wp"),
                    ],
                ),
            ),
        ]
        arguments = [
            ArgumentPhaseResult(model="m1", success=True),
            ArgumentPhaseResult(model="m2", success=True),
            ArgumentPhaseResult(model="m3", success=True),
        ]

        output = FullRunOutput(
            config=RunConfig(topic="t", models=MODELS, base_url="http://localhost:1", output_dir=str(tmp_path)),
            arguments=arguments,
            judgments=judgments,
        )
        write_report(tmp_path, output)
        report = (tmp_path / "report.md").read_text(encoding="utf-8")

        assert "0/1 (missing 1)" in report
        assert "missing" in report, "Report should flag missing judgments when models are skipped"

    def test_console_ranking_shows_actual_expected_even_when_complete(self):
        scores = [
            ScoreSummary(
                model="m1",
                received_score=1,
                given_score_sum=0,
                average_received_score=1.0,
                rank=1,
                num_judgments_received=2,
                expected_num_judgments=2,
                argument_status="success",
            ),
            ScoreSummary(
                model="m2",
                received_score=0,
                given_score_sum=1,
                average_received_score=0.0,
                rank=2,
                num_judgments_received=0,
                expected_num_judgments=0,
                argument_status="success",
            ),
        ]

        with reporting.console.capture() as capture:
            reporting.print_ranking_table(scores)
        output = capture.get()

        assert "2/2" in output
        assert "0/0" in output


# ---------------------------------------------------------------------------
# Backward compatibility — old artifacts still load
# ---------------------------------------------------------------------------

class TestBackwardCompatibility:
    def test_score_summary_without_expected_field(self):
        old_json = json.dumps({
            "model": "m1",
            "received_score": 5,
            "given_score_sum": 3,
            "average_received_score": 2.5,
            "rank": 1,
            "num_judgments_received": 2,
            "argument_status": "success",
        })
        s = ScoreSummary.model_validate_json(old_json)
        assert s.expected_num_judgments == 0

    def test_old_full_run_output_still_loads(self, tmp_path: Path):
        old_output = {
            "config": {
                "topic": "t", "models": ["m1"], "base_url": "http://localhost:1",
                "output_dir": str(tmp_path), "num_ctx": 4096,
                "argument_temperature": 0.7, "judge_temperature": 0.0,
                "max_retries": 2, "timeout": 600, "resume": False,
            },
            "arguments": [
                {"model": "m1", "success": True, "argument": None, "error": None, "metadata": None}
            ],
            "judgments": [],
        }
        output = FullRunOutput(**old_output)
        assert output is not None

    def test_old_judgment_item_still_constructed_normally(self):
        """A standard JudgmentItem (no extra fields) constructs without error."""
        item = JudgmentItem(target_model="t", score=0, reason="r",
                            strongest_point="sp", weakest_point="wp")
        assert item.score == 0

    def test_old_data_with_extra_fields_still_loads(self):
        """Old persisted data with unexpected extra fields (e.g. manual
        annotations, or data from a future version) should load without
        crashing. This is ensured by NOT using extra='forbid' on models
        that appear in persisted run artifacts."""
        old_data = {
            "model": "m1",
            "topic": "test topic",
            "position": "For",
            "argument": "word " * 350,
            "key_claims": ["c1", "c2", "c3"],
            "assumptions": ["a1"],
            "weaknesses": ["w1"],
            "notes": "user-added annotation",
            "confidence": 0.95,
        }
        # This must not raise ValidationError
        record = ArgumentRecord(**old_data)
        assert record.model == "m1"
        assert record.topic == "test topic"
        # Extra fields are silently ignored

    def test_old_judgment_batch_with_extra_fields_still_loads(self):
        """JudgmentBatch loads even with extra fields in judgments."""
        old_data = {
            "judge_model": "judge_a",
            "topic": "t",
            "judgments": [
                {
                    "target_model": "target_b",
                    "score": 1,
                    "reason": "r",
                    "strongest_point": "sp",
                    "weakest_point": "wp",
                    "version": 2,
                },
            ],
        }
        batch = JudgmentBatch(**old_data)
        assert batch.judge_model == "judge_a"
        assert len(batch.judgments) == 1


# ---------------------------------------------------------------------------
# Connection error handling
# ---------------------------------------------------------------------------

def test_runner_handles_connection_error(tmp_path: Path):
    """Runner gracefully handles connection error without crashing."""
    config = _make_config(
        models=["m1"],
        out_dir=str(tmp_path),
        base_url="http://127.0.0.1:1",
        timeout=2,
    )
    out_dir = tmp_path
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)

    output = run_experiment(config, out_dir)
    assert output is not None
    any_failed = not all(a.success for a in output.arguments) or \
                 not all(j.success for j in output.judgments)
    assert any_failed, "Expected at least one phase to fail with unreachable Ollama"
