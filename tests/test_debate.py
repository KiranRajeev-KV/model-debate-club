from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest
from typer.testing import CliRunner

from arena.cli import app
from arena.debate_runner import (
    build_debate_context,
    choose_speaker_order,
    run_debate,
)
from arena.debate_schemas import (
    DebateConfig,
    DebateSummary,
    DebateTranscript,
    DebateTurn,
)
from arena.ollama_client import GenerateResponse
from arena.prompts import DEBATE_SUMMARY_SYSTEM_PROMPT, DEBATE_SYSTEM_PROMPT
from arena.schemas import CallMetadata, make_ollama_schema

cli_runner = CliRunner()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_debate_command_exists():
    result = cli_runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "debate" in result.output


def test_debate_help_shows_options():
    result = cli_runner.invoke(app, ["debate", "--help"])
    assert result.exit_code == 0
    assert "--rounds" in result.output
    assert "--seed" in result.output
    assert "--models" in result.output
    assert "--summary-model" in result.output


def test_debate_less_than_two_models_exits():
    result = cli_runner.invoke(
        app, ["debate", "test", "--models", "m1"]
    )
    assert result.exit_code == 1
    assert "At least two models" in result.output


def test_debate_rounds_default():
    """Default rounds should be 10."""
    result = cli_runner.invoke(app, ["debate", "--help"])
    assert result.exit_code == 0
    # The help should show default of 10
    assert "10" in result.output


# ---------------------------------------------------------------------------
# Speaker ordering
# ---------------------------------------------------------------------------

class TestChooseSpeakerOrder:
    def test_deterministic_seed(self):
        order1 = choose_speaker_order(
            ["A", "B", "C"], seed=42
        )
        order2 = choose_speaker_order(
            ["A", "B", "C"], seed=42
        )
        assert order1 == order2

    def test_different_seeds_different_starter(self):
        starters = set()
        for seed in range(100):
            order = choose_speaker_order(
                ["A", "B", "C"], seed=seed
            )
            starters.add(order[0])
        # Over 100 seeds, all 3 models should be starters at least once
        assert starters == {"A", "B", "C"}

    def test_preserves_list_content(self):
        order = choose_speaker_order(
            ["A", "B", "C"], seed=42
        )
        assert set(order) == {"A", "B", "C"}
        assert len(order) == 3

    def test_stable_across_rounds(self):
        models = ["A", "B", "C"]
        order = choose_speaker_order(models, seed=7)
        # Same order repeats every round
        for _ in range(5):
            assert choose_speaker_order(models, seed=7) == order

    def test_each_model_appears_exactly_once(self):
        models = ["A", "B", "C", "D"]
        order = choose_speaker_order(models, seed=99)
        assert len(order) == 4
        assert sorted(order) == sorted(models)

    def test_two_models(self):
        order = choose_speaker_order(["X", "Y"], seed=1)
        assert set(order) == {"X", "Y"}
        assert len(order) == 2


# ---------------------------------------------------------------------------
# Context builder
# ---------------------------------------------------------------------------

def _make_turn(round_idx, turn_idx, model, content, success=True):
    return DebateTurn(
        round_index=round_idx,
        turn_index=turn_idx,
        speaker_model=model,
        content=content,
        metadata=CallMetadata(
            model=model,
            phase="debate_turn",
            success=success,
            duration_s=1.0,
        ),
    )


class TestBuildDebateContext:
    def test_empty_transcript(self):
        ctx = build_debate_context(
            topic="Test topic",
            models=["A", "B"],
            rounds=3,
            speaker_order=["B", "A"],
            turns=[],
        )
        assert "Test topic" in ctx
        assert "A" in ctx
        assert "B" in ctx

    def test_shows_recent_turns(self):
        turns = [
            _make_turn(1, 1, "B", "First"),
            _make_turn(1, 2, "A", "Second"),
        ]
        ctx = build_debate_context(
            topic="Test",
            models=["A", "B"],
            rounds=1,
            speaker_order=["B", "A"],
            turns=turns,
        )
        assert "First" in ctx
        assert "Second" in ctx

    def test_truncates_long_transcript(self):
        turns = [
            _make_turn(1, i, "A" if i % 2 == 0 else "B", f"Content_{i}")
            for i in range(1, 21)
        ]
        ctx = build_debate_context(
            topic="Test",
            models=["A", "B"],
            rounds=10,
            speaker_order=["A", "B"],
            turns=turns,
            max_recent_turns=6,
        )
        # Should mention truncation
        assert "showing last 6" in ctx
        # Should NOT include very early content
        import re
        early = re.findall(r"\bContent_[1-9]\b", ctx)
        assert "Content_1" not in early, f"Early content found: {early}"
        assert "Content_15" in ctx


# ---------------------------------------------------------------------------
# Debate runner (mocked)
# ---------------------------------------------------------------------------

_DUMMY_TURN = (
    "This is a test debate turn with enough words to meet the minimum "
    "requirement for content validation in the debate mode of the arena. "
    "It needs to be at least eighty words to be considered valid by the "
    "parser and to have enough substance for meaningful debate testing. "
)

_MOCK_SUMMARY = DebateSummary(
    summary_model="model_a",
    overview="A neutral overview of the test debate.",
    main_points=["Point one", "Point two"],
    agreements=["Everyone agreed on one thing"],
    disagreements=["They disagreed on another"],
    funniest_or_most_interesting_moment="The funny moment",
    open_questions=["What about X?"],
)


def _mock_debate_generate(self, model, system, prompt, **kwargs):
    return GenerateResponse(
        model=model,
        response=f"{_DUMMY_TURN} [says {model}]",
        done=True,
        total_duration=1000000000,
        load_duration=500000000,
        prompt_eval_count=50,
        eval_count=100,
    )


def _mock_summary_generate(self, model, system, prompt, format_schema=None, **kwargs):
    from arena.prompts import DEBATE_SUMMARY_SYSTEM_PROMPT
    if system == DEBATE_SUMMARY_SYSTEM_PROMPT:
        return GenerateResponse(
            model=model,
            response=_MOCK_SUMMARY.model_dump_json(),
            done=True,
            total_duration=2000000000,
            load_duration=1000000000,
            prompt_eval_count=80,
            eval_count=150,
        )
    return _mock_debate_generate(self, model, system, prompt, **kwargs)


def _make_debate_config(
    models: list[str],
    out_dir: str | Path,
    rounds: int = 2,
    seed: int | None = 42,
    summary_model: str | None = None,
) -> DebateConfig:
    return DebateConfig(
        topic="test topic",
        models=models,
        base_url="http://localhost:11434",
        output_dir=str(out_dir),
        rounds=rounds,
        seed=seed,
        summary_model=summary_model,
        timeout=600,
    )


class TestDebateRunner:
    def test_produces_correct_turn_count(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B", "C"],
            out_dir=tmp_path,
            rounds=2,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            result = run_debate(config, tmp_path)

        assert len(result.transcript.turns) == 6  # 3 models * 2 rounds

    def test_each_model_speaks_once_per_round(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B", "C"],
            out_dir=tmp_path,
            rounds=3,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            result = run_debate(config, tmp_path)

        for round_num in range(1, 4):
            round_turns = [
                t for t in result.transcript.turns
                if t.round_index == round_num
            ]
            speakers = [t.speaker_model for t in round_turns]
            assert sorted(speakers) == ["A", "B", "C"]

    def test_raw_files_written(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            run_debate(config, tmp_path)

        raw_dir = tmp_path / "raw"
        raw_files = list(raw_dir.glob("*.json"))
        assert len(raw_files) >= 2  # At least 2 turn files

        for rf in raw_files:
            data = json.loads(rf.read_text(encoding="utf-8"))
            assert "raw_request" in data
            assert "raw_response" in data

    def test_transcript_saved(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            run_debate(config, tmp_path)

        transcript_path = tmp_path / "debate_transcript.json"
        assert transcript_path.exists()
        data = json.loads(transcript_path.read_text(encoding="utf-8"))
        assert data["topic"] == "test topic"
        assert len(data["turns"]) == 2

    def test_summary_generated(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            result = run_debate(config, tmp_path)

        assert result.transcript.summary is not None
        assert result.transcript.summary.overview.startswith(
            "A neutral overview"
        )

    def test_summary_failure_does_not_erase_transcript(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
        )

        call_count = [0]

        def mock_gen(self, model, system, prompt, **kwargs):
            call_count[0] += 1
            if call_count[0] > 2:  # Summary call fails
                return GenerateResponse(
                    model=model, response="", done=True,
                    error="Summary failed",
                )
            return GenerateResponse(
                model=model,
                response=f"{_DUMMY_TURN} [says {model}]",
                done=True,
            )

        with patch(
            "arena.ollama_client.OllamaClient.generate",
            mock_gen,
        ):
            result = run_debate(config, tmp_path)

        assert result.transcript.summary is None
        assert len(result.transcript.turns) == 2
        # Transcript should still be saved
        transcript_path = tmp_path / "debate_transcript.json"
        assert transcript_path.exists()
        data = json.loads(transcript_path.read_text(encoding="utf-8"))
        assert len(data["turns"]) == 2

    def test_summary_empty_structured_response_retries_without_schema(
        self, tmp_path: Path
    ):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
            summary_model="A",
        )
        calls: list[dict[str, object]] = []

        def mock_gen(self, model, system, prompt, format_schema=None, **kwargs):
            calls.append(
                {
                    "model": model,
                    "system": system,
                    "format_schema": format_schema,
                }
            )
            if system == DEBATE_SUMMARY_SYSTEM_PROMPT and len(calls) == 3:
                return GenerateResponse(
                    model=model,
                    response="",
                    done=True,
                )
            if system == DEBATE_SUMMARY_SYSTEM_PROMPT and len(calls) == 4:
                return GenerateResponse(
                    model=model,
                    response=_MOCK_SUMMARY.model_dump_json(),
                    done=True,
                )
            return GenerateResponse(
                model=model,
                response=f"{_DUMMY_TURN} [says {model}]",
                done=True,
            )

        with patch(
            "arena.ollama_client.OllamaClient.generate",
            mock_gen,
        ):
            result = run_debate(config, tmp_path)

        assert result.transcript.summary is not None
        assert result.transcript.summary.overview == _MOCK_SUMMARY.overview
        assert len(calls) == 4
        assert calls[0]["system"] == DEBATE_SYSTEM_PROMPT
        assert calls[1]["system"] == DEBATE_SYSTEM_PROMPT
        assert calls[2]["system"] == DEBATE_SUMMARY_SYSTEM_PROMPT
        assert calls[2]["format_schema"] == make_ollama_schema(DebateSummary)
        assert calls[3]["system"] == DEBATE_SUMMARY_SYSTEM_PROMPT
        assert calls[3]["format_schema"] is None

    def test_summary_raw_metadata_saved_on_success(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
            summary_model="A",
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            run_debate(config, tmp_path)

        raw_path = tmp_path / "raw" / "debate_summary_A.json"
        assert raw_path.exists()
        data = json.loads(raw_path.read_text(encoding="utf-8"))
        assert data["model"] == "A"
        assert data["phase"] == "debate_summary"
        assert data["success"] is True
        assert data["raw_request"]["format_schema"] is True
        assert data["raw_response"]["model"] == "A"

    def test_summary_raw_metadata_saved_on_response_error(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
            summary_model="A",
        )

        def mock_gen(self, model, system, prompt, format_schema=None, **kwargs):
            if system == DEBATE_SUMMARY_SYSTEM_PROMPT:
                return GenerateResponse(
                    model=model,
                    response="",
                    done=True,
                    error="summary boom",
                )
            return GenerateResponse(
                model=model,
                response=f"{_DUMMY_TURN} [says {model}]",
                done=True,
            )

        with patch(
            "arena.ollama_client.OllamaClient.generate",
            mock_gen,
        ):
            result = run_debate(config, tmp_path)

        assert result.transcript.summary is None
        raw_path = tmp_path / "raw" / "debate_summary_A.json"
        assert raw_path.exists()
        data = json.loads(raw_path.read_text(encoding="utf-8"))
        assert data["success"] is False
        assert data["error"] == "summary boom"
        assert data["raw_request"]["format_schema"] is True
        assert data["raw_response"]["error"] == "summary boom"

    def test_report_contains_transcript(self, tmp_path: Path):
        from arena.reporting import write_debate_report

        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            result = run_debate(config, tmp_path)

        write_debate_report(tmp_path, result)
        report_path = tmp_path / "report.md"
        assert report_path.exists()
        report_text = report_path.read_text(encoding="utf-8")
        assert "Debate Arena Report" in report_text
        assert "Round 1" in report_text
        assert _DUMMY_TURN.strip() in report_text

    def test_topic_and_config_saved(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            run_debate(config, tmp_path)

        assert (tmp_path / "topic.txt").exists()
        assert (tmp_path / "config.json").exists()
        config_data = json.loads(
            (tmp_path / "config.json").read_text(encoding="utf-8")
        )
        assert config_data["rounds"] == 1
        assert config_data["topic"] == "test topic"

    def test_chat_interface_content(self, tmp_path: Path):
        """Verify debate turn content contains the model's mock response."""
        config = _make_debate_config(
            models=["model_a", "model_b"],
            out_dir=tmp_path,
            rounds=1,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_debate_generate,
        ):
            result = run_debate(config, tmp_path)

        for t in result.transcript.turns:
            assert t.content != ""
            assert t.speaker_model in t.content

    def test_config_saves_summary_model(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B"],
            out_dir=tmp_path,
            rounds=1,
            summary_model="model_a",
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            result = run_debate(config, tmp_path)

        assert result.transcript.summary is not None
        assert result.transcript.summary.summary_model == "model_a"

    def test_starter_model_in_transcript(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B", "C"],
            out_dir=tmp_path,
            rounds=1,
            seed=42,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            result = run_debate(config, tmp_path)

        assert result.transcript.starter_model in ["A", "B", "C"]
        # First turn's speaker should be the starter
        assert result.transcript.turns[0].speaker_model == result.transcript.starter_model

    def test_debate_summary_schema_generation(self):
        schema = make_ollama_schema(DebateSummary)
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "summary_model" in schema["required"]
        assert "overview" in schema["required"]
        assert "main_points" in schema["required"]
        assert "agreements" in schema["required"]
        assert "disagreements" in schema["required"]
        assert "open_questions" in schema["required"]
        assert "$schema" not in schema
        assert "title" not in schema

    def test_speaker_order_saved_correctly(self, tmp_path: Path):
        config = _make_debate_config(
            models=["A", "B", "C"],
            out_dir=tmp_path,
            rounds=1,
            seed=42,
        )
        with patch(
            "arena.ollama_client.OllamaClient.generate",
            _mock_summary_generate,
        ):
            result = run_debate(config, tmp_path)

        order = result.transcript.speaker_order
        assert set(order) == {"A", "B", "C"}
        assert len(order) == 3
        # Verify the order is consistent across all rounds
        for i, t in enumerate(result.transcript.turns):
            expected_model = order[i % 3]
            assert t.speaker_model == expected_model, (
                f"Turn {i}: expected {expected_model}, got {t.speaker_model}"
            )


# ---------------------------------------------------------------------------
# Transcript validation
# ---------------------------------------------------------------------------

class TestDebateTranscriptValidation:
    def test_requires_at_least_two_models(self):
        with pytest.raises(Exception):
            DebateTranscript(
                topic="t", models=["m1"], rounds=1,
                starter_model="m1", speaker_order=["m1"],
            )

    def test_rounds_must_be_positive(self):
        with pytest.raises(Exception):
            DebateTranscript(
                topic="t", models=["m1", "m2"], rounds=0,
                starter_model="m1", speaker_order=["m1", "m2"],
            )

    def test_speaker_order_matches_models(self):
        with pytest.raises(Exception):
            DebateTranscript(
                topic="t", models=["m1", "m2"], rounds=1,
                starter_model="m1",
                speaker_order=["m1", "m2", "m3"],
            )

    def test_valid_transcript(self):
        t = DebateTranscript(
            topic="test",
            models=["m1", "m2"],
            rounds=2,
            starter_model="m2",
            speaker_order=["m2", "m1"],
        )
        assert t.rounds == 2
        assert t.starter_model == "m2"

    def test_valid_rotation_three_models(self):
        t = DebateTranscript(
            topic="test",
            models=["m1", "m2", "m3"],
            rounds=1,
            starter_model="m2",
            speaker_order=["m2", "m3", "m1"],
        )
        assert t.speaker_order == ["m2", "m3", "m1"]

    def test_invalid_speaker_order_permutation_rejected(self):
        with pytest.raises(Exception):
            DebateTranscript(
                topic="test",
                models=["m1", "m2", "m3"],
                rounds=1,
                starter_model="m2",
                speaker_order=["m2", "m1", "m3"],
            )

    def test_wrong_starter_rejected(self):
        with pytest.raises(Exception):
            DebateTranscript(
                topic="test",
                models=["m1", "m2", "m3"],
                rounds=1,
                starter_model="m1",
                speaker_order=["m2", "m3", "m1"],
            )

    def test_duplicate_model_in_speaker_order_rejected(self):
        with pytest.raises(Exception):
            DebateTranscript(
                topic="test",
                models=["m1", "m2", "m3"],
                rounds=1,
                starter_model="m1",
                speaker_order=["m1", "m2", "m2"],
            )

    def test_missing_model_in_speaker_order_rejected(self):
        with pytest.raises(Exception):
            DebateTranscript(
                topic="test",
                models=["m1", "m2", "m3"],
                rounds=1,
                starter_model="m1",
                speaker_order=["m1", "m2", "m4"],
            )


# ---------------------------------------------------------------------------
# DebateConfig validation
# ---------------------------------------------------------------------------

class TestDebateConfigValidation:
    def test_rounds_default(self):
        c = DebateConfig(
            topic="t", models=["m1", "m2"],
            base_url="http://localhost:11434",
            output_dir="/tmp",
        )
        assert c.rounds == 10

    def test_rounds_must_be_ge_1(self):
        with pytest.raises(Exception):
            DebateConfig(
                topic="t", models=["m1", "m2"],
                base_url="http://localhost:11434",
                output_dir="/tmp", rounds=0,
            )

    def test_models_min_length_2(self):
        with pytest.raises(Exception):
            DebateConfig(
                topic="t", models=["m1"],
                base_url="http://localhost:11434",
                output_dir="/tmp",
            )
