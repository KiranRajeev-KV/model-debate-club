from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from typer.testing import CliRunner

from arena.cli import app
from arena.schemas import ArgumentPhaseResult, FullRunOutput, RunConfig, ScoreSummary

runner = CliRunner()


def test_cli_help_contains_run():
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "run" in result.output


def test_cli_run_help_shows_options():
    result = runner.invoke(app, ["run", "--help"])
    assert result.exit_code == 0
    assert "--resume" in result.output
    assert "--max-retries" in result.output
    # Bug 4: help should clarify max_retries meaning
    assert "repair attempts" in result.output.lower() or "Ollama" in result.output


def test_cli_run_no_models_exits():
    result = runner.invoke(app, ["run", "test", "--models", ""])
    assert result.exit_code == 1
    assert "At least one model" in result.output


def test_cli_resume_with_nonexistent_dir_exits(tmp_path: Path):
    result = runner.invoke(app, [
        "run", "test",
        "--models", "m1",
        "--resume", str(tmp_path / "nonexistent"),
        "--base-url", "http://localhost:1",
    ])
    assert result.exit_code == 1
    assert "not found" in result.output.lower()


def test_cli_resume_does_not_call_make_output_dir(tmp_path: Path):
    """Bug 1: --resume <path> should not create a new timestamped directory."""
    run_dir = tmp_path / "existing-run"
    run_dir.mkdir(parents=True)

    mock_output = FullRunOutput(
        config=RunConfig(
            topic="t",
            models=["m1"],
            base_url="http://localhost:1",
            output_dir=str(run_dir),
        ),
        arguments=[ArgumentPhaseResult(model="m1", success=True)],
        judgments=[],
    )

    with patch("arena.cli.make_output_dir") as mock_make_dir, \
         patch("arena.cli.run_experiment", return_value=mock_output), \
         patch("arena.cli.compute_scores", return_value=[ScoreSummary(
             model="m1", received_score=0, given_score_sum=0, average_received_score=0.0,
             rank=1, num_judgments_received=0, argument_status="success",
         )]), \
         patch("arena.cli.build_pairwise_matrix", return_value={"m1": {"m1": "SELF"}}), \
         patch("arena.cli.print_ranking_table"), \
         patch("arena.cli.print_pairwise_matrix"):
        result = runner.invoke(app, [
            "run", "test",
            "--models", "m1",
            "--resume", str(run_dir),
            "--base-url", "http://localhost:1",
        ])

    assert result.exit_code == 0, f"CLI exited with {result.exit_code}: {result.output}"
    mock_make_dir.assert_not_called()
