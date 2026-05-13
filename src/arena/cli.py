from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from arena.config import build_run_config, make_output_dir
from arena.debate_runner import run_debate
from arena.debate_schemas import DebateConfig
from arena.reporting import (
    print_pairwise_matrix,
    print_ranking_table,
    write_debate_report,
)
from arena.runner import run_experiment
from arena.scoring import build_pairwise_matrix, compute_scores

app = typer.Typer(
    name="arena",
    help="LLM Argument Arena: pit Ollama models against each other in argument generation and judging.",
    no_args_is_help=True,
    pretty_exceptions_show_locals=False,
    add_completion=False,
)
console = Console()

DEFAULT_MODELS = "deepseek-r1:8b,qwen3:8b-q4_K_M,qwen3.5:4b-q4_K_M"


@app.callback()
def main() -> None:
    pass


@app.command()
def run(
    topic: str = typer.Argument(
        ..., help="Topic for argument generation."
    ),
    models: str = typer.Option(
        DEFAULT_MODELS,
        "--models",
        help="Comma-separated list of Ollama model names.",
    ),
    base_url: str = typer.Option(
        "http://localhost:11434",
        "--base-url",
        help="Ollama API base URL.",
    ),
    out: str = typer.Option(
        "runs",
        "--out",
        help="Base output directory for run results.",
    ),
    num_ctx: int = typer.Option(
        4096,
        "--num-ctx",
        help="Context window size for each model.",
    ),
    argument_temperature: float = typer.Option(
        0.7,
        "--argument-temperature",
        help="Temperature for argument generation.",
    ),
    judge_temperature: float = typer.Option(
        0.0,
        "--judge-temperature",
        help="Temperature for judging.",
    ),
    max_retries: int = typer.Option(
        2,
        "--max-retries",
        help="Number of repair attempts after the initial model response "
        "(each attempt may trigger up to 2 Ollama calls).",
    ),
    timeout: int = typer.Option(
        600,
        "--timeout",
        help="HTTP timeout in seconds per request.",
    ),
    resume: Optional[str] = typer.Option(
        None,
        "--resume",
        help="Path to an existing run directory to resume.",
    ),
) -> None:
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    if not model_list:
        console.print("[red]Error:[/red] At least one model is required.")
        raise typer.Exit(code=1)

    if resume is not None:
        out_dir = Path(resume)
        if not out_dir.is_dir():
            console.print(f"[red]Error:[/red] Resume directory not found: {resume}")
            raise typer.Exit(code=1)
        config = build_run_config(
            topic=topic,
            models=model_list,
            base_url=base_url,
            out_dir=str(out_dir),
            num_ctx=num_ctx,
            argument_temperature=argument_temperature,
            judge_temperature=judge_temperature,
            max_retries=max_retries,
            timeout=timeout,
            resume=True,
        )
        console.print(
            f"[bold green]Resuming run...[/bold green] Output: [bold]{out_dir}[/bold]"
        )
    else:
        config = build_run_config(
            topic=topic,
            models=model_list,
            base_url=base_url,
            out_dir=out,
            num_ctx=num_ctx,
            argument_temperature=argument_temperature,
            judge_temperature=judge_temperature,
            max_retries=max_retries,
            timeout=timeout,
            resume=False,
        )
        out_dir = make_output_dir(base_dir=out)
        console.print(
            f"[bold green]Starting run...[/bold green] Output: [bold]{out_dir}[/bold]"
        )

    try:
        output = run_experiment(config, out_dir)
    except ConnectionError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    scores = compute_scores(output.judgments, config.models, output.arguments)
    matrix = build_pairwise_matrix(output.judgments, config.models)

    console.print()
    print_ranking_table(scores)
    console.print()
    print_pairwise_matrix(matrix, config.models)
    console.print()

    any_arg_success = any(a.success for a in output.arguments)
    any_judge_success = any(j.success for j in output.judgments)

    if any_arg_success and any_judge_success:
        console.print(
            f"[green]Run complete. Output in: {out_dir}[/green]"
        )
        sys.exit(0)
    elif any_arg_success:
        console.print(
            "[yellow]Warning:[/yellow] Argument phase succeeded but no judgments completed."
        )
        sys.exit(0)
    else:
        console.print(
            "[red]Run failed:[/red] No arguments or judgments could be produced."
        )
        sys.exit(1)


@app.command()
def debate(
    topic: str = typer.Argument(
        ..., help="Topic for debate."
    ),
    models: str = typer.Option(
        DEFAULT_MODELS,
        "--models",
        help="Comma-separated list of Ollama model names.",
    ),
    base_url: str = typer.Option(
        "http://localhost:11434",
        "--base-url",
        help="Ollama API base URL.",
    ),
    out: str = typer.Option(
        "runs",
        "--out",
        help="Base output directory for debate results.",
    ),
    num_ctx: int = typer.Option(
        4096,
        "--num-ctx",
        help="Context window size for each model.",
    ),
    temperature: float = typer.Option(
        0.7,
        "--temperature",
        help="Temperature for debate turn generation.",
    ),
    rounds: int = typer.Option(
        10,
        "--rounds",
        help="Number of complete debate cycles (each model speaks once per cycle).",
    ),
    seed: Optional[int] = typer.Option(
        None,
        "--seed",
        help="Random seed for reproducible speaker order.",
    ),
    summary_model: Optional[str] = typer.Option(
        None,
        "--summary-model",
        help="Model to use for summary generation (default: first speaker).",
    ),
    timeout: int = typer.Option(
        600,
        "--timeout",
        help="HTTP timeout in seconds per request.",
    ),
) -> None:
    model_list = [m.strip() for m in models.split(",") if m.strip()]
    if len(model_list) < 2:
        console.print("[red]Error:[/red] At least two models are required for debate.")
        raise typer.Exit(code=1)

    debate_config = DebateConfig(
        topic=topic,
        models=model_list,
        base_url=base_url,
        output_dir=out,
        num_ctx=num_ctx,
        temperature=temperature,
        rounds=rounds,
        seed=seed,
        summary_model=summary_model,
        timeout=timeout,
    )

    out_dir = make_output_dir(base_dir=out)
    debate_config.output_dir = str(out_dir)
    console.print(
        f"[bold green]Starting debate...[/bold green] "
        f"Output: [bold]{out_dir}[/bold]"
    )
    console.print(
        f"  Models: {', '.join(model_list)}"
    )
    console.print(f"  Rounds: {rounds} ({rounds * len(model_list)} total turns)")
    if seed is not None:
        console.print(f"  Seed: {seed}")

    try:
        result = run_debate(debate_config, out_dir)
    except ConnectionError as e:
        console.print(f"[red]{e}[/red]")
        raise typer.Exit(code=1)

    write_debate_report(out_dir, result)

    turn_count = len(result.transcript.turns)
    console.print()
    console.print(
        f"[bold green]Debate complete![/bold green] "
        f"{turn_count} turns in {out_dir}"
    )
    console.print(f"  Report: [bold]{out_dir / 'report.md'}[/bold]")
    sys.exit(0)
