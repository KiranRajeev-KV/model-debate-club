from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.table import Table

from arena.debate_schemas import DebateResult
from arena.schemas import (
    ArgumentPhaseResult,
    FullRunOutput,
    JudgmentPhaseResult,
    RunConfig,
    ScoreSummary,
)
from arena.scoring import build_pairwise_matrix, compute_scores

console = Console()


def print_ranking_table(scores: list[ScoreSummary]) -> None:
    table = Table(title="Final Ranking")
    table.add_column("Rank", style="bold cyan")
    table.add_column("Model", style="bold white")
    table.add_column("Received Score", justify="right")
    table.add_column("Avg Received", justify="right")
    table.add_column("Judgments (actual/expected)", justify="right")
    table.add_column("Argument Status")

    for s in scores:
        expected_str = str(s.expected_num_judgments)
        actual = s.num_judgments_received
        if actual < s.expected_num_judgments:
            expected_str = f"{actual}/{s.expected_num_judgments}"
        table.add_row(
            str(s.rank),
            s.model,
            str(s.received_score),
            f"{s.average_received_score:.2f}",
            expected_str,
            s.argument_status,
        )
    console.print(table)


def print_pairwise_matrix(
    matrix: dict[str, dict[str, str]],
    models: list[str],
) -> None:
    table = Table(title="Pairwise Judgment Matrix (Judge → Target)")
    table.add_column("Judge \\ Target", style="bold white")
    for m in models:
        table.add_column(m, justify="center")

    for judge in models:
        row = [judge]
        for target in models:
            val = matrix[judge][target]
            if not val:
                display = "—"
                styled = "—"
            elif val == "SELF":
                display = f"[dim]{val}[/dim]"
                styled = display
            elif val == "1":
                display = f"[green]{val}[/green]"
                styled = display
            elif val == "-1":
                display = f"[red]{val}[/red]"
                styled = display
            elif val == "0":
                display = f"[yellow]{val}[/yellow]"
                styled = display
            elif val == "ERR":
                display = f"[bold red]{val}[/bold red]"
                styled = display
            else:
                display = val
                styled = val
            row.append(styled)
        table.add_row(*row)
    console.print(table)


def write_report(output_dir: Path, run_output: FullRunOutput) -> None:
    config = run_output.config
    models = config.models
    scores = compute_scores(run_output.judgments, models, run_output.arguments)
    matrix = build_pairwise_matrix(run_output.judgments, models)

    lines: list[str] = []
    lines.append("# LLM Argument Arena Report\n")
    lines.append(f"**Topic:** {config.topic}\n")
    lines.append(f"**Models:** {', '.join(models)}\n")
    lines.append(f"**Run Config:**\n")
    lines.append(f"- Base URL: {config.base_url}")
    lines.append(f"- num_ctx: {config.num_ctx}")
    lines.append(f"- argument_temperature: {config.argument_temperature}")
    lines.append(f"- judge_temperature: {config.judge_temperature}")
    lines.append(f"- max_retries: {config.max_retries}")
    lines.append(f"- timeout: {config.timeout}")
    lines.append(f"- resume: {config.resume}")
    lines.append(f"- created_at: {config.created_at}\n")

    lines.append("## Final Ranking\n\n")
    lines.append("| Rank | Model | Received Score | Avg Received | Judgments Received | Expected | Argument Status |")
    lines.append("|------|-------|---------------|-------------|-------------------|----------|-----------------|")
    for s in scores:
        expected_str = str(s.expected_num_judgments)
        actual = s.num_judgments_received
        if actual < s.expected_num_judgments:
            expected_str = f"{actual}/{s.expected_num_judgments} (missing {s.expected_num_judgments - actual})"
        lines.append(
            f"| {s.rank} | {s.model} | {s.received_score} | "
            f"{s.average_received_score:.2f} | {s.num_judgments_received} | "
            f"{expected_str} | {s.argument_status} |"
        )
    lines.append("")

    lines.append("## Pairwise Judgment Matrix\n\n")
    header = "| Judge \\ Target | " + " | ".join(models) + " |"
    sep = "|----------------|" + "|".join("---" for _ in models) + "|"
    lines.append(header)
    lines.append(sep)
    for judge in models:
        row = f"| {judge} |"
        for target in models:
            row += f" {matrix[judge][target]} |"
        lines.append(row)
    lines.append("")

    lines.append("## Arguments\n\n")
    for arg in run_output.arguments:
        if arg.success and arg.argument:
            a = arg.argument
            lines.append(f"### {a.model}\n")
            lines.append(f"**Position:** {a.position}\n")
            lines.append(f"{a.argument}\n")
            lines.append(f"**Key Claims:**")
            for c in a.key_claims:
                lines.append(f"- {c}")
            lines.append("")
            lines.append(f"**Assumptions:**")
            for asm in a.assumptions:
                lines.append(f"- {asm}")
            lines.append("")
            lines.append(f"**Weaknesses (self-identified):**")
            for w in a.weaknesses:
                lines.append(f"- {w}")
            lines.append("")
        else:
            lines.append(f"### {arg.model} — FAILED\n")
            lines.append(f"Error: {arg.error}\n")

    lines.append("## Judgments\n\n")
    for jr in run_output.judgments:
        if jr.success and jr.batch:
            lines.append(f"### Judge: {jr.judge_model}\n")
            for ji in jr.batch.judgments:
                score_label = {1: "Strong", 0: "Mixed", -1: "Weak"}.get(
                    ji.score, str(ji.score)
                )
                lines.append(f"**Target:** {ji.target_model}")
                lines.append(f"**Score:** {ji.score} ({score_label})")
                lines.append(f"**Reason:** {ji.reason}")
                lines.append(f"**Strongest Point:** {ji.strongest_point}")
                lines.append(f"**Weakest Point:** {ji.weakest_point}")
                lines.append("")
        else:
            lines.append(f"### Judge: {jr.judge_model} — FAILED\n")
            lines.append(f"Error: {jr.error}\n")

    failures = [a for a in run_output.arguments if not a.success] + [
        j for j in run_output.judgments if not j.success
    ]
    if failures:
        lines.append("## Failures / Errors\n\n")
        for f in failures:
            if isinstance(f, ArgumentPhaseResult):
                lines.append(f"- Argument [{f.model}]: {f.error}")
            elif isinstance(f, JudgmentPhaseResult):
                lines.append(f"- Judgment [{f.judge_model}]: {f.error}")
        lines.append("")

    lines.append("## Reproduction\n\n")
    models_str = ",".join(models)
    lines.append(f"```bash")
    lines.append(
        f'uv run arena run "{config.topic}" --models {models_str} --base-url {config.base_url}'
    )
    lines.append("```\n")

    report_path = output_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")


def write_debate_report(output_dir: Path, result: DebateResult) -> None:
    transcript = result.transcript
    config = result.config
    models = config.models

    lines: list[str] = []
    lines.append("# Debate Arena Report\n")
    lines.append(
        f"**Topic:** {config.topic}  |  **Mode:** debate  |  "
        f"**Rounds:** {config.rounds} ({config.rounds * len(models)} turns)\n"
    )
    lines.append(f"**Models:** {', '.join(models)}\n")
    lines.append(
        f"**Speaker order:** {' → '.join(transcript.speaker_order)}  |  "
        f"**Starter:** {transcript.starter_model}"
    )
    if config.seed is not None:
        lines.append(f"  |  **Seed:** {config.seed}")
    lines.append("\n")
    lines.append("---\n")

    lines.append("## Summary\n")
    if transcript.summary:
        s = transcript.summary
        lines.append(f"\n*Summarized by {s.summary_model}*\n")
        lines.append(f"{s.overview}\n")
        lines.append("**Main Points**\n")
        for p in s.main_points:
            lines.append(f"- {p}")
        lines.append("")
        lines.append("**Agreements**\n")
        for a in s.agreements:
            lines.append(f"- {a}")
        lines.append("")
        lines.append("**Disagreements**\n")
        for d in s.disagreements:
            lines.append(f"- {d}")
        lines.append("")
        if s.funniest_or_most_interesting_moment:
            lines.append("**Best Moment**\n")
            lines.append(f"> {s.funniest_or_most_interesting_moment}\n")
        lines.append("**Open Questions**\n")
        for q in s.open_questions:
            lines.append(f"- {q}")
        lines.append("")
    else:
        lines.append("\n*No summary generated.*\n")

    lines.append("---\n")
    lines.append("## Transcript\n")
    current_round = 0
    for t in transcript.turns:
        if t.round_index != current_round:
            current_round = t.round_index
            lines.append(f"\n### Round {current_round}\n")

        wc = len(t.content.split())
        dur = (
            f" ({wc} words, {t.metadata.duration_s:.1f}s)"
            if t.metadata
            else f" ({wc} words)"
        )
        if t.metadata and not t.metadata.success:
            lines.append(
                f"\n**{t.speaker_model}** — *failed*{dur}\n"
            )
            lines.append(f"> {t.content}\n")
        else:
            lines.append(f"\n**{t.speaker_model}**{dur}\n")
            lines.append(f"{t.content}\n")
        lines.append("---")

    lines.append("\n## Stats\n")
    total_words = sum(len(t.content.split()) for t in transcript.turns)
    failed_turns = [
        t for t in transcript.turns
        if t.metadata and not t.metadata.success
    ]
    total_duration = sum(
        (t.metadata.duration_s if t.metadata else 0)
        for t in transcript.turns
    )
    lines.append(f"\n| **Metric** | **Value** |")
    lines.append(f"|-----------|----------|")
    lines.append(f"| Total turns | {len(transcript.turns)} |")
    lines.append(f"| Total words | {total_words} |")
    lines.append(f"| Total duration | {total_duration:.1f}s |")
    lines.append(f"| Failed turns | {len(failed_turns)} |")

    lines.append("\n**Per model:**\n")
    lines.append("| Model | Turns | Words | Duration |")
    lines.append("|-------|-------|-------|----------|")
    for model in models:
        model_turns = [t for t in transcript.turns if t.speaker_model == model]
        m_words = sum(len(t.content.split()) for t in model_turns)
        m_dur = sum(
            (t.metadata.duration_s if t.metadata else 0) for t in model_turns
        )
        lines.append(
            f"| {model} | {len(model_turns)} | {m_words} | {m_dur:.1f}s |"
        )

    report_path = output_dir / "report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
