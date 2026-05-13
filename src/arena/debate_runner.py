from __future__ import annotations

import json
import random
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from rich.console import Console

from arena.config import make_output_dir
from arena.debate_schemas import (
    DebateConfig,
    DebateResult,
    DebateSummary,
    DebateTranscript,
    DebateTurn,
)
from arena.ollama_client import GenerateResponse, OllamaClient
from arena.prompts import (
    DEBATE_SUMMARY_SYSTEM_PROMPT,
    DEBATE_SYSTEM_PROMPT,
    build_debate_first_turn_prompt,
    build_debate_summary_prompt,
    build_debate_turn_prompt,
)
from arena.schemas import CallMetadata, make_ollama_schema

console = Console()

SUMMARY_SCHEMA: dict[str, Any] = make_ollama_schema(DebateSummary)


def choose_speaker_order(models: list[str], seed: int | None = None) -> list[str]:
    rng = random.Random(seed) if seed is not None else random.Random()
    starter_idx = rng.randrange(len(models))
    return models[starter_idx:] + models[:starter_idx]


def build_debate_context(
    topic: str,
    models: list[str],
    rounds: int,
    speaker_order: list[str],
    turns: list[DebateTurn],
    max_recent_turns: int = 6,
) -> str:
    lines: list[str] = []
    lines.append(f"Topic: {topic}")
    lines.append(f"Models: {', '.join(models)}")
    lines.append(f"Total rounds: {rounds}")
    lines.append(f"Speaker order: {' → '.join(speaker_order)}")
    lines.append("")

    if not turns:
        return "\n".join(lines)

    recent = turns[-max_recent_turns:] if len(turns) > max_recent_turns else turns
    skipped = len(turns) - len(recent)
    if skipped > 0:
        lines.append(f"[Earlier turns omitted; showing last {len(recent)} turns]")
        lines.append("")

    for t in recent:
        lines.append(f"Round {t.round_index} — {t.speaker_model}:")
        lines.append(t.content)
        lines.append("")

    return "\n".join(lines)


def _save_raw_debate_turn(
    raw_dir: Path, model: str, turn_index: int, metadata: CallMetadata
) -> None:
    safe = model.replace(":", "_").replace("/", "_")
    path = raw_dir / f"debate_turn_{turn_index:04d}_{safe}.json"
    data = metadata.model_dump()
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _save_raw_summary(
    raw_dir: Path, model: str, metadata: CallMetadata
) -> None:
    safe = model.replace(":", "_").replace("/", "_")
    path = raw_dir / f"debate_summary_{safe}.json"
    data = metadata.model_dump()
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _save_transcript(out_dir: Path, transcript: DebateTranscript) -> None:
    path = out_dir / "debate_transcript.json"
    path.write_text(
        json.dumps(transcript.model_dump(), indent=2, default=str),
        encoding="utf-8",
    )





def run_debate(config: DebateConfig, out_dir: Path) -> DebateResult:
    client = OllamaClient(base_url=config.base_url, timeout=config.timeout)

    speaker_order = choose_speaker_order(config.models, config.seed)

    transcript = DebateTranscript(
        topic=config.topic,
        models=config.models,
        rounds=config.rounds,
        starter_model=speaker_order[0],
        speaker_order=speaker_order,
    )

    turn_index = 0
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    word_limit = f"{config.turn_min_words}-{config.turn_max_words} words"

    opts = {
        "num_ctx": config.num_ctx,
        "temperature": config.temperature,
        "top_p": 0.9,
    }

    for round_num in range(1, config.rounds + 1):
        for i, model in enumerate(speaker_order):
            turn_index += 1
            start = time.monotonic()

            console.print(
                f"[bold]Round {round_num}/{config.rounds} — "
                f"{model}[/bold] (turn {turn_index})"
            )

            context = build_debate_context(
                topic=config.topic,
                models=config.models,
                rounds=config.rounds,
                speaker_order=speaker_order,
                turns=transcript.turns,
            )

            prev_speaker = (
                speaker_order[i - 1] if turn_index > 1 else None
            )
            prev_content = (
                transcript.turns[-1].content
                if transcript.turns
                else None
            )

            if prev_speaker is None or prev_content is None:
                prompt = build_debate_first_turn_prompt(
                    topic=config.topic,
                    model=model,
                    round_num=round_num,
                    total_rounds=config.rounds,
                    models=config.models,
                    word_limit=word_limit,
                )
            else:
                prompt = build_debate_turn_prompt(
                    topic=config.topic,
                    model=model,
                    round_num=round_num,
                    total_rounds=config.rounds,
                    previous_speaker=prev_speaker,
                    previous_content=prev_content,
                    word_limit=word_limit,
                )

            full_prompt = f"{context}\n\n---\n\n{prompt}"

            try:
                resp = client.generate(
                    model=model,
                    system=DEBATE_SYSTEM_PROMPT,
                    prompt=full_prompt,
                    format_schema=None,
                    options=opts,
                    keep_alive=0,
                )
                elapsed = time.monotonic() - start

                content = resp.response if not resp.error else ""
                if not content.strip():
                    content = (
                        f"[{model} failed to respond: "
                        f"{resp.error or 'empty response'}]"
                    )

                metadata = CallMetadata(
                    model=model,
                    phase="debate_turn",
                    success=not resp.error,
                    duration_s=round(elapsed, 2),
                    load_duration_s=(
                        round(resp.load_duration / 1e9, 2)
                        if resp.load_duration
                        else None
                    ),
                    prompt_eval_count=resp.prompt_eval_count,
                    eval_count=resp.eval_count,
                    error=resp.error,
                    raw_request={
                        "model": model,
                        "system": DEBATE_SYSTEM_PROMPT,
                        "prompt": full_prompt,
                        "format_schema": None,
                        "options": opts,
                        "keep_alive": 0,
                        "stream": False,
                    },
                    raw_response=resp.model_dump(),
                )

                turn = DebateTurn(
                    round_index=round_num,
                    turn_index=turn_index,
                    speaker_model=model,
                    content=content,
                    metadata=metadata,
                )
                transcript.turns.append(turn)

                _save_raw_debate_turn(
                    raw_dir, model, turn_index, metadata
                )
                _save_transcript(out_dir, transcript)

                console.print(
                    f"  [green]✓[/green] {len(content.split())} words"
                )

            except (ConnectionError, TimeoutError, RuntimeError) as e:
                elapsed = time.monotonic() - start
                error_msg = str(e)
                metadata = CallMetadata(
                    model=model,
                    phase="debate_turn",
                    success=False,
                    duration_s=round(elapsed, 2),
                    error=error_msg,
                )
                turn = DebateTurn(
                    round_index=round_num,
                    turn_index=turn_index,
                    speaker_model=model,
                    content=f"[{model} failed: {error_msg}]",
                    metadata=metadata,
                )
                transcript.turns.append(turn)
                _save_raw_debate_turn(raw_dir, model, turn_index, metadata)
                _save_transcript(out_dir, transcript)
                console.print(f"  [red]✗ {error_msg}[/red]")

    _save_transcript(out_dir, transcript)

    summary = _generate_summary(client, config, transcript, opts, raw_dir)
    if summary is not None:
        transcript.summary = summary
        _save_summary(out_dir, summary)
        _save_transcript(out_dir, transcript)

    (out_dir / "topic.txt").write_text(config.topic, encoding="utf-8")
    (out_dir / "config.json").write_text(
        config.model_dump_json(indent=2), encoding="utf-8"
    )

    return DebateResult(transcript=transcript, config=config)


def _save_summary(out_dir: Path, summary: DebateSummary) -> None:
    path = out_dir / "debate_summary.json"
    path.write_text(
        json.dumps(summary.model_dump(), indent=2, default=str),
        encoding="utf-8",
    )


def _generate_summary(
    client: OllamaClient,
    config: DebateConfig,
    transcript: DebateTranscript,
    opts: dict[str, Any],
    raw_dir: Path,
) -> DebateSummary | None:
    summary_model = config.summary_model or transcript.speaker_order[0]
    schema_text = json.dumps(SUMMARY_SCHEMA, indent=2)

    transcript_text = _format_transcript_for_summary(transcript)

    prompt = build_debate_summary_prompt(
        config.topic, transcript_text, schema_text
    )

    console.print(
        f"[bold]Generating summary using {summary_model}...[/bold]"
    )

    winning_resp: GenerateResponse | None = None
    used_format = True
    elapsed = 0.0

    try:
        start = time.monotonic()
        resp = client.generate(
            model=summary_model,
            system=DEBATE_SUMMARY_SYSTEM_PROMPT,
            prompt=prompt,
            format_schema=SUMMARY_SCHEMA,
            options={
                "num_ctx": config.num_ctx,
                "temperature": 0.0,
                "top_p": 0.9,
            },
            keep_alive=0,
        )
        elapsed = time.monotonic() - start
        winning_resp = resp

        metadata = CallMetadata(
            model=summary_model,
            phase="debate_summary",
            success=False,
            duration_s=round(elapsed, 2),
            load_duration_s=(
                round(resp.load_duration / 1e9, 2)
                if resp.load_duration
                else None
            ),
            prompt_eval_count=resp.prompt_eval_count,
            eval_count=resp.eval_count,
            error=resp.error,
            raw_request={
                "model": summary_model,
                "system": DEBATE_SUMMARY_SYSTEM_PROMPT,
                "prompt": prompt,
                "format_schema": True,
                "options": {
                    "num_ctx": config.num_ctx,
                    "temperature": 0.0,
                    "top_p": 0.9,
                },
                "keep_alive": 0,
                "stream": False,
            },
            raw_response=resp.model_dump(),
        )

        if resp.error:
            _save_raw_summary(raw_dir, summary_model, metadata)
            console.print(
                f"  [red]Summary failed: {resp.error}[/red]"
            )
            return None

    except (ConnectionError, TimeoutError, RuntimeError) as e:
        metadata = CallMetadata(
            model=summary_model,
            phase="debate_summary",
            success=False,
            duration_s=round(elapsed, 2),
            error=str(e),
            raw_request={
                "model": summary_model,
                "system": DEBATE_SUMMARY_SYSTEM_PROMPT,
                "prompt": prompt,
                "format_schema": True,
                "options": {
                    "num_ctx": config.num_ctx,
                    "temperature": 0.0,
                    "top_p": 0.9,
                },
                "keep_alive": 0,
                "stream": False,
            },
        )
        _save_raw_summary(raw_dir, summary_model, metadata)
        console.print(f"  [red]Summary failed: {e}[/red]")
        return None

    from arena.json_utils import parse_json

    if not resp.response.strip():
        console.print(
            "  [yellow]Summary: empty response; retrying without schema[/yellow]"
        )
        start = time.monotonic()
        resp2 = client.generate(
            model=summary_model,
            system=DEBATE_SUMMARY_SYSTEM_PROMPT,
            prompt=prompt,
            format_schema=None,
            options={
                "num_ctx": config.num_ctx,
                "temperature": 0.0,
                "top_p": 0.9,
            },
            keep_alive=0,
        )
        elapsed = time.monotonic() - start
        if not resp2.error and resp2.response.strip():
            winning_resp = resp2
            used_format = False
            metadata.duration_s = round(elapsed, 2)
            metadata.load_duration_s = (
                round(resp2.load_duration / 1e9, 2)
                if resp2.load_duration
                else None
            )
            metadata.prompt_eval_count = resp2.prompt_eval_count
            metadata.eval_count = resp2.eval_count
            metadata.error = resp2.error
            metadata.raw_request = {
                "model": summary_model,
                "system": DEBATE_SUMMARY_SYSTEM_PROMPT,
                "prompt": prompt,
                "format_schema": False,
                "options": {
                    "num_ctx": config.num_ctx,
                    "temperature": 0.0,
                    "top_p": 0.9,
                },
                "keep_alive": 0,
                "stream": False,
            }
            metadata.raw_response = resp2.model_dump()
        else:
            metadata.duration_s = round(elapsed, 2)
            metadata.load_duration_s = (
                round(resp2.load_duration / 1e9, 2)
                if resp2.load_duration
                else None
            )
            metadata.prompt_eval_count = resp2.prompt_eval_count
            metadata.eval_count = resp2.eval_count
            metadata.error = resp2.error
            metadata.raw_request = {
                "model": summary_model,
                "system": DEBATE_SUMMARY_SYSTEM_PROMPT,
                "prompt": prompt,
                "format_schema": False,
                "options": {
                    "num_ctx": config.num_ctx,
                    "temperature": 0.0,
                    "top_p": 0.9,
                },
                "keep_alive": 0,
                "stream": False,
            }
            metadata.raw_response = resp2.model_dump()

    parsed = parse_json(winning_resp.response if winning_resp else "")
    if parsed is None:
        _save_raw_summary(raw_dir, summary_model, metadata)
        console.print(
            "  [red]Summary failed: could not parse JSON response[/red]"
        )
        return None

    if parsed is None:
        _save_raw_summary(raw_dir, summary_model, metadata)
        console.print(
            "  [red]Summary failed: could not parse JSON after retry[/red]"
        )
        return None

    try:
        summary = DebateSummary(**parsed)
        summary.summary_model = summary_model
        metadata.success = True
        metadata.error = None
        metadata.raw_request = {
            "model": summary_model,
            "system": DEBATE_SUMMARY_SYSTEM_PROMPT,
            "prompt": prompt,
            "format_schema": used_format,
            "options": {
                "num_ctx": config.num_ctx,
                "temperature": 0.0,
                "top_p": 0.9,
            },
            "keep_alive": 0,
            "stream": False,
        }
        metadata.raw_response = winning_resp.model_dump() if winning_resp else None
        _save_raw_summary(raw_dir, summary_model, metadata)
        console.print(f"  [green]✓ Summary generated[/green]")
        return summary
    except ValidationError as e:
        metadata.error = str(e)
        metadata.raw_request = {
            "model": summary_model,
            "system": DEBATE_SUMMARY_SYSTEM_PROMPT,
            "prompt": prompt,
            "format_schema": used_format,
            "options": {
                "num_ctx": config.num_ctx,
                "temperature": 0.0,
                "top_p": 0.9,
            },
            "keep_alive": 0,
            "stream": False,
        }
        metadata.raw_response = winning_resp.model_dump() if winning_resp else None
        _save_raw_summary(raw_dir, summary_model, metadata)
        console.print(f"  [red]Summary validation failed: {e}[/red]")
        return None


def _format_transcript_for_summary(transcript: DebateTranscript) -> str:
    lines: list[str] = []
    for t in transcript.turns:
        lines.append(
            f"Round {t.round_index}, {t.speaker_model}: {t.content}"
        )
        lines.append("")
    return "\n".join(lines)
