from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from pydantic import ValidationError
from rich.console import Console

from arena.json_utils import build_repair_prompt, parse_json
from arena.ollama_client import OllamaClient
from arena.prompts import (
    ARGUMENT_SYSTEM_PROMPT,
    JUDGE_SYSTEM_PROMPT,
    build_argument_prompt,
    build_judge_prompt,
)
from arena.schemas import (
    ArgumentPhaseResult,
    ArgumentRecord,
    CallMetadata,
    FullRunOutput,
    JudgmentBatch,
    JudgmentPhaseResult,
    RunConfig,
    make_ollama_schema,
)

console = Console()

ARGUMENT_SCHEMA: dict[str, Any] = make_ollama_schema(ArgumentRecord)
JUDGMENT_SCHEMA: dict[str, Any] = make_ollama_schema(JudgmentBatch)


def _save_raw(
    raw_dir: Path,
    phase: str,
    model: str,
    metadata: CallMetadata,
) -> None:
    safe = model.replace(":", "_").replace("/", "_")
    path = raw_dir / f"{phase}_{safe}.json"
    data = metadata.model_dump()
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")


def _load_json(path: Path) -> Any | None:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _word_count(text: str) -> int:
    return len(text.split())


def _parse_argument_response(
    raw_text: str, expected_model: str, topic: str
) -> ArgumentRecord | None:
    parsed = parse_json(raw_text)
    if parsed is None:
        return None
    try:
        argument = ArgumentRecord(**parsed)
    except ValidationError:
        return None
    if argument.model != expected_model:
        return None
    if argument.topic != topic:
        return None
    wc = _word_count(argument.argument)
    if wc < 300 or wc > 600:
        return None
    return argument


def _parse_judgment_response(
    raw_text: str,
    expected_judge: str | None = None,
    topic: str | None = None,
    valid_models: set[str] | None = None,
) -> JudgmentBatch | None:
    parsed = parse_json(raw_text)
    if parsed is None:
        return None
    try:
        batch = JudgmentBatch(**parsed)
    except ValidationError:
        return None
    if expected_judge is not None and batch.judge_model != expected_judge:
        return None
    if topic is not None and batch.topic != topic:
        return None
    required_targets: set[str] | None = None
    if valid_models is not None:
        required_targets = set(valid_models) - {batch.judge_model}
    seen: set[str] = set()
    for ji in batch.judgments:
        if ji.target_model in seen:
            return None
        seen.add(ji.target_model)
        if ji.target_model == batch.judge_model:
            return None
        if valid_models is not None and ji.target_model not in valid_models:
            return None
    if required_targets is not None and seen != required_targets:
        return None
    return batch


def _attempt_repair_argument(
    client: OllamaClient,
    model: str,
    raw_text: str,
    expected_model: str,
    topic: str,
    num_ctx: int,
) -> ArgumentRecord | None:
    schema_text = json.dumps(ARGUMENT_SCHEMA, indent=2)
    repair_prompt = build_repair_prompt(raw_text, schema_text)

    for use_format in (False, True):
        try:
            resp = client.generate(
                model=model,
                system=ARGUMENT_SYSTEM_PROMPT,
                prompt=repair_prompt,
                format_schema=ARGUMENT_SCHEMA if use_format else None,
                options={"num_ctx": num_ctx, "temperature": 0.0, "top_p": 0.9},
                keep_alive=0,
            )
            if resp.error:
                continue
            parsed = _parse_argument_response(
                resp.response, expected_model, topic
            )
            if parsed is not None:
                return parsed
        except Exception:
            continue
    return None


def _attempt_repair_judgment(
    client: OllamaClient,
    model: str,
    raw_text: str,
    num_ctx: int,
    topic: str | None = None,
    valid_models: set[str] | None = None,
) -> JudgmentBatch | None:
    schema_text = json.dumps(JUDGMENT_SCHEMA, indent=2)
    repair_prompt = build_repair_prompt(raw_text, schema_text)

    for use_format in (False, True):
        try:
            resp = client.generate(
                model=model,
                system=JUDGE_SYSTEM_PROMPT,
                prompt=repair_prompt,
                format_schema=JUDGMENT_SCHEMA if use_format else None,
                options={"num_ctx": num_ctx, "temperature": 0.0, "top_p": 0.9},
                keep_alive=0,
            )
            if resp.error:
                continue
            parsed = _parse_judgment_response(
                resp.response, model, topic, valid_models
            )
            if parsed is not None:
                return parsed
        except Exception:
            continue
    return None


def run_pass1(
    client: OllamaClient,
    config: RunConfig,
    out_dir: Path,
) -> list[ArgumentPhaseResult]:
    arg_path = out_dir / "arguments.json"
    existing: list[dict] | None = None
    if config.resume:
        data = _load_json(arg_path)
        if isinstance(data, list):
            existing = data

    results: list[ArgumentPhaseResult] = []
    done_models: set[str] = set()

    if existing is not None:
        for entry in existing:
            try:
                apr = ArgumentPhaseResult(**entry)
                results.append(apr)
                if apr.success:
                    done_models.add(apr.model)
            except ValidationError:
                continue

    opts = {
        "num_ctx": config.num_ctx,
        "temperature": config.argument_temperature,
        "top_p": 0.9,
    }

    for model in config.models:
        if model in done_models:
            continue

        console.print(f"Loading model [bold]{model}[/bold] for argument generation...")
        start = time.monotonic()
        result = ArgumentPhaseResult(model=model, success=False)

        try:
            prompt = build_argument_prompt(
                config.topic, model, json.dumps(ARGUMENT_SCHEMA, indent=2)
            )
            resp = client.generate(
                model=model,
                system=ARGUMENT_SYSTEM_PROMPT,
                prompt=prompt,
                format_schema=ARGUMENT_SCHEMA,
                options=opts,
                keep_alive=0,
            )
            elapsed = time.monotonic() - start

            metadata = CallMetadata(
                model=model,
                phase="argument",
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
            )

            if resp.error:
                result.error = resp.error
                result.metadata = metadata
                results.append(result)
                _save_raw(out_dir / "raw", "argument", model, metadata)
                console.print(f"  [red]Error from {model}: {resp.error}[/red]")
                continue

            raw_text = resp.response
            argument = _parse_argument_response(
                resp.response, model, config.topic
            )

            winning_resp = resp
            used_format = True

            if argument is None and not resp.response.strip():
                console.print(
                    f"  [yellow]{model} returned empty response with format_schema; "
                    f"retrying without schema constraint[/yellow]"
                )
                resp2 = client.generate(
                    model=model,
                    system=ARGUMENT_SYSTEM_PROMPT,
                    prompt=prompt,
                    format_schema=None,
                    options=opts,
                    keep_alive=0,
                )
                if not resp2.error and resp2.response.strip():
                    raw_text = resp2.response
                    argument = _parse_argument_response(
                        resp2.response, model, config.topic
                    )
                    winning_resp = resp2
                    used_format = False

            retries = 0
            while argument is None and retries < config.max_retries:
                argument = _attempt_repair_argument(
                    client, model, raw_text, model, config.topic, config.num_ctx
                )
                retries += 1

            if argument is not None:
                result.success = True
                result.argument = argument
            else:
                result.error = (
                    f"Failed to parse valid JSON after "
                    f"{config.max_retries} repair attempts"
                )

            metadata.success = result.success
            metadata.raw_request = {
                "model": model,
                "system": ARGUMENT_SYSTEM_PROMPT,
                "prompt": prompt,
                "format_schema": used_format,
                "options": opts,
                "keep_alive": 0,
                "stream": False,
            }
            metadata.raw_response = winning_resp.model_dump()
            result.metadata = metadata
            _save_raw(out_dir / "raw", "argument", model, metadata)

        except (ConnectionError, TimeoutError, RuntimeError) as e:
            result.error = str(e)
            result.metadata = CallMetadata(
                model=model,
                phase="argument",
                success=False,
                duration_s=round(time.monotonic() - start, 2),
                error=str(e),
            )
            _save_raw(out_dir / "raw", "argument", model, result.metadata)

        results.append(result)
        arg_path.write_text(
            json.dumps([r.model_dump() for r in results], indent=2, default=str),
            encoding="utf-8",
        )

        status = "completed" if result.success else "failed"
        console.print(f"  Model [bold]{model}[/bold] argument {status}; keep_alive=0 requested")

    return results


def run_pass2(
    client: OllamaClient,
    config: RunConfig,
    out_dir: Path,
    arguments: list[ArgumentPhaseResult],
) -> list[JudgmentPhaseResult]:
    judg_path = out_dir / "judgments.json"
    existing: list[dict] | None = None
    if config.resume:
        data = _load_json(judg_path)
        if isinstance(data, list):
            existing = data

    results: list[JudgmentPhaseResult] = []
    done_judges: set[str] = set()

    if existing is not None:
        for entry in existing:
            try:
                jpr = JudgmentPhaseResult(**entry)
                results.append(jpr)
                if jpr.success:
                    done_judges.add(jpr.judge_model)
            except ValidationError:
                continue

    successful_args = {
        a.model: a.argument
        for a in arguments
        if a.success and a.argument is not None
    }

    opts = {
        "num_ctx": config.num_ctx,
        "temperature": config.judge_temperature,
        "top_p": 0.9,
    }

    for judge_model in config.models:
        if judge_model in done_judges:
            continue

        targets = [
            (m, a)
            for m, a in successful_args.items()
            if m != judge_model
        ]

        console.print(f"Loading model [bold]{judge_model}[/bold] for judging...")

        if not targets:
            results.append(
                JudgmentPhaseResult(
                    judge_model=judge_model,
                    success=False,
                    error="No other models with successful arguments to judge",
                )
            )
            judg_path.write_text(
                json.dumps([r.model_dump() for r in results], indent=2, default=str),
                encoding="utf-8",
            )
            continue

        args_for_judging = [
            {"model": m, "argument": a.argument}
            for m, a in targets
        ]

        start = time.monotonic()
        result = JudgmentPhaseResult(judge_model=judge_model, success=False)

        try:
            prompt = build_judge_prompt(
                judge_model,
                config.topic,
                json.dumps(args_for_judging, indent=2),
                json.dumps(JUDGMENT_SCHEMA, indent=2),
            )
            resp = client.generate(
                model=judge_model,
                system=JUDGE_SYSTEM_PROMPT,
                prompt=prompt,
                format_schema=JUDGMENT_SCHEMA,
                options=opts,
                keep_alive=0,
            )
            elapsed = time.monotonic() - start

            metadata = CallMetadata(
                model=judge_model,
                phase="judgment",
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
            )

            valid_models = set(successful_args.keys())

            if resp.error:
                result.error = resp.error
                result.metadata = metadata

            else:
                raw_text = resp.response
                batch = _parse_judgment_response(
                    resp.response, judge_model, config.topic, valid_models
                )

                winning_resp = resp
                used_format = True

                if batch is None and not resp.response.strip():
                    console.print(
                        f"  [yellow]{judge_model} returned empty response with format_schema; "
                        f"retrying without schema constraint[/yellow]"
                    )
                    resp2 = client.generate(
                        model=judge_model,
                        system=JUDGE_SYSTEM_PROMPT,
                        prompt=prompt,
                        format_schema=None,
                        options=opts,
                        keep_alive=0,
                    )
                    if not resp2.error and resp2.response.strip():
                        raw_text = resp2.response
                        batch = _parse_judgment_response(
                            resp2.response, judge_model, config.topic, valid_models
                        )
                        winning_resp = resp2
                        used_format = False

                retries = 0
                while batch is None and retries < config.max_retries:
                    batch = _attempt_repair_judgment(
                        client, judge_model, raw_text, config.num_ctx,
                        config.topic, valid_models,
                    )
                    retries += 1

                if batch is not None:
                    result.success = True
                    result.batch = batch
                else:
                    result.error = (
                        f"Failed to parse valid JSON after "
                        f"{config.max_retries} repair attempts"
                    )

                metadata.success = result.success
                metadata.raw_request = {
                    "model": judge_model,
                    "system": JUDGE_SYSTEM_PROMPT,
                    "prompt": prompt,
                    "format_schema": used_format,
                    "options": opts,
                    "keep_alive": 0,
                    "stream": False,
                }
                metadata.raw_response = winning_resp.model_dump()
                result.metadata = metadata

            _save_raw(out_dir / "raw", "judgment", judge_model, metadata)

        except (ConnectionError, TimeoutError, RuntimeError) as e:
            result.error = str(e)
            result.metadata = CallMetadata(
                model=judge_model,
                phase="judgment",
                success=False,
                duration_s=round(time.monotonic() - start, 2),
                error=str(e),
            )
            _save_raw(out_dir / "raw", "judgment", judge_model, result.metadata)

        results.append(result)
        judg_path.write_text(
            json.dumps([r.model_dump() for r in results], indent=2, default=str),
            encoding="utf-8",
        )

        status = "completed" if result.success else "failed"
        console.print(f"  Model [bold]{judge_model}[/bold] judging {status}; keep_alive=0 requested")

    return results


def run_experiment(config: RunConfig, out_dir: Path) -> FullRunOutput:
    client = OllamaClient(base_url=config.base_url, timeout=config.timeout)

    arguments = run_pass1(client, config, out_dir)
    judgments = run_pass2(client, config, out_dir, arguments)

    output = FullRunOutput(
        config=config,
        arguments=arguments,
        judgments=judgments,
    )

    (out_dir / "topic.txt").write_text(config.topic, encoding="utf-8")
    (out_dir / "config.json").write_text(
        config.model_dump_json(indent=2), encoding="utf-8"
    )

    from arena.scoring import compute_scores

    scores = compute_scores(judgments, config.models, arguments)

    (out_dir / "scores.json").write_text(
        json.dumps([s.model_dump() for s in scores], indent=2),
        encoding="utf-8",
    )

    from arena.reporting import write_report

    write_report(out_dir, output)

    return output
