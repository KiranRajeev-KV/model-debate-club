from __future__ import annotations

from datetime import datetime
from pathlib import Path
from uuid import uuid4

from arena.schemas import RunConfig


def make_output_dir(base_dir: str) -> Path:
    ts = datetime.now().strftime("%Y%m%dT%H%M%S")
    short_id = str(uuid4())[:8]
    dir_name = f"{ts}-{short_id}"
    out = Path(base_dir) / dir_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(exist_ok=True)
    return out


def build_run_config(
    topic: str,
    models: list[str],
    base_url: str,
    out_dir: str,
    num_ctx: int,
    argument_temperature: float,
    judge_temperature: float,
    max_retries: int,
    timeout: int,
    resume: bool,
) -> RunConfig:
    return RunConfig(
        topic=topic,
        models=models,
        base_url=base_url,
        output_dir=out_dir,
        num_ctx=num_ctx,
        argument_temperature=argument_temperature,
        judge_temperature=judge_temperature,
        max_retries=max_retries,
        timeout=timeout,
        resume=resume,
    )
