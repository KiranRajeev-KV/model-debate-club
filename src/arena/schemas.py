from __future__ import annotations

import copy
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class ArgumentRecord(BaseModel):
    model: str
    topic: str
    position: str
    argument: str
    key_claims: list[str] = Field(min_length=3, max_length=7)
    assumptions: list[str] = Field(min_length=1, max_length=5)
    weaknesses: list[str] = Field(min_length=1, max_length=5)


class JudgmentItem(BaseModel):
    target_model: str
    score: Literal[-1, 0, 1]
    reason: str
    strongest_point: str
    weakest_point: str


class JudgmentBatch(BaseModel):
    judge_model: str
    topic: str
    judgments: list[JudgmentItem] = Field(min_length=1)


class CallMetadata(BaseModel):
    model: str
    phase: str
    success: bool
    duration_s: float
    load_duration_s: float | None = None
    prompt_eval_count: int | None = None
    eval_count: int | None = None
    error: str | None = None
    raw_request: dict[str, Any] | None = None
    raw_response: dict[str, Any] | None = None


class ArgumentPhaseResult(BaseModel):
    model: str
    success: bool
    argument: ArgumentRecord | None = None
    error: str | None = None
    metadata: CallMetadata | None = None


class JudgmentPhaseResult(BaseModel):
    judge_model: str
    success: bool
    batch: JudgmentBatch | None = None
    error: str | None = None
    metadata: CallMetadata | None = None


class ScoreSummary(BaseModel):
    model: str
    received_score: int
    given_score_sum: int
    average_received_score: float
    rank: int
    num_judgments_received: int
    argument_status: str = "success"
    expected_num_judgments: int = 0


class RunConfig(BaseModel):
    topic: str
    models: list[str]
    base_url: str
    output_dir: str
    num_ctx: int = 4096
    argument_temperature: float = 0.7
    judge_temperature: float = 0.0
    max_retries: int = 2
    timeout: int = 600
    resume: bool = False
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat())


class FullRunOutput(BaseModel):
    config: RunConfig
    arguments: list[ArgumentPhaseResult]
    judgments: list[JudgmentPhaseResult]


def make_ollama_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate an Ollama-compatible JSON schema from a Pydantic model.

    Inlines $defs references for nested models and adds
    additionalProperties: false on object schemas to improve
    Ollama grammar-constrained generation.
    """
    schema = model_cls.model_json_schema()
    schema.pop("$schema", None)
    schema.pop("title", None)

    defs = schema.pop("$defs", None)

    if defs:

        def _resolve_refs(obj: Any) -> None:
            if isinstance(obj, dict):
                if "$ref" in obj:
                    ref_name = obj["$ref"].rsplit("/", 1)[-1]
                    if ref_name in defs:
                        resolved = copy.deepcopy(defs[ref_name])
                        resolved.pop("title", None)
                        obj.clear()
                        obj.update(resolved)
                        _resolve_refs(obj)
                    return
                for v in obj.values():
                    _resolve_refs(v)
            elif isinstance(obj, list):
                for item in obj:
                    _resolve_refs(item)

        _resolve_refs(schema)

    def _strip_titles(obj: Any) -> None:
        if isinstance(obj, dict):
            obj.pop("title", None)
            for v in obj.values():
                _strip_titles(v)
        elif isinstance(obj, list):
            for item in obj:
                _strip_titles(item)

    def _add_additional_properties(obj: Any) -> None:
        if isinstance(obj, dict):
            if "properties" in obj and "additionalProperties" not in obj:
                obj["additionalProperties"] = False
            for v in obj.values():
                _add_additional_properties(v)
        elif isinstance(obj, list):
            for item in obj:
                _add_additional_properties(item)

    _strip_titles(schema)
    _add_additional_properties(schema)

    return schema
