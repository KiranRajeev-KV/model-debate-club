from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, model_validator

from arena.schemas import CallMetadata


class DebateTurn(BaseModel):
    round_index: int
    turn_index: int
    speaker_model: str
    content: str
    metadata: CallMetadata | None = None


class DebateSummary(BaseModel):
    summary_model: str
    overview: str
    main_points: list[str] = Field(min_length=1)
    agreements: list[str] = Field(min_length=1)
    disagreements: list[str] = Field(min_length=1)
    funniest_or_most_interesting_moment: str | None = None
    open_questions: list[str] = Field(min_length=1)


class DebateTranscript(BaseModel):
    topic: str
    models: list[str] = Field(min_length=2)
    rounds: int = Field(ge=1)
    starter_model: str
    speaker_order: list[str]
    turns: list[DebateTurn] = Field(default_factory=list)
    summary: DebateSummary | None = None

    @model_validator(mode="after")
    def _check_speaker_order_is_rotation(self) -> "DebateTranscript":
        expected = list(self.models)
        if len(self.speaker_order) != len(expected):
            raise ValueError(
                f"speaker_order length {len(self.speaker_order)} "
                f"does not match models length {len(expected)}"
            )
        rotated = self.speaker_order[:len(expected)]
        if len(set(rotated)) != len(rotated):
            raise ValueError(
                f"speaker_order {rotated} contains duplicate models"
            )
        if set(rotated) != set(expected):
            raise ValueError(
                f"speaker_order {rotated} does not contain the same models as {expected}"
            )
        valid_rotations = [
            expected[i:] + expected[:i] for i in range(len(expected))
        ]
        if rotated not in valid_rotations:
            raise ValueError(
                f"speaker_order {rotated} is not a cyclic rotation of {expected}"
            )
        if self.starter_model != rotated[0]:
            raise ValueError(
                f"starter_model {self.starter_model} does not match "
                f"speaker_order[0] {rotated[0]}"
            )
        return self


class DebateConfig(BaseModel):
    topic: str
    models: list[str] = Field(min_length=2)
    base_url: str
    output_dir: str
    num_ctx: int = 4096
    temperature: float = 0.7
    rounds: int = Field(default=10, ge=1)
    seed: int | None = None
    summary_model: str | None = None
    turn_min_words: int = 80
    turn_max_words: int = 250
    timeout: int = 600


class DebateResult(BaseModel):
    transcript: DebateTranscript
    config: DebateConfig
