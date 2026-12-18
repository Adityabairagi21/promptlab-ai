"""Validated data types shared by every layer."""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class GenerationParams(BaseModel):
    """Generation settings. None means "not set": the provider's own default applies."""
    model_config = ConfigDict(extra="forbid")

    temperature: float = Field(0.7, ge=0, le=2)
    max_tokens: int = Field(256, ge=1, le=8192)
    top_p: float = Field(1.0, gt=0, le=1)
    top_k: int | None = Field(None, ge=0, le=1000)
    repetition_penalty: float | None = Field(None, ge=0.5, le=2)
    frequency_penalty: float | None = Field(None, ge=-2, le=2)
    presence_penalty: float | None = Field(None, ge=-2, le=2)
    seed: int | None = Field(None, ge=0)

    def split(self, supported: tuple[str, ...]) -> tuple[dict, dict]:
        """(parameters to send, parameters the provider does not support)."""
        given = {k: v for k, v in self.model_dump().items() if v is not None}
        return ({k: v for k, v in given.items() if k in supported},
                {k: v for k, v in given.items() if k not in supported})


class Usage(BaseModel):
    input_tokens: int
    output_tokens: int
    source: Literal["reported", "estimated"]

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


class LLMResult(BaseModel):
    text: str
    provider: str
    model: str
    usage: Usage
    latency_s: float
    finish_reason: str = "stop"
    sent_params: dict = Field(default_factory=dict)
    ignored_params: dict = Field(default_factory=dict)

    @property
    def truncated(self) -> bool:
        return self.finish_reason == "length"


class Example(BaseModel):
    input: str = Field(min_length=1)
    output: str = Field(min_length=1)


class Experiment(BaseModel):
    """One saved model call."""
    id: str = Field(default_factory=lambda: f"EXP-{datetime.now():%Y%m%d}-{uuid.uuid4().hex[:8]}")
    created_at: str = Field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    provider: str
    model: str
    technique: str
    prompt: str  # the full prompt, every message with its role
    parameters: dict
    output: str
    input_tokens: int
    output_tokens: int
    usage_source: str
    latency_s: float
    finish_reason: str
    observations: str = ""
    ratings: dict[str, int] = Field(default_factory=dict)  # manual scores, 1 to 5
