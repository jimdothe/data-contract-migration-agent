"""Public, dataset-independent contracts for read-only analytics runs."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    database_id: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9_.-]+$")
    question: str = Field(min_length=1, max_length=16000)
    evidence: str = Field(default="", max_length=32000)

    @field_validator("question")
    @classmethod
    def nonempty_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Question must contain non-whitespace text")
        return value


class QueryResult(BaseModel):
    """Completed means SQL executed, not that its answer is semantically correct."""

    model_config = ConfigDict(extra="forbid")

    request: QueryRequest
    status: Literal["completed", "abstained", "failed"]
    sql: str | None = None
    explanation: str = ""
    assumptions: list[str] = Field(default_factory=list)
    execution: dict[str, Any] | None = None
    trace: list[dict[str, Any]] = Field(default_factory=list)
    metrics: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
