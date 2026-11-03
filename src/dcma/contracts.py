"""Version-one public request and assessment contracts, independent of any LLM SDK."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ProjectId = str
Classification = Literal["confirmed_breaking", "potentially_breaking", "compatible", "unknown"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class ChangeRequest(StrictModel):
    request_id: str = Field(min_length=1)
    project_id: ProjectId = Field(pattern=r"^[a-zA-Z0-9_-]{1,80}$")
    schema_name: str = "main"
    table: str = Field(min_length=1)
    column: str = Field(min_length=1)
    kind: Literal["rename", "type", "nullability"]
    new_name: str | None = None
    new_type: str | None = None
    nullable: bool | None = None

    @model_validator(mode="after")
    def valid_change(self) -> ChangeRequest:
        supplied = {k for k in ("new_name", "new_type", "nullable") if getattr(self, k) is not None}
        required = {"rename": "new_name", "type": "new_type", "nullability": "nullable"}
        if supplied != {required[self.kind]}:
            raise ValueError(f"{self.kind} requires only {required[self.kind]}")
        if self.kind == "rename" and (not self.new_name or self.new_name == self.column):
            raise ValueError("A rename requires a different, nonempty column name")
        if self.kind == "type" and not self.new_type.strip():
            raise ValueError("A type change requires a nonempty type")
        return self


class Evidence(StrictModel):
    path: str = Field(min_length=1)
    start_line: int = Field(ge=1)
    end_line: int = Field(ge=1)
    quote: str = Field(min_length=1)

    @model_validator(mode="after")
    def ordered_lines(self) -> Evidence:
        if self.end_line < self.start_line:
            raise ValueError("Evidence line range is reversed")
        return self


class Finding(StrictModel):
    model: str = Field(min_length=1)
    classification: Classification
    reason: str = Field(min_length=1)
    # The public interface uses dbt unique_ids, including the source node first.
    dependency_path: list[str]
    evidence: list[Evidence] = Field(min_length=1)


class Coverage(StrictModel):
    scope: Literal["selected_dbt_subgraph"]
    inspected_models: list[str]
    limitations: list[str]


class Assessment(StrictModel):
    schema_version: Literal[1]
    request: ChangeRequest
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    baseline_database_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    findings: list[Finding]
    coverage: Coverage
    conclusion: str = Field(min_length=1)

    @model_validator(mode="after")
    def no_duplicate_models(self) -> Assessment:
        models = [finding.model for finding in self.findings]
        if len(models) != len(set(models)):
            raise ValueError("Duplicate findings for the same model")
        if len(self.coverage.inspected_models) != len(set(self.coverage.inspected_models)):
            raise ValueError("Duplicate inspected model IDs")
        return self
