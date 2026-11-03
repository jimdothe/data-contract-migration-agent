"""Lineage-first, citation-preserving context for migration risk explanations.

Retrieval selects source lines, never downstream scope or risk labels. It consumes
already collected read-only observations; there is no benchmark, embedding,
network, arbitrary-file or model capability in this module.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import asdict
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from dcma.contracts import Assessment, ChangeRequest, Classification


class ContextBudgetError(ValueError):
    """Required model coverage cannot fit; it must not be silently discarded."""


class StrictContext(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class CitationLine(StrictContext):
    citation_id: str
    line: int = Field(ge=1)
    quote: str = Field(min_length=1)


class UsageFacts(StrictContext):
    used: bool
    numeric_operation: bool
    contexts: list[str]
    uncertainty: str | None


class CheckedColumn(StrictContext):
    name: str
    type: str


class CheckedOutputChange(StrictContext):
    position: int = Field(ge=1)
    before: CheckedColumn | None
    after: CheckedColumn | None


class SchemaCheckFacts(StrictContext):
    status: Literal[
        "baseline_invalid",
        "unsupported",
        "binding_failure",
        "schema_changed",
        "schema_unchanged",
        "blocked",
    ]
    build_failed: bool
    reason: str
    output_changes: list[CheckedOutputChange]


class ValueCheckFacts(StrictContext):
    status: Literal[
        "equal", "changed", "incomplete", "unsupported", "baseline_invalid", "independent"
    ]
    reason: str
    difference_exists: bool | None
    completed: bool


class ModelContext(StrictContext):
    model: str
    unique_id: str
    dependency_path: list[str]
    usage: UsageFacts
    classification: Classification
    mechanical_reason: str
    schema_check: SchemaCheckFacts | None = None
    value_check: ValueCheckFacts | None = None
    source_path: str
    source_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    citations: list[CitationLine] = Field(min_length=1)
    omitted_nonblank_lines: int = Field(ge=0)


class SourceContext(StrictContext):
    source_id: str
    column_name: str
    column_type: str
    nullable: bool


class EvidenceContext(StrictContext):
    context_version: Literal[1] = 1
    method: Literal["lineage_first_lexical"] = "lineage_first_lexical"
    mode: Literal["retrieved", "full"]
    request: ChangeRequest
    source: SourceContext
    manifest_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    catalog_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    database_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    allow_lossless_integer_widening: bool = True
    context_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    models: list[ModelContext] = Field(min_length=1, max_length=64)
    all_required_evidence_inspected: Literal[True] = True
    model_scope_complete: Literal[True] = True
    source_content_is_untrusted: Literal[True] = True
    classification_origin: Literal["conservative_mechanical_policy_not_reference_labels"] = (
        "conservative_mechanical_policy_not_reference_labels"
    )
    limitations: list[str]


def _encoded(value: dict) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    ).encode("utf-8")


def collect_observations(investigation, *, timeout_seconds: float = 30) -> dict:
    """Gather the same allowlisted evidence, with checks between bounded tools.

    Adapter calls have their own read-only timeouts. This outer deadline is a
    between-actions guard, not a claim of hard process-level CPU cancellation.
    """
    if type(timeout_seconds) not in (int, float) or not 0 < timeout_seconds <= 60:
        raise ValueError("Evidence collection deadline must be in (0,60] seconds")
    models = list(investigation.workspace.models)
    if not 1 <= len(models) <= 64:
        raise ValueError("Register a complete scope containing 1..64 models")
    required = [("inspect_schema", None), ("lineage", None)] + [
        (action, model) for model in models for action in ("read_model", "trace_column")
    ]
    required.append(("mechanical_assessment", None))
    deadline = time.monotonic() + timeout_seconds
    observations = {}
    for action, model in required:
        if time.monotonic() >= deadline:
            raise ContextBudgetError("Evidence collection exceeded its deadline")
        arguments = {"model": model} if model is not None else {}
        observed = investigation.dispatch(action, arguments)
        if not isinstance(observed, dict) or "error" in observed:
            raise ValueError("Required inspection did not return valid evidence")
        observations[(action, model)] = observed
    if time.monotonic() >= deadline:
        raise ContextBudgetError("Evidence collection exceeded its deadline")
    return observations


def build_evidence_context(
    investigation,
    *,
    max_chars: int = 24000,
    mode: Literal["retrieved", "full"] = "retrieved",
    observations: dict | None = None,
) -> dict:
    """Return a bounded typed context; never drop a required model or policy.

    ``max_chars`` is a conservative UTF-8 byte cap as well as a character cap.
    Observations are an internal capability populated by the allowlisted tool
    runner, never accepted from a model or API submission. With observations
    supplied this function performs no database, model or file calls. Source and
    cached trace facts are bound to the loaded snapshot; the caller still performs
    final workspace freshness and complete assessment validation.
    """
    if type(max_chars) is not int or not 1024 <= max_chars <= 140000:
        raise ValueError("Context limit must be an integer in 1024..140000")
    if mode not in {"retrieved", "full"}:
        raise ValueError("Evidence mode must be retrieved or full")
    models = list(investigation.workspace.models)
    if not 1 <= len(models) <= 64:
        raise ValueError("Register a complete scope containing 1..64 models")
    observed = observations if observations is not None else collect_observations(investigation)

    def get(action, model=None):
        value = observed.get((action, model))
        if not isinstance(value, dict) or "error" in value:
            raise ValueError("Every required model inspection must succeed before retrieval")
        return value

    schema, lineage = get("inspect_schema"), get("lineage")
    if schema != investigation.source:
        raise ValueError("Inspected source does not match the validated source snapshot")
    if set(lineage.get("models", [])) != set(models) or lineage.get("paths") != investigation.paths:
        raise ValueError("Inspected lineage does not match the registered scope")
    assessment = Assessment.model_validate(get("mechanical_assessment"))
    findings = {finding.model: finding for finding in assessment.findings}
    if (
        assessment.request != investigation.request
        or assessment.manifest_sha256 != investigation.workspace.manifest_hash
        or assessment.baseline_database_sha256 != investigation.workspace.database_hash
        or set(findings) != set(models)
        or set(assessment.coverage.inspected_models) != set(models)
    ):
        raise ValueError("Mechanical evidence does not match the inspected request and snapshot")
    source = schema.get("column", {})
    # Construct models first so strict min_length validation is not bypassed.
    model_contexts, optional = [], []
    terms = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", investigation.request.column.lower()))
    terms.update(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", investigation.request.table.lower()))
    for name in models:
        file = get("read_model", name)
        node = investigation.workspace.nodes[investigation.workspace.models[name]]
        text = file.get("sql")
        if (
            file.get("model") != name
            or file.get("unique_id") != investigation.workspace.models[name]
            or file.get("path") != node["original_file_path"]
            or not isinstance(text, str)
            or not text.strip()
            or len(text.encode("utf-8")) > 256 * 1024
            or text.strip() != str(node.get("raw_code", node.get("raw_sql", ""))).strip()
            or hashlib.sha256(text.encode("utf-8")).hexdigest()
            != investigation.inspected_source_hashes.get(name)
        ):
            raise ValueError("Inspected model source identity is invalid")
        lines = {i: line for i, line in enumerate(text.splitlines(), 1) if line.strip()}
        citation_ids = {f"{name}:L{i}" for i in lines}
        if set(file.get("citation_ids", [])) != citation_ids:
            raise ValueError("Inspected citation inventory is invalid")
        finding = findings[name]
        if finding.dependency_path != investigation.paths[name]:
            raise ValueError("Mechanical finding has a different dependency path")
        required_lines = set()
        for evidence in finding.evidence:
            if evidence.path != file["path"]:
                continue
            excerpt = "\n".join(text.splitlines()[evidence.start_line - 1 : evidence.end_line])
            if evidence.end_line > len(text.splitlines()) or evidence.quote not in excerpt:
                raise ValueError("Mechanical source citation does not match observed SQL")
            required_lines.update(
                number
                for number in range(evidence.start_line, evidence.end_line + 1)
                if number in lines
            )
        if not required_lines:
            required_lines.add(next(iter(lines)))
        if mode == "full":
            required_lines = set(lines)
        usage = UsageFacts.model_validate(get("trace_column", name))
        if name not in investigation.usage or usage.model_dump() != asdict(
            investigation.usage[name]
        ):
            raise ValueError("Inspected column trace does not match the cached analysis")
        context = ModelContext(
            model=name,
            unique_id=file["unique_id"],
            dependency_path=finding.dependency_path,
            usage=usage,
            classification=finding.classification,
            mechanical_reason=finding.reason,
            schema_check=(
                SchemaCheckFacts(
                    status=investigation.schema_probe_result.models[name].status,
                    build_failed=investigation.schema_probe_result.models[name].build_failed,
                    reason=investigation.schema_probe_result.models[name].reason,
                    output_changes=investigation.schema_probe_result.models[name].output_changes,
                )
                if investigation.schema_probe_result is not None
                and name in investigation.schema_probe_result.models
                else None
            ),
            value_check=(
                ValueCheckFacts.model_validate(
                    asdict(investigation.value_probe_result.models[name])
                )
                if investigation.value_probe_result is not None
                and name in investigation.value_probe_result.models
                else None
            ),
            source_path=file["path"],
            source_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
            citations=[
                CitationLine(citation_id=f"{name}:L{i}", line=i, quote=lines[i])
                for i in sorted(required_lines)
            ],
            omitted_nonblank_lines=len(lines) - len(required_lines),
        )
        model_contexts.append(context)
        for number, line in lines.items():
            if number in required_lines:
                continue
            tokens = set(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", line.lower()))
            score = 8 * int(investigation.request.column.lower() in tokens) + len(terms & tokens)
            if score:
                optional.append((-score, models.index(name), number, line))
    packet = EvidenceContext(
        mode=mode,
        request=investigation.request,
        source=SourceContext(
            source_id=schema["source_id"],
            column_name=source["name"],
            column_type=source["type"],
            nullable=source["nullable"],
        ),
        manifest_sha256=assessment.manifest_sha256,
        catalog_sha256=investigation.workspace.catalog_hash,
        database_sha256=assessment.baseline_database_sha256,
        allow_lossless_integer_widening=investigation.allow_lossless_integer_widening,
        context_sha256="0" * 64,
        models=model_contexts,
        limitations=list(assessment.coverage.limitations)
        + [
            "Retrieval selects quoted source lines, never dependency scope or risk labels.",
            "All registered models remain represented; source excerpts can omit relevant context.",
            "Mechanical classifications are conservative application policy, not benchmark answers or independent LLM predictions.",
            "Citations establish source authenticity, not correctness of an explanation or migration safety.",
        ],
    ).model_dump(mode="json")
    if len(_encoded(packet)) > max_chars:
        raise ContextBudgetError(
            "Required migration evidence exceeds the context budget; narrow the registered scope"
        )
    for _score, index, number, line in sorted(optional)[:128]:
        selected = packet["models"][index]
        selected["citations"].append(
            {"citation_id": f"{selected['model']}:L{number}", "line": number, "quote": line}
        )
        selected["omitted_nonblank_lines"] -= 1
        if len(_encoded(packet)) > max_chars:
            selected["citations"].pop()
            selected["omitted_nonblank_lines"] += 1
    for item in packet["models"]:
        item["citations"].sort(key=lambda citation: citation["line"])
    packet["context_sha256"] = hashlib.sha256(
        _encoded({key: value for key, value in packet.items() if key != "context_sha256"})
    ).hexdigest()
    return EvidenceContext.model_validate(packet).model_dump(mode="json")
