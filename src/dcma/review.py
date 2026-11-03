"""Deterministic review gates over migration assessments, never execution approval.

This layer summarizes the assessed scope. It does not supply independent evidence,
invoke another model, or certify that every consumer of a data source was found.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from dcma.contracts import Assessment, Classification, StrictModel

CLASSIFICATIONS = ("confirmed_breaking", "potentially_breaking", "compatible", "unknown")
SourceConstraintStatus = Literal[
    "not_applicable", "not_checked", "satisfied", "violated", "incomplete"
]


class _SourceConstraintCheck(BaseModel):
    """Minimum strict adapter evidence; descriptive extras cannot decide the gate."""

    model_config = ConfigDict(strict=True, extra="ignore")
    check: Literal["not_null"]
    method: Literal["exists_null"]
    scope: Literal["current_source"]
    complete: bool
    has_null: bool | None
    null_rows_lower_bound: int | None
    current_rows_satisfy_not_null: bool | None
    error_code: Literal["QUERY_TIMEOUT", "CHECK_FAILED"] | None


def _source_constraint_status(assessment: Assessment, source_check) -> SourceConstraintStatus:
    request = assessment.request
    if request.kind != "nullability" or request.nullable is not False:
        return "not_applicable"
    if source_check is None:
        return "not_checked"
    if not isinstance(source_check, dict):
        return "incomplete"
    try:
        check = _SourceConstraintCheck.model_validate(source_check)
    except (ValidationError, ValueError, TypeError):
        return "incomplete"
    if (
        not check.complete
        or check.error_code is not None
        or type(check.has_null) is not bool
        or check.null_rows_lower_bound != int(check.has_null)
        or check.current_rows_satisfy_not_null is not (not check.has_null)
    ):
        return "incomplete"
    return "violated" if check.has_null else "satisfied"


class MigrationReview(StrictModel):
    review_version: Literal[1] = 1
    method: Literal["deterministic_assessment_review"] = "deterministic_assessment_review"
    verdict: Literal["block", "review_required", "within_scope_compatible"]
    source_constraint_status: SourceConstraintStatus = "not_checked"
    recommended_action: str = Field(min_length=1)
    classification_counts: dict[Classification, int]
    affected_models: list[str]
    unresolved_models: list[str]
    required_checks: list[str] = Field(min_length=1)
    limitations: list[str] = Field(min_length=1)
    migration_execution_authorized: Literal[False] = False

    @model_validator(mode="after")
    def complete_counts(self) -> MigrationReview:
        if set(self.classification_counts) != set(CLASSIFICATIONS):
            raise ValueError("Review requires all four classification counts")
        if any(count < 0 for count in self.classification_counts.values()):
            raise ValueError("Review classification counts cannot be negative")
        if self.classification_counts["confirmed_breaking"] and self.verdict != "block":
            raise ValueError("Confirmed breaking findings must block the review")
        if self.source_constraint_status == "violated" and self.verdict != "block":
            raise ValueError("A violated source constraint must block the review")
        if self.verdict == "within_scope_compatible" and self.source_constraint_status not in {
            "not_applicable",
            "satisfied",
        }:
            raise ValueError(
                "A compatible review requires a satisfied or inapplicable source check"
            )
        if self.verdict == "within_scope_compatible" and (
            not self.classification_counts["compatible"]
            or any(
                self.classification_counts[label]
                for label in CLASSIFICATIONS
                if label != "compatible"
            )
        ):
            raise ValueError("A compatible review requires a nonempty, all-compatible scope")
        if len(self.affected_models) != len(set(self.affected_models)) or len(
            self.unresolved_models
        ) != len(set(self.unresolved_models)):
            raise ValueError("Review model lists cannot contain duplicates")
        if not set(self.unresolved_models).issubset(self.affected_models):
            raise ValueError("Unresolved models must be included in affected models")
        if len(self.unresolved_models) != self.classification_counts["unknown"]:
            raise ValueError("Unresolved model count does not match unknown findings")
        if len(self.affected_models) != sum(
            self.classification_counts[label] for label in CLASSIFICATIONS if label != "compatible"
        ):
            raise ValueError("Affected model count does not match non-compatible findings")
        return self


def build_review(assessment: Assessment, *, source_check: dict | None = None) -> MigrationReview:
    """Return a fail-safe summary of a structurally valid Assessment.

    Callers must still validate the assessment against the live Investigation for
    provenance, model coverage, dependency paths and authentic source citations.
    A compatible verdict is deliberately scoped and never permits a migration.
    """
    findings = assessment.findings
    source_status = _source_constraint_status(assessment, source_check)
    counts = {label: 0 for label in CLASSIFICATIONS}
    for finding in findings:
        counts[finding.classification] += 1
    affected = sorted(
        finding.model for finding in findings if finding.classification != "compatible"
    )
    unresolved = sorted(
        finding.model for finding in findings if finding.classification == "unknown"
    )
    scope_matches = {finding.model for finding in findings} == set(
        assessment.coverage.inspected_models
    )
    checks = []
    if counts["confirmed_breaking"] or source_status == "violated":
        verdict = "block"
        action = (
            "Do not deploy this change: the current source contains NULL values that violate the proposed NOT NULL constraint."
            if source_status == "violated"
            else "Do not deploy this change: resolve the confirmed breaking findings first."
        )
        if counts["confirmed_breaking"]:
            checks.append(
                "Update the affected consumers or proposed contract to resolve each confirmed failure."
            )
    elif (
        counts["potentially_breaking"]
        or counts["unknown"]
        or not findings
        or not scope_matches
        or source_status in {"not_checked", "incomplete"}
    ):
        verdict = "review_required"
        action = "Require an engineer review; unresolved or potential impacts prevent a compatibility claim."
    else:
        verdict = "within_scope_compatible"
        action = "No blocking impact was identified under the inspected compatibility policy; complete deployment checks before proceeding."
    if counts["potentially_breaking"]:
        checks.append(
            "Evaluate permitted future values and behavior changes for each potential impact."
        )
    if counts["unknown"]:
        checks.append(
            "Resolve the listed SQL, lineage, conversion or profiling evidence gaps; unknown is not safe."
        )
    if not findings or not scope_matches:
        checks.append(
            "Establish a nonempty, complete and validated model scope before relying on this review."
        )
    request = assessment.request
    if source_status == "violated":
        checks.append(
            "Resolve existing source NULL values or revise the proposed constraint before deployment; this source-level block does not invent downstream impact findings."
        )
    elif source_status in {"not_checked", "incomplete"}:
        checks.append(
            "Complete a current-source NOT NULL check before making a compatibility claim; missing, timed-out or malformed evidence is not proof of absence."
        )
    if request.kind == "nullability":
        checks.append(
            "Check the complete source and ingestion contract for NOT NULL enforcement; bounded samples do not prove future safety."
            if not request.nullable
            else "Test downstream behavior with permitted NULL values, including joins, filters and aggregations."
        )
    elif request.kind == "type":
        checks.append(
            "Validate conversion, output types and precision with completed schema and current-value checks before accepting a lossless signed integer widening permitted by project policy."
        )
        checks.append(
            "Review fixed external type contracts, future values and decimal/narrowing conversions separately; current query-result equality does not authorize production deployment."
        )
    else:
        checks.append(
            "Check renamed references in model SQL and contracts, including consumers outside dbt."
        )
    checks.extend(
        [
            "Refresh and compile dbt artifacts, then rerun the assessment against a stable database snapshot.",
            "Rehearse the change and downstream tests in an isolated copy; this agent does not execute migrations.",
            "Have a data owner review external consumers and ingestion assumptions not covered by the selected dbt graph.",
        ]
    )
    limitations = list(dict.fromkeys(assessment.coverage.limitations))
    limitations.extend(
        [
            "This review is a deterministic summary of the assessment, not an independent LLM or execution oracle.",
            "Authentic citations and a within-scope compatible verdict do not establish production-wide safety.",
            "No migration execution is authorized or performed by this review.",
            "Source-constraint status is separate from model impact counts and covers only the current relation at check time, not future ingestion.",
            "Verified current-snapshot value equality does not establish future-data compatibility or acceptance by external fixed-type consumers.",
        ]
    )
    return MigrationReview(
        verdict=verdict,
        source_constraint_status=source_status,
        recommended_action=action,
        classification_counts=counts,
        affected_models=affected,
        unresolved_models=unresolved,
        required_checks=list(dict.fromkeys(checks)),
        limitations=list(dict.fromkeys(limitations)),
    )
