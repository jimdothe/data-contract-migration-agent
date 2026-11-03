"""Ordinary unit fixtures for deterministic review, not benchmark examples."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from dcma.contracts import Assessment, ChangeRequest, Coverage, Evidence, Finding
from dcma.review import MigrationReview, build_review


def assessment(*classifications, **change):
    return Assessment(
        schema_version=1,
        request=ChangeRequest(
            request_id="review-unit",
            project_id="unit",
            table="source",
            column="source_key",
            **(change or {"kind": "rename", "new_name": "replacement_key"}),
        ),
        manifest_sha256="a" * 64,
        baseline_database_sha256="b" * 64,
        findings=[
            Finding(
                model=f"model_{index}",
                classification=classification,
                reason="Unit fixture for review aggregation; not a risk prediction.",
                dependency_path=["source.unit", f"model.unit.{index}"],
                evidence=[
                    Evidence(path="models/unit.sql", start_line=1, end_line=1, quote="SELECT 1")
                ],
            )
            for index, classification in enumerate(classifications)
        ],
        coverage=Coverage(
            scope="selected_dbt_subgraph",
            inspected_models=[f"model_{index}" for index in range(len(classifications))],
            limitations=["Only unit fixture scope."],
        ),
        conclusion="Unit fixture, never an execution approval.",
    )


@pytest.mark.parametrize(
    "labels, verdict",
    [
        (["confirmed_breaking", "unknown", "compatible"], "block"),
        (["potentially_breaking", "compatible"], "review_required"),
        (["unknown", "compatible"], "review_required"),
        (["compatible", "compatible"], "within_scope_compatible"),
        ([], "review_required"),
    ],
)
def test_review_gate_is_fail_safe(labels, verdict):
    result = build_review(assessment(*labels))
    assert result.verdict == verdict
    assert sum(result.classification_counts.values()) == len(labels)
    assert result.migration_execution_authorized is False
    assert result.method == "deterministic_assessment_review"
    assert result.affected_models == [
        f"model_{i}" for i, label in enumerate(labels) if label != "compatible"
    ]
    assert result.unresolved_models == [
        f"model_{i}" for i, label in enumerate(labels) if label == "unknown"
    ]
    assert result == MigrationReview.model_validate_json(result.model_dump_json())


def test_review_requires_complete_scope_even_when_findings_are_compatible():
    report = assessment("compatible")
    report.coverage.inspected_models.append("missing_model")
    review = build_review(report)
    assert review.verdict == "review_required"
    assert any("complete and validated model scope" in item for item in review.required_checks)


@pytest.mark.parametrize(
    "change, expected",
    [
        ({"kind": "rename", "new_name": "new_key"}, "renamed references"),
        ({"kind": "type", "new_type": "BIGINT"}, "output types and precision"),
        ({"kind": "nullability", "nullable": True}, "permitted NULL"),
        ({"kind": "nullability", "nullable": False}, "complete source and ingestion contract"),
    ],
)
def test_review_retains_operation_specific_deployment_checks(change, expected):
    review = build_review(assessment("compatible", **change))
    assert any(expected in check for check in review.required_checks)
    assert any("isolated copy" in check for check in review.required_checks)
    assert any("external consumers" in check for check in review.required_checks)
    assert any("not an independent LLM" in limitation for limitation in review.limitations)


def test_review_does_not_mutate_or_remove_assessment_limitations():
    report = assessment("unknown")
    before = report.model_dump_json()
    review = build_review(report)
    assert report.model_dump_json() == before
    assert report.coverage.limitations[0] in review.limitations
    assert any("unknown is not safe" in check for check in review.required_checks)


@pytest.mark.parametrize(
    "changes",
    [
        {"migration_execution_authorized": True},
        {"classification_counts": {"compatible": 1}},
        {
            "classification_counts": {
                "confirmed_breaking": -1,
                "potentially_breaking": 0,
                "compatible": 1,
                "unknown": 0,
            }
        },
        {
            "classification_counts": {
                "confirmed_breaking": 0,
                "potentially_breaking": 0,
                "compatible": "1",
                "unknown": 0,
            }
        },
        {"verdict": "block", "unexpected": "extra"},
        {"unresolved_models": ["missing"]},
    ],
)
def test_review_contract_rejects_invalid_or_authorizing_output(changes):
    payload = build_review(assessment("compatible")).model_dump()
    payload.update(changes)
    with pytest.raises(ValidationError):
        MigrationReview.model_validate(payload)


def test_confirmed_break_cannot_be_renamed_to_compatible_review():
    payload = build_review(assessment("confirmed_breaking")).model_dump()
    payload["verdict"] = "within_scope_compatible"
    with pytest.raises(ValidationError, match="must block"):
        MigrationReview.model_validate(payload)


def source_check(has_null: bool | None = False, *, complete: bool = True) -> dict:
    """Ordinary adapter-shaped unit evidence, not migration benchmark labels."""
    return {
        "check": "not_null",
        "method": "exists_null",
        "scope": "current_source",
        "complete": complete,
        "has_null": has_null,
        "null_rows_lower_bound": int(has_null) if type(has_null) is bool else None,
        "current_rows_satisfy_not_null": not has_null if type(has_null) is bool else None,
        "error_code": None if complete else "QUERY_TIMEOUT",
        "warning": "Current-source predicate only; future ingestion is not proven.",
    }


def test_source_constraint_violation_blocks_even_all_independent_compatible_models():
    report = assessment("compatible", "compatible", kind="nullability", nullable=False)
    for finding in report.findings:
        finding.dependency_path = []
    before = report.model_dump_json()
    review = build_review(report, source_check=source_check(True))
    assert review.source_constraint_status == "violated"
    assert review.verdict == "block"
    assert review.classification_counts == {
        "confirmed_breaking": 0,
        "potentially_breaking": 0,
        "compatible": 2,
        "unknown": 0,
    }
    assert review.affected_models == []
    assert review.unresolved_models == []
    assert report.model_dump_json() == before
    assert any("source-level block" in text for text in review.required_checks)
    assert review.migration_execution_authorized is False


@pytest.mark.parametrize(
    ("check", "status", "verdict"),
    [
        (None, "not_checked", "review_required"),
        (source_check(None, complete=False), "incomplete", "review_required"),
        (source_check(False), "satisfied", "within_scope_compatible"),
        (source_check(True), "violated", "block"),
    ],
)
def test_tightening_review_requires_completed_strict_source_evidence(check, status, verdict):
    review = build_review(
        assessment("compatible", kind="nullability", nullable=False), source_check=check
    )
    assert review.source_constraint_status == status
    assert review.verdict == verdict
    assert review.classification_counts["compatible"] == 1


@pytest.mark.parametrize(
    "changes",
    [
        {"check": "bounded_profile"},
        {"method": "sample"},
        {"scope": "unknown"},
        {"complete": "true"},
        {"complete": 1},
        {"has_null": 0},
        {"has_null": "false"},
        {"null_rows_lower_bound": True},
        {"null_rows_lower_bound": 1},
        {"current_rows_satisfy_not_null": False},
        {"current_rows_satisfy_not_null": "true"},
        {"error_code": "QUERY_TIMEOUT"},
    ],
)
def test_malformed_source_check_never_produces_compatible_review(changes):
    check = {**source_check(False), **changes}
    review = build_review(
        assessment("compatible", kind="nullability", nullable=False), source_check=check
    )
    assert review.source_constraint_status == "incomplete"
    assert review.verdict == "review_required"


@pytest.mark.parametrize("check", [{}, [], "false", False])
def test_missing_or_wrong_shape_source_evidence_is_incomplete(check):
    review = build_review(
        assessment("compatible", kind="nullability", nullable=False), source_check=check
    )
    assert review.source_constraint_status == "incomplete"
    assert review.verdict == "review_required"


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "rename", "new_name": "new_key"},
        {"kind": "type", "new_type": "BIGINT"},
        {"kind": "nullability", "nullable": True},
    ],
)
def test_source_not_null_check_is_not_applicable_to_other_changes(change):
    review = build_review(assessment("compatible", **change), source_check=source_check(True))
    assert review.source_constraint_status == "not_applicable"
    assert review.verdict == "within_scope_compatible"


@pytest.mark.parametrize("status", ["violated", "incomplete", "not_checked", "safe", True])
def test_review_contract_does_not_allow_compatible_unresolved_source_status(status):
    payload = build_review(assessment("compatible")).model_dump()
    payload["source_constraint_status"] = status
    with pytest.raises(ValidationError):
        MigrationReview.model_validate(payload)


def test_type_review_keeps_current_value_and_external_contract_limits_explicit():
    review = build_review(assessment("compatible", kind="type", new_type="BIGINT"))
    assert any(
        "completed schema and current-value checks" in check for check in review.required_checks
    )
    assert any("fixed external type contracts" in check for check in review.required_checks)
    assert any("future-data compatibility" in limitation for limitation in review.limitations)
    assert review.migration_execution_authorized is False
