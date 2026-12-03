"""Saved-input audit bookkeeping; no database, model calls or reference relabels."""

import copy
import importlib.util
from pathlib import Path

import pytest


@pytest.fixture
def audit():
    path = Path(__file__).parents[1] / "scripts/audit_migration_unknowns.py"
    spec = importlib.util.spec_from_file_location("audit_migration_unknowns", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def saved_inputs():
    request = {"request_id": "unit", "column": "unused", "kind": "nullability", "nullable": True}
    suite = {
        "cases": [
            {
                "request": request,
                "expected": {
                    "unused": "unknown",
                    "review": "unknown",
                    "breaking": "confirmed_breaking",
                },
            }
        ]
    }
    report = {
        "scores": {"unwarranted_safe_count": 1},
        "runs": [
            {
                "case_id": "unit",
                "assessment": {
                    "request": copy.deepcopy(request),
                    "findings": [
                        {"model": "unused", "classification": "compatible"},
                        {"model": "review", "classification": "unknown"},
                        {"model": "breaking", "classification": "compatible"},
                    ],
                },
            }
        ],
    }
    return report, suite


def test_unknown_audit_matches_only_compatible_against_unknown_without_changing_inputs(audit):
    report, suite = saved_inputs()
    originals = copy.deepcopy((report, suite))
    matches = audit.compatible_unknowns(report, suite)
    assert [match["finding"]["model"] for match in matches] == ["unused"]
    assert matches[0]["case"]["expected"]["unused"] == "unknown"
    assert (report, suite) == originals


def test_unknown_audit_rejects_mismatched_saved_request(audit):
    report, suite = saved_inputs()
    report["runs"][0]["assessment"]["request"]["column"] = "different"
    with pytest.raises(ValueError, match="request differs"):
        audit.compatible_unknowns(report, suite)


def test_unknown_audit_accepts_only_optional_null_serialization_defaults(audit):
    report, suite = saved_inputs()
    report["runs"][0]["assessment"]["request"].update(new_type=None, new_name=None)
    assert len(audit.compatible_unknowns(report, suite)) == 1
    report["runs"][0]["assessment"]["request"]["new_type"] = "BIGINT"
    with pytest.raises(ValueError, match="request differs"):
        audit.compatible_unknowns(report, suite)


def test_unknown_audit_preserves_recorded_unwarranted_safe_denominator(audit):
    report, suite = saved_inputs()
    report["scores"]["unwarranted_safe_count"] = 0
    with pytest.raises(ValueError, match="count differs"):
        audit.compatible_unknowns(report, suite)
