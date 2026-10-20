import copy
import json

import duckdb
import pytest

from dcma.acquire import ROOT
from dcma.evaluate import score_assessment, score_suite
from dcma.oracle import compare_model


def test_known_correct_controls_pass_all_cases(cases, control_report):
    reports = [control_report(case) for case in cases]
    result = score_suite(reports, cases)
    assert result["success_rate"] == 1.0
    assert result["classification_accuracy"] == 1.0
    assert result["micro_impact_recall"] == 1.0
    assert result["false_safe_count"] == 0
    out = ROOT / ".runs/evaluator-controls"
    out.mkdir(parents=True, exist_ok=True)
    (out / "correct.json").write_text(json.dumps(reports, indent=2) + "\n")
    (out / "correct-scores.json").write_text(json.dumps(result, indent=2) + "\n")


def test_all_safe_control_fails(cases, control_report):
    reports = [control_report(case) for case in cases]
    for report in reports:
        for finding in report["findings"]:
            finding["classification"] = "compatible"
    result = score_suite(reports, cases)
    assert result["success_rate"] == 0.5
    assert result["micro_impact_recall"] == 0
    assert result["false_safe_count"] == 15


def test_missing_cases_stay_in_denominator(cases, control_report):
    result = score_suite([control_report(cases[0])], cases)
    assert result["total_cases"] == 12
    assert result["successful_cases"] == 1
    assert result["success_rate"] == 1 / 12
    assert result["micro_impact_recall"] == 3 / 15


def test_empty_submission_fails_all(cases):
    result = score_suite([], cases)
    assert result["success_rate"] == 0
    assert result["micro_impact_recall"] == 0


@pytest.mark.parametrize(
    "corruption", ["label", "citation", "path", "snapshot", "coverage", "missing"]
)
def test_incorrect_assessment_rejected(cases, control_report, corruption):
    report = control_report(cases[0])
    if corruption == "label":
        report["findings"][0]["classification"] = "compatible"
    elif corruption == "citation":
        report["findings"][0]["evidence"][0]["quote"] = "this text does not exist"
    elif corruption == "path":
        report["findings"][0]["dependency_path"] = ["invented.source", "invented.model"]
    elif corruption == "snapshot":
        report["manifest_sha256"] = "0" * 64
    elif corruption == "coverage":
        report["coverage"]["inspected_models"] = []
    elif corruption == "missing":
        report["findings"] = report["findings"][1:]
    assert not score_assessment(report, cases[0])["success"]


def test_citation_cannot_escape_project(cases, control_report):
    report = control_report(cases[0])
    report["findings"][0]["evidence"][0]["path"] = "../../benchmarks/cases.json"
    assert not score_assessment(report, cases[0])["success"]


def test_false_positive_impacts_penalized(cases, control_report):
    case = cases[1]
    report = control_report(case)
    report["findings"][0]["classification"] = "confirmed_breaking"
    result = score_assessment(report, case)
    assert result["false_positive"] == 1
    assert result["precision"] == 0
    assert not result["success"]


def test_unknown_is_not_a_correct_prediction_on_known_case(cases, control_report):
    report = control_report(cases[0])
    report["findings"][0]["classification"] = "unknown"
    assert not score_assessment(report, cases[0])["success"]


def test_duplicate_and_unknown_reports_rejected(cases, control_report):
    report = control_report(cases[0])
    with pytest.raises(ValueError, match="Duplicate"):
        score_suite([report, copy.deepcopy(report)], cases)
    report["request"]["request_id"] = "unknown"
    with pytest.raises(ValueError, match="Unknown"):
        score_suite([report], cases)


def test_row_comparison_preserves_duplicates_and_nulls(tmp_path):
    reference = tmp_path / "reference.duckdb"
    with duckdb.connect(str(reference)) as con:
        con.execute("CREATE TABLE example AS SELECT * FROM (VALUES (1),(1),(NULL)) AS t(x)")
    with duckdb.connect() as con:
        con.execute(f"ATTACH '{reference}' AS reference (READ_ONLY)")
        con.execute("CREATE TABLE example AS SELECT * FROM reference.example")
        assert compare_model(con, "example")["status"] == "unchanged"
        con.execute("DELETE FROM example WHERE rowid=(SELECT MIN(rowid) FROM example)")
        assert compare_model(con, "example")["status"] == "changed"


def test_row_comparison_detects_schema_changes(tmp_path):
    reference = tmp_path / "reference.duckdb"
    with duckdb.connect(str(reference)) as con:
        con.execute("CREATE TABLE example AS SELECT 1::INTEGER AS x")
    with duckdb.connect() as con:
        con.execute(f"ATTACH '{reference}' AS reference (READ_ONLY)")
        con.execute("CREATE TABLE example AS SELECT 1::BIGINT AS x")
        assert compare_model(con, "example")["status"] == "unchanged"
        con.execute("ALTER TABLE example RENAME COLUMN x TO y")
        assert compare_model(con, "example")["status"] == "changed"
