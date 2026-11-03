"""Software-only audit bookkeeping tests; no reference queries or model calls."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "audit_semantic_checks", scripts / "audit_semantic_checks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def analysis(status="needs_review", *, rule=False):
    return {
        "status": status,
        "checks": [
            {
                "code": "EXPLICIT_FLOOR" if rule else "LITERAL_VALUES_UNVERIFIED",
                "status": "consistent" if rule else "needs_review",
                "evidence": [{"text": "PRIVATE_SOURCE_TEXT"}],
            }
        ],
        "issues": [
            {
                "code": "LITERAL_VALUES_UNVERIFIED",
                "severity": "needs_review",
                "evidence": [{"text": "PRIVATE_SOURCE_TEXT"}],
                "sql_evidence": [{"text": "PRIVATE_REFERENCE_SQL"}],
            }
        ],
        "literal_probes": [{"value": "PRIVATE_CELL"}],
    }


def test_summary_does_not_leak_sql_evidence_question_text_or_cells(audit):
    result = audit.summarize_check(analysis())
    rendered = json.dumps(result)
    assert "PRIVATE_" not in rendered
    assert result["literal_probes"] == 1
    assert not result["supported_requirement_codes"]


def test_literal_suggestions_are_not_counted_as_semantic_rule_coverage(audit):
    rows = [
        {"check": audit.summarize_check(analysis())},
        {"check": audit.summarize_check(analysis(rule=True))},
        {"check": audit.summarize_check(None)},
    ]
    summary = audit.summarize_population(rows, "check")
    assert summary["selected_denominator"] == 3
    assert summary["sql_present"] == 2 and summary["no_sql"] == 1
    assert summary["active_supported_requirement_questions"] == 1
    assert summary["zero_supported_requirement_questions"] == 1
    assert summary["advisory_literal_only_questions"] == 2


def test_unknown_scope_is_blocking_but_not_substantive_requirement_coverage(audit):
    value = analysis("unknown")
    value["checks"] = [{"code": "UNSUPPORTED_SQL_SCOPE", "status": "unknown"}]
    value["issues"] = [{"code": "UNSUPPORTED_SQL_SCOPE", "severity": "needs_review"}]
    result = audit.summarize_check(value)
    assert result["would_enforce_block"] and not result["supported_requirement_codes"]
    summary = audit.summarize_population([{"check": result}], "check")
    assert (
        summary["unknown_questions"] == 1 and summary["zero_supported_requirement_questions"] == 0
    )


def test_contradiction_is_separate_from_advisory(audit):
    value = analysis("contradiction", rule=True)
    value["issues"] = [{"code": "FLOOR_VS_ROUND", "severity": "contradiction"}]
    assert audit.summarize_check(value)["would_enforce_block"]
    assert not audit.summarize_check(analysis())["would_enforce_block"]


def test_cli_refuses_existing_output_before_reading_inputs(audit, tmp_path, monkeypatch):
    output = tmp_path / "existing.json"
    output.write_text("preserve")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "audit_semantic_checks.py",
            "--selection",
            "missing",
            "--baseline",
            "missing",
            "--agent",
            "missing",
            "--output",
            str(output),
        ],
    )
    with pytest.raises(SystemExit):
        audit.main()
    assert output.read_text() == "preserve"
