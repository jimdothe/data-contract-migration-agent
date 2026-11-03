import pytest
from pydantic import ValidationError

from dcma.contracts import Assessment, ChangeRequest, Evidence
from dcma.oracle import mutation_sql


def request(**overrides):
    return dict(
        request_id="example",
        project_id="tpch001",
        table="lineitem",
        column="l_orderkey",
        kind="rename",
        new_name="new_key",
        **overrides,
    )


@pytest.mark.parametrize(
    "changes",
    [
        {"new_name": None},
        {"new_type": "VARCHAR"},
        {"new_name": "l_orderkey"},
        {"new_name": ""},
        {"kind": "delete"},
        {"project_id": "../invented"},
        {"unexpected": True},
    ],
)
def test_invalid_requests_rejected(changes):
    data = request()
    data.update(changes)
    with pytest.raises(ValidationError):
        ChangeRequest.model_validate(data)


def test_nullability_requires_boolean():
    data = request()
    data.update(kind="nullability", new_name=None, nullable="false")
    with pytest.raises(ValidationError):
        ChangeRequest.model_validate(data)


def test_quoted_identifiers_cannot_add_sql_statements():
    data = request()
    data["new_name"] = 'x"; DROP TABLE orders; --'
    sql = mutation_sql(ChangeRequest.model_validate(data))
    assert 'TO "x""; DROP TABLE orders; --"' in sql


def test_evaluator_restricts_type_mutations():
    data = request()
    data.update(kind="type", new_name=None, new_type="VARCHAR; DROP TABLE orders")
    with pytest.raises(ValueError, match="Unsupported"):
        mutation_sql(ChangeRequest.model_validate(data))


def test_evidence_rejects_reversed_lines():
    with pytest.raises(ValidationError):
        Evidence(path="models/a.sql", start_line=4, end_line=1, quote="select")


def test_duplicate_findings_rejected(cases, control_report):
    report = control_report(cases[0])
    report["findings"].append(report["findings"][0])
    with pytest.raises(ValidationError, match="Duplicate findings"):
        Assessment.model_validate(report)
