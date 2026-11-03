from __future__ import annotations

import copy
import json

import duckdb
import pytest

from dcma.catalog import family_for, split_for
from dcma.catalog_oracle import label_outcomes, pack_evidence, validate_measurement
from dcma.catalog_prepare import normalize_sql, recipe_sha256, render_sql, verify_prepared
from dcma.contracts import ChangeRequest
from dcma.evaluate import score_assessment
from dcma.workspace import ROOT


@pytest.mark.parametrize(
    "left,right",
    [
        ("mrr001", "mrr002"),
        ("tpch001", "tpch002"),
        ("f1001", "f1003"),
        ("shopify001", "shopify_holistic_reporting001"),
        ("xero001", "xero_new002"),
        ("netflix001", "movie_recomm001"),
        ("google_play001", "app_reporting002"),
    ],
)
def test_related_families_never_cross_splits(left, right):
    assert family_for(left) == family_for(right)
    assert split_for(family_for(left)) == split_for(family_for(right))


def test_pilot_families_remain_development():
    assert split_for("tpch") == split_for("mrr") == "development"


def test_only_whitelisted_jinja_is_rendered():
    text = (
        "SELECT x.id FROM {{ source('raw', 'items') }} x JOIN {{ ref('previous') }} p ON x.id=p.id"
    )
    sql, parents, sources = render_sql(text, {("raw", "items"): "items"})
    assert 'main."items"' in sql
    assert parents == {"previous"}
    assert sources == {("raw", "items")}


@pytest.mark.parametrize(
    "text",
    [
        "{{ dangerous_macro() }}",
        "SELECT {{ var('secret') }}",
        "DELETE FROM items",
        "SELECT 1; DROP TABLE items",
        "WITH x AS (SELECT 1)",
        "SELECT random()",
    ],
)
def test_no_macro_or_incomplete_task_is_silently_completed(text):
    with pytest.raises((ValueError, duckdb.Error)):
        render_sql(text, {})


def test_clock_freezing_preserves_literals_and_comments():
    sql, changes = normalize_sql(
        "SELECT CURRENT_DATE AS d, 'current_date' AS label -- current_date\n"
    )
    assert "DATE '2025-01-01'" in sql
    assert "'current_date' AS label -- current_date" in sql
    assert changes


def test_execution_label_policy_does_not_call_predictor():
    request = ChangeRequest(
        request_id="x",
        project_id="example",
        table="raw",
        column="id",
        kind="rename",
        new_name="new_id",
    )
    outcomes = {
        "broken": {"status": "failed"},
        "descendant": {"status": "blocked"},
        "schema": {"status": "changed", "shape_compatible": False},
        "values": {"status": "changed", "shape_compatible": True},
        "same": {"status": "unchanged"},
    }
    assert label_outcomes(outcomes, request, set(), False) == {
        "broken": "confirmed_breaking",
        "descendant": "confirmed_breaking",
        "schema": "confirmed_breaking",
        "values": "potentially_breaking",
        "same": "compatible",
    }


def test_one_null_witness_does_not_prove_compatibility():
    request = ChangeRequest(
        request_id="x",
        project_id="example",
        table="raw",
        column="id",
        kind="nullability",
        nullable=True,
    )
    outcomes = {"dependent": {"status": "unchanged"}, "independent": {"status": "unchanged"}}
    assert label_outcomes(outcomes, request, {"dependent"}, True) == {
        "dependent": "unknown",
        "independent": "compatible",
    }


@pytest.mark.parametrize(
    "error", ["INTERRUPT Error: interrupted", "Out of Memory Error", "IO Error: full disk"]
)
def test_resource_failures_are_not_contract_labels(error):
    with pytest.raises(ValueError, match="not evidence"):
        validate_measurement({"outcomes": {"model": {"status": "failed", "error": error}}})


def test_schema_evidence_is_deduplicated_without_loss():
    schema = [["id", "INTEGER", "YES", None, None, None]]
    original = {
        "outcomes": {
            "m": {
                "status": "unchanged",
                "shape_compatible": True,
                "before_columns": schema,
                "after_columns": schema,
            }
        }
    }
    packed = pack_evidence(original)
    outcome = packed["outcomes"]["m"]
    assert len(packed["schema_definitions"]) == 1
    assert packed["schema_definitions"][outcome["before_schema_sha256"]] == schema
    assert outcome["after_schema_sha256"] == outcome["before_schema_sha256"]
    assert original["outcomes"]["m"]["before_columns"] == schema
    assert pack_evidence(packed) == packed
    merged = pack_evidence(
        {
            "old": packed["outcomes"],
            "new": original["outcomes"],
            "schema_definitions": packed["schema_definitions"],
        }
    )
    assert merged["schema_definitions"][merged["old"]["m"]["before_schema_sha256"]] == schema


def test_unknown_reference_is_not_a_known_negative_for_impact_precision(cases, control_report):
    case = copy.deepcopy(cases[0])
    report = control_report(case)
    model = next(iter(case["expected"]))
    case["expected"][model] = "unknown"
    result = score_assessment(report, case)
    assert result["unknown_ground_truth_count"] == 1
    assert result["false_positive"] == 0
    assert result["true_positive"] == 2


def test_catalog_family_assignments_and_frozen_requests_are_consistent():
    path = ROOT / "reports/catalog-audit.json"
    if not path.exists():
        pytest.skip("Run catalog acquisition first")
    audit = json.loads(path.read_text())
    assert audit["catalog_count"] == 68
    assignments = {}
    for project in audit["projects"]:
        assignments.setdefault(project["family"], set()).add(project["split"])
    assert all(len(splits) == 1 for splits in assignments.values())
    requests_path = ROOT / "benchmarks/catalog-requests.json"
    if requests_path.exists():
        requests = json.loads(requests_path.read_text())["requests"]
        keys = set()
        ids = set()
        for case in requests:
            request = ChangeRequest.model_validate(case["request"])
            key = (
                request.project_id,
                request.schema_name,
                request.table,
                request.column,
                request.kind,
                request.new_type,
                request.nullable,
            )
            assert key not in keys
            keys.add(key)
            assert request.request_id not in ids
            ids.add(request.request_id)
            assert assignments[case["family"]] == {case["split"]}


def test_catalog_preparation_hashes_if_available():
    path = ROOT / "reports/catalog-preparation.json"
    if not path.exists():
        pytest.skip("Run catalog preparation first")
    report = json.loads(path.read_text())
    for record in report["projects"]:
        root = ROOT / ".data/catalog/baselines" / record["project_id"]
        if not (root / "provenance.json").exists():
            pytest.skip("Prepared databases are not present on this checkout")
        assert verify_prepared(root)["model_order"]


def test_recipe_identity_is_portable_but_binds_semantic_inputs():
    record = {
        "revision": "pinned",
        "recipe": "v1",
        "source_database_sha256": "a" * 64,
        "prepared_files": [{"path": "models/a.sql", "prepared_sha256": "b" * 64}],
        "model_order": ["a"],
        "manifest_sha256": "old invocation",
        "baseline_database_sha256": "old physical file",
    }
    rebuilt = copy.deepcopy(record)
    rebuilt.update(manifest_sha256="new invocation", baseline_database_sha256="new physical file")
    assert recipe_sha256(record) == recipe_sha256(rebuilt)
    rebuilt["prepared_files"][0]["prepared_sha256"] = "c" * 64
    assert recipe_sha256(record) != recipe_sha256(rebuilt)


def test_frozen_expansion_is_complete_and_has_disjoint_families():
    lock_path = ROOT / "benchmarks/catalog-lock.json"
    if not lock_path.exists():
        pytest.skip("Run catalog expansion first")
    from dcma.acquire import digest

    lock = json.loads(lock_path.read_text())
    assert digest(ROOT / "benchmarks/catalog-cases.json") == lock["cases_sha256"]
    assert digest(ROOT / "benchmarks/catalog-requests.json") == lock["requests_sha256"]
    cases = json.loads((ROOT / "benchmarks/catalog-cases.json").read_text())["cases"]
    oracle = json.loads((ROOT / "reports/catalog-oracle.json").read_text())
    assert len(cases) == lock["cases"] == oracle["verified_cases"] >= 300
    assert len({c["request"]["request_id"] for c in cases}) == len(cases)
    controls = {c["project_id"]: c["passed"] for c in oracle["controls"]}
    assert all(controls[name] for name in lock["eligible_projects"])
    families = {}
    measurements = {r["case_id"]: r for r in oracle["results"]}
    for case in cases:
        families.setdefault(case["family"], set()).add(case["split"])
        measurement = measurements[case["request"]["request_id"]]
        validate_measurement(measurement)
        assert measurement["expected"] == case["expected"]
        assert measurement["observations"] == case["observations"]
        assert (
            case["input_recipe_sha256"]
            == lock["projects"][case["request"]["project_id"]]["input_recipe_sha256"]
        )
    assert all(len(values) == 1 for values in families.values())
