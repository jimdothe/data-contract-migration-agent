from __future__ import annotations

import copy
import json
import time
from dataclasses import replace

import duckdb
import pytest

from dcma.adapters import Database, identifier, sha256_file
from dcma.agent import run_agent
from dcma.benchmark import run_suite
from dcma.contracts import ChangeRequest
from dcma.investigation import Investigation
from dcma.workspace import Project, Workspace, load_projects


def request(project="mrr001", column="subscription_id", **change):
    return ChangeRequest(
        request_id="test",
        project_id=project,
        table="subscription_periods" if project == "mrr001" else "lineitem",
        column=column,
        **(change or {"kind": "rename", "new_name": "new_column"}),
    )


@pytest.fixture
def investigation():
    return Investigation(Workspace(Project.benchmark("mrr001")), request())


def test_expired_deadline_rejects_cached_safe_probe_results(investigation):
    investigation.profile_result = {"null_rows": 0, "complete_scan": True}
    investigation.schema_probe_result = object()
    investigation.value_probe_result = object()
    investigation.workspace.deadline = time.monotonic() - 1
    for operation in (
        investigation.profile_source,
        investigation.probe_schema,
        investigation.probe_values,
        investigation.baseline,
    ):
        with pytest.raises(TimeoutError, match="deadline"):
            operation()


def test_intermediate_star_does_not_make_unused_column_a_dependency(investigation):
    usage = investigation.trace_column("customer_revenue_by_month")
    assert usage == {"used": False, "numeric_operation": False, "contexts": [], "uncertainty": None}
    assert all(f.classification == "compatible" for f in investigation.baseline().findings)


@pytest.mark.parametrize("column", ["customer_id", "monthly_amount", "start_date", "end_date"])
def test_cte_join_and_expression_dependencies(column):
    item = Investigation(Workspace(Project.benchmark("mrr001")), request(column=column))
    assert item.trace_column("customer_revenue_by_month")["used"]
    assert item.trace_column("customer_churn_month")["used"]
    assert item.paths["util_months"] == []


def test_tpch_group_and_order_alias_are_resolved():
    item = Investigation(Workspace(Project.benchmark("tpch001")), request("tpch001", "l_orderkey"))
    assert item.trace_column("monthly_return_revenue")["used"]
    assert item.trace_column("monthly_return_revenue")["uncertainty"] is None


def test_tpch_unused_column_not_inferred_from_comment():
    item = Investigation(Workspace(Project.benchmark("tpch001")), request("tpch001", "l_comment"))
    assert all(f.classification == "compatible" for f in item.baseline().findings)


def test_numeric_type_change_detected_without_executing_it():
    item = Investigation(
        Workspace(Project.benchmark("mrr001")),
        request(column="monthly_amount", kind="type", new_type="VARCHAR"),
    )
    before = sha256_file(item.workspace.project.database.path)
    result = item.baseline()
    assert (
        next(f for f in result.findings if f.model == "customer_revenue_by_month").classification
        == "confirmed_breaking"
    )
    assert sha256_file(item.workspace.project.database.path) == before


def test_incomplete_profile_does_not_prove_not_null(monkeypatch):
    item = Investigation(
        Workspace(Project.benchmark("tpch001")),
        request("tpch001", "l_orderkey", kind="nullability", nullable=False),
    )
    monkeypatch.setattr(
        item.workspace.project.database,
        "check_not_null",
        lambda *_: {"complete": False, "has_null": None, "error_code": "QUERY_TIMEOUT"},
    )
    assert not item.profile_source()["complete_scan"]
    assert all(f.classification == "unknown" for f in item.baseline().findings)


def test_completed_constraint_query_can_resolve_a_bounded_sample():
    item = Investigation(
        Workspace(Project.benchmark("tpch001")),
        request("tpch001", "l_orderkey", kind="nullability", nullable=False),
    )
    profile = item.profile_source()
    assert not profile["complete_scan"]
    assert profile["not_null_check"]["complete"]
    assert profile["not_null_check"]["has_null"] is False
    assert all(f.classification == "compatible" for f in item.baseline().findings)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT mysterious_udf(customer_id) FROM mrr.main.subscription_periods",
        "SELECT customer_id FROM mrr.main.subscription_periods UNION SELECT customer_id FROM mrr.main.subscription_periods",
        "DELETE FROM mrr.main.subscription_periods",
    ],
)
def test_unsupported_sql_is_unknown_not_safe(sql):
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.nodes = copy.deepcopy(workspace.nodes)
    workspace.nodes[workspace.models["customer_revenue_by_month"]]["compiled_code"] = sql
    item = Investigation(workspace, request(column="customer_id"))
    finding = next(f for f in item.baseline().findings if f.model == "customer_revenue_by_month")
    assert finding.classification == "unknown"


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("execute_sql", {"sql": "DROP TABLE subscription_periods"}),
        ("read_file", {"path": "benchmarks/cases.json"}),
        ("read_model", {"model": "../../benchmarks/cases.json"}),
        ("read_model", {"model": "mrr"}),
        ("inspect_schema", {"sql": "SELECT 1"}),
    ],
)
def test_tool_allowlist(investigation, tool, arguments):
    with pytest.raises((ValueError, TypeError)):
        investigation.dispatch(tool, arguments)


def test_read_only_and_external_access_enforced(tmp_path):
    path = tmp_path / "source.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE source(id INTEGER)")
        con.execute("INSERT INTO source VALUES (1)")
    database = Database("duckdb://" + str(path))
    before = sha256_file(path)
    with database.connect() as con:
        with pytest.raises(duckdb.Error):
            con.execute("DELETE FROM source")
        with pytest.raises(duckdb.Error):
            con.execute("SELECT * FROM read_csv('/etc/passwd')")
    assert sha256_file(path) == before


def test_citation_ids_attach_exact_source_lines(investigation):
    workspace = investigation.workspace
    citation = workspace.citation("customer_revenue_by_month:L52")
    assert citation.path == "models/customer_revenue_by_month.sql"
    assert (
        citation.quote == workspace.read_model("customer_revenue_by_month")["sql"].splitlines()[51]
    )
    for invalid in (
        "customer_revenue_by_month:L0",
        "customer_revenue_by_month:L9999",
        "../../secret:L1",
        "not-an-id",
    ):
        with pytest.raises(ValueError):
            workspace.citation(invalid)


def test_quoted_identifiers_are_not_executable():
    assert identifier('x"; DROP TABLE users; --') == '"x""; DROP TABLE users; --"'
    with pytest.raises(ValueError):
        identifier("bad\x00name")


def test_catalog_drift_rejected():
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.catalog = copy.deepcopy(workspace.catalog)
    source = next(iter(workspace.catalog["sources"].values()))
    next(iter(source["columns"].values()))["type"] = "VARCHAR"
    with pytest.raises(ValueError, match="types differ"):
        Investigation(workspace, request())


def test_stale_sql_manifest_rejected():
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.nodes = copy.deepcopy(workspace.nodes)
    workspace.nodes[workspace.models["customer_revenue_by_month"]]["raw_code"] = "SELECT 1"
    with pytest.raises(ValueError, match="recompile"):
        workspace.read_model("customer_revenue_by_month")


def test_scope_cannot_omit_intermediate_models():
    project = replace(Project.benchmark("mrr001"), model_names=["customer_churn_month"])
    with pytest.raises(ValueError, match="ancestor model"):
        Workspace(project)


def test_missing_graph_edges_do_not_hide_physical_source_reads():
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.manifest = copy.deepcopy(workspace.manifest)
    workspace.manifest["child_map"] = {}
    investigation = Investigation(workspace, request(column="customer_id"))
    labels = {f.model: f.classification for f in investigation.baseline().findings}
    assert labels["customer_revenue_by_month"] == "unknown"
    assert labels["customer_churn_month"] == "unknown"


def test_file_symlink_cannot_escape_project(tmp_path):
    outside = tmp_path / "secret.sql"
    outside.write_text("secret")
    root = tmp_path / "project"
    root.mkdir()
    (root / "escape.sql").symlink_to(outside)
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.project = replace(workspace.project, root=root)
    workspace.nodes = copy.deepcopy(workspace.nodes)
    workspace.nodes[workspace.models["customer_revenue_by_month"]]["original_file_path"] = (
        "escape.sql"
    )
    workspace.files.add("escape.sql")
    with pytest.raises(ValueError, match="escapes"):
        workspace.read_model("customer_revenue_by_month")


def test_custom_project_config_requires_server_side_secret(tmp_path, monkeypatch):
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "projects": [
                    {
                        "id": "customer-warehouse",
                        "project_root": str(tmp_path),
                        "connection_env": "DCMA_TEST_CONNECTION",
                    }
                ]
            }
        )
    )
    monkeypatch.delenv("DCMA_TEST_CONNECTION", raising=False)
    with pytest.raises(ValueError, match="Missing connection"):
        load_projects(config)
    monkeypatch.setenv("DCMA_TEST_CONNECTION", "postgresql://user:secret@localhost/customer")
    projects = load_projects(config)
    assert projects["customer-warehouse"].database.kind == "postgres"
    assert request(project="customer-warehouse").project_id == "customer-warehouse"


def test_rules_predictions_scored_without_labels_in_runtime(cases):
    projects = {name: Project.benchmark(name) for name in ("tpch001", "mrr001")}
    result = run_suite(cases, projects, "rules")
    assert result["scores"]["submitted_cases"] == 12
    assert result["scores"]["false_safe_count"] == 0
    assert result["operations"]["completed_input_tokens"] == 0
    # Frozen pilot labels remain untouched. Verified signed-integer widening and
    # the complete NULL predicate now match the pilot's current-snapshot policy.
    assert result["scores"]["successful_cases"] == 12


def test_rule_runtime_does_not_open_evaluator_labels(monkeypatch, investigation):
    from pathlib import Path

    original = Path.open

    def guard(path, *args, **kwargs):
        assert "benchmarks/cases" not in str(path)
        assert "/reports/" not in str(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    assert run_agent(investigation)["assessment"]["findings"]


def test_consumed_integer_widening_requires_consumer_type_check():
    strict = replace(Project.benchmark("mrr001"), allow_lossless_integer_widening=False)
    item = Investigation(
        Workspace(strict),
        request(column="monthly_amount", kind="type", new_type="BIGINT"),
    )
    labels = {finding.model: finding for finding in item.baseline().findings}
    assert labels["customer_revenue_by_month"].classification == "unknown"
    assert "strict consumer output types" in labels["customer_revenue_by_month"].reason
    assert "consumer" in labels["customer_revenue_by_month"].reason
    assert labels["customer_churn_month"].classification == "unknown"
    assert labels["util_months"].classification == "compatible"


def test_unchanged_canonical_type_is_still_compatible():
    item = Investigation(
        Workspace(Project.benchmark("mrr001")),
        request(column="monthly_amount", kind="type", new_type="INT"),
    )
    assert all(finding.classification == "compatible" for finding in item.baseline().findings)


def test_potential_parent_impact_does_not_become_false_safe_downstream(monkeypatch, investigation):
    # Unit classification setup over the existing model graph, not benchmark labels.
    def classify(model, _usage):
        return (
            ("potentially_breaking", "A permitted value may affect the required parent.")
            if model == "customer_revenue_by_month"
            else ("compatible", "No direct column consumption found.")
        )

    monkeypatch.setattr(investigation, "classify", classify)
    labels = {
        finding.model: finding.classification for finding in investigation.baseline().findings
    }
    assert labels["customer_churn_month"] == "potentially_breaking"
    assert labels["util_months"] == "compatible"


def test_unknown_parent_evidence_propagates_to_previously_potential_model(
    monkeypatch, investigation
):
    def classify(model, _usage):
        if model == "customer_revenue_by_month":
            return "unknown", "Parent SQL is unsupported."
        if model == "customer_churn_month":
            return "potentially_breaking", "Direct but incomplete evidence."
        return "compatible", "Independent."

    monkeypatch.setattr(investigation, "classify", classify)
    labels = {
        finding.model: finding.classification for finding in investigation.baseline().findings
    }
    assert labels["customer_churn_month"] == "unknown"


@pytest.mark.parametrize("artifact", ["manifest", "catalog"])
def test_changed_artifact_rejected_before_returning_assessment(tmp_path, artifact):
    project = Project.benchmark("mrr001")
    manifest = tmp_path / "manifest.json"
    catalog = tmp_path / "catalog.json"
    manifest.write_bytes(project.manifest_path.read_bytes())
    catalog.write_bytes(project.catalog_path.read_bytes())
    workspace = Workspace(replace(project, manifest_path=manifest, catalog_path=catalog))
    item = Investigation(workspace, request())
    report = item.baseline()
    changed = manifest if artifact == "manifest" else catalog
    changed.write_text(changed.read_text() + "\n")
    with pytest.raises(ValueError, match=f"dbt {artifact} changed"):
        item.validate_assessment(report)


def test_final_source_schema_recheck_rejects_live_nullability_drift(monkeypatch, investigation):
    report = investigation.baseline()
    columns = copy.deepcopy(investigation.source["columns"])
    columns[0]["nullable"] = not columns[0]["nullable"]
    monkeypatch.setattr(investigation.workspace.project.database, "columns", lambda *_: columns)
    with pytest.raises(ValueError, match="Source schema changed"):
        investigation.validate_assessment(report)


def test_missing_both_graph_views_does_not_hide_compiled_model_dependency():
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.manifest = copy.deepcopy(workspace.manifest)
    workspace.nodes = copy.deepcopy(workspace.nodes)
    workspace.manifest["child_map"] = {}
    for node in workspace.nodes.values():
        node["depends_on"]["nodes"] = []
    item = Investigation(workspace, request(column="customer_id"))
    labels = {finding.model: finding.classification for finding in item.baseline().findings}
    assert labels["customer_revenue_by_month"] == "unknown"
    assert labels["customer_churn_month"] == "unknown"
    assert labels["util_months"] == "compatible"


def test_changed_raw_model_rejected_at_final_snapshot_validation(tmp_path):
    project = Project.benchmark("mrr001")
    original = Workspace(project)
    for model in original.models:
        metadata = original.read_model(model)
        destination = tmp_path / metadata["path"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(metadata["sql"])
    item = Investigation(Workspace(replace(project, root=tmp_path)), request())
    report = item.baseline()
    changed = tmp_path / item.workspace.read_model("customer_revenue_by_month")["path"]
    changed.write_text(changed.read_text() + "\n-- changed after assessment\n")
    with pytest.raises(ValueError, match="recompile"):
        item.validate_assessment(report)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT mysterious_udf(1) AS date_month",
        "SELECT * FROM read_csv('/private/not-accessed.csv')",
        "SELECT * FROM query('SELECT customer_id FROM mrr.main.subscription_periods')",
        "SELECT * FROM unregistered_relation",
        "SELECT customer_id AS date_month FROM other_catalog.main.subscription_periods",
        "SELECT customer_id AS date_month FROM mrr.main.subscription_periods",
    ],
)
def test_unsupported_or_undeclared_reads_cannot_hide_behind_empty_lineage(sql):
    # Change only an in-memory compiled-model view; preserve every project file,
    # source row and benchmark record. util_months has no source lineage edge.
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.nodes = copy.deepcopy(workspace.nodes)
    workspace.nodes[workspace.models["util_months"]]["compiled_code"] = sql
    item = Investigation(workspace, request(column="customer_id"))
    assert item.paths["util_months"] == []
    assert "util_months" in item.graph_uncertainty
    finding = next(f for f in item.baseline().findings if f.model == "util_months")
    assert finding.classification == "unknown"


@pytest.mark.parametrize("new_name", ["customer_id", "CUSTOMER_ID", "SUBSCRIPTION_ID"])
def test_rename_collision_is_rejected_before_schema_probing(new_name):
    workspace = Workspace(Project.benchmark("mrr001"))
    before = sha256_file(workspace.project.database.path)
    with pytest.raises(ValueError, match="collides"):
        Investigation(workspace, request(kind="rename", new_name=new_name))
    assert sha256_file(workspace.project.database.path) == before


@pytest.mark.parametrize(
    "series, expected",
    [
        ("GENERATE_SERIES(0, 2)", "compatible"),
        ("GENERATE_SERIES(2, 0, -1)", "compatible"),
        ("GENERATE_SERIES(0, 1000000000)", "unknown"),
        ("GENERATE_SERIES(0, LENGTH('abc'))", "unknown"),
        ("GENERATE_SERIES(0, 2, 0)", "unknown"),
        ("RANGE(0, 2)", "unknown"),
    ],
)
def test_only_bounded_literal_series_can_establish_source_independence(series, expected):
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.nodes = copy.deepcopy(workspace.nodes)
    workspace.nodes[workspace.models["util_months"]]["compiled_code"] = (
        "SELECT DATE '2020-01-01' AS date_month FROM " + series
    )
    item = Investigation(workspace, request())
    assert item.paths["util_months"] == []
    finding = next(f for f in item.baseline().findings if f.model == "util_months")
    assert finding.classification == expected


def test_natural_join_implicit_key_rename_remains_unknown():
    workspace = Workspace(Project.benchmark("mrr001"))
    workspace.nodes = copy.deepcopy(workspace.nodes)
    workspace.nodes[workspace.models["customer_revenue_by_month"]]["compiled_code"] = (
        "SELECT s.monthly_amount FROM mrr.main.subscription_periods s "
        "NATURAL JOIN mrr.main.subscription_periods t"
    )
    item = Investigation(workspace, request(column="customer_id"))
    usage = item.trace_column("customer_revenue_by_month")
    assert usage["uncertainty"] and "NATURAL JOIN" in usage["uncertainty"]
    findings = {finding.model: finding for finding in item.baseline().findings}
    assert findings["customer_revenue_by_month"].classification == "unknown"
    assert findings["customer_churn_month"].classification == "unknown"


@pytest.mark.parametrize("independent_only", [False, True])
def test_source_not_null_violation_gates_even_unused_column(monkeypatch, independent_only):
    project = Project.benchmark("mrr001")
    if independent_only:
        project = replace(project, model_names=["util_months"])
    workspace = Workspace(project)
    checks = []

    def complete_violation(*args, **kwargs):
        checks.append(args)
        return {
            "check": "not_null",
            "method": "exists_null",
            "scope": "current_source",
            "complete": True,
            "has_null": True,
            "null_rows_lower_bound": 1,
            "current_rows_satisfy_not_null": False,
            "error_code": None,
        }

    monkeypatch.setattr(workspace.project.database, "check_not_null", complete_violation)
    monkeypatch.setattr(
        workspace.project.database,
        "profile",
        lambda *_, **kwargs: {
            "sample_rows": 10000,
            "null_rows": 0,
            "limit": 10000,
            "complete_scan": False,
        },
    )
    item = Investigation(workspace, request(kind="nullability", nullable=False))
    if not independent_only:
        assert not item.trace_column("customer_revenue_by_month")["used"]
    result = run_agent(item)
    assert len(checks) == 1
    assert result["review"]["source_constraint_status"] == "violated"
    assert result["review"]["verdict"] == "block"
    assert result["review"]["migration_execution_authorized"] is False
    if independent_only:
        assert all(f["classification"] == "compatible" for f in result["assessment"]["findings"])
        assert result["review"]["affected_models"] == []
