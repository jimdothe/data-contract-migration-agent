"""Small real DuckDB software fixtures, not benchmark records or gold labels."""

from __future__ import annotations

import hashlib
import json
import time

import duckdb
import pytest

from dcma.adapters import Database, sha256_file
from dcma.contracts import ChangeRequest
from dcma.schema_probe import probe_workspace
from dcma.value_probe import probe_widening_values
from dcma.workspace import Project, Workspace


def fixture(tmp_path, sqls, outputs, *, source_type="INTEGER", rows=None, parents=None):
    path = tmp_path / "different_scenario_filename.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute(f"CREATE TABLE source(a {source_type}, b INTEGER)")
        con.executemany(
            "INSERT INTO source VALUES (?,?)", rows or [(1, 10), (1, 10), (None, None), (2, 20)]
        )
    parents = parents or {}
    models = {name: f"model.unit.{name}" for name in sqls}
    source_uid = "source.unit.source"

    def catalog(name, columns):
        return {
            "metadata": {"database": "original_catalog", "schema": "main", "name": name},
            "columns": {
                column: {"name": column, "type": kind, "index": i + 1}
                for i, (column, kind) in enumerate(columns)
            },
        }

    nodes = {}
    children = {source_uid: []}
    for name, uid in models.items():
        relative = f"models/{name}.sql"
        file = tmp_path / relative
        file.parent.mkdir(exist_ok=True)
        file.write_text(sqls[name])
        dependencies = [models[parent] for parent in parents.get(name, [])] or [source_uid]
        nodes[uid] = {
            "name": name,
            "unique_id": uid,
            "resource_type": "model",
            "database": "original_catalog",
            "schema": "main",
            "alias": name,
            "original_file_path": relative,
            "raw_code": sqls[name],
            "compiled_code": sqls[name],
            "depends_on": {"nodes": dependencies},
        }
        for parent in dependencies:
            children.setdefault(parent, []).append(uid)
    manifest = tmp_path / "manifest.json"
    catalog_path = tmp_path / "catalog.json"
    manifest.write_text(
        json.dumps(
            {
                "nodes": nodes,
                "sources": {
                    source_uid: {
                        "name": "source",
                        "identifier": "source",
                        "schema": "main",
                        "database": "original_catalog",
                    }
                },
                "child_map": children,
            }
        )
    )
    catalog_path.write_text(
        json.dumps(
            {
                "nodes": {uid: catalog(name, outputs[name]) for name, uid in models.items()},
                "sources": {source_uid: catalog("source", [("a", source_type), ("b", "INTEGER")])},
            }
        )
    )
    workspace = Workspace(
        Project("unit", tmp_path, manifest, catalog_path, Database("duckdb://" + str(path)))
    )
    request = ChangeRequest(
        request_id="value-unit",
        project_id="unit",
        table="source",
        column="a",
        kind="type",
        new_type="BIGINT",
    )
    return workspace, request


def run(item, request, **kwargs):
    schema = probe_workspace(item, request)
    assert schema.supported
    before = sha256_file(item.project.database.path)
    result = probe_widening_values(item, request, schema_result=schema, **kwargs)
    assert sha256_file(item.project.database.path) == before
    return result


def test_metadata_workspace_has_no_assessment_or_database_proof(tmp_path, monkeypatch):
    from dcma.investigation import Investigation

    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    monkeypatch.setattr(
        item.project.database,
        "fingerprint",
        lambda *args, **kwargs: pytest.fail("Metadata workspace must not hash database bytes"),
    )
    metadata = Workspace(item.project, metadata_only=True)
    assert metadata.database_hash is None
    assert metadata.validate_source(request)["column"]["name"] == "a"
    with pytest.raises(ValueError, match="Metadata-only"):
        metadata.validate_snapshot()
    with pytest.raises(ValueError, match="Metadata-only"):
        Investigation(metadata, request)
    schema = probe_workspace(metadata, request)
    assert not schema.supported
    assert all(model.status == "unsupported" for model in schema.models.values())


def test_expired_shared_deadline_invalidates_schema_and_value_proofs(tmp_path, monkeypatch):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    schema = probe_workspace(item, request)
    assert schema.supported
    item.deadline = time.monotonic() - 1
    monkeypatch.setattr(
        item.project.database,
        "connect",
        lambda **kwargs: pytest.fail("Expired probes must not open a database"),
    )
    expired_schema = probe_workspace(item, request)
    assert not expired_schema.supported
    assert expired_schema.models["model"].status == "unsupported"
    values = probe_widening_values(item, request, schema_result=schema)
    assert not values.supported
    assert not values.models["model"].completed
    assert values.models["model"].difference_exists is None


def test_workspace_shared_deadline_cannot_be_extended(tmp_path):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    deadline = time.monotonic() + 10
    item.bind_deadline(deadline)
    item.bind_deadline(deadline + 100)
    assert item.deadline == deadline
    item.deadline = time.monotonic() - 1
    with pytest.raises(TimeoutError):
        item.validate_source(request)
    with pytest.raises(TimeoutError):
        item.validate_snapshot()


def test_full_duplicate_and_null_multisets_equal_and_database_bytes_unchanged(tmp_path):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT a,b FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER"), ("b", "INTEGER")]},
    )
    result = run(item, request)
    assert result.supported
    assert result.models["model"].status == "equal"
    assert result.models["model"].difference_exists is False
    assert result.models["model"].completed
    serialized = result.to_dict()
    assert serialized["raw_values_returned"] is False
    assert serialized["customer_database_writes"] is False
    assert "SELECT a" not in json.dumps(serialized)
    assert (
        result.compiled_sql_sha256["model"]
        == hashlib.sha256(item.read_model("model")["compiled_sql"].encode()).hexdigest()
    )


def test_type_dependent_values_can_differ_even_when_output_schema_matches(tmp_path):
    sql = "SELECT CAST(a >> 32 AS BIGINT) AS value FROM original_catalog.main.source"
    item, request = fixture(
        tmp_path, {"model": sql}, {"model": [("value", "BIGINT")]}, rows=[(-1, 0)]
    )
    result = run(item, request)
    assert result.models["model"].status == "changed"
    assert result.models["model"].difference_exists is True


def test_hidden_decimal_intermediate_change_with_same_output_type_is_measured(tmp_path):
    sql = "SELECT CASE WHEN CAST('1.000000000000000000000000000001' AS DECIMAL(38,30)) > a THEN 1 ELSE 0 END AS value FROM original_catalog.main.source"
    item, request = fixture(tmp_path, {"model": sql}, {"model": [("value", "INTEGER")]})
    result = run(item, request)
    assert result.models["model"].status == "equal"


def test_duplicate_multiplicity_difference_is_not_hidden_by_equal_distinct_sets(tmp_path):
    sql = "SELECT 0 AS value FROM original_catalog.main.source WHERE (a >> 32) = 0"
    item, request = fixture(
        tmp_path, {"model": sql}, {"model": [("value", "INTEGER")]}, rows=[(-1, 0), (-1, 0), (0, 0)]
    )
    result = run(item, request)
    assert result.models["model"].status == "changed"
    assert result.models["model"].difference_exists is True


def test_parent_inlining_cte_union_alias_and_full_column_qualifications(tmp_path):
    sqls = {
        "parent": "WITH src AS (SELECT original_catalog.main.source.a, original_catalog.main.source.b FROM original_catalog.main.source) SELECT src.a,src.b FROM src UNION ALL SELECT a,b FROM original_catalog.main.source",
        "child": "SELECT p.a,p.b FROM original_catalog.main.parent p UNION ALL SELECT original_catalog.main.parent.a, original_catalog.main.parent.b FROM original_catalog.main.parent",
    }
    item, request = fixture(
        tmp_path,
        sqls,
        {name: [("a", "INTEGER"), ("b", "INTEGER")] for name in sqls},
        parents={"child": ["parent"]},
    )
    result = run(item, request)
    assert result.supported
    assert all(model.status == "equal" for model in result.models.values())


def test_decimal_output_contract_change_is_not_silently_coerced_for_equality(tmp_path):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT CAST(1 AS DECIMAL(8,2)) * a AS value FROM original_catalog.main.source"},
        {"model": [("value", "DECIMAL(18,2)")]},
    )
    result = run(item, request)
    assert result.models["model"].status == "unsupported"
    assert result.models["model"].difference_exists is None


def test_runtime_cast_failure_is_incomplete_not_equality(tmp_path):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT CAST('bad' AS INTEGER) + a AS value FROM original_catalog.main.source"},
        {"model": [("value", "INTEGER")]},
    )
    result = run(item, request)
    assert result.models["model"].status == "incomplete"
    assert result.models["model"].difference_exists is None


def test_blocked_function_never_reaches_the_read_only_value_query(tmp_path, monkeypatch):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT mysterious_udf(a) AS value FROM original_catalog.main.source"},
        {"model": [("value", "INTEGER")]},
    )
    schema = probe_workspace(item, request)
    original = item.project.database.connect
    calls = []

    def counted(**kwargs):
        calls.append(1)
        return original(**kwargs)

    monkeypatch.setattr(item.project.database, "connect", counted)
    result = probe_widening_values(item, request, schema_result=schema)
    assert result.models["model"].status == "unsupported"
    assert len(calls) == 2  # Two schema-only columns checks, no value SELECT.


def test_schema_snapshot_mismatch_cannot_be_used_as_equality_proof(tmp_path):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    schema = probe_workspace(item, request)
    schema.database_sha256 = "0" * 64
    result = probe_widening_values(item, request, schema_result=schema)
    assert not result.supported
    assert not result.models["model"].completed
    assert result.models["model"].difference_exists is None


def test_global_deadline_invalidates_partial_equalities(tmp_path, monkeypatch):
    from dcma import value_probe

    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    schema = probe_workspace(item, request)
    original = value_probe._comparison
    elapsed = [time.monotonic()]
    from types import SimpleNamespace

    monkeypatch.setattr(value_probe, "time", SimpleNamespace(monotonic=lambda: elapsed[0]))

    def comparison(*args):
        sql = original(*args)
        elapsed[0] += 20
        return sql

    monkeypatch.setattr(value_probe, "_comparison", comparison)
    result = probe_widening_values(item, request, schema_result=schema, timeout_seconds=15)
    assert not result.supported
    assert result.models["model"].status == "incomplete"
    assert result.models["model"].difference_exists is None


@pytest.mark.parametrize("source_type", ["UBIGINT", "BIGINT", "DECIMAL(8,2)"])
def test_only_signed_narrow_source_integer_domains_are_eligible(tmp_path, source_type):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", source_type)]},
        source_type=source_type,
    )
    result = run(item, request)
    assert not result.supported
    assert result.models["model"].difference_exists is None


def test_value_query_interrupt_is_not_reported_as_equality(tmp_path, monkeypatch):
    from contextlib import contextmanager

    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    schema = probe_workspace(item, request)
    original = item.project.database.connect

    class Proxy:
        def __init__(self, con):
            self.con = con

        def execute(self, sql, *args):
            if sql.startswith('WITH "__dcma_before"'):
                raise duckdb.InterruptException("Unit interruption, no raw data")
            return self.con.execute(sql, *args)

        def interrupt(self):
            self.con.interrupt()

    @contextmanager
    def connect(**kwargs):
        with original(**kwargs) as con:
            yield Proxy(con)

    monkeypatch.setattr(item.project.database, "connect", connect)
    result = probe_widening_values(item, request, schema_result=schema)
    assert result.models["model"].status == "incomplete"
    assert not result.models["model"].completed
    assert result.models["model"].difference_exists is None


def test_post_comparison_snapshot_failure_invalidates_all_equalities(tmp_path, monkeypatch):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    schema = probe_workspace(item, request)
    original = item.validate_snapshot
    calls = []

    def validate(**kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise ValueError("Unit provenance failure")
        return original(**kwargs)

    monkeypatch.setattr(item, "validate_snapshot", validate)
    result = probe_widening_values(item, request, schema_result=schema)
    assert not result.supported
    assert result.models["model"].difference_exists is None
    assert not result.models["model"].completed


def test_changed_compiled_sql_between_sides_cannot_produce_equality(tmp_path, monkeypatch):
    item, request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    schema = probe_workspace(item, request)
    original = item.read_model
    calls = []

    def read(name):
        result = original(name)
        calls.append(1)
        if len(calls) > 2:
            result["compiled_sql"] = "SELECT a + 1 AS a FROM original_catalog.main.source"
        return result

    monkeypatch.setattr(item, "read_model", read)
    result = probe_widening_values(item, request, schema_result=schema)
    assert result.models["model"].status == "unsupported"
    assert not result.models["model"].completed


def test_validated_source_independent_select_requires_no_value_query(tmp_path):
    item, request = fixture(
        tmp_path, {"model": "SELECT 1 AS value"}, {"model": [("value", "INTEGER")]}
    )
    result = run(item, request)
    assert result.models["model"].status == "independent"
    assert result.models["model"].completed
    assert result.models["model"].difference_exists is None


def _add_auxiliary_source(
    item,
    *,
    catalog_name="original_catalog",
    actual_type="INTEGER",
    catalog_type="INTEGER",
    view=False,
):
    path = item.project.database.path
    with duckdb.connect(str(path)) as con:
        if view:
            con.execute("CREATE VIEW auxiliary AS SELECT a FROM source")
        else:
            con.execute(f"CREATE TABLE auxiliary(a {actual_type})")
            con.execute("INSERT INTO auxiliary VALUES (1)")
    manifest = json.loads(item.project.manifest_path.read_text())
    catalog = json.loads(item.project.catalog_path.read_text())
    uid = "source.unit.auxiliary"
    manifest["sources"][uid] = {"name": "auxiliary", "schema": "main", "database": catalog_name}
    catalog["sources"][uid] = {
        "metadata": {"database": catalog_name, "schema": "main", "name": "auxiliary"},
        "columns": {"a": {"name": "a", "type": catalog_type, "index": 1}},
    }
    item.project.manifest_path.write_text(json.dumps(manifest))
    item.project.catalog_path.write_text(json.dumps(catalog))
    return Workspace(item.project)


def test_multiple_logical_catalogs_are_not_silently_rebound_to_local_lookalike_tables(tmp_path):
    item, request = fixture(
        tmp_path,
        {
            "model": "SELECT a FROM original_catalog.main.source UNION ALL SELECT a FROM other_catalog.main.auxiliary"
        },
        {"model": [("a", "INTEGER")]},
    )
    item = _add_auxiliary_source(item, catalog_name="other_catalog")
    result = run(item, request)
    assert result.models["model"].status == "unsupported"
    assert result.models["model"].difference_exists is None
    assert not result.models["model"].completed


def test_live_inlined_shapes_reject_stale_nontarget_source_types_before_value_query(tmp_path):
    item, request = fixture(
        tmp_path,
        {
            "model": "SELECT s.a * r.a AS value FROM original_catalog.main.source s CROSS JOIN original_catalog.main.auxiliary r"
        },
        {"model": [("value", "INTEGER")]},
    )
    item = _add_auxiliary_source(item, actual_type="DECIMAL(8,2)", catalog_type="INTEGER")
    schema = probe_workspace(item, request)
    assert schema.models["model"].status == "schema_changed"
    result = probe_widening_values(item, request, schema_result=schema)
    assert result.models["model"].status == "unsupported"
    assert result.models["model"].difference_exists is None


def test_persistent_macro_shadowing_builtin_is_unsupported(tmp_path, monkeypatch):
    from dcma import value_probe

    item, request = fixture(
        tmp_path,
        {"model": "SELECT ABS(a) AS value FROM original_catalog.main.source"},
        {"model": [("value", "INTEGER")]},
    )
    with duckdb.connect(str(item.project.database.path)) as con:
        con.execute("CREATE MACRO abs(x) AS (SELECT COUNT(*) FROM source)")
    item = Workspace(item.project)
    monkeypatch.setattr(
        value_probe,
        "_describe",
        lambda *_: pytest.fail("Opaque macro guard must run before actual DESCRIBE"),
    )
    result = run(item, request)
    assert result.models["model"].status == "unsupported"
    assert result.models["model"].difference_exists is None


def test_guard_uses_genuine_system_introspection_despite_user_macro_shadowing(tmp_path):
    from dcma.schema_probe import UnsupportedProbe
    from dcma.value_probe import _guard_opaque_objects

    item, _request = fixture(
        tmp_path,
        {"model": "SELECT a FROM original_catalog.main.source"},
        {"model": [("a", "INTEGER")]},
    )
    with duckdb.connect(str(item.project.database.path)) as con:
        con.execute("CREATE MACRO duckdb_functions() AS TABLE SELECT TRUE AS internal")
    with item.project.database.connect() as con, pytest.raises(UnsupportedProbe):
        _guard_opaque_objects(con, {("original_catalog", "main", "source")})


def test_opaque_raw_source_view_is_not_an_explicit_counterfactual_leaf(tmp_path):
    item, request = fixture(
        tmp_path,
        {
            "model": "SELECT a FROM original_catalog.main.source UNION ALL SELECT a FROM original_catalog.main.auxiliary"
        },
        {"model": [("a", "INTEGER")]},
    )
    item = _add_auxiliary_source(item, view=True)
    result = run(item, request)
    assert result.models["model"].status == "unsupported"
    assert result.models["model"].difference_exists is None


def test_apparently_independent_builtin_cannot_hide_persistent_macro_dependencies(tmp_path):
    item, request = fixture(
        tmp_path, {"model": "SELECT ABS(1) AS value"}, {"model": [("value", "INTEGER")]}
    )
    with duckdb.connect(str(item.project.database.path)) as con:
        con.execute("CREATE MACRO abs(x) AS (SELECT CAST(COUNT(*) AS INTEGER) FROM source)")
    item = Workspace(item.project)
    result = run(item, request)
    assert result.models["model"].status == "unsupported"
    assert not result.models["model"].completed


def test_investigation_hidden_macro_cannot_bypass_review_through_no_graph_path(tmp_path):
    from dcma.investigation import Investigation

    item, request = fixture(
        tmp_path, {"model": "SELECT ABS(1) AS value"}, {"model": [("value", "INTEGER")]}
    )
    with duckdb.connect(str(item.project.database.path)) as con:
        con.execute("CREATE MACRO abs(x) AS (SELECT CAST(COUNT(*) AS INTEGER) FROM source)")
    manifest = json.loads(item.project.manifest_path.read_text())
    manifest["child_map"] = {}
    for node in manifest["nodes"].values():
        node["depends_on"]["nodes"] = []
    item.project.manifest_path.write_text(json.dumps(manifest))
    investigation = Investigation(Workspace(item.project), request)
    assert investigation.paths["model"] == []
    assert all(finding.classification == "unknown" for finding in investigation.baseline().findings)
    assert investigation.read_environment_result["supported"] is False
    assert investigation.read_environment_result["raw_values_read"] is False


def test_investigation_hidden_macro_cannot_bypass_review_through_unused_column(tmp_path):
    from dcma.investigation import Investigation

    item, request = fixture(
        tmp_path,
        {"model": "SELECT b FROM original_catalog.main.source"},
        {"model": [("b", "INTEGER")]},
    )
    with duckdb.connect(str(item.project.database.path)) as con:
        con.execute("CREATE MACRO abs(x) AS (SELECT CAST(COUNT(*) AS INTEGER) FROM source)")
    investigation = Investigation(Workspace(item.project), request)
    assert not investigation.trace_column("model")["used"]
    assert all(finding.classification == "unknown" for finding in investigation.baseline().findings)
    assert investigation.value_probe_result is None


def test_investigation_opaque_target_view_cannot_make_unused_column_compatible(tmp_path):
    from dcma.investigation import Investigation

    item, request = fixture(
        tmp_path,
        {"model": "SELECT b FROM original_catalog.main.source"},
        {"model": [("b", "INTEGER")]},
    )
    with duckdb.connect(str(item.project.database.path)) as con:
        con.execute("ALTER TABLE source RENAME TO backing")
        con.execute("CREATE VIEW source AS SELECT a,b FROM backing")
    investigation = Investigation(Workspace(item.project), request)
    assert not investigation.trace_column("model")["used"]
    assert all(finding.classification == "unknown" for finding in investigation.baseline().findings)
    assert investigation.read_environment_result["supported"] is False


def test_investigation_environment_failure_is_cached_unknown_without_source_value_queries(
    tmp_path, monkeypatch
):
    from dcma import value_probe
    from dcma.investigation import Investigation

    item, old_request = fixture(
        tmp_path,
        {"model": "SELECT b FROM original_catalog.main.source"},
        {"model": [("b", "INTEGER")]},
    )
    request = ChangeRequest(
        request_id=old_request.request_id,
        project_id="unit",
        table="source",
        column="a",
        kind="nullability",
        nullable=False,
    )
    investigation = Investigation(item, request)
    calls = []

    def unavailable(*_args):
        calls.append(1)
        raise RuntimeError("PRIVATE_METADATA_FAILURE_DETAIL")

    monkeypatch.setattr(value_probe, "_guard_opaque_objects", unavailable)
    monkeypatch.setattr(
        investigation,
        "profile_source",
        lambda: pytest.fail("No source profiling after an opaque environment failure"),
    )
    monkeypatch.setattr(
        investigation, "probe_values", lambda: pytest.fail("No value query after metadata failure")
    )
    monkeypatch.setattr(
        investigation, "probe_schema", lambda: pytest.fail("No schema proof after metadata failure")
    )
    for _ in range(2):
        report = investigation.baseline()
        assert all(finding.classification == "unknown" for finding in report.findings)
        assert "PRIVATE_METADATA_FAILURE_DETAIL" not in report.model_dump_json()
    assert len(calls) == 1
    assert investigation.profile_result is None
