"""Schema-only unit fixtures; no benchmark records, gold labels or database rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import sqlglot
from sqlglot import exp

from dcma.contracts import ChangeRequest
from dcma.schema_probe import probe_workspace, safe_literal_series_table, safe_static_unpivot


def workspace(sqls, outputs, *, parents=None, source_columns=None):
    source_columns = source_columns or [("a", "INTEGER"), ("b", "INTEGER")]
    parents = parents or {}
    source_uid = "source.unit.source"
    models = {name: f"model.unit.{name}" for name in sqls}
    source = {"name": "source", "schema": "main", "database": "unit"}
    nodes = {
        uid: {
            "name": name,
            "schema": "main",
            "database": "unit",
            "alias": name,
            "depends_on": {"nodes": [models[parent] for parent in parents.get(name, [])]},
        }
        for name, uid in models.items()
    }

    def catalog(name, columns):
        return {
            "metadata": {"database": "unit", "schema": "main", "name": name},
            "columns": {
                column: {"name": column, "type": kind, "index": i + 1}
                for i, (column, kind) in enumerate(columns)
            },
        }

    return SimpleNamespace(
        project=SimpleNamespace(
            project_id="unit", dialect="duckdb", database=SimpleNamespace(kind="duckdb")
        ),
        manifest_hash="a" * 64,
        catalog_hash="b" * 64,
        database_hash="c" * 64,
        models=models,
        sources={source_uid: source},
        nodes=nodes,
        catalog={
            "sources": {source_uid: catalog("source", source_columns)},
            "nodes": {uid: catalog(name, outputs[name]) for name, uid in models.items()},
        },
        source=lambda _request: (source_uid, source),
        read_model=lambda name: {"compiled_sql": sqls[name]},
    )


def request(**change):
    return ChangeRequest(
        request_id="probe-unit",
        project_id="unit",
        table="source",
        column="a",
        **(change or {"kind": "rename", "new_name": "new_a"}),
    )


def test_unused_explicit_projection_still_has_to_bind_and_blocks_child():
    item = workspace(
        {
            "parent": "SELECT b FROM (SELECT a, b FROM unit.main.source) s",
            "child": "SELECT b FROM unit.main.parent",
        },
        {"parent": [("b", "INTEGER")], "child": [("b", "INTEGER")]},
        parents={"child": ["parent"]},
    )
    result = probe_workspace(item, request())
    assert result.supported
    assert result.models["parent"].status == "binding_failure"
    assert result.models["parent"].build_failed is True
    assert result.models["child"].status == "blocked"
    assert result.models["child"].build_failed is True


def test_numeric_to_text_binding_failure_requires_valid_baseline():
    item = workspace(
        {"model": "SELECT a + 1 AS value FROM unit.main.source"}, {"model": [("value", "INTEGER")]}
    )
    result = probe_workspace(item, request(kind="type", new_type="VARCHAR"))
    assert result.models["model"].status == "binding_failure"
    assert result.models["model"].before_schema[0].type == "INT"


def test_output_schema_changes_do_not_imply_failed_parent_or_block_child():
    item = workspace(
        {
            "parent": "SELECT a FROM source",
            "child": "SELECT CAST(a AS INTEGER) AS narrowed FROM parent",
        },
        {"parent": [("a", "INTEGER")], "child": [("narrowed", "INTEGER")]},
        parents={"child": ["parent"]},
    )
    result = probe_workspace(item, request(kind="type", new_type="BIGINT"))
    assert result.models["parent"].status == "schema_changed"
    assert not result.models["parent"].build_failed
    assert result.models["child"].status == "schema_unchanged"
    assert not result.models["child"].build_failed
    assert result.models["parent"].output_changes[0]["after"]["type"] == "BIGINT"


def test_integer_widening_can_change_downstream_decimal_precision():
    item = workspace(
        {"model": "SELECT amount * a AS value FROM unit.main.source"},
        {"model": [("value", "DECIMAL(18,2)")]},
        source_columns=[("a", "INTEGER"), ("amount", "DECIMAL(8,2)")],
    )
    probe = probe_workspace(item, request(kind="type", new_type="BIGINT")).models["model"]
    assert probe.status == "schema_changed"
    assert probe.before_schema[0].type == "DECIMAL(18, 2)"
    assert probe.after_schema[0].type == "DECIMAL(27, 2)"
    assert not probe.build_failed


@pytest.mark.parametrize("sql", ["SELECT missing FROM source", "SELECT a FROM source"])
def test_baseline_binding_or_catalog_drift_is_not_proposed_breakage(sql):
    item = workspace({"model": sql}, {"model": [("wrong_output", "VARCHAR")]})
    probe = probe_workspace(item, request()).models["model"]
    assert probe.status == "baseline_invalid"
    assert not probe.build_failed


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM source",
        "SELECT a INTO copy FROM source",
        "SELECT 1; DROP TABLE source",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM '/etc/passwd'",
        "SELECT * FROM information_schema.tables",
        "SELECT * FROM unregistered",
        "SELECT query('SELECT 1')",
        "SELECT getenv('SECRET')",
        "SELECT current_setting('threads')",
        "SELECT mysterious_udf(a) FROM source",
        "SELECT $1 FROM source",
        "WITH RECURSIVE t AS (SELECT 1 AS a UNION ALL SELECT a+1 FROM t) SELECT a FROM t",
        "SELECT s.a FROM source s NATURAL JOIN source t",
        "SELECT * FROM source PIVOT (SUM(b) FOR a IN (1, 2))",
        "SELECT COLUMNS('^a') FROM source",
        "WITH d AS (DELETE FROM source RETURNING *) SELECT * FROM d",
    ],
)
def test_unsafe_or_unsupported_sql_never_reaches_customer_or_external_capabilities(sql):
    item = workspace({"model": sql}, {"model": [("a", "INTEGER")]})
    result = probe_workspace(item, request())
    assert result.models["model"].status == "unsupported"
    assert result.models["model"].build_failed is False


def test_union_with_registered_relations_and_aliases_is_supported():
    item = workspace(
        {
            "model": "WITH c AS (SELECT s.a FROM unit.main.source s) SELECT a FROM c UNION ALL SELECT a FROM source"
        },
        {"model": [("a", "INTEGER")]},
    )
    result = probe_workspace(item, request(kind="type", new_type="BIGINT"))
    assert result.models["model"].status == "schema_changed"


def test_allowlisted_pure_scalar_date_string_and_regex_functions_bind():
    item = workspace(
        {
            "model": "SELECT STRFTIME(DATE '2020-01-01', '%Y') AS formatted, STRPTIME('2020-01-01', '%Y-%m-%d') AS parsed, REGEXP_MATCHES('abc', 'a') AS matched, REPLACE('abc', 'a', 'b') AS replaced, SPLIT_PART('a|b', '|', 1) AS part FROM source"
        },
        {
            "model": [
                ("formatted", "VARCHAR"),
                ("parsed", "TIMESTAMP"),
                ("matched", "BOOLEAN"),
                ("replaced", "VARCHAR"),
                ("part", "VARCHAR"),
            ]
        },
    )
    assert (
        probe_workspace(item, request(kind="type", new_type="INTEGER")).models["model"].status
        == "schema_unchanged"
    )


def test_source_nullability_does_not_claim_value_or_constraint_proof():
    item = workspace({"model": "SELECT a FROM source"}, {"model": [("a", "INTEGER")]})
    result = probe_workspace(item, request(kind="nullability", nullable=False))
    assert result.models["model"].status == "schema_unchanged"
    assert "constraints and behavior remain unverified" in result.models["model"].reason
    assert result.metadata_only is True
    assert result.to_dict()["models"]["model"]["before_schema"] == [{"name": "a", "type": "INT"}]


@pytest.mark.parametrize(
    "new_type",
    [
        "INTEGER); COPY source TO '/tmp/leak'; --",
        "STRUCT(a INTEGER)",
        "DECIMAL(39,0)",
        "DECIMAL(4,5)",
    ],
)
def test_unvalidated_source_types_are_unsupported(new_type):
    item = workspace({"model": "SELECT a FROM source"}, {"model": [("a", "INTEGER")]})
    result = probe_workspace(item, request(kind="type", new_type=new_type))
    assert not result.supported
    assert result.models["model"].status == "unsupported"


def test_unregistered_model_parent_edge_is_not_silently_normalized():
    item = workspace(
        {"parent": "SELECT a FROM source", "child": "SELECT a FROM parent"},
        {"parent": [("a", "INTEGER")], "child": [("a", "INTEGER")]},
    )
    assert probe_workspace(item, request()).models["child"].status == "unsupported"


@pytest.mark.parametrize("timeout", [True, 0, float("nan"), 31])
def test_invalid_budget_rejected_before_private_database_creation(timeout):
    item = workspace({"model": "SELECT a FROM source"}, {"model": [("a", "INTEGER")]})
    with pytest.raises(ValueError):
        probe_workspace(item, request(), timeout_seconds=timeout)


def test_unsigned_to_signed_with_shielded_output_is_not_a_conversion_safety_proof():
    item = workspace(
        {"model": "SELECT CAST(a AS INTEGER) AS value FROM source"},
        {"model": [("value", "INTEGER")]},
        source_columns=[("a", "UBIGINT")],
    )
    result = probe_workspace(item, request(kind="type", new_type="BIGINT"))
    assert result.models["model"].status == "schema_unchanged"
    assert "values, constraints and behavior remain unverified" in result.models["model"].reason
    assert any("cast feasibility" in limitation for limitation in result.limitations)


def test_deadline_during_final_describe_invalidates_partial_proof(monkeypatch):
    from dcma import schema_probe

    item = workspace({"model": "SELECT a FROM source"}, {"model": [("a", "INTEGER")]})
    elapsed = [0]
    monkeypatch.setattr(schema_probe, "time", SimpleNamespace(monotonic=lambda: elapsed[0]))
    original = schema_probe._describe
    calls = []

    def describe(*args):
        columns = original(*args)
        calls.append(1)
        if len(calls) == 2:
            elapsed[0] = 6
        return columns

    monkeypatch.setattr(schema_probe, "_describe", describe)
    result = probe_workspace(item, request(kind="type", new_type="BIGINT"), timeout_seconds=5)
    assert not result.supported
    assert result.models["model"].status == "unsupported"
    assert not result.models["model"].build_failed
    assert result.models["model"].output_changes == []


@pytest.mark.parametrize(
    "arguments",
    ["0, 29219", "0, 99999", "0, 100000, 2", "5, 1, -1", "-100, 100, 2", "5, 1"],
)
def test_only_bounded_literal_integer_series_is_source_independent(arguments):
    tree = sqlglot.parse_one(
        f"SELECT * FROM GENERATE_SERIES({arguments}) AS sequence(day)", read="duckdb"
    )
    assert safe_literal_series_table(next(tree.find_all(exp.Table)))


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM GENERATE_SERIES(0, 100000)",
        "SELECT * FROM GENERATE_SERIES(0, 10000000000)",
        "SELECT * FROM GENERATE_SERIES(0, 10, 0)",
        "SELECT * FROM GENERATE_SERIES(a, 10)",
        "SELECT * FROM GENERATE_SERIES(0, a)",
        "SELECT * FROM GENERATE_SERIES(0, 10, a)",
        "SELECT * FROM GENERATE_SERIES(0, 1 + 2)",
        "SELECT * FROM GENERATE_SERIES(0.0, 10)",
        "SELECT * FROM GENERATE_SERIES(0, 10) WITH ORDINALITY",
        "SELECT * FROM GENERATE_SERIES(0, 10) AS t(a,b)",
        "SELECT * FROM RANGE(0, 10)",
        "SELECT * FROM read_csv('/etc/passwd')",
        "SELECT * FROM GENERATE_SERIES(DATE '2020-01-01', DATE '2020-02-01', INTERVAL 1 DAY)",
    ],
)
def test_nonliteral_large_extra_or_external_series_shapes_are_rejected(sql):
    tree = sqlglot.parse_one(sql, read="duckdb")
    assert not safe_literal_series_table(next(tree.find_all(exp.Table)))
    item = workspace({"model": sql}, {"model": [("a", "INTEGER")]})
    assert probe_workspace(item, request()).models["model"].status == "unsupported"


def test_anonymous_function_cannot_spoof_literal_series_class():
    table = exp.Table(
        this=exp.Anonymous(
            this="GENERATE_SERIES", expressions=[exp.Literal.number(0), exp.Literal.number(10)]
        )
    )
    assert not safe_literal_series_table(table)


def test_literal_series_aliased_column_binds_without_registered_relation_or_data():
    item = workspace(
        {"model": "SELECT day FROM GENERATE_SERIES(0, 29219) AS SEQUENCE(day)"},
        {"model": [("day", "BIGINT")]},
    )
    result = probe_workspace(item, request())
    assert result.supported
    assert result.models["model"].status == "schema_unchanged"
    assert not result.models["model"].build_failed


@pytest.mark.parametrize(
    "sql, columns",
    [
        (
            "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 5) SELECT n FROM t",
            [("n", "INTEGER")],
        ),
        (
            "WITH RECURSIVE t AS (SELECT DATE '2020-01-01' AS d UNION ALL SELECT d + INTERVAL '1' MONTH FROM t WHERE d < DATE '2021-01-01') SELECT d FROM t",
            [("d", "DATE")],
        ),
    ],
)
def test_narrow_source_independent_recursive_literal_generators_bind_schema_only(sql, columns):
    item = workspace({"model": sql}, {"model": columns})
    result = probe_workspace(item, request())
    assert result.models["model"].status == "schema_unchanged"
    assert not result.models["model"].build_failed


@pytest.mark.parametrize(
    "sql",
    [
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT 'bad' FROM t WHERE n < 5) SELECT n FROM t",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT CAST(n AS VARCHAR) FROM t WHERE n < 5) SELECT n FROM t",
        "WITH RECURSIVE t(n) AS (SELECT a FROM source UNION ALL SELECT n + 1 FROM t WHERE n < 5) SELECT n FROM t",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n < 1000000000) SELECT n FROM t",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 0 FROM t WHERE n < 5) SELECT n FROM t",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t WHERE n > 5) SELECT n FROM t",
        "WITH RECURSIVE t(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM t JOIN read_csv('/etc/passwd') r ON TRUE WHERE n < 5) SELECT n FROM t",
    ],
)
def test_general_recursive_types_sources_or_unbounded_steps_remain_unsupported(sql):
    item = workspace({"model": sql}, {"model": [("n", "INTEGER")]})
    result = probe_workspace(item, request())
    assert result.models["model"].status == "unsupported"
    assert not result.models["model"].build_failed


def test_original_mrr_literal_date_spine_can_be_described_without_running_rows():
    from dcma.workspace import Project, Workspace

    item = Workspace(Project.benchmark("mrr001"))
    before = item.database_hash
    result = probe_workspace(
        item,
        ChangeRequest(
            request_id="original-recursive-schema-test",
            project_id="mrr001",
            table="subscription_periods",
            column="customer_id",
            kind="rename",
            new_name="customer_key",
        ),
    )
    assert result.models["util_months"].status == "schema_unchanged"
    assert result.models["customer_revenue_by_month"].status == "binding_failure"
    assert result.models["customer_churn_month"].status == "blocked"
    assert item.project.database.fingerprint({}) == before


def test_supported_scalar_type_canonicalization_is_idempotent():
    from dcma.schema_probe import _SCALARS, _type

    for scalar in _SCALARS | {"TIMESTAMP WITH TIME ZONE", "TIME WITH TIME ZONE", "DECIMAL(18,2)"}:
        assert _type(_type(scalar)) == _type(scalar), scalar


def test_sum_integer_hugeint_output_catalog_binds_without_global_abort():
    item = workspace(
        {"model": "SELECT SUM(a) AS total FROM source"}, {"model": [("total", "HUGEINT")]}
    )
    result = probe_workspace(item, request(kind="type", new_type="BIGINT"))
    assert result.supported
    assert result.models["model"].status == "schema_unchanged"
    assert result.models["model"].before_schema[0].type == "INT128"
    assert result.models["model"].after_schema[0].type == "INT128"


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT name, value FROM source UNPIVOT (value FOR name IN (a,b))",
        "SELECT u.name, u.value FROM source s UNPIVOT (value FOR name IN (a,b)) u",
        "WITH src AS (SELECT * FROM source) SELECT name,value FROM src UNPIVOT (value FOR name IN (a,b))",
        "SELECT name,value FROM (SELECT a,b FROM source) src UNPIVOT (value FOR name IN (a,b))",
        "UNPIVOT source ON a,b INTO NAME name VALUE value",
    ],
)
def test_static_single_value_unpivot_rename_binding_failure_across_registered_scopes(sql):
    item = workspace({"model": sql}, {"model": [("name", "VARCHAR"), ("value", "INTEGER")]})
    result = probe_workspace(item, request())
    assert result.supported
    assert result.models["model"].status == "binding_failure", result.models["model"]
    assert result.models["model"].build_failed


def test_static_unpivot_unused_passthrough_rename_does_not_change_selected_schema():
    item = workspace(
        {"model": "SELECT name,value FROM source UNPIVOT (value FOR name IN (a,b))"},
        {"model": [("name", "VARCHAR"), ("value", "INTEGER")]},
        source_columns=[("a", "INTEGER"), ("b", "INTEGER"), ("spare", "VARCHAR")],
    )
    change = request().model_copy(update={"column": "spare", "new_name": "new_spare"})
    assert probe_workspace(item, change).models["model"].status == "schema_unchanged"


def test_static_unpivot_numeric_common_type_changes_are_output_contract_not_build_failure():
    item = workspace(
        {"model": "SELECT name,value FROM source UNPIVOT (value FOR name IN (a,b))"},
        {"model": [("name", "VARCHAR"), ("value", "DECIMAL(12,2)")]},
        source_columns=[("a", "INTEGER"), ("b", "DECIMAL(8,2)")],
    )
    result = probe_workspace(item, request(kind="type", new_type="BIGINT"))
    assert result.models["model"].status == "schema_changed"
    assert not result.models["model"].build_failed
    assert result.models["model"].after_schema[1].type == "DECIMAL(21, 2)"


@pytest.mark.parametrize("nulls", ["", " INCLUDE NULLS", " EXCLUDE NULLS"])
def test_static_unpivot_null_handling_is_metadata_only(nulls):
    sql = f"SELECT name,value FROM source UNPIVOT{nulls} (value FOR name IN (a AS 'first',b AS 'second'))"
    item = workspace({"model": sql}, {"model": [("name", "VARCHAR"), ("value", "INTEGER")]})
    result = probe_workspace(item, request(kind="nullability", nullable=True))
    assert result.models["model"].status == "schema_unchanged"
    assert any("NULL behavior" in limitation for limitation in result.limitations)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM source PIVOT (SUM(b) FOR a IN (1,2))",
        "SELECT * FROM source UNPIVOT ((v1,v2) FOR name IN ((a,b)))",
        "UNPIVOT source ON COLUMNS(*) INTO NAME name VALUE value",
        "UNPIVOT source ON COLUMNS(* EXCLUDE a) INTO NAME name VALUE value",
        "UNPIVOT source ON a+b INTO NAME name VALUE value",
        "SELECT * FROM source UNPIVOT (value FOR name IN (a,a))",
        "SELECT * FROM source UNPIVOT (value FOR name IN (missing))",
        "SELECT * FROM source UNPIVOT (value FOR value IN (a,b))",
        "SELECT * FROM source UNPIVOT (value FOR name IN (a AS 'same',b AS 'same'))",
        "SELECT * FROM read_csv('/etc/passwd') UNPIVOT (value FOR name IN (a,b))",
    ],
)
def test_unpivot_dynamic_ambiguous_multi_output_or_external_forms_remain_unsupported(sql):
    item = workspace({"model": sql}, {"model": [("name", "VARCHAR"), ("value", "INTEGER")]})
    result = probe_workspace(item, request())
    assert result.models["model"].status == "unsupported"
    assert not result.models["model"].build_failed


def test_unpivot_helper_qualified_inputs_must_match_underlying_alias():
    tree = sqlglot.parse_one(
        "SELECT u.value FROM source s UNPIVOT (value FOR name IN (s.a,s.b)) u", read="duckdb"
    )
    pivot = next(tree.find_all(exp.Pivot))
    assert safe_static_unpivot(pivot, {"a", "b"})
    pivot.args["fields"][0].expressions[0].set("table", exp.to_identifier("other"))
    assert not safe_static_unpivot(pivot, {"a", "b"})
