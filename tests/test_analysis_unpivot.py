"""Generic SQL-only lineage fixtures; no benchmark records or database rows."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlglot import exp

from dcma.analysis import ColumnAnalyzer, UnsupportedSQL
from dcma.contracts import ChangeRequest


@pytest.fixture(autouse=True)
def no_sql_execution(monkeypatch):
    monkeypatch.setattr(
        "dcma.schema_probe.duckdb.connect",
        lambda *a, **k: pytest.fail("Static lineage must not open or execute a database"),
    )


def analyzer(
    sql, column="a", *, parent=None, parent_columns=None, dialect="duckdb", extra_source_schemas=()
):
    sqls = {"result": sql}
    if parent is not None:
        sqls["parent"] = parent
    models = {name: "model.unit." + name for name in sqls}
    schema = {"source": {"id": "INTEGER", "a": "INTEGER", "b": "INTEGER", "c": "INTEGER"}}
    if parent is not None:
        schema["parent"] = parent_columns or {"id": "INTEGER", "a": "INTEGER"}
    sources = {
        "source.unit." + namespace: {
            "name": "source",
            "identifier": "source",
            "schema": namespace,
            "database": "unit",
        }
        for namespace in ("main", *extra_source_schemas)
    }
    nodes = {
        uid: {"name": name, "alias": name, "schema": "main", "database": "unit"}
        for name, uid in models.items()
    }
    catalog = {
        group: {
            uid: {"metadata": {"database": "unit", "schema": node["schema"], "name": node["name"]}}
            for uid, node in values.items()
        }
        for group, values in (("sources", sources), ("nodes", nodes))
    }
    item = SimpleNamespace(
        project=SimpleNamespace(dialect=dialect),
        models=models,
        sources=sources,
        nodes=nodes,
        catalog=catalog,
        schema={
            "unit": {
                "main": schema,
                **{namespace: {"source": schema["source"]} for namespace in extra_source_schemas},
            }
        },
        paths=lambda request: {name: ["source.unit.source", uid] for name, uid in models.items()},
        read_model=lambda name: {"compiled_sql": sqls[name]},
    )
    change = ChangeRequest(
        request_id="static-lineage",
        project_id="unit",
        table="source",
        column=column,
        kind="nullability",
        nullable=True,
    )
    return ColumnAnalyzer(item, change)


@pytest.mark.parametrize("column,used", [("a", True), ("b", True), ("c", False), ("id", False)])
def test_unpivot_value_maps_to_every_static_input(column, used):
    usage = analyzer(
        "SELECT value FROM unit.main.source UNPIVOT (value FOR key IN (a,b))", column
    ).inspect("result")
    assert usage.uncertainty is None
    assert usage.used is used


@pytest.mark.parametrize("projection", ["id", "key", "1 AS constant"])
@pytest.mark.parametrize("column", ["a", "b"])
def test_default_unpivot_null_exclusion_affects_every_output(projection, column):
    usage = analyzer(
        f"SELECT {projection} FROM unit.main.source UNPIVOT (value FOR key IN (a,b))", column
    ).inspect("result")
    assert usage.uncertainty is None and usage.used
    assert any("UNPIVOT" in context for context in usage.contexts)


def test_unpivot_passthrough_maps_to_original_input_without_inventing_numeric_use():
    sql = "SELECT id + 1 AS next_id FROM unit.main.source UNPIVOT (value FOR key IN (a,b))"
    direct = analyzer(sql, "id").inspect("result")
    membership = analyzer(sql, "a").inspect("result")
    unused = analyzer(sql, "c").inspect("result")
    assert direct.used and direct.numeric_operation
    assert membership.used and not membership.numeric_operation
    assert unused.uncertainty is None and not unused.used


def test_arithmetic_on_unpivot_value_tracks_numeric_use_of_all_inputs():
    sql = "SELECT u.value + 1 AS next_value FROM unit.main.source s UNPIVOT (value FOR key IN (a,b)) u"
    for column in ("a", "b"):
        usage = analyzer(sql, column).inspect("result")
        assert usage.uncertainty is None and usage.used and usage.numeric_operation


def test_static_literal_unpivot_labels_do_not_hide_input_dependencies():
    sql = (
        "SELECT key FROM unit.main.source UNPIVOT (value FOR key IN (a AS 'first', b AS 'second'))"
    )
    assert analyzer(sql, "a").inspect("result").used
    assert analyzer(sql, "b").inspect("result").used
    assert not analyzer(sql, "c").inspect("result").used


def test_include_nulls_is_conservatively_dependent_not_certified_value_safe():
    sql = "SELECT id FROM unit.main.source UNPIVOT INCLUDE NULLS (value FOR key IN (a,b))"
    usage = analyzer(sql).inspect("result")
    assert usage.uncertainty is None and usage.used


@pytest.mark.parametrize(
    "sql",
    [
        "WITH cte AS (SELECT id,a,b FROM unit.main.source) SELECT id FROM cte UNPIVOT (value FOR key IN (a,b))",
        "SELECT u.id FROM (SELECT id,a,b FROM unit.main.source) s UNPIVOT (value FOR key IN (a,b)) u",
        "UNPIVOT unit.main.source ON a,b INTO NAME key VALUE value",
    ],
)
def test_static_unpivot_physical_cte_and_subquery_inputs_are_resolved(sql):
    usage = analyzer(sql, "b").inspect("result")
    assert usage.uncertainty is None and usage.used


@pytest.mark.parametrize("projection", ["id", "COUNT(*) AS count_rows"])
def test_registered_unpivot_parent_controls_reach_child_even_without_value_projection(projection):
    item = analyzer(
        f"SELECT {projection} FROM unit.main.parent",
        "a",
        parent="SELECT id,key,value FROM unit.main.source UNPIVOT (value FOR key IN (a,b))",
        parent_columns={"id": "INTEGER", "key": "VARCHAR", "value": "INTEGER"},
    )
    usage = item.inspect("result")
    assert usage.uncertainty is None and usage.used


@pytest.mark.parametrize("projection", ["id", "COUNT(*) AS count_rows"])
def test_distinct_parent_uses_dropped_column_for_child_cardinality(projection):
    item = analyzer(
        f"SELECT {projection} FROM unit.main.parent",
        "a",
        parent="SELECT DISTINCT id,a FROM unit.main.source",
    )
    usage = item.inspect("result")
    assert usage.uncertainty is None and usage.used


def test_distinct_does_not_invent_dependency_on_unselected_source_column():
    usage = analyzer("SELECT DISTINCT id FROM unit.main.source", "a").inspect("result")
    assert usage.uncertainty is None and not usage.used


@pytest.mark.parametrize("column,used", [("a", True), ("c", False)])
def test_distinct_on_retains_unprojected_key_dependency(column, used):
    sql = (
        "WITH dedup AS (SELECT DISTINCT ON (a) id FROM unit.main.source) "
        "SELECT COUNT(*) AS count_rows FROM dedup"
    )
    usage = analyzer(sql, column).inspect("result")
    assert usage.uncertainty is None and usage.used is used
    if used:
        assert any("DISTINCT ON" in context for context in usage.contexts)


@pytest.mark.parametrize(
    "expression,used",
    [
        ("UNNEST(STRING_SPLIT(CAST(a AS VARCHAR), ','))", True),
        ("UNNEST([a,b]) + 1", True),
        ("UNNEST([1,2])", False),
        ("STRING_SPLIT(CAST(a AS VARCHAR), ',')", False),
    ],
)
def test_dropped_unnest_output_still_controls_rows_but_scalar_projection_does_not(expression, used):
    sql = (
        f"WITH expanded AS (SELECT {expression} AS value FROM unit.main.source) "
        "SELECT COUNT(*) AS count_rows FROM expanded"
    )
    usage = analyzer(sql).inspect("result")
    assert usage.uncertainty is None and usage.used is used
    if used:
        assert any("UNNEST" in context for context in usage.contexts)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT UNNEST(a, recursive := true) AS value FROM unit.main.source",
        "SELECT UNNEST(a, max_depth := 2) AS value FROM unit.main.source",
        "SELECT UNNEST(UNNEST(a)) AS value FROM unit.main.source",
        "SELECT x.value FROM unit.main.source, UNNEST([a]) AS x(value)",
    ],
)
def test_unsupported_unnest_shapes_are_unknown_even_when_output_is_dropped(sql):
    usage = analyzer(f"SELECT COUNT(*) AS count_rows FROM ({sql}) expanded").inspect("result")
    assert usage.uncertainty


def test_projection_unnest_semantics_are_not_assumed_for_other_engines():
    sql = (
        "SELECT COUNT(*) AS count_rows FROM "
        "(SELECT UNNEST(a) AS value FROM unit.main.source) expanded"
    )
    assert analyzer(sql, dialect="postgres").inspect("result").uncertainty


def test_unused_unnest_cte_does_not_invent_row_dependency():
    sql = (
        "WITH unused AS (SELECT UNNEST([a,b]) AS value FROM unit.main.source) "
        "SELECT COUNT(*) AS count_rows FROM unit.main.source"
    )
    usage = analyzer(sql).inspect("result")
    assert usage.uncertainty is None and not usage.used


def test_cte_distinct_star_changes_child_cardinality_even_when_key_is_dropped():
    sql = "WITH dedup AS (SELECT DISTINCT * FROM unit.main.source) SELECT id FROM dedup"
    usage = analyzer(sql, "a").inspect("result")
    assert usage.uncertainty is None and usage.used


def test_unused_distinct_cte_does_not_pollute_selected_source_dependencies():
    sql = "WITH unused AS (SELECT DISTINCT id,a FROM unit.main.source) SELECT id FROM unit.main.source"
    usage = analyzer(sql, "a").inspect("result")
    assert usage.uncertainty is None and not usage.used


def test_count_parent_filter_tracks_membership_but_plain_projection_does_not():
    child = "SELECT COUNT(*) AS count_rows FROM unit.main.parent"
    filtered = analyzer(child, parent="SELECT id,a FROM unit.main.source WHERE a > 0").inspect(
        "result"
    )
    plain = analyzer(child, parent="SELECT id,a FROM unit.main.source").inspect("result")
    assert filtered.uncertainty is None and filtered.used
    assert plain.uncertainty is None and not plain.used


@pytest.mark.parametrize("projection", ["id", "COUNT(*) AS count_rows"])
def test_group_by_all_parent_retains_dropped_grouping_dependencies(projection):
    item = analyzer(
        f"SELECT {projection} FROM unit.main.parent",
        parent="SELECT id,a FROM unit.main.source GROUP BY ALL",
    )
    usage = item.inspect("result")
    assert usage.uncertainty is None and usage.used


def test_named_window_ordering_is_not_lost_from_row_number_dependencies():
    sql = (
        "SELECT ROW_NUMBER() OVER ranked AS position FROM unit.main.source "
        "WINDOW ranked AS (ORDER BY a)"
    )
    usage = analyzer(sql).inspect("result")
    assert usage.uncertainty is None and usage.used
    assert any("ORDER BY" in context for context in usage.contexts)


@pytest.mark.parametrize(
    "suffix",
    [
        "LIMIT (SELECT MAX(a) FROM unit.main.source)",
        "LIMIT (SELECT 1)",
        "OFFSET (SELECT MAX(a) FROM unit.main.source)",
        "LIMIT $1",
    ],
)
def test_nested_or_parameterized_limit_offset_is_unknown_not_skipped(suffix):
    usage = analyzer("SELECT id FROM unit.main.source " + suffix).inspect("result")
    assert usage.uncertainty


def test_literal_limit_offset_does_not_invent_column_dependencies():
    usage = analyzer("SELECT id FROM unit.main.source LIMIT 2 OFFSET 1").inspect("result")
    assert usage.uncertainty is None and not usage.used


def test_cte_unpivot_controls_reach_count_without_projected_columns():
    sql = (
        "WITH tall AS (SELECT id,key,value FROM unit.main.source "
        "UNPIVOT (value FOR key IN (a,b))) SELECT COUNT(*) AS count_rows FROM tall"
    )
    usage = analyzer(sql, "b").inspect("result")
    assert usage.uncertainty is None and usage.used


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT * FROM unit.main.source PIVOT (SUM(a) FOR b IN (1,2))",
        "SELECT * FROM unit.main.source UNPIVOT ((v1,v2) FOR key IN ((a,b)))",
        "SELECT * FROM unit.main.source UNPIVOT (value FOR key IN (a+1,b))",
        "SELECT * FROM unit.main.source UNPIVOT (value FOR key IN (a,a))",
        "SELECT * FROM unit.main.source UNPIVOT (value FOR key IN (a,missing))",
        "SELECT * FROM unit.main.source UNPIVOT (id FOR key IN (a,b))",
        "UNPIVOT unit.main.source ON COLUMNS('^a') INTO NAME key VALUE value",
    ],
)
def test_dynamic_complex_ambiguous_or_ordinary_pivot_is_unknown(sql):
    usage = analyzer(sql).inspect("result")
    assert usage.uncertainty is not None
    assert not usage.used


def test_other_engine_unpivot_semantics_are_not_assumed():
    usage = analyzer(
        "SELECT value FROM unit.main.source UNPIVOT (value FOR key IN (a,b))",
        dialect="postgres",
    ).inspect("result")
    assert usage.uncertainty


@pytest.mark.parametrize("table", ["source", "main.source", "unit.main.source"])
def test_missing_physical_qualifiers_resolve_to_unique_registered_source(table):
    usage = analyzer(f"SELECT a FROM {table}").inspect("result")
    assert usage.uncertainty is None and usage.used


@pytest.mark.parametrize("table", ["source", "main.source", "unit.main.source"])
def test_unpivot_passthrough_and_controls_use_canonical_source_identity(table):
    sql = f"SELECT id FROM {table} UNPIVOT (value FOR key IN (a,b))"
    for column in ("id", "a", "b"):
        usage = analyzer(sql, column).inspect("result")
        assert usage.uncertainty is None and usage.used


@pytest.mark.parametrize("table", ["parent", "main.parent", "unit.main.parent"])
def test_missing_model_qualifiers_still_trace_passthrough_output(table):
    item = analyzer(
        f"SELECT id FROM {table}",
        parent="SELECT a AS id FROM source",
        parent_columns={"id": "INTEGER"},
    )
    usage = item.inspect("result")
    assert usage.uncertainty is None and usage.used


def test_ambiguous_unqualified_sources_are_unknown_not_independent():
    item = analyzer("SELECT a FROM source", extra_source_schemas=("other",))
    assert item.inspect("result").uncertainty
    with pytest.raises(UnsupportedSQL, match="not uniquely registered"):
        item.table_column(exp.to_table("source"), "a")


def test_explicit_schema_disambiguates_source_and_preserves_distinct_identity():
    selected = analyzer("SELECT a FROM unit.main.source", extra_source_schemas=("other",))
    other = analyzer("SELECT a FROM unit.other.source", extra_source_schemas=("other",))
    assert selected.inspect("result").used
    usage = other.inspect("result")
    assert usage.uncertainty is None and not usage.used


def test_ambiguous_unqualified_registered_models_are_unknown():
    item = analyzer("SELECT id FROM parent", parent="SELECT a AS id FROM source")
    workspace = item.workspace
    uid = "model.unit.other_parent"
    workspace.models["other_parent"] = uid
    workspace.nodes[uid] = {
        "name": "other_parent",
        "alias": "parent",
        "database": "unit",
        "schema": "other",
    }
    workspace.catalog["nodes"][uid] = {
        "metadata": {"database": "unit", "schema": "other", "name": "parent"}
    }
    workspace.schema["unit"]["other"] = {"parent": {"id": "INTEGER"}}
    checked = ColumnAnalyzer(workspace, item.request)
    assert checked.inspect("result").uncertainty
    with pytest.raises(UnsupportedSQL, match="not uniquely registered"):
        checked._registered_model(exp.to_table("parent"))
