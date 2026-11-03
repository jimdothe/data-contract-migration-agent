"""Generic positional UNION ALL lineage; no benchmark records, rows or inference."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from dcma.analysis import ColumnAnalyzer
from dcma.contracts import ChangeRequest


@pytest.fixture(autouse=True)
def no_database_execution(monkeypatch):
    monkeypatch.setattr(
        "dcma.schema_probe.duckdb.connect",
        lambda *a, **k: pytest.fail("Static UNION lineage cannot open a database"),
    )


def inspect(sql, column="a", *, parent=None, parent_columns=None):
    statements = {"result": sql}
    if parent is not None:
        statements["parent"] = parent
    models = {name: "model.unit." + name for name in statements}
    sources = {"source.unit.raw": {"name": "raw", "schema": "main", "database": "unit"}}
    nodes = {
        uid: {"name": name, "alias": name, "schema": "main", "database": "unit"}
        for name, uid in models.items()
    }
    catalog = {
        group: {
            uid: {"metadata": {"name": node["name"], "schema": "main", "database": "unit"}}
            for uid, node in values.items()
        }
        for group, values in (("sources", sources), ("nodes", nodes))
    }
    schema = {"raw": {"id": "INTEGER", "a": "INTEGER", "b": "INTEGER", "c": "INTEGER"}}
    if parent is not None:
        schema["parent"] = parent_columns or {"output": "INTEGER"}
    workspace = SimpleNamespace(
        project=SimpleNamespace(dialect="duckdb"),
        models=models,
        nodes=nodes,
        sources=sources,
        catalog=catalog,
        schema={"unit": {"main": schema}},
        paths=lambda request: {name: ["source.unit.raw", uid] for name, uid in models.items()},
        read_model=lambda name: {"compiled_sql": statements[name]},
    )
    request = ChangeRequest(
        request_id="union-unit",
        project_id="unit",
        table="raw",
        column=column,
        kind="nullability",
        nullable=True,
    )
    return ColumnAnalyzer(workspace, request).inspect("result")


@pytest.mark.parametrize("column,used", [("a", True), ("b", True), ("c", False)])
def test_union_output_depends_on_same_position_in_both_branches(column, used):
    usage = inspect(
        "SELECT a AS output FROM raw UNION ALL SELECT b AS different_name FROM raw", column
    )
    assert usage.uncertainty is None and usage.used is used


def test_third_and_later_union_branches_are_not_missed():
    sql = "SELECT 0 AS output UNION ALL SELECT id AS second FROM raw UNION ALL SELECT a AS third FROM raw"
    usage = inspect(sql)
    assert usage.uncertainty is None and usage.used


def test_many_static_union_branches_are_resolved_without_data():
    branches = [f"SELECT {i} AS output FROM raw" for i in range(14)]
    branches.append("SELECT a AS final_name FROM raw")
    usage = inspect(" UNION ALL ".join(branches))
    assert usage.uncertainty is None and usage.used


def test_cte_union_literal_and_renamed_later_alias_use_first_branch_identity():
    sql = (
        "WITH tall AS (SELECT 'left' AS name,id AS output FROM raw "
        "UNION ALL SELECT 'right',a AS later_name FROM raw) SELECT output FROM tall"
    )
    usage = inspect(sql)
    assert usage.uncertainty is None and usage.used


def test_later_branch_duplicate_aliases_do_not_replace_positional_identity():
    parent = "SELECT id AS output,c AS ignored FROM raw UNION ALL SELECT a AS repeated,b AS repeated FROM raw"
    first = inspect(
        "SELECT output FROM parent",
        "a",
        parent=parent,
        parent_columns={"output": "INTEGER", "ignored": "INTEGER"},
    )
    second = inspect(
        "SELECT output FROM parent",
        "b",
        parent=parent,
        parent_columns={"output": "INTEGER", "ignored": "INTEGER"},
    )
    assert first.uncertainty is None and first.used
    assert second.uncertainty is None and not second.used


def test_unconsumed_union_payload_is_not_a_dependency_without_distinct():
    parent = "SELECT id AS output,a AS ignored FROM raw UNION ALL SELECT id,b FROM raw"
    for column in ("a", "b"):
        usage = inspect(
            "SELECT output FROM parent",
            column,
            parent=parent,
            parent_columns={"output": "INTEGER", "ignored": "INTEGER"},
        )
        assert usage.uncertainty is None and not usage.used


def test_branch_filter_controls_reach_count_child_without_projected_columns():
    parent = "SELECT id AS output FROM raw UNION ALL SELECT id FROM raw WHERE a IS NOT NULL"
    usage = inspect("SELECT COUNT(*) AS count_rows FROM parent", parent=parent)
    assert usage.uncertainty is None and usage.used


def test_count_child_does_not_consume_union_values_without_membership_controls():
    parent = "SELECT a AS output FROM raw UNION ALL SELECT b FROM raw"
    usage = inspect("SELECT COUNT(*) AS count_rows FROM parent", parent=parent)
    assert usage.uncertainty is None and not usage.used


def test_branch_distinct_controls_still_reach_dropped_payload():
    parent = "SELECT DISTINCT id AS output,a AS ignored FROM raw UNION ALL SELECT id,b FROM raw"
    usage = inspect(
        "SELECT output FROM parent",
        parent=parent,
        parent_columns={"output": "INTEGER", "ignored": "INTEGER"},
    )
    assert usage.uncertainty is None and usage.used


def test_arithmetic_in_later_branch_retains_numeric_context():
    usage = inspect("SELECT id AS output FROM raw UNION ALL SELECT a + 1 AS other FROM raw")
    assert usage.uncertainty is None and usage.used and usage.numeric_operation


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT a AS output FROM raw UNION SELECT b FROM raw",
        "SELECT a AS output FROM raw UNION DISTINCT SELECT b FROM raw",
        "SELECT a AS output FROM raw UNION ALL BY NAME SELECT b AS output FROM raw",
        "SELECT a AS output FROM raw INTERSECT ALL SELECT b FROM raw",
        "SELECT a AS output FROM raw EXCEPT ALL SELECT b FROM raw",
        "SELECT a AS output FROM raw UNION ALL SELECT b,id FROM raw",
        "SELECT a AS output,b AS output FROM raw UNION ALL SELECT b,id FROM raw",
        "SELECT a AS output FROM raw UNION ALL SELECT b FROM raw ORDER BY output",
        "SELECT a AS output FROM raw UNION ALL SELECT b FROM raw LIMIT 1",
        "SELECT a AS output FROM raw UNION ALL SELECT b FROM raw OFFSET 1",
        "SELECT a AS output FROM raw UNION ALL SELECT * FROM read_csv('/private/not-read.csv')",
        "WITH changed AS (DELETE FROM raw RETURNING a) SELECT a AS output FROM changed UNION ALL SELECT b FROM raw",
        "SELECT a AS output FROM raw; DELETE FROM raw",
    ],
)
def test_nonpositional_or_unsupported_union_shapes_remain_unknown(sql):
    usage = inspect(sql)
    assert usage.uncertainty


def test_mismatched_width_is_unknown_even_when_child_drops_the_extra_column():
    parent = "SELECT id AS output FROM raw UNION ALL SELECT id,a FROM raw"
    usage = inspect("SELECT output FROM parent", parent=parent)
    assert usage.uncertainty
