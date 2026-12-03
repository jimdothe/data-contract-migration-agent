"""Synthetic dbt regressions with executable future-NULL cardinality witnesses.

These fixtures are deliberately independent of the frozen evaluation datasets.
All SQL execution is confined to disposable test databases.
"""

from __future__ import annotations

import json

import duckdb
import pytest

from dcma.adapters import Database
from dcma.contracts import ChangeRequest
from dcma.investigation import Investigation
from dcma.review import build_review
from dcma.workspace import Project, Workspace


def synthetic_project(root, sqls, *, source_type, rows):
    """Build registered source/model metadata from the actual temporary schema."""
    database = root / "unit.duckdb"
    nodes = {}
    catalog_nodes = {}
    source_uid = "source.unit.raw"
    child_map = {source_uid: []}

    def catalog_entry(name, columns):
        return {
            "metadata": {"name": name, "schema": "main", "database": "unit"},
            "columns": {
                column: {"name": column, "type": dtype, "index": index}
                for index, (column, dtype, *_rest) in enumerate(columns)
            },
        }

    with duckdb.connect(str(database)) as connection:
        connection.execute(f"CREATE TABLE raw(id INTEGER, a {source_type} NOT NULL)")
        connection.executemany("INSERT INTO raw VALUES (?, ?)", rows)
        catalog_source = catalog_entry("raw", connection.execute("DESCRIBE raw").fetchall())
        for name, sql in sqls.items():
            connection.execute(f"CREATE TABLE {name} AS " + sql.replace("unit.main.", "main."))
            uid = "model.unit." + name
            parent = "model.unit.parent" if name == "result" and "parent" in sqls else source_uid
            nodes[uid] = {
                "unique_id": uid,
                "resource_type": "model",
                "name": name,
                "alias": name,
                "schema": "main",
                "database": "unit",
                "original_file_path": name + ".sql",
                "raw_code": sql,
                "compiled_code": sql,
                "depends_on": {"nodes": [parent]},
            }
            (root / (name + ".sql")).write_text(sql)
            child_map.setdefault(parent, []).append(uid)
            child_map[uid] = []
            catalog_nodes[uid] = catalog_entry(
                name, connection.execute(f"DESCRIBE {name}").fetchall()
            )

    manifest = {
        "nodes": nodes,
        "sources": {source_uid: {"name": "raw", "schema": "main", "database": "unit"}},
        "child_map": child_map,
    }
    catalog = {"nodes": catalog_nodes, "sources": {source_uid: catalog_source}}
    (root / "manifest.json").write_text(json.dumps(manifest))
    (root / "catalog.json").write_text(json.dumps(catalog))
    return Workspace(
        Project(
            "unit",
            root,
            root / "manifest.json",
            root / "catalog.json",
            Database("duckdb://" + str(database)),
        )
    )


@pytest.mark.parametrize("shape", ["subquery", "cte", "registered_parent"])
@pytest.mark.parametrize(
    "inner,source_type,rows,current_count,future_count,context",
    [
        (
            "SELECT DISTINCT ON (a) id FROM unit.main.raw",
            "INTEGER",
            [(1, 10), (2, 20)],
            2,
            1,
            "DISTINCT ON",
        ),
        (
            "SELECT UNNEST(STRING_SPLIT(a, ',')) AS value FROM unit.main.raw",
            "VARCHAR",
            [(1, "x,y"), (2, "z")],
            3,
            0,
            "UNNEST",
        ),
    ],
    ids=["distinct_on_key", "unnest_rows"],
)
def test_future_null_cardinality_change_requires_review(
    tmp_path, shape, inner, source_type, rows, current_count, future_count, context
):
    if shape == "registered_parent":
        sqls = {"parent": inner, "result": "SELECT COUNT(*) AS n FROM unit.main.parent"}
    elif shape == "cte":
        sqls = {"result": f"WITH input AS ({inner}) SELECT COUNT(*) AS n FROM input"}
    else:
        sqls = {"result": f"SELECT COUNT(*) AS n FROM ({inner}) input"}
    workspace = synthetic_project(tmp_path, sqls, source_type=source_type, rows=rows)

    # Relaxing NOT NULL permits this future source state. The current rows need
    # not change during assessment: the witness establishes a behavioral risk.
    future_source = f"(VALUES (1,NULL::{source_type}), (2,NULL::{source_type})) raw(id,a)"
    future_inner = inner.replace("unit.main.raw", future_source)
    with duckdb.connect(str(tmp_path / "unit.duckdb"), read_only=True) as connection:
        assert connection.execute("SELECT n FROM result").fetchone() == (current_count,)
        assert connection.execute(f"SELECT COUNT(*) FROM ({future_inner}) input").fetchone() == (
            future_count,
        )
    assert current_count != future_count

    request = ChangeRequest(
        request_id="cardinality-regression",
        project_id="unit",
        table="raw",
        column="a",
        kind="nullability",
        nullable=True,
    )
    investigation = Investigation(workspace, request)
    assessment = investigation.baseline()
    investigation.validate_assessment(assessment)
    usage = investigation.trace_column("result")
    assert usage["uncertainty"] is None and usage["used"]
    assert any(context in expression for expression in usage["contexts"])
    assert all(finding.classification == "potentially_breaking" for finding in assessment.findings)
    assert build_review(assessment).verdict == "review_required"
