"""Live checks against an explicitly configured disposable PostgreSQL instance.

Set DCMA_TEST_POSTGRES_URL to enable locally. Each test owns one random schema;
direct writes only prepare and clean up synthetic fixtures. App operations use the
read-only Database adapter. These checks do not establish production snapshot
isolation or a complete database-content fingerprint.
"""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace
from uuid import uuid4

import psycopg
import pytest
from psycopg import sql

from dcma.adapters import Database
from dcma.agent import Budget, run_agent
from dcma.contracts import ChangeRequest
from dcma.investigation import Investigation
from dcma.workspace import Project, Workspace


@pytest.fixture
def postgres():
    connection = os.environ.get("DCMA_TEST_POSTGRES_URL")
    if not connection:
        pytest.skip("Set DCMA_TEST_POSTGRES_URL to a disposable PostgreSQL test instance")
    schema = "dcma_it_" + uuid4().hex
    with psycopg.connect(connection, autocommit=True) as writer:
        writer.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        try:
            for table in ("late_null", "no_null", "empty_source"):
                relation = sql.Identifier(schema, table)
                writer.execute(
                    sql.SQL("CREATE TABLE {} (row_id INTEGER NOT NULL, value INTEGER)").format(
                        relation
                    )
                )
                if table != "empty_source":
                    expression = (
                        sql.SQL("CASE WHEN i = 10001 THEN NULL ELSE i END")
                        if table == "late_null"
                        else sql.SQL("i")
                    )
                    writer.execute(
                        sql.SQL(
                            "INSERT INTO {} SELECT i, {} FROM generate_series(1, 10001) AS g(i)"
                        ).format(relation, expression)
                    )
            writer.execute(
                sql.SQL("CREATE VIEW {} AS SELECT NULL::integer AS value FROM pg_sleep(2)").format(
                    sql.Identifier(schema, "slow_source")
                )
            )
            yield SimpleNamespace(
                writer=writer,
                schema=schema,
                database=Database(connection),
                connection=connection,
            )
        finally:
            # The only destructive statement is limited to this fixture's schema.
            writer.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))


def test_live_postgres_metadata_and_bounded_profile_do_not_hide_a_late_null(postgres):
    database = postgres.database
    assert database.columns(postgres.schema, "late_null") == [
        {"name": "row_id", "type": "integer", "nullable": False},
        {"name": "value", "type": "integer", "nullable": True},
    ]
    profile = database.profile(postgres.schema, "late_null", "value")
    assert profile["sample_rows"] == profile["limit"] == 10000
    assert profile["null_rows"] == 0
    assert profile["complete_scan"] is False
    check = database.check_not_null(postgres.schema, "late_null", "value")
    assert check["complete"] is True
    assert check["has_null"] is True
    assert check["null_rows_lower_bound"] == 1
    assert check["current_rows_satisfy_not_null"] is False
    assert check["error_code"] is None
    assert "rows" not in check


@pytest.mark.parametrize("table", ["no_null", "empty_source"])
def test_live_postgres_complete_predicate_establishes_current_null_absence(postgres, table):
    check = postgres.database.check_not_null(postgres.schema, table, "value")
    assert check["complete"] is True
    assert check["has_null"] is False
    assert check["null_rows_lower_bound"] == 0
    assert check["current_rows_satisfy_not_null"] is True
    assert check["error_code"] is None
    assert "future ingestion" in check["warning"]


@pytest.mark.parametrize(
    "statement",
    [
        "INSERT INTO {} VALUES (10002, 1)",
        "UPDATE {} SET value = 0 WHERE row_id = 1",
        "DELETE FROM {} WHERE row_id = 1",
        "ALTER TABLE {} ADD COLUMN forbidden INTEGER",
    ],
)
def test_live_postgres_refuses_actual_writes(postgres, statement):
    relation = sql.Identifier(postgres.schema, "no_null")
    before = postgres.writer.execute(
        sql.SQL("SELECT row_id, value FROM {} ORDER BY row_id").format(relation)
    ).fetchall()
    with (
        pytest.raises(psycopg.errors.ReadOnlySqlTransaction),
        postgres.database.connect() as con,
    ):
        assert con.execute("SHOW transaction_read_only").fetchone()[0] == "on"
        con.execute(sql.SQL(statement).format(relation))
    after = postgres.writer.execute(
        sql.SQL("SELECT row_id, value FROM {} ORDER BY row_id").format(relation)
    ).fetchall()
    assert after == before
    assert [column["name"] for column in postgres.database.columns(postgres.schema, "no_null")] == [
        "row_id",
        "value",
    ]


def test_live_postgres_server_cancels_queries_at_the_adapter_timeout(postgres):
    database = Database(postgres.connection, timeout=0.1)
    with pytest.raises(psycopg.errors.QueryCanceled), database.connect() as con:
        timeout = con.execute("SELECT current_setting('statement_timeout')::interval").fetchone()[0]
        assert timeout.total_seconds() == 0.1
        con.execute("SELECT pg_sleep(2)")
    # A cancelled operation does not poison a subsequent fresh connection.
    assert database.columns(postgres.schema, "no_null")[1]["name"] == "value"


def test_live_postgres_timed_out_null_predicate_is_incomplete(postgres):
    database = Database(postgres.connection, timeout=0.1)
    check = database.check_not_null(postgres.schema, "slow_source", "value")
    assert check["complete"] is False
    assert check["has_null"] is None
    assert check["current_rows_satisfy_not_null"] is None
    assert check["error_code"] == "QUERY_TIMEOUT"
    assert postgres.schema not in str(check)


def test_live_postgres_shared_deadline_shortens_the_server_statement_timeout(postgres):
    deadline = time.monotonic() + 0.3
    with (
        pytest.raises(psycopg.errors.QueryCanceled),
        postgres.database.connect(deadline=deadline) as con,
    ):
        timeout = con.execute("SELECT current_setting('statement_timeout')::interval").fetchone()[0]
        assert 0 < timeout.total_seconds() <= 0.3
        con.execute("SELECT pg_sleep(2)")


def _registered_project(postgres, root, table):
    """Register small synthetic dbt artifacts without any external fixture download."""
    model_id = "model.postgres_test.consumer"
    source_id = "source.postgres_test.source"
    raw_sql = f'SELECT value FROM "{postgres.schema}"."{table}"'
    model_path = root / "models" / "consumer.sql"
    model_path.parent.mkdir()
    model_path.write_text(raw_sql + "\n")
    common = {"schema": postgres.schema, "database": None}
    manifest = {
        "nodes": {
            model_id: {
                **common,
                "unique_id": model_id,
                "resource_type": "model",
                "name": "consumer",
                "alias": "consumer",
                "original_file_path": "models/consumer.sql",
                "raw_code": raw_sql,
                "compiled_code": raw_sql,
                "depends_on": {"nodes": [source_id]},
            }
        },
        "sources": {
            source_id: {
                **common,
                "unique_id": source_id,
                "name": table,
                "identifier": table,
                "resource_type": "source",
            }
        },
        "child_map": {source_id: [model_id], model_id: []},
    }
    catalog = {
        "sources": {
            source_id: {
                "metadata": {**common, "name": table},
                "columns": {
                    "row_id": {"name": "row_id", "type": "integer", "index": 1},
                    "value": {"name": "value", "type": "integer", "index": 2},
                },
            }
        },
        "nodes": {
            model_id: {
                "metadata": {**common, "name": "consumer"},
                "columns": {"value": {"name": "value", "type": "integer", "index": 1}},
            }
        },
    }
    manifest_path, catalog_path = root / "manifest.json", root / "catalog.json"
    manifest_path.write_text(json.dumps(manifest))
    catalog_path.write_text(json.dumps(catalog))
    return Project(
        "postgres_test",
        root,
        manifest_path,
        catalog_path,
        postgres.database,
        dialect="postgres",
    )


@pytest.mark.parametrize(
    "table, status, verdict, classification",
    [
        ("late_null", "violated", "block", "confirmed_breaking"),
        ("no_null", "satisfied", "within_scope_compatible", "compatible"),
    ],
)
def test_live_postgres_end_to_end_not_null_review_preserves_source_rows(
    postgres, tmp_path, table, status, verdict, classification
):
    relation = sql.Identifier(postgres.schema, table)
    before = postgres.writer.execute(
        sql.SQL("SELECT row_id, value FROM {} ORDER BY row_id").format(relation)
    ).fetchall()
    project = _registered_project(postgres, tmp_path, table)
    request = ChangeRequest(
        request_id="postgres-nullability",
        project_id=project.project_id,
        schema_name=postgres.schema,
        table=table,
        column="value",
        kind="nullability",
        nullable=False,
    )
    result = run_agent(Investigation(Workspace(project), request), budget=Budget(max_seconds=10))
    assert result["review"]["source_constraint_status"] == status
    assert result["review"]["verdict"] == verdict
    assert result["review"]["migration_execution_authorized"] is False
    assert result["assessment"]["findings"][0]["classification"] == classification
    assert result["checks"]["not_null_check"]["complete"] is True
    assert any(
        "metadata fingerprint, not a database content snapshot" in limitation
        for limitation in result["assessment"]["coverage"]["limitations"]
    )
    after = postgres.writer.execute(
        sql.SQL("SELECT row_id, value FROM {} ORDER BY row_id").format(relation)
    ).fetchall()
    assert after == before
    assert postgres.database.columns(postgres.schema, table)[1]["nullable"] is True
