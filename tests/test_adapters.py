from __future__ import annotations

import os
from contextlib import contextmanager

import duckdb
import psycopg
import pytest

from dcma.adapters import Database, identifier, sha256_file


def test_postgres_transactions_and_timeouts_are_forced(monkeypatch):
    captured = {}

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, statement):
            captured["statement"] = statement

    def connect(connection, **kwargs):
        captured.update(kwargs)
        return Connection()

    monkeypatch.setattr("dcma.adapters.psycopg.connect", connect)
    database = Database("postgresql://user:password@localhost/customer", timeout=3)
    with database.connect():
        pass
    assert captured["connect_timeout"] == 3
    assert "default_transaction_read_only=on" in captured["options"]
    assert "statement_timeout=3000" in captured["options"]
    assert captured["statement"] == "SET TRANSACTION READ ONLY"


@pytest.mark.parametrize(
    "connection",
    ["sqlite:///x", "https://example.com", "duckdb://remote/x", "duckdb:///x?unsafe=1"],
)
def test_unsupported_connection_forms_rejected(connection):
    with pytest.raises(ValueError):
        Database(connection)


@pytest.mark.skipif(
    not os.environ.get("DCMA_TEST_POSTGRES_URL"),
    reason="No live PostgreSQL test connection configured",
)
def test_live_postgres_read_only():
    database = Database(os.environ["DCMA_TEST_POSTGRES_URL"])
    with database.connect() as con:
        assert con.execute("SHOW transaction_read_only").fetchone()[0] == "on"
        assert con.execute("SHOW statement_timeout").fetchone()[0] != "0"


@pytest.fixture
def null_check_database(tmp_path):
    path = tmp_path / "null-check.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute(
            "CREATE TABLE late_null AS "
            "SELECT CASE WHEN i = 10000 THEN NULL ELSE i END AS value FROM range(10001) r(i)"
        )
        con.execute("CREATE TABLE no_null AS SELECT i AS value FROM range(10001) r(i)")
        con.execute("CREATE TABLE empty_source(value BIGINT)")
    return Database("duckdb://" + str(path))


def test_complete_not_null_check_finds_null_beyond_bounded_profile(null_check_database):
    profile = null_check_database.profile("main", "late_null", "value")
    assert profile["sample_rows"] == 10000
    assert profile["null_rows"] == 0
    assert profile["complete_scan"] is False
    check = null_check_database.check_not_null("main", "late_null", "value")
    assert check["complete"] is True
    assert check["has_null"] is True
    assert check["null_rows_lower_bound"] == 1
    assert check["current_rows_satisfy_not_null"] is False
    assert check["error_code"] is None


@pytest.mark.parametrize("table", ["no_null", "empty_source"])
def test_complete_not_null_check_can_establish_current_absence(null_check_database, table):
    check = null_check_database.check_not_null("main", table, "value")
    assert check["complete"] is True
    assert check["has_null"] is False
    assert check["null_rows_lower_bound"] == 0
    assert check["current_rows_satisfy_not_null"] is True
    assert check["scope"] == "current_source"
    assert "future ingestion" in check["warning"]
    assert check["error_code"] is None


def test_complete_null_check_retains_read_only_access_and_database_bytes(null_check_database):
    before = sha256_file(null_check_database.path)
    for table in ("late_null", "no_null", "empty_source"):
        assert null_check_database.check_not_null("main", table, "value")["complete"]
    with null_check_database.connect() as con, pytest.raises(duckdb.InvalidInputException):
        con.execute("INSERT INTO no_null VALUES (NULL)")
    assert sha256_file(null_check_database.path) == before


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (TimeoutError("private timeout path"), "QUERY_TIMEOUT"),
        (duckdb.InterruptException("private database interrupt"), "QUERY_TIMEOUT"),
        (psycopg.errors.QueryCanceled("private postgres diagnostics"), "QUERY_TIMEOUT"),
        (duckdb.OutOfMemoryException("private resource diagnostics"), "CHECK_FAILED"),
    ],
)
def test_incomplete_not_null_query_never_claims_absence(
    null_check_database, monkeypatch, failure, expected_code
):
    monkeypatch.setattr(null_check_database, "columns", lambda *args: [{"name": "value"}])

    class FailedConnection:
        def execute(self, statement):
            raise failure

    @contextmanager
    def connection():
        yield FailedConnection()

    monkeypatch.setattr(null_check_database, "connect", connection)
    check = null_check_database.check_not_null("main", "late_null", "value")
    assert check["complete"] is False
    assert check["has_null"] is None
    assert check["null_rows_lower_bound"] is None
    assert check["current_rows_satisfy_not_null"] is None
    assert check["error_code"] == expected_code
    assert "private" not in str(check)


def test_not_null_metadata_timeout_is_incomplete(null_check_database, monkeypatch):
    def failed_columns(*args):
        raise TimeoutError("private metadata diagnostics")

    monkeypatch.setattr(null_check_database, "columns", failed_columns)
    check = null_check_database.check_not_null("main", "late_null", "value")
    assert check["complete"] is False
    assert check["has_null"] is None
    assert check["error_code"] == "QUERY_TIMEOUT"
    assert "private" not in str(check)


def test_not_null_check_validates_declared_column(null_check_database):
    with pytest.raises(ValueError, match="Source column is missing"):
        null_check_database.check_not_null("main", "late_null", "missing")
    check = null_check_database.check_not_null("main", "missing_table", "value")
    assert check["complete"] is False
    assert check["error_code"] == "CHECK_FAILED"


@pytest.mark.parametrize("component", ["schema", "table", "column"])
def test_not_null_identifiers_reject_nul_before_metadata_access(
    null_check_database, monkeypatch, component
):
    def forbidden_columns(*args):
        raise AssertionError("Invalid identifier must fail before database access")

    monkeypatch.setattr(null_check_database, "columns", forbidden_columns)
    values = {"schema": "main", "table": "late_null", "column": "value"}
    values[component] = "invalid\x00identifier"
    with pytest.raises(ValueError, match="Invalid database identifier"):
        null_check_database.check_not_null(**values)


def test_not_null_check_quotes_literal_identifiers(tmp_path):
    path = tmp_path / "quoted-identifiers.duckdb"
    schema, table, column = 'odd"schema', 'source"; DROP TABLE sentinel; --', 'value"column'
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE sentinel(value INT)")
        con.execute(f"CREATE SCHEMA {identifier(schema)}")
        con.execute(
            f"CREATE TABLE {identifier(schema)}.{identifier(table)} ({identifier(column)} INT)"
        )
        con.execute(f"INSERT INTO {identifier(schema)}.{identifier(table)} VALUES (1), (NULL)")
    database = Database("duckdb://" + str(path))
    before = sha256_file(path)
    assert database.check_not_null(schema, table, column)["has_null"] is True
    assert database.columns("main", "sentinel")[0]["name"] == "value"
    assert sha256_file(path) == before


@pytest.mark.parametrize("response", [None, (), (False, True), ("false",), (0,)])
def test_invalid_not_null_query_response_is_incomplete(null_check_database, monkeypatch, response):
    monkeypatch.setattr(null_check_database, "columns", lambda *args: [{"name": "value"}])

    class Connection:
        def execute(self, statement):
            return self

        def fetchone(self):
            return response

    @contextmanager
    def connection():
        yield Connection()

    monkeypatch.setattr(null_check_database, "connect", connection)
    check = null_check_database.check_not_null("main", "no_null", "value")
    assert check["complete"] is False
    assert check["current_rows_satisfy_not_null"] is None
    assert check["error_code"] == "CHECK_FAILED"


def test_postgres_not_null_check_uses_only_mocked_read_only_connections(monkeypatch):
    connections, statements = [], []

    class Connection:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def execute(self, statement, parameters=None):
            statements.append((statement, parameters))
            return self

        def fetchall(self):
            return [('value"column', "integer", "YES")]

        def fetchone(self):
            return (False,)

    def connection(connection, **kwargs):
        connections.append(kwargs)
        return Connection()

    monkeypatch.setattr("dcma.adapters.psycopg.connect", connection)
    database = Database("postgresql://user:private@localhost/customer", timeout=3)
    check = database.check_not_null('odd"schema', 'source"table', 'value"column')
    assert check["complete"] is True
    assert check["current_rows_satisfy_not_null"] is True
    assert len(connections) == 2
    assert all("default_transaction_read_only=on" in kwargs["options"] for kwargs in connections)
    assert all("statement_timeout=3000" in kwargs["options"] for kwargs in connections)
    assert statements[0] == ("SET TRANSACTION READ ONLY", None)
    assert statements[1][1] == ('odd"schema', 'source"table')
    assert statements[2] == ("SET TRANSACTION READ ONLY", None)
    assert statements[3] == (
        'SELECT EXISTS(SELECT 1 FROM "odd""schema"."source""table" WHERE "value""column" IS NULL LIMIT 1)',
        None,
    )
    assert "private" not in str(check)
