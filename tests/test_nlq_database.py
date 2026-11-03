"""Software safety fixtures, not generated BIRD examples or benchmark labels."""

import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from dcma.nlq.database import QueryError, QueryRejected, QueryTimeout, SQLiteDatabase


@pytest.fixture
def database_path(tmp_path):
    path = tmp_path / "fixture?#.sqlite"
    with sqlite3.connect(path) as con:
        con.executescript(
            "CREATE TABLE departments(id INTEGER PRIMARY KEY, name TEXT NOT NULL);"
            "CREATE TABLE people(id INTEGER PRIMARY KEY, department_id INTEGER "
            "REFERENCES departments(id), name TEXT, salary REAL);"
            "INSERT INTO departments VALUES(1, 'Research'), (2, 'Sales');"
            "INSERT INTO people VALUES(1, 1, 'Alice', 100.5), "
            "(2, 1, 'Bob', 90), (3, 2, NULL, 80);"
            "CREATE VIEW names AS SELECT name FROM people;"
            'CREATE TABLE "odd""; DROP TABLE people;--"("strange""column" TEXT);'
        )
    return path


@pytest.fixture
def database(database_path):
    return SQLiteDatabase(database_path)


def test_inspect_tables_columns_and_foreign_keys(database):
    tables = database.list_tables()["tables"]
    assert {"name": "people", "type": "table"} in tables
    assert {"name": "names", "type": "view"} in tables
    assert not any(table["name"].startswith("sqlite_") for table in tables)
    described = database.describe_table("people")
    assert described["columns"][1]["name"] == "department_id"
    assert described["foreign_keys"][0]["table"] == "departments"
    assert described["foreign_keys"][0]["from"] == "department_id"
    assert database.describe_table("departments")["columns"][1]["nullable"] is False
    assert database.describe_table("names")["columns"][0]["name"] == "name"


def test_join_cte_aggregate_and_comments(database):
    result = database.execute(
        "-- the word DELETE in a comment is harmless\n"
        "WITH totals AS (SELECT department_id, SUM(salary) total FROM people "
        "GROUP BY department_id) SELECT d.name, t.total FROM totals t "
        "JOIN departments d ON d.id=t.department_id ORDER BY t.total DESC;"
    )
    assert result["columns"] == ["name", "total"]
    assert result["rows"] == [["Research", 190.5], ["Sales", 80.0]]
    assert result["truncated"] is False
    assert result["elapsed_ms"] >= 0


def test_functions_set_operations_windows_and_json_safe_values(database):
    result = database.execute(
        "SELECT id, ROW_NUMBER() OVER (ORDER BY id), "
        "strftime('%Y', '2020-01-02'), LOWER(COALESCE(name, 'NULL')) FROM people"
    )
    assert result["rows"][0] == [1, 1, "2020", "alice"]
    assert database.execute("SELECT 1 UNION SELECT 2")["rows"] == [[1], [2]]
    result = database.execute("SELECT x'00ff' blob_value, 1e999 infinity, NULL absent")
    assert result["rows"] == [
        [{"type": "blob", "hex": "00ff"}, {"type": "float", "value": "inf"}, None]
    ]
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM people",
        "UPDATE people SET name='Mallory'",
        "INSERT INTO people(id) VALUES(99)",
        "CREATE TABLE surprise(id)",
        "DROP TABLE people",
        "ALTER TABLE people ADD COLUMN secret",
        "ATTACH DATABASE '/tmp/other.sqlite' AS other",
        "DETACH DATABASE main",
        "PRAGMA query_only=OFF",
        "VACUUM INTO '/tmp/copied.sqlite'",
        "BEGIN",
        "SELECT 1; DELETE FROM people",
        "WITH t AS (DELETE FROM people RETURNING *) SELECT * FROM t",
        "SELECT * INTO copied FROM people",
        "EXPLAIN SELECT * FROM people",
        "",
        "SELECT 1\x00",
    ],
)
def test_rejects_non_read_queries(database, sql):
    with pytest.raises(QueryRejected):
        database.execute(sql)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT load_extension('/tmp/extension')",
        "SELECT readfile('/etc/passwd')",
        "SELECT writefile('/tmp/bad', 'payload')",
        "SELECT * FROM pragma_database_list",
        "SELECT * FROM pragma_table_info('people')",
        "SELECT * FROM other.people",
    ],
)
def test_rejects_extensions_filesystem_and_metadata_escape(database, sql):
    with pytest.raises(QueryError):
        database.execute(sql)


def test_identifier_injection_does_not_change_database(database):
    weird = 'odd"; DROP TABLE people;--'
    assert database.describe_table(weird)["columns"][0]["name"] == 'strange"column'
    assert database.sample_values(weird, 'strange"column')["values"] == []
    with pytest.raises(QueryRejected):
        database.describe_table('people"; DELETE FROM people;--')
    with pytest.raises(QueryRejected):
        database.sample_values("people", "name; DELETE FROM people")
    assert database.execute("SELECT COUNT(*) FROM people")["rows"] == [[3]]


def test_query_and_metadata_do_not_mutate_source(database_path, database):
    before = hashlib.sha256(database_path.read_bytes()).hexdigest()
    database.execute("SELECT * FROM people")
    database.describe_table("people")
    with pytest.raises(QueryRejected):
        database.execute("DELETE FROM people")
    assert hashlib.sha256(database_path.read_bytes()).hexdigest() == before


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM people",
        "CREATE TABLE prohibited(x)",
        "PRAGMA query_only=OFF",
        "ATTACH DATABASE ':memory:' AS other",
        "SELECT load_extension('/tmp/extension')",
    ],
)
def test_engine_authorizer_protects_even_if_parser_gate_is_bypassed(database, monkeypatch, sql):
    monkeypatch.setattr("dcma.nlq.database._validate_select", lambda _sql: None)
    with pytest.raises(QueryRejected):
        database.execute(sql)
    assert database.execute("SELECT COUNT(*) FROM people")["rows"] == [[3]]


def test_output_row_limits_and_explicit_sample_truncation(database_path):
    db = SQLiteDatabase(database_path, max_rows=2)
    preview = db.execute("SELECT name FROM people ORDER BY id")
    assert preview["rows"] == [["Alice"], ["Bob"]]
    assert preview["truncated"] is True
    assert db.execute("SELECT name FROM people WHERE id<3")["truncated"] is False
    assert db.sample_values("people", "id", limit=1)["truncated"] is True


def test_output_byte_limit_and_individual_sqlite_value_limit(database_path):
    db = SQLiteDatabase(database_path, max_result_bytes=100)
    preview = db.execute("SELECT printf('%200s', 'x') AS value")
    assert preview["rows"] == []
    assert preview["truncated"] is True
    with pytest.raises(QueryError):
        db.execute("SELECT zeroblob(2000000)")
    with pytest.raises(QueryError):
        db.describe_table("people")


def test_schema_budget_is_independent_of_small_row_previews(database_path):
    db = SQLiteDatabase(database_path, max_result_bytes=100, max_metadata_bytes=65536)
    assert db.describe_table("people")["columns"]
    assert db.list_tables()["tables"]
    preview = db.execute("SELECT printf('%200s', 'x') AS value")
    assert preview["rows"] == []
    assert preview["truncated"] is True


@pytest.mark.parametrize("value", [0, True, -1, 67_108_865])
def test_metadata_budget_rejects_invalid_values(database_path, value):
    with pytest.raises(QueryRejected):
        SQLiteDatabase(database_path, max_metadata_bytes=value)


def test_evaluator_budget_is_configurable_but_defaults_stay_small(database_path):
    assert SQLiteDatabase(database_path).max_rows == 100
    db = SQLiteDatabase(database_path, max_rows=1_000_000, max_result_bytes=64 * 1024 * 1024)
    assert db.execute("SELECT * FROM people")["truncated"] is False


def test_caller_can_shorten_but_not_extend_operation_deadline(database_path):
    db = SQLiteDatabase(database_path, timeout=5)
    assert db._operation_timeout(1000) == 5
    with pytest.raises(QueryTimeout):
        db.execute(
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT SUM(x) FROM n",
            timeout_seconds=0.01,
        )
    with pytest.raises(QueryTimeout):
        db.list_tables(timeout_seconds=0)
    with pytest.raises(QueryRejected):
        db.execute("SELECT 1", timeout_seconds=float("nan"))


def test_timeout_interrupts_recursive_query_and_connection_recovers(database_path):
    db = SQLiteDatabase(database_path, timeout=0.03)
    with pytest.raises(QueryTimeout):
        db.execute(
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT SUM(x) FROM n"
        )
    assert db.execute("SELECT COUNT(*) FROM people")["rows"] == [[3]]


def test_concurrent_calls_have_independent_connections(database):
    with ThreadPoolExecutor(max_workers=4) as executor:
        rows = list(
            executor.map(lambda _: database.execute("SELECT SUM(salary) FROM people"), range(8))
        )
    assert all(result["rows"] == [[270.5]] for result in rows)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"timeout": 0},
        {"timeout": float("nan")},
        {"timeout": True},
        {"timeout": 31},
        {"max_rows": 0},
        {"max_rows": True},
        {"max_rows": 1_000_001},
        {"max_result_bytes": 0},
        {"max_result_bytes": True},
    ],
)
def test_configuration_limits(database_path, kwargs):
    with pytest.raises(QueryRejected):
        SQLiteDatabase(database_path, **kwargs)


def test_rejects_invalid_identifiers_samples_and_missing_database(database, tmp_path):
    for table in ("", "\x00", "not_a_table"):
        with pytest.raises(QueryRejected):
            database.describe_table(table)
    for limit in (0, True, 21, "5"):
        with pytest.raises(QueryRejected):
            database.sample_values("people", "name", limit=limit)
    with pytest.raises(FileNotFoundError):
        SQLiteDatabase(tmp_path / "missing.sqlite")
