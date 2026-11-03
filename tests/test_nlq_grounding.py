"""Software metadata/safety fixtures, not generated benchmark questions or labels."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path

import pytest
import sqlglot

from dcma.nlq import grounding
from dcma.nlq.database import QueryError, QueryRejected, QueryTimeout, SQLiteDatabase
from dcma.nlq.grounding import PublishedCatalog, compact_schema

_DDL = """CREATE TABLE "parent" (
  "id" INTEGER, -- Record identifier; example: [1, 2]
  PRIMARY KEY ("id")
);
CREATE TABLE "child" (
  "parent_id" INTEGER, -- Owner identifier; example: [1, 2]
  "Total Value" REAL, -- Revenue amount; example: [1.5, 2.5]
  FOREIGN KEY ("parent_id") REFERENCES "parent" ("id")
);"""


@pytest.fixture
def catalog_source(tmp_path, monkeypatch):
    root = tmp_path / "catalog-cache"
    path = root / "upstream/baseline_inference/schemas/sqlite.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"fixture": _DDL}))
    lock = {
        "dataset": "metadata-unit-test",
        "revision": "fixed-test-revision",
        "files": {
            "baseline_inference/schemas/sqlite.json": hashlib.sha256(path.read_bytes()).hexdigest()
        },
        "database_source": {"images": {"fixture": {}}},
    }
    monkeypatch.setattr(grounding, "read_lock", lambda: lock)
    return root, path, lock


@pytest.fixture
def mechanism_db(tmp_path):
    path = tmp_path / "mechanism.sqlite"
    with sqlite3.connect(path) as con:
        con.executescript(
            "CREATE TABLE parent(id INTEGER PRIMARY KEY);"
            'CREATE TABLE child(parent_id INTEGER REFERENCES parent(id), "Total Value" REAL, name TEXT);'
            "CREATE TABLE statuses(value TEXT);"
            "CREATE TABLE generated(a INTEGER NOT NULL, b INTEGER GENERATED ALWAYS AS (a+1));"
            "CREATE TABLE implicit_fk(parent_id INTEGER REFERENCES parent);"
        )
        con.executemany(
            "INSERT INTO statuses VALUES(?)",
            [
                ("Banned",),
                ("BANnED",),
                ("Legal",),
                ("Straße",),
                (None,),
                ("O'Reilly",),
            ],
        )
        con.execute('INSERT INTO child VALUES(1, 1.25, "Alice")')
    return SQLiteDatabase(path)


def test_verified_metadata_is_aligned_to_runtime_names_without_overwriting_types(catalog_source):
    root, _path, _lock = catalog_source
    catalog = PublishedCatalog.from_bird(root, "fixture")
    raw = {
        "table": "child",
        "columns": [
            {"name": "parent_id", "type": "TEXT"},
            {"name": "Total Value", "type": "REAL"},
            {"name": "new_runtime_column", "type": "TEXT"},
        ],
        "foreign_keys": [],
    }
    enriched = catalog.enrich(raw, runtime_identifiers={"parent": {"id"}})
    assert enriched["columns"][0]["type"] == "TEXT"
    assert enriched["columns"][1]["description"] == "Revenue amount"
    assert enriched["columns"][1]["examples"] == [1.5, 2.5]
    assert "description" not in enriched["columns"][2]
    assert "description" not in raw["columns"][1]
    assert enriched["foreign_keys"] == []  # Publisher hints never become runtime constraints.
    assert enriched["published_join_hints"][0]["to_columns"] == ["id"]
    assert catalog.enrich({"table": "unknown", "columns": [], "foreign_keys": []}) == {
        "table": "unknown",
        "columns": [],
        "foreign_keys": [],
    }
    copy = catalog.provenance
    copy["sha256"] = "mutated"
    assert catalog.provenance["sha256"] != "mutated"


def test_join_hints_require_every_runtime_endpoint(catalog_source):
    root, _path, _lock = catalog_source
    catalog = PublishedCatalog.from_bird(root, "fixture")
    schema = {"table": "child", "columns": [{"name": "parent_id", "type": "INTEGER"}]}
    assert "published_join_hints" not in catalog.enrich(schema)
    assert "published_join_hints" not in catalog.enrich(
        schema, runtime_identifiers={"parent": {"other"}}
    )
    schema["columns"] = [{"name": "unrelated", "type": "INTEGER"}]
    assert "published_join_hints" not in catalog.enrich(
        schema, runtime_identifiers={"parent": {"id"}}
    )


def test_catalog_hash_tampering_and_unknown_database_are_rejected(catalog_source):
    root, path, _lock = catalog_source
    with pytest.raises(ValueError, match="not in"):
        PublishedCatalog.from_bird(root, "unknown")
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="integrity"):
        PublishedCatalog.from_bird(root, "fixture")


def test_database_association_requires_pinned_bytes_not_only_catalog_id(catalog_source, tmp_path):
    root, _path, lock = catalog_source
    database = tmp_path / "registered-snapshot"
    database.write_bytes(b"Software association fixture, not benchmark data")
    lock["database_source"]["images"]["fixture"]["database_sha256"] = hashlib.sha256(
        database.read_bytes()
    ).hexdigest()
    catalog = PublishedCatalog.from_bird(root, "fixture")
    catalog.verify_database(database)
    database.write_bytes(b"Different bytes with the same registered database identity")
    with pytest.raises(ValueError, match="exact original database snapshot"):
        catalog.verify_database(database)


def test_database_association_refuses_missing_published_database_digest(catalog_source, tmp_path):
    root, _path, _lock = catalog_source
    catalog = PublishedCatalog.from_bird(root, "fixture")
    with pytest.raises(ValueError, match="pinned database snapshot"):
        catalog.verify_database(tmp_path / "not-opened")


def test_catalog_cannot_follow_a_schema_symlink_outside_cache(catalog_source, tmp_path):
    root, path, _lock = catalog_source
    outside = tmp_path / "outside.json"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    with pytest.raises(ValueError, match="inside"):
        PublishedCatalog.from_bird(root, "fixture")


@pytest.mark.parametrize(
    "ddl",
    [
        "DROP TABLE parent",
        "PRAGMA query_only=OFF",
        "ATTACH DATABASE '/tmp/x' AS x",
        "CREATE TABLE x AS SELECT 1",
        "CREATE VIEW x AS SELECT 1",
        "CREATE TABLE x(id INTEGER); DELETE FROM x;",
    ],
)
def test_publisher_ddl_is_parse_only_allowlisted_metadata(catalog_source, monkeypatch, ddl):
    root, path, lock = catalog_source
    path.write_text(json.dumps({"fixture": ddl}))
    lock["files"]["baseline_inference/schemas/sqlite.json"] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    monkeypatch.setattr(
        sqlite3, "connect", lambda *a, **kw: pytest.fail("Metadata must never execute DDL")
    )
    with pytest.raises((ValueError, TypeError)):
        PublishedCatalog.from_bird(root, "fixture")


def test_comments_have_bounded_literal_examples_and_never_eval_code():
    metadata = grounding._comment_metadata(
        ["d" * 500 + "; example: [1, 2, 3, '" + "s" * 500 + "']"]
    )
    assert len(metadata["description"]) == 240
    assert metadata["description_truncated"] is True
    assert metadata["examples"] == [1, 2]
    assert metadata["examples_truncated"] is True
    assert (
        grounding._comment_metadata(["unsafe; example: [__import__('os').getcwd()]"])[
            "examples_unavailable"
        ]
        is True
    )


def test_database_enrichment_and_compact_constraints_are_runtime_grounded(
    catalog_source, mechanism_db
):
    root, _path, _lock = catalog_source
    db = SQLiteDatabase(mechanism_db.path, catalog=PublishedCatalog.from_bird(root, "fixture"))
    raw = mechanism_db.describe_table("child")
    enriched = db.describe_table("child")
    assert "provenance" not in raw
    assert enriched["columns"][1]["description"] == "Revenue amount"
    assert enriched["foreign_keys"] == raw["foreign_keys"]
    compact = compact_schema(enriched)
    assert '"Total Value" REAL' in compact["ddl"]
    assert 'FOREIGN KEY ("parent_id") REFERENCES "parent" ("id")' in compact["ddl"]
    assert "hidden" not in compact["columns"][0]
    assert compact["columns"][1]["examples"] == [1.5, 2.5]
    assert isinstance(sqlglot.parse_one(compact["ddl"], read="sqlite"), sqlglot.exp.Create)
    parent = compact_schema(db.describe_table("parent"))
    assert 'PRIMARY KEY ("id")' in parent["ddl"]


def test_compact_schema_preserves_implicit_fk_and_marks_generated_summary(mechanism_db):
    implicit = compact_schema(mechanism_db.describe_table("implicit_fk"))
    assert 'REFERENCES "parent"\n' in implicit["ddl"]
    generated = compact_schema(mechanism_db.describe_table("generated"))
    assert '"a" INTEGER NOT NULL' in generated["ddl"]
    assert generated["columns"][1]["hidden_kind"] == 2
    assert "not reconstructed" in generated["ddl_note"]


def test_compact_schema_quotes_identifiers_and_orders_composite_constraints():
    schema = {
        "table": 'odd"table',
        "columns": [
            {"name": "second", "type": "INTEGER", "nullable": False, "primary_key_position": 2},
            {"name": "first", "type": "INTEGER", "nullable": False, "primary_key_position": 1},
        ],
        "foreign_keys": [
            {
                "id": 0,
                "sequence": 1,
                "from": "second",
                "table": "parent",
                "to": "b",
                "on_delete": "CASCADE",
            },
            {
                "id": 0,
                "sequence": 0,
                "from": "first",
                "table": "parent",
                "to": "a",
                "on_delete": "CASCADE",
            },
        ],
    }
    ddl = compact_schema(schema)["ddl"]
    assert 'CREATE TABLE "odd""table"' in ddl
    assert 'PRIMARY KEY ("first", "second")' in ddl
    assert 'FOREIGN KEY ("first", "second") REFERENCES "parent" ("a", "b") ON DELETE CASCADE' in ddl


def test_validation_compiles_without_executing_rows_or_functions(mechanism_db):
    assert mechanism_db.validate_sql("SELECT zeroblob(2000000)")["valid"] is True
    with pytest.raises(QueryError):
        mechanism_db.execute("SELECT zeroblob(2000000)")
    assert (
        mechanism_db.validate_sql(
            "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM n) SELECT SUM(x) FROM n"
        )["valid"]
        is True
    )


def test_validation_returns_actionable_bounded_missing_identifier_feedback(mechanism_db):
    result = mechanism_db.validate_sql("SELECT c.TotalValue FROM child AS c")
    assert result["valid"] is False
    assert result["error_code"] == "UNKNOWN_COLUMN"
    assert any('"child"."Total Value"' in item for item in result["suggestions"])
    result = mechanism_db.validate_sql("SELECT * FROM chlid")
    assert result["error_code"] == "UNKNOWN_TABLE"
    assert any('"child"' in item for item in result["suggestions"])
    assert len(json.dumps(result).encode()) < 2048
    assert str(mechanism_db.path) not in json.dumps(result)


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM child",
        "PRAGMA query_only=OFF",
        "ATTACH ':memory:' AS x",
        "SELECT 1; SELECT 2",
        "SELECT load_extension('/tmp/module')",
    ],
)
def test_validation_cannot_bypass_read_only_engine(mechanism_db, sql):
    before = hashlib.sha256(mechanism_db.path.read_bytes()).hexdigest()
    assert mechanism_db.validate_sql(sql)["valid"] is False
    assert hashlib.sha256(mechanism_db.path.read_bytes()).hexdigest() == before


def test_validation_authorizer_survives_parser_gate_bypass(mechanism_db, monkeypatch):
    monkeypatch.setattr("dcma.nlq.database._validate_select", lambda sql: None)
    result = mechanism_db.validate_sql("DELETE FROM child")
    assert result["valid"] is False
    assert result["error_code"] == "QUERY_REJECTED"


def test_lookup_exact_casefold_unicode_and_null_keep_original_cells(mechanism_db):
    assert mechanism_db.lookup_values("statuses", "value", "Banned")["values"] == ["Banned"]
    result = mechanism_db.lookup_values("statuses", "value", "banned")
    assert result["values"] == ["BANnED", "Banned"]
    assert result["match_mode"] == "casefold"
    assert mechanism_db.lookup_values("statuses", "value", "STRASSE")["values"] == ["Straße"]
    assert mechanism_db.lookup_values("statuses", "value", None)["values"] == [None]
    assert mechanism_db.lookup_values("child", "Total Value", 1.25)["values"] == [1.25]
    assert mechanism_db.lookup_values("statuses", "value", "O'Reilly")["values"] == ["O'Reilly"]


def test_lookup_limits_identifiers_injection_and_deadlines(mechanism_db):
    result = mechanism_db.lookup_values("statuses", "value", "banned", limit=1)
    assert len(result["values"]) == 1 and result["truncated"] is True
    assert mechanism_db.lookup_values("statuses", "value", "'; DROP TABLE child;--")["values"] == []
    with pytest.raises(QueryRejected, match="Valid column hints"):
        mechanism_db.lookup_values("child", "TotalValue", "x")
    with pytest.raises(QueryRejected, match="Total Value"):
        mechanism_db.sample_values("child", "TotalValue")
    with pytest.raises(QueryRejected):
        mechanism_db.lookup_values("statuses", "value; DROP TABLE child", "x")
    with pytest.raises(QueryTimeout):
        mechanism_db.lookup_values("statuses", "value", "x", timeout_seconds=0)
    assert mechanism_db.validate_sql("SELECT 1", timeout_seconds=0)["error_code"] == "TIMEOUT"
    with pytest.raises(QueryError):
        mechanism_db.execute("SELECT _dcma_casefold('Banned')")
    assert mechanism_db.execute("SELECT count(*) FROM child")["rows"] == [[1]]


@pytest.mark.parametrize("term", [True, [], {}, float("nan"), float("inf"), 2**80, "x" * 1025])
def test_lookup_scalar_allowlist(mechanism_db, term):
    with pytest.raises(QueryRejected):
        mechanism_db.lookup_values("statuses", "value", term)


def test_all_original_bird_metadata_loads_without_annotation_or_csv_reads(monkeypatch):
    root_value = os.environ.get("BIRD_DATA_ROOT")
    if not root_value:
        pytest.skip("Set BIRD_DATA_ROOT for read-only original metadata integration")
    root = Path(root_value)
    original_open = Path.open
    opened = []

    def guarded_open(path, *args, **kwargs):
        opened.append(path)
        if path.suffix == ".csv" or path.name == "mini_dev_sqlite.jsonl":
            pytest.fail("Grounding must not read annotations, CSV data, or gold SQL")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    lock = grounding.read_lock()
    catalogs = {
        name: PublishedCatalog.from_bird(root, name) for name in lock["database_source"]["images"]
    }
    assert len(catalogs) == 11
    assert sum(len(catalog._tables) for catalog in catalogs.values()) == 76
    financial = catalogs["financial"]
    path = root / "databases/financial/financial.sqlite"
    before = hashlib.sha256(path.read_bytes()).hexdigest()
    db = SQLiteDatabase(path, catalog=financial, max_metadata_bytes=65536)
    schema = db.describe_table("district")
    a11 = next(column for column in schema["columns"] if column["name"] == "A11")
    assert a11["description"] == "average salary"
    assert schema["provenance"]["sha256"] == lock["files"]["baseline_inference/schemas/sqlite.json"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == before
    assert not any(path.name == "mini_dev_sqlite.jsonl" for path in opened)
