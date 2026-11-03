"""Offline diagnostic checks; SQL literals here are software parser fixtures only."""

from __future__ import annotations

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

from dcma.nlq import embeddings, providers
from dcma.nlq.dataset import DEFAULT_ROOT, BirdDataset, read_lock


@pytest.fixture
def audit_module(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "retrieval_audit_fixture", scripts / "audit_schema_retrieval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def publisher_root():
    root = Path(os.environ.get("BIRD_DATA_ROOT", DEFAULT_ROOT))
    if (
        not (root / "upstream/data/mini_dev_sqlite.jsonl").is_file()
        or not (root / "databases/card_games/card_games.sqlite").is_file()
    ):
        pytest.skip("Original publisher cache is not acquired")
    return root


@pytest.mark.parametrize(
    "sql,expected",
    [
        ('SELECT * FROM "source a" AS x', ["source a"]),
        ('WITH cte AS (SELECT * FROM "source a") SELECT * FROM cte', ["source a"]),
        ('SELECT * FROM (SELECT * FROM "source a") derived JOIN b ON 1=1', ["b", "source a"]),
        ("SELECT * FROM B UNION SELECT * FROM b", ["b"]),
        (
            'SELECT * FROM b WHERE EXISTS (SELECT 1 FROM "source a" WHERE "source a".id=b.id)',
            ["b", "source a"],
        ),
        ('WITH b AS (SELECT * FROM "source a") SELECT * FROM b', ["source a"]),
        ("SELECT * FROM main.b", ["b"]),
        ("SELECT 1", []),
    ],
)
def test_scope_labels_resolve_aliases_ctes_subqueries_case_and_unions(audit_module, sql, expected):
    assert audit_module.required_tables(sql, ["source a", "b"]) == expected


@pytest.mark.parametrize(
    "sql,code",
    [
        ("SELECT * FROM missing", "reference_table_not_in_runtime_schema"),
        ("SELECT * FROM attached.b", "reference_source_unsupported"),
        ("SELECT * FROM json_each('[1]')", "reference_source_unsupported"),
        ("SELECT * FROM", "reference_parse_or_scope_error"),
        ("SELECT * FROM b; SELECT * FROM b", "reference_not_one_query"),
        ("DELETE FROM b", "reference_not_one_query"),
        ("", "reference_sql_missing"),
    ],
)
def test_unresolved_or_unsupported_reference_is_explicit_and_never_leaks_sql(
    audit_module, sql, code
):
    with pytest.raises(audit_module.ReferenceLabelError) as error:
        audit_module.required_tables(sql, ["b"])
    assert str(error.value) == code


def test_ambiguous_runtime_identifiers_are_not_silently_collapsed(audit_module):
    with pytest.raises(audit_module.ReferenceLabelError, match="ambiguous_runtime"):
        audit_module.required_tables("SELECT * FROM a", ["a", "A"])


def test_metadata_only_retrieval_receives_original_public_query_not_gold(
    audit_module, publisher_root, monkeypatch
):
    published = next(row for row in BirdDataset(publisher_root).rows() if row["question_id"] == 54)
    captures = []
    packets = []
    original = audit_module.SchemaRetriever

    class CapturingRetriever:
        def __init__(self, schemas, *, database_id):
            assert database_id == published["db_id"]
            encoded = json.dumps(schemas)
            assert published["question"] not in encoded
            assert published["SQL"] not in encoded
            self.retriever = original(schemas, database_id=database_id)

        @property
        def metadata(self):
            return self.retriever.metadata

        def retrieve(self, query, **kwargs):
            assert query == published["question"] + "\nSupporting evidence:\n" + (
                published["evidence"] or ""
            )
            assert published["SQL"] not in query
            captures.append(kwargs)
            packet = self.retriever.retrieve(query, **kwargs)
            packets.append(packet)
            return packet

    def forbidden(*_a, **_kw):
        pytest.fail("BM25 diagnostic must not construct/call text or embedding providers")

    monkeypatch.setattr(audit_module, "SchemaRetriever", CapturingRetriever)
    monkeypatch.setattr(providers, "_request_json", forbidden)
    monkeypatch.setattr(embeddings, "create_embedding_provider", forbidden)
    report = audit_module.run_audit(publisher_root, question_ids=[54])
    assert captures == [{"top_k": 4, "max_context_bytes": 24000}]
    assert report["summary"]["questions_selected"] == 1
    assert report["summary"]["reference_label_errors"] == 0
    assert report["summary"]["retrieval_errors"] == 0
    assert report["summary"]["model_calls"] == report["summary"]["embedding_calls"] == 0
    record = report["records"][0]
    database = audit_module.SQLiteDatabase(
        BirdDataset(publisher_root).database_path(published["db_id"])
    )
    available = [table["name"] for table in database.list_tables()["tables"]]
    assert record["required_tables"] == audit_module.required_tables(published["SQL"], available)
    assert record["retrieved_payload_bytes"] <= 24000
    assert record["raw_retrieval_packet_bytes"] == len(audit_module._json(packets[0]).encode())
    assert record["retrieved_context_bytes"] == len(
        audit_module._json(
            {
                "tool": "retrieved_schema_context",
                "untrusted_result": audit_module.prompt_context(packets[0]),
            }
        ).encode()
    )
    assert "prompt_context" in report["configuration"]["context_serialization"]
    assert (
        record["context_ratio_to_full"]
        == record["retrieved_context_bytes"] / record["full_compact_context_bytes"]
    )
    serialized = json.dumps(report)
    assert published["question"] not in serialized and published["SQL"] not in serialized
    assert "schemas" not in report["records"][0]
    config = report["configuration"]
    assert config["revision"] == read_lock()["revision"]
    assert config["annotation_sha256"] == read_lock()["files"]["data/mini_dev_sqlite.jsonl"]
    assert (
        config["catalog_provenance"][published["db_id"]]["sha256"]
        == read_lock()["files"]["baseline_inference/schemas/sqlite.json"]
    )
    assert "src/dcma/nlq/workflow.py" in config["source"]["files"]
    assert (
        config["database_sha256"][published["db_id"]]
        == read_lock()["database_source"]["images"][published["db_id"]]["database_sha256"]
    )


def test_label_error_kept_in_selected_denominator_not_silently_excluded(
    audit_module, publisher_root, monkeypatch
):
    def unresolved(*_a):
        raise audit_module.ReferenceLabelError("reference_scope_unresolved")

    monkeypatch.setattr(audit_module, "required_tables", unresolved)
    report = audit_module.run_audit(publisher_root, question_ids=[54])
    assert report["summary"]["questions_selected"] == 1
    assert report["summary"]["reference_label_errors"] == 1
    assert report["summary"]["reference_labels_resolved"] == 0
    assert report["summary"]["required_table_recall_micro"] is None
    assert report["summary"]["all_required_coverage_selected_denominator"] == 0
    assert report["summary"]["all_required_coverage_resolved_denominator"] is None
    assert report["records"][0]["reference_label_error"] == "reference_scope_unresolved"


def test_retrieval_error_counts_missing_tables_and_retains_safe_error_only(
    audit_module, publisher_root, monkeypatch
):
    class FailingRetriever:
        def __init__(self, *_a, **_kw):
            self.metadata = {"method": "bm25", "corpus_sha256": "software-error-fixture"}

        def retrieve(self, *_a, **_kw):
            raise ValueError("sensitive runtime excerpt must not appear in report")

    monkeypatch.setattr(audit_module, "SchemaRetriever", FailingRetriever)
    report = audit_module.run_audit(publisher_root, question_ids=[54])
    assert report["summary"]["retrieval_errors"] == 1
    assert report["summary"]["required_table_recall_micro"] == 0
    assert report["summary"]["all_required_coverage_selected_denominator"] == 0
    assert report["records"][0]["missing_tables"]
    assert "sensitive runtime" not in json.dumps(report)


def test_bad_selection_or_options_fail_before_dataset_access(audit_module, monkeypatch, tmp_path):
    monkeypatch.setattr(audit_module, "BirdDataset", lambda *_a: pytest.fail("No dataset work"))
    with pytest.raises(ValueError):
        audit_module.run_audit(top_k=True)
    with pytest.raises(ValueError):
        audit_module.run_audit(question_ids=[1], selection=tmp_path / "unopened.json")


def test_cli_refuses_overwrite_before_reading_dataset(audit_module, monkeypatch, tmp_path):
    output = tmp_path / "preserved.json"
    output.write_text('{"preserve":true}')
    monkeypatch.setattr(
        audit_module, "run_audit", lambda *_a, **_kw: pytest.fail("No dataset work")
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["audit", "--selection", str(tmp_path / "unopened.json"), "--output", str(output)],
    )
    with pytest.raises(SystemExit) as error:
        audit_module.main()
    assert error.value.code == 2
    assert output.read_text() == '{"preserve":true}'


def test_source_drift_aborts_instead_of_publishing_mixed_measurement(
    audit_module, publisher_root, monkeypatch
):
    calls = iter([{"sha256": "before"}, {"sha256": "after"}])
    monkeypatch.setattr(audit_module, "_fingerprint", lambda: next(calls))
    with pytest.raises(ValueError, match="changed during measurement"):
        audit_module.run_audit(publisher_root, question_ids=[54])
