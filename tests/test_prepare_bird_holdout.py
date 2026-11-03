"""ID/history software mechanics only; no generated benchmark tasks or labels."""

from __future__ import annotations

import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_bird_holdout.py"
_SPEC = importlib.util.spec_from_file_location("prepare_bird_holdout_script", _SCRIPT)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


def lock():
    return {
        "dataset": "unit-id-metadata",
        "revision": "fixed-unit-revision",
        "files": {"data/mini_dev_sqlite.jsonl": "a" * 64},
        "database_source": {"images": {f"db{i}": {} for i in range(11)}},
    }


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def test_projection_discards_sql_evidence_status_outcomes_and_labels():
    source = {
        "request": {
            "database_id": "unit",
            "question": "Software request fingerprint fixture",
            "evidence": "Never retain this evidence",
        },
        "sql": "Never retain this SQL",
        "SQL": "Never retain reference SQL",
        "status": "Never retain an outcome",
        "scores": {"correct": True},
        "metrics": {"turns": 1, "input_tokens": 20},
    }
    result = runner.projected_json(json.dumps(source))
    assert result == {
        "request": {"database_id": "unit", "question": "Software request fingerprint fixture"},
        "metrics": {"turns": 1, "input_tokens": 20},
    }


def test_request_fingerprint_handles_submission_whitespace_and_case():
    first = runner.request_fingerprint(
        {"database_id": "unit", "question": "Software request fixture"}
    )
    assert first == runner.request_fingerprint(
        {"request": {"database_id": "unit", "question": "  SOFTWARE\nrequest  fixture "}}
    )
    assert first != runner.request_fingerprint(
        {"database_id": "other", "question": "Software request fixture"}
    )


def test_native_history_uses_only_recorded_ids_not_unattempted_configuration(tmp_path):
    path = tmp_path / "partial.json"
    source = {
        "configuration": {
            "dataset": lock()["dataset"],
            "revision": lock()["revision"],
            "provider_name": "ollama",
            "model": "unit-local",
            "question_ids": list(range(500)),
        },
        "runs": [
            {
                "question_id": 7,
                "database_id": "db7",
                "sql": "Discard this",
                "run": {"status": "ignored", "metrics": {"turns": 0}},
            }
        ],
    }
    write_json(path, source)
    found, kind, digest = runner.scan_json(path, lock(), {7: "db7"}, {})
    assert found == {7} and "conservative" in kind and len(digest) == 64


def test_reference_and_evaluator_controls_are_not_model_history(tmp_path):
    path = tmp_path / "reference-check.json"
    write_json(
        path,
        {
            "dataset": lock()["dataset"],
            "results": [{"question_id": i, "correct": True} for i in range(500)],
        },
    )
    assert runner.scan_json(path, lock(), {i: f"db{i % 11}" for i in range(500)}, {})[0] == set()


def test_single_query_fingerprint_finds_exposure_without_exporting_text(tmp_path):
    request = {"database_id": "unit", "question": "Software request fixture"}
    path = tmp_path / "query.json"
    write_json(path, {"request": request, "metrics": {"turns": 1}, "sql": "Discard this SQL"})
    found, kind, _ = runner.scan_json(
        path, lock(), {}, {runner.request_fingerprint(request): {123}}
    )
    assert found == {123} and kind == "single_query_model_attempt"


def test_jobstore_reads_started_requests_readonly_without_using_outcomes(tmp_path):
    path = tmp_path / "jobs.sqlite3"
    request = {"request": {"database_id": "unit", "question": "Software request fixture"}}
    with sqlite3.connect(path) as con:
        con.executescript(
            "CREATE TABLE jobs(id TEXT, request TEXT, result TEXT); CREATE TABLE events(job TEXT,payload TEXT);"
        )
        con.execute("INSERT INTO jobs VALUES(?,?,?)", ("started", json.dumps(request), None))
        con.execute("INSERT INTO jobs VALUES(?,?,?)", ("queued", json.dumps(request), None))
        con.execute(
            "INSERT INTO events VALUES(?,?)",
            ("started", json.dumps({"kind": "model_started", "sql": "Never inspect this"})),
        )
    before = path.read_bytes()
    found, audit = runner.scan_jobs(path, {runner.request_fingerprint(request): {125}})
    assert found == {125} and audit["matched_requests"] == 1
    assert audit["requests_without_inference_evidence"] == 1
    assert "question" not in runner.canonical(audit) and path.read_bytes() == before


def test_history_deduplicates_ids_and_snapshot_counts_across_copies(tmp_path):
    roots = [tmp_path / "first", tmp_path / "second"]
    source = {
        "configuration": {
            "dataset": lock()["dataset"],
            "revision": lock()["revision"],
            "provider_name": "ollama",
            "model": "unit",
        },
        "runs": [{"question_id": 4, "database_id": "db4"}],
    }
    for root in roots:
        write_json(root / ".runs/native.json", source)
        write_json(root / ".runs/reference.json", {"results": [{"question_id": 299}]})
    found, audit = runner.scan_history(roots, lock(), [{"question_id": 4, "db_id": "db4"}], {})
    assert found == {4} and audit["json_artifacts_scanned"] == 4
    assert audit["unique_inference_history_snapshots"] == 1
    assert audit["non_inference_or_reference_artifacts_ignored"] == 2


def test_allocator_exact_count_database_coverage_and_disjoint_ids():
    rows = [{"question_id": i, "db_id": f"db{i % 11}"} for i in range(500)]
    excluded = set(range(111))
    first = runner.select(rows, excluded)
    assert first == runner.select(rows, excluded)
    ids, quotas, eligible = first
    assert len(ids) == 24 and len(set(ids)) == 24 and not set(ids) & excluded
    assert len(quotas) == 11 and min(quotas.values()) >= 1 and sum(quotas.values()) == 24
    assert ids == sorted(ids) and sum(eligible.values()) == 389
    with pytest.raises(ValueError):
        runner.select(rows, excluded, count=10)


def test_prepare_metadata_and_extra_history_exclusion(tmp_path, monkeypatch):
    rows = [{"question_id": i, "db_id": f"db{i % 11}"} for i in range(500)]
    source = {
        "dataset": lock()["dataset"],
        "revision": lock()["revision"],
        "annotation_sha256": lock()["files"]["data/mini_dev_sqlite.jsonl"],
        "count": 100,
        "question_ids": list(range(100)),
        "excluded_question_ids": list(range(100, 111)),
    }
    path = tmp_path / "dev.json"
    write_json(path, source)
    monkeypatch.setattr(runner, "read_lock", lock)
    monkeypatch.setattr(runner, "annotation_metadata", lambda *_: (rows, {}))
    monkeypatch.setattr(
        runner, "scan_history", lambda *_: ({111}, {"observed_model_attempt_question_ids": [111]})
    )
    result = runner.prepare(tmp_path, path, [tmp_path])
    assert result["exclusion_groups"]["history_ids_additional_to_dev_and_debug"] == [111]
    assert not set(result["question_ids"]) & set(range(112))
    assert result["claims"]["model_training_contamination"] == "unknown"
    assert not result["claims"]["official_blind_test"]
    assert not result["claims"]["holdout_inference_performed"]
    assert not result["claims"]["holdout_grading_performed"]
    assert sum(result["database_counts"].values()) == 24
    assert "SQL" not in result and "question" not in result and "outcomes" not in result


def test_existing_manifest_cannot_be_overwritten(tmp_path):
    path = tmp_path / "holdout.json"
    runner.publish({"question_ids": [1]}, path)
    before = path.read_bytes()
    with pytest.raises(FileExistsError):
        runner.publish({"question_ids": [2]}, path)
    assert path.read_bytes() == before


def test_cli_requires_explicit_checkouts_before_data_history_or_preparation(
    tmp_path, monkeypatch, capsys
):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Missing checkout arguments must fail before any inspection or preparation")

    for name in ("read_lock", "annotation_metadata", "scan_history", "prepare", "publish"):
        monkeypatch.setattr(runner, name, forbidden)
    output = tmp_path / "uncreated" / "holdout.json"
    with pytest.raises(SystemExit) as error:
        runner.main(["--root", str(tmp_path / "missing-data"), "--output", str(output)])
    assert error.value.code == 2
    assert "--checkout" in capsys.readouterr().err
    assert not output.parent.exists()


def test_cli_forwards_every_explicit_checkout_without_implicit_defaults(
    tmp_path, monkeypatch, capsys
):
    checkouts = [tmp_path / "first-checkout", tmp_path / "second-checkout"]
    output = tmp_path / "holdout.json"
    received = []

    def prepare(root, manifest, roots, *, count, seed):
        received.append((root, manifest, roots, count, seed))
        return {
            "count": count,
            "excluded_question_ids": [],
            "database_counts": {},
            "exclusion_groups": {"history_ids_additional_to_dev_and_debug": []},
        }

    monkeypatch.setattr(runner, "prepare", prepare)
    runner.main(
        [
            "--root",
            str(tmp_path / "metadata"),
            "--development-manifest",
            str(tmp_path / "development.json"),
            "--checkout",
            str(checkouts[0]),
            "--checkout",
            str(checkouts[1]),
            "--output",
            str(output),
        ]
    )
    assert received == [(tmp_path / "metadata", tmp_path / "development.json", checkouts, 24, 42)]
    assert output.is_file()
    assert json.loads(capsys.readouterr().out)["manifest"] == str(output)
