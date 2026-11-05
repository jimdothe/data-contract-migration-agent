"""Offline guards for the separate, predeclared public-project smoke runner."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import duckdb
import pytest

from dcma.acquire import ROOT, digest

_SPEC = importlib.util.spec_from_file_location(
    "external_validation_script", ROOT / "scripts/validate_external_project.py"
)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


def test_external_plan_covers_all_models_and_is_separate_from_original_suite():
    plan = runner.load_plan()
    assert plan["revision"] == "fd7bfacae4f497ff044a6a0275268676bf1b64c3"
    assert len(plan["files"]) == 10
    assert len(plan["cases"]) == 5
    assert "LICENSE" in plan["files"]
    assert "not a blind" in plan["purpose"]
    assert not any(
        request["request"]["project_id"] in {"tpch001", "mrr001"} for request in plan["cases"]
    )


def test_plan_rejects_incomplete_model_expectations(tmp_path):
    plan = runner.load_plan()
    plan["cases"][0]["expected_observations"].pop("customers")
    path = tmp_path / "bad-plan.json"
    path.write_text(json.dumps(plan))
    with pytest.raises(ValueError, match="complete model scope"):
        runner.load_plan(path)


def test_acquisition_verifies_cached_git_blob_without_using_network(tmp_path, monkeypatch):
    data = b"select 1 as id\n"
    file = tmp_path / "model.sql"
    file.write_bytes(data)
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    monkeypatch.setattr(runner, "urlopen", lambda *_a, **_k: pytest.fail("Unexpected network read"))
    plan = {"files": {"model.sql": blob}}
    records = runner.acquire(plan, tmp_path)
    assert records == [{"path": "model.sql", "git_blob": blob, "sha256": digest(file)}]
    file.write_bytes(b"select 2 as id\n")
    with pytest.raises(ValueError, match="Pinned Git blob mismatch"):
        runner.acquire(plan, tmp_path)
    assert file.read_bytes() == b"select 2 as id\n"


def test_seed_adaptation_preserves_original_artifacts_and_model_sql():
    seed = "seed.jaffle_shop.raw_customers"
    model = "model.jaffle_shop.stg_customers"
    manifest = {
        "nodes": {
            seed: {
                "resource_type": "seed",
                "package_name": "jaffle_shop",
                "name": "raw_customers",
                "alias": "raw_customers",
                "schema": "main",
                "database": "jaffle",
            },
            model: {
                "resource_type": "model",
                "raw_code": "select * from {{ ref('raw_customers') }}",
                "compiled_code": 'select * from "jaffle"."main"."raw_customers"',
                "depends_on": {"nodes": [seed]},
            },
        },
        "sources": {},
        "child_map": {seed: [model], model: []},
        "parent_map": {seed: [], model: [seed]},
    }
    catalog = {"nodes": {seed: {"columns": {"id": {"type": "INTEGER"}}}, model: {}}, "sources": {}}
    before_manifest, before_catalog = copy.deepcopy(manifest), copy.deepcopy(catalog)
    adapted, adapted_catalog, replacements = runner.adapt_seed_sources(manifest, catalog)
    source = "source.jaffle_shop.raw_customers"
    assert manifest == before_manifest and catalog == before_catalog
    assert replacements == {seed: source}
    assert adapted["nodes"][model]["compiled_code"] == manifest["nodes"][model]["compiled_code"]
    assert adapted["nodes"][model]["raw_code"] == manifest["nodes"][model]["raw_code"]
    assert adapted["nodes"][model]["depends_on"]["nodes"] == [source]
    assert adapted["child_map"][source] == [model]
    assert adapted["parent_map"][model] == [source]
    assert adapted_catalog["sources"][source] == catalog["nodes"][seed]
    assert seed not in adapted["nodes"] and seed not in adapted_catalog["nodes"]


def test_prepared_source_integrity_is_rechecked(tmp_path):
    file = tmp_path / "model.sql"
    file.write_text("select 1 as id")
    provenance = {
        "prepared_file_sha256": {"model.sql": digest(file)},
        "upstream_files": [{"path": "model.sql", "sha256": digest(file)}],
    }
    runner.validate_prepared(tmp_path, provenance)
    file.write_text("select 2 as id")
    with pytest.raises(ValueError, match="External baseline integrity mismatch"):
        runner.validate_prepared(tmp_path, provenance)


def synthetic_external_project(root: Path) -> dict:
    """A view-containing baseline and independent, materialized reference bags."""
    with duckdb.connect(str(root / "jaffle.duckdb")) as connection:
        connection.execute("CREATE TABLE raw(a INTEGER NOT NULL)")
        connection.execute("INSERT INTO raw VALUES (1),(2)")
        connection.execute("CREATE VIEW parent AS SELECT a FROM jaffle.main.raw")
        connection.execute("CREATE TABLE child AS SELECT a FROM parent")
    with duckdb.connect(str(root / "reference-outputs.duckdb")) as connection:
        for model in ("parent", "child"):
            connection.execute(f"CREATE TABLE {model}(a INTEGER)")
            connection.execute(f"INSERT INTO {model} VALUES (1),(2)")
    nodes = {
        "model.unit.parent": {
            "resource_type": "model",
            "name": "parent",
            "compiled_code": "SELECT a FROM jaffle.main.raw",
            "depends_on": {"nodes": []},
        },
        "model.unit.child": {
            "resource_type": "model",
            "name": "child",
            "compiled_code": "SELECT a FROM jaffle.main.parent",
            "depends_on": {"nodes": ["model.unit.parent"]},
        },
    }
    runner.write_json(root / "target/dcma-manifest.json", {"nodes": nodes})
    return {"model_order": ["parent", "child"]}


def test_disposable_oracle_cannot_use_stale_outputs_or_call_assessment(tmp_path, monkeypatch):
    plan = synthetic_external_project(tmp_path)
    database_hash = digest(tmp_path / "jaffle.duckdb")
    monkeypatch.setattr(
        runner, "Investigation", lambda *_a, **_k: pytest.fail("Oracle called assessment")
    )
    case = {
        "request": {
            "request_id": "rename",
            "project_id": "unit",
            "table": "raw",
            "column": "a",
            "kind": "rename",
            "new_name": "renamed",
        },
        "expected_observations": {"parent": "failed", "child": "blocked"},
    }
    report = runner.observe_case(case, plan, tmp_path, tmp_path)
    assert report["expected_observations_match"]
    assert report["unchanged_rebuild_control"]["child"]["status"] == "unchanged"
    assert digest(tmp_path / "jaffle.duckdb") == database_hash
    assert not list(tmp_path.glob("rename-*"))


def test_future_value_witness_is_separate_from_ddl_only_observation(tmp_path):
    plan = synthetic_external_project(tmp_path)
    case = {
        "request": {
            "request_id": "relax",
            "project_id": "unit",
            "table": "raw",
            "column": "a",
            "kind": "nullability",
            "nullable": True,
        },
        "challenge_sql": "UPDATE raw SET a=NULL WHERE a=1",
        "expected_observations": {"parent": "changed", "child": "changed"},
    }
    report = runner.observe_case(case, plan, tmp_path, tmp_path)
    assert report["expected_observations_match"]
    assert report["ddl_only_preserves_rows_before_future_witness"]
    assert report["challenge"]["changed_source_rows"] == 1
    assert report["outcomes"]["child"]["differing_rows_with_multiplicity"] == 2


def test_empty_future_witness_is_rejected(tmp_path):
    plan = synthetic_external_project(tmp_path)
    case = {
        "request": {
            "request_id": "empty-witness",
            "project_id": "unit",
            "table": "raw",
            "column": "a",
            "kind": "nullability",
            "nullable": True,
        },
        "challenge_sql": "UPDATE raw SET a=NULL WHERE a=999",
        "expected_observations": {"parent": "unchanged", "child": "unchanged"},
    }
    with pytest.raises(ValueError, match="changed no source rows"):
        runner.observe_case(case, plan, tmp_path, tmp_path)


@pytest.mark.parametrize("occupied_kind", ["file", "symlink", "dangling_symlink"])
@pytest.mark.parametrize("occupied_output", ["full", "summary"])
def test_occupied_output_cannot_start_work(tmp_path, monkeypatch, occupied_kind, occupied_output):
    full, summary = tmp_path / "full.json", tmp_path / "summary.json"
    occupied = full if occupied_output == "full" else summary
    if occupied_kind == "file":
        occupied.write_text("existing measurement")
    else:
        target = tmp_path / "target.json"
        if occupied_kind == "symlink":
            target.write_text("existing measurement")
        occupied.symlink_to(target)
    monkeypatch.setattr(
        runner,
        "load_plan",
        lambda *_a: pytest.fail("Occupied output started plan/preparation work"),
    )
    work = tmp_path / "work"
    with pytest.raises(FileExistsError, match="create-only"):
        runner.run(tmp_path / "plan.json", work, full, summary_output=summary)
    assert not work.exists()
    if occupied_kind == "file":
        assert occupied.read_text() == "existing measurement"
    else:
        assert occupied.is_symlink()


@pytest.fixture
def publication_run(tmp_path, monkeypatch):
    """Isolate publication/provenance guards without network or database setup."""
    plan_path = tmp_path / "plan.json"
    plan_path.write_text("{}")
    monkeypatch.setattr(runner, "load_plan", lambda *_a: {"cases": [], "purpose": "guard test"})
    monkeypatch.setattr(
        runner,
        "prepare",
        lambda *_a: (tmp_path, {"prepared_file_sha256": {}, "upstream_files": []}),
    )
    monkeypatch.setattr(runner, "fixture_fingerprints", lambda *_a: {"fixture": "unchanged"})
    monkeypatch.setattr(
        runner,
        "source_provenance",
        lambda: {"files": {"solver": "unchanged"}, "aggregate_sha256": "unchanged"},
    )
    monkeypatch.setattr(runner, "dependency_provenance", lambda: {"dependency": "unchanged"})
    return plan_path, tmp_path / "work", tmp_path / "result.json"


def test_racing_writer_cannot_be_overwritten(publication_run, monkeypatch):
    from dcma import benchmark

    _plan, _work, output = publication_run
    original_link = benchmark.os.link

    def competitor(source, destination):
        destination.write_text("competing measurement")
        original_link(source, destination)

    monkeypatch.setattr(benchmark.os, "link", competitor)
    with pytest.raises(FileExistsError):
        runner.run(*publication_run)
    assert output.read_text() == "competing measurement"
    assert not list(output.parent.glob(".dcma-report-*.tmp"))


@pytest.mark.parametrize("changed", ["solver_source", "runner", "plan", "fixtures", "dependencies"])
def test_measurement_integrity_requires_every_recorded_input_unchanged(
    publication_run, monkeypatch, changed
):
    before_after = iter(["before", "after"])
    if changed == "solver_source":
        monkeypatch.setattr(
            runner,
            "source_provenance",
            lambda: {"files": {"solver": next(before_after)}, "aggregate_sha256": "varies"},
        )
    elif changed == "fixtures":
        monkeypatch.setattr(
            runner, "fixture_fingerprints", lambda *_a: {"fixture": next(before_after)}
        )
    elif changed == "dependencies":
        monkeypatch.setattr(
            runner, "dependency_provenance", lambda: {"dependency": next(before_after)}
        )
    else:
        original_digest = runner.digest
        watched = Path(runner.__file__).resolve() if changed == "runner" else publication_run[0]
        monkeypatch.setattr(
            runner,
            "digest",
            lambda path: next(before_after) if path == watched else original_digest(path),
        )
    report = runner.run(*publication_run)
    assert report["measurement_integrity_valid"] is False
    assert report["runtime_provenance"]["integrity_checks"][changed + "_unchanged"] is False
    assert json.loads(publication_run[2].read_text())["measurement_integrity_valid"] is False
