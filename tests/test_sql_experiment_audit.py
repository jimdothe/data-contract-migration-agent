"""Audit mechanics use software-only artifacts, never generated benchmark tasks."""

from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_sql_experiment.py"
_SPEC = importlib.util.spec_from_file_location("sql_experiment_audit", _SCRIPT)
audit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(audit)


def identity():
    return {
        "provider": "ollama",
        "model": "software-fixture",
        "model_digest": "a" * 64,
        "ollama_version": "fixture",
        "num_ctx": 40960,
        "native_context_length": 40960,
        "remote": False,
        "preflight_verified": True,
        "capabilities": ["completion", "thinking"],
    }


def run(status="completed", *, sql_only=True):
    metadata = {
        **identity(),
        "think": True,
        "require_plan": not sql_only,
        "allow_retrieval": False,
        "temperature": 0,
        "seed": 42,
    }
    if sql_only:
        metadata["protocol"] = "sql_only"
    return {
        "status": status,
        "error": "PROVIDER_ERROR" if status == "failed" else None,
        "trace": [{"kind": "model_started"}],
        "metrics": {
            "input_tokens": 100,
            "output_tokens": 20,
            "usage_unavailable_calls": 0,
            "strategy": "agent",
            "workflow": "verified",
            "model": "software-fixture",
            "provider": "ollama",
            "provider_metadata": metadata,
            "correctness_verified": False,
            "seconds": 3.0,
        },
    }


def configuration():
    return {
        "strategy": "agent",
        "workflow": "verified",
        "model": "software-fixture",
        "provider_options": {"require_plan": True, "allow_retrieval": True, "temperature": 0},
    }


def test_sql_only_uses_adapter_settings_not_wrapper_plan_flags_even_failed():
    for status in ("completed", "failed", "abstained"):
        assert audit.validate_provider(
            run(status), configuration(), {"protocol": "sql_only", "think": True}, identity()
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_digest", "b" * 64),
        ("ollama_version", "changed"),
        ("num_ctx", 8192),
        ("think", False),
        ("require_plan", True),
        ("allow_retrieval", True),
        ("temperature", 0.5),
        ("seed", 7),
        ("protocol", "decision"),
        ("preflight_verified", False),
    ],
)
def test_every_used_failure_requires_frozen_identity_and_settings(field, value):
    result = run("failed")
    result["metrics"]["provider_metadata"][field] = value
    with pytest.raises(ValueError):
        audit.validate_provider(
            result, configuration(), {"protocol": "sql_only", "think": True}, identity()
        )


def test_partial_unknown_usage_retained_but_completed_stage_is_invalid():
    result = run("failed")
    result["metrics"]["usage_unavailable_calls"] = 1
    with pytest.raises(ValueError, match="Unknown model usage"):
        audit.validate_provider(
            result, configuration(), {"protocol": "sql_only", "think": True}, identity()
        )
    assert audit.validate_provider(
        result,
        configuration(),
        {"protocol": "sql_only", "think": True},
        identity(),
        allow_unknown=True,
    )
    totals = audit.aggregate([{"run": result}])
    assert totals["usage_unavailable_calls"] == 1 and totals["input_tokens"] == 100


@pytest.mark.parametrize(
    "mutation", ["completed", "abstained", "sql", "execution", "integrity", "digest"]
)
def test_continuation_never_accepts_answer_or_identity_failure_with_unknown_usage(mutation):
    result = run("failed")
    result["metrics"]["usage_unavailable_calls"] = 1
    if mutation in {"completed", "abstained"}:
        result["status"] = mutation
    elif mutation == "sql":
        result["sql"] = "software fixture; not executed"
    elif mutation == "execution":
        result["execution"] = {"rows": []}
    elif mutation == "integrity":
        result["metrics"]["provider_metadata"]["integrity_failed"] = True
    else:
        result["metrics"]["provider_metadata"]["model_digest"] = "b" * 64
    with pytest.raises(ValueError):
        audit.validate_provider(
            result,
            configuration(),
            {"protocol": "sql_only", "think": True},
            identity(),
            allow_unknown=True,
        )


def test_continuation_flag_must_match_plan_run_metadata_and_any_optional_profile():
    key = "continue_on_unknown_usage"
    assert audit.continuation_policy({}, {}, {"run_metadata": {"experiment_profile": {}}}) is False
    for value in (False, True):
        experiment, plan = {key: value}, {key: value}
        config = {"run_metadata": {key: value, "experiment_profile": {}}}
        assert audit.continuation_policy(experiment, plan, config) is value
        for bad in (not value, "true", 1, None):
            changed = copy.deepcopy(config)
            changed["run_metadata"][key] = bad
            with pytest.raises(ValueError):
                audit.continuation_policy(experiment, plan, changed)
        with pytest.raises(ValueError, match="missing"):
            audit.continuation_policy(experiment, {}, config)
        config["run_metadata"]["experiment_profile"][key] = not value
        with pytest.raises(ValueError, match="profile"):
            audit.continuation_policy(experiment, plan, config)


def test_structured_native_settings_match_actual_retrieval_flag():
    result = run(sql_only=False)
    result["metrics"]["provider_metadata"]["allow_retrieval"] = True
    assert audit.validate_provider(
        result, configuration(), {"protocol": "decision", "think": True}, identity()
    )


def test_known_zero_unattested_preflight_failure_is_not_claimed_as_inference():
    result = run("failed")
    result["metrics"].update(
        input_tokens=0, output_tokens=0, provider_metadata={"preflight_verified": False}
    )
    assert (
        audit.validate_provider(
            result, configuration(), {"protocol": "sql_only", "think": True}, identity()
        )
        is False
    )
    result["metrics"]["usage_unavailable_calls"] = 1
    with pytest.raises(ValueError, match="identity mismatch"):
        audit.validate_provider(
            result,
            configuration(),
            {"protocol": "sql_only", "think": True},
            identity(),
            allow_unknown=True,
        )


def test_aggregate_exact_counts_nearest_rank_and_sanitized_error_codes():
    entries = [{"run": run()}, {"run": run("failed")}, {"run": run("abstained")}]
    entries[0]["run"]["metrics"]["seconds"] = 1.0
    entries[2]["run"]["metrics"]["seconds"] = 9.0
    entries[2]["run"]["error"] = "untrusted question or SQL text"
    totals = audit.aggregate(entries)
    assert totals["input_tokens"] == 300 and totals["output_tokens"] == 60
    assert totals["total_inference_tokens"] == 360
    assert totals["median_seconds"] == 3 and totals["p95_seconds"] == 9
    assert totals["run_statuses"] == {"completed": 1, "failed": 1, "abstained": 1}
    assert totals["error_codes"] == {"PROVIDER_ERROR": 1, "UNCLASSIFIED_ABSTAINED": 1}


@pytest.mark.parametrize(
    "field,value", [("input_tokens", True), ("output_tokens", -1), ("seconds", float("nan"))]
)
def test_nonfinite_and_invalid_counters_rejected(field, value):
    result = run()
    result["metrics"][field] = value
    with pytest.raises(ValueError):
        audit.aggregate([{"run": result}])


def test_every_source_hash_and_aggregate_verified_and_traversal_rejected(tmp_path):
    source = tmp_path / "software.txt"
    source.write_text("software fixture")
    files = {"software.txt": audit.sha256(source)}
    fingerprint = {"files": files, "sha256": audit.digest(files)}
    audit.verify_fingerprint(fingerprint, tmp_path)
    source.write_text("changed fixture")
    with pytest.raises(ValueError, match="file hash"):
        audit.verify_fingerprint(fingerprint, tmp_path)
    fingerprint["files"] = {"../software.txt": "a" * 64}
    with pytest.raises(ValueError, match="Unsafe"):
        audit.verify_fingerprint(fingerprint, tmp_path)
    fingerprint = {"files": {"software.txt": audit.sha256(source)}, "sha256": "a" * 64}
    with pytest.raises(ValueError, match="aggregate"):
        audit.verify_fingerprint(fingerprint, tmp_path)


def scores():
    return {
        "valid_evaluation": True,
        "source_databases_unchanged": True,
        "questions": 2,
        "submitted_predictions": 2,
        "correct": 1,
        "execution_accuracy": 0.5,
        "outcomes": {"correct": 1, "incorrect": 1},
        "results": [
            {"question_id": 1, "database_id": "software", "status": "correct", "correct": True},
            {"question_id": 2, "database_id": "software", "status": "incorrect", "correct": False},
        ],
    }


def test_full_per_id_outcomes_checked_even_if_aggregate_accuracy_unchanged():
    saved, recomputed = scores(), scores()
    audit.compare_score(saved, recomputed, [1, 2])
    recomputed["results"][0]["correct"], recomputed["results"][1]["correct"] = False, True
    with pytest.raises(ValueError, match="per-ID"):
        audit.compare_score(saved, recomputed, [1, 2])
    recomputed = copy.deepcopy(saved)
    recomputed["results"][0]["status"] = "prediction_error"
    with pytest.raises(ValueError, match="per-ID"):
        audit.compare_score(saved, recomputed, [1, 2])


@pytest.mark.parametrize("mutation", ["missing", "duplicate", "unknown", "unknown_correctness"])
def test_incomplete_duplicate_unknown_ids_and_correctness_not_counted_as_wrong(mutation):
    saved, recomputed = scores(), scores()
    if mutation == "missing":
        recomputed["results"].pop()
    elif mutation == "duplicate":
        recomputed["results"][1]["question_id"] = 1
    elif mutation == "unknown":
        recomputed["results"][1]["question_id"] = 3
    else:
        recomputed["results"][1]["correct"] = None
    with pytest.raises(ValueError, match="Incomplete"):
        audit.compare_score(saved, recomputed, [1, 2])


def test_create_only_output_duplicate_keys_and_nonfinite_inputs(tmp_path, monkeypatch):
    target = tmp_path / "audit.json"
    audit.publish({"model_calls": 0}, target)
    with pytest.raises(FileExistsError):
        audit.publish({"changed": True}, target)
    assert json.loads(target.read_text()) == {"model_calls": 0}
    monkeypatch.setattr(
        audit, "audit", lambda *_: pytest.fail("Existing output must fail before scoring")
    )
    with pytest.raises(SystemExit):
        audit.main(
            [
                "--directory",
                str(tmp_path),
                "--snapshot",
                str(tmp_path),
                "--root",
                str(tmp_path),
                "--output",
                str(target),
            ]
        )
    for content in ('{"x":1,"x":2}', '{"x":NaN}'):
        invalid = tmp_path / "invalid.json"
        invalid.write_text(content)
        with pytest.raises(ValueError):
            audit.read_json(invalid)


@pytest.mark.parametrize(
    "complete,continue_unknown", [(True, False), (False, False), (True, True), (False, True)]
)
def test_audit_orchestration_never_scores_partial_and_preserves_unknown_usage(
    tmp_path, monkeypatch, complete, continue_unknown
):
    """Only metadata/control-flow software fixtures; no dataset task file exists."""
    snapshot, directory = tmp_path / "snapshot", tmp_path / "output"
    (snapshot / "src/dcma/nlq").mkdir(parents=True)
    (snapshot / "benchmarks").mkdir()
    directory.mkdir()
    source = snapshot / "src/dcma/nlq/fixture.py"
    source.write_text("# Software provenance fixture, never imported\n")
    fingerprint = {"files": {"src/dcma/nlq/fixture.py": audit.sha256(source)}}
    fingerprint["sha256"] = audit.digest(fingerprint["files"])
    extension = {"files": {"fixture.py": audit.sha256(source)}}
    extension["sha256"] = audit.digest(extension["files"])
    selection = {"count": 1, "seed": 42, "question_ids": [1]}
    parent = {"count": 2, "question_ids": [1, 2], "excluded_question_ids": [0]}
    (snapshot / "benchmarks/bird-qwen3-sample100.json").write_text(json.dumps(parent))
    experiment = {
        "source_fingerprint": fingerprint,
        "selection": selection,
        "model_metadata": identity(),
        "model": "software-fixture",
        "num_ctx": 40960,
    }
    if continue_unknown:
        experiment["continue_on_unknown_usage"] = True
    for name in ("plan.json", "experiment.json"):
        (directory / name).write_text(json.dumps(experiment))
    database = tmp_path / "software-bytes"
    database.write_bytes(b"not a dataset or database; only SHA fixture")
    lock = {"dataset": "software-fixture", "revision": "fixture"}
    config = {
        **configuration(),
        "dataset": lock["dataset"],
        "revision": lock["revision"],
        "dataset_lock_sha256": audit.digest(lock),
        "database_sha256": {"software": audit.sha256(database)},
        "catalog_provenance": {"software": {"source": "software-only"}},
        "solver_code": extension,
        "extension_code": extension,
        "run_metadata": {"experiment_profile": {"protocol": "sql_only", "think": True}},
    }
    if continue_unknown:
        config["run_metadata"]["continue_on_unknown_usage"] = True
    unknown = continue_unknown or not complete
    result = run("failed" if unknown else "completed")
    result["metrics"]["usage_unavailable_calls"] = int(unknown)
    runs = [{"run": result}]
    checkpoint = {"configuration": config, "runs": runs}
    (directory / "arm.partial.json").write_text(json.dumps(checkpoint))
    outcome = {
        "question_id": 1,
        "database_id": "software",
        "status": "missing_prediction" if unknown else "correct",
        "correct": not unknown,
    }
    scored = {
        "valid_evaluation": True,
        "source_databases_unchanged": True,
        "questions": 1,
        "submitted_predictions": 1,
        "correct": int(not unknown),
        "execution_accuracy": float(not unknown),
        "outcomes": {outcome["status"]: 1},
        "results": [outcome],
    }
    operations = audit.aggregate(runs)
    report = (
        {
            "configuration": config,
            "runs": runs,
            "scores": scored,
            "operations": {
                **operations,
                "reported_input_tokens": operations["input_tokens"],
                "reported_output_tokens": operations["output_tokens"],
                "inference_usage_complete": not unknown,
            },
        }
        if complete
        else None
    )
    if report:
        (directory / "arm.json").write_text(json.dumps(report))
    helper = SimpleNamespace(prepare_selection=lambda *_args, **_kwargs: selection)
    runner = SimpleNamespace(
        ARMS=("arm",),
        prepare_selection=helper.prepare_selection,
        validate_saved=lambda *_: (report, checkpoint),
    )
    monkeypatch.setattr(audit, "load_runner", lambda *_: runner)
    dataset = SimpleNamespace(
        lock=lock,
        rows=lambda: [{"question_id": 1, "db_id": "software"}],
        database_path=lambda _: database,
    )
    monkeypatch.setattr(audit, "BirdDataset", lambda _: dataset)
    monkeypatch.setattr(
        audit.PublishedCatalog,
        "from_bird",
        lambda *_: SimpleNamespace(provenance={"source": "software-only"}),
    )
    monkeypatch.setattr(audit, "_load_checkpoint", lambda *_: runs)
    calls = []
    monkeypatch.setattr(
        audit, "score_predictions", lambda *_args, **_kwargs: calls.append("score") or scored
    )
    audited = audit.audit(directory, snapshot, tmp_path)
    assert calls == (["score"] if complete else [])
    assert audited["arms"]["arm"]["strict_ex"] == (float(not unknown) if complete else None)
    assert audited["arms"]["arm"]["quality_complete"] is complete
    assert audited["arms"]["arm"]["inference_usage_complete"] is (not unknown)
    assert audited["recorded_usage_is_lower_bound"] is unknown
    assert audited["global_recorded_usage"]["usage_unavailable_calls"] == int(unknown)
    assert audited["excluded_question_ids"] == [0]
    rendered = json.dumps(audited)
    assert '"question"' not in rendered and '"sql"' not in rendered


def test_original_holdout_manifest_and_nested_ids_validate_without_gold_or_model_calls(monkeypatch):
    project = _SCRIPT.parents[1]
    root = Path(os.environ.get("BIRD_DATA_ROOT", project / ".data/bird-mini-dev"))
    runner = audit.load_runner(project, "holdout")
    manifest_path = project / "benchmarks/bird-qwen3-holdout24.json"
    manifest = audit.read_json(manifest_path)
    parent_path = project / "benchmarks/bird-qwen3-sample100.json"
    parent = audit.read_json(parent_path)
    assert manifest["parent_development_manifest_sha256"] == audit.sha256(parent_path)
    experiment = {
        "manifest": manifest,
        "holdout_manifest_sha256": audit.sha256(manifest_path),
        "selection": {"count": 12},
    }
    if manifest["preparation_script_sha256"] != audit.sha256(
        project / "scripts/prepare_bird_holdout.py"
    ):

        def forbidden(*_args, **_kwargs):
            pytest.fail("Changed preparer must be rejected before dataset or model access")

        monkeypatch.setattr(audit, "BirdDataset", forbidden)
        monkeypatch.setattr(runner.holdout, "annotation_metadata", forbidden)
        monkeypatch.setattr(runner, "ollama_model_metadata", forbidden)
        with pytest.raises(ValueError, match="Holdout preparation/development provenance changed"):
            audit.holdout_selection(experiment, runner, project, root, parent)
    else:
        if not (root / "upstream/data/mini_dev_sqlite.jsonl").is_file():
            pytest.skip("Pinned original public metadata has not been acquired")
        monkeypatch.setattr(
            audit.BirdDataset,
            "rows",
            lambda *_: pytest.fail("Gold-bearing rows not needed for selection validation"),
        )
        selected, history = audit.holdout_selection(experiment, runner, project, root, parent)
        assert len(selected["question_ids"]) == 12
        assert len(selected["database_counts"]) == 11
        assert not set(selected["question_ids"]) & set(manifest["excluded_question_ids"])
        assert set(selected["question_ids"]) <= set(manifest["question_ids"])
        assert sum(history.values()) == len(manifest["exclusion_audit"]["sources"])
    experiment["manifest"] = {**manifest, "question_ids": list(reversed(manifest["question_ids"]))}
    with pytest.raises(ValueError, match="manifest bytes"):
        audit.holdout_selection(experiment, runner, project, root, parent)


def test_holdout_profile_requires_same_protocol_and_exact_frozen_contract():
    runner = audit.load_runner(_SCRIPT.parents[1], "holdout")
    profiles = {
        name: runner.profile(name, protocol="sql_only", think=True, workflow="verified")
        for name in runner.ARMS
    }
    audit.validate_holdout_profiles({"profiles": profiles}, runner)
    profiles["agent"]["think"] = False
    with pytest.raises(ValueError, match="different protocol"):
        audit.validate_holdout_profiles({"profiles": profiles}, runner)
