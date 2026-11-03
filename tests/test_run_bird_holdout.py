"""Offline holdout runner mechanics, not generated benchmark tasks or answers."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
from collections import Counter
from pathlib import Path

import pytest

from dcma.nlq.agent import Budget
from dcma.nlq.sql_provider import SQLOnlyOllamaProvider

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_bird_holdout.py"
_SPEC = importlib.util.spec_from_file_location("bird_holdout_runner_test", _SCRIPT)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)


def identity():
    return {
        "provider": "ollama",
        "model": "qwen3:8b",
        "model_digest": "a" * 64,
        "ollama_version": "unit",
        "num_ctx": 40960,
        "native_context_length": 40960,
        "remote": False,
        "preflight_verified": True,
        "capabilities": ["completion", "thinking"],
    }


@pytest.fixture
def manifest_fixture(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    rows = [{"question_id": i, "db_id": f"db{i % 11}"} for i in range(500)]
    original = {"question_ids": list(range(100)), "excluded_question_ids": list(range(100, 111))}
    development = tmp_path / "development.json"
    runner.publish(original, development)
    excluded = set(range(112))
    ids, counts, eligible = runner.holdout.select(rows, excluded, 24, 42)
    lock = {
        "dataset": "unit-meta",
        "revision": "unit-rev",
        "files": {"data/mini_dev_sqlite.jsonl": "a" * 64},
        "database_source": {"images": {f"db{i}": {} for i in range(11)}},
    }
    sources = [{"checkout": 0, "path": ".runs/native.json", "question_ids": [111]}]
    manifest = {
        "dataset": lock["dataset"],
        "revision": lock["revision"],
        "annotation_sha256": "a" * 64,
        "count": 24,
        "seed": 42,
        "question_ids": ids,
        "database_counts": counts,
        "eligible_counts": eligible,
        "excluded_question_ids": sorted(excluded),
        "preparation_script_sha256": hashlib.sha256(
            Path(runner.holdout.__file__).read_bytes()
        ).hexdigest(),
        "parent_development_manifest_sha256": hashlib.sha256(development.read_bytes()).hexdigest(),
        "exclusion_groups": {
            "original_development100": list(range(100)),
            "explicit_debug_ids": list(range(100, 111)),
            "observed_model_attempt_ids": [111],
        },
        "exclusion_audit": {
            "observed_model_attempt_question_ids": [111],
            "checkout_labels": [root.name],
            "sources": sources,
        },
        "claims": {
            "model_training_contamination": "unknown",
            "official_blind_test": False,
            "holdout_inference_performed": False,
            "holdout_grading_performed": False,
        },
    }
    path = tmp_path / "holdout.json"
    runner.publish(manifest, path)
    monkeypatch.setattr(runner, "read_lock", lambda: lock)
    monkeypatch.setattr(runner.holdout, "annotation_metadata", lambda *_: (rows, {}))
    monkeypatch.setattr(runner.holdout, "scan_history", lambda *_: ({111}, {"sources": sources}))
    return path, manifest, root, development, rows


def test_manifest_bytes_db_allocation_and_history_are_verified(manifest_fixture, tmp_path):
    path, manifest, root, development, _ = manifest_fixture
    actual, sha, audit = runner.validate_manifest(
        path, tmp_path, development, [root], tmp_path / "new-output"
    )
    assert actual == manifest and sha == hashlib.sha256(path.read_bytes()).hexdigest()
    assert audit["external_selected_overlap"] == [] and len(audit["id_database_metadata"]) == 24


def test_fresh_external_holdout_exposure_blocks_inference(manifest_fixture, tmp_path, monkeypatch):
    path, manifest, root, development, _ = manifest_fixture
    selected = manifest["question_ids"][0]
    monkeypatch.setattr(
        runner.holdout,
        "scan_history",
        lambda *_: (
            {111, selected},
            {
                "sources": [
                    {"checkout": 0, "path": ".runs/native.json", "question_ids": [111, selected]}
                ]
            },
        ),
    )
    with pytest.raises(ValueError, match="already appear"):
        runner.validate_manifest(path, tmp_path, development, [root], tmp_path / "new-output")


def test_only_own_exact_checkpoint_paths_can_resume_exposed_ids(
    manifest_fixture, tmp_path, monkeypatch
):
    path, manifest, root, development, _ = manifest_fixture
    selected = manifest["question_ids"][0]
    directory = root / ".runs/current"
    sources = [
        {"checkout": 0, "path": ".runs/native.json", "question_ids": [111]},
        {
            "checkout": 0,
            "path": ".runs/current/single_pass.partial.json",
            "question_ids": [selected],
        },
    ]
    monkeypatch.setattr(
        runner.holdout, "scan_history", lambda *_: ({111, selected}, {"sources": sources})
    )
    assert (
        runner.validate_manifest(path, tmp_path, development, [root], directory)[2][
            "external_selected_overlap"
        ]
        == []
    )


@pytest.mark.parametrize("count", [12, 24])
def test_nested_selection_is_metadata_only_disjoint_and_exact_denominator(manifest_fixture, count):
    _, manifest, _, _, rows = manifest_fixture
    metadata = [row for row in rows if row["question_id"] in set(manifest["question_ids"])]
    first = runner.nested_selection(manifest, count, metadata)
    assert first == runner.nested_selection(manifest, count, metadata)
    assert len(first["question_ids"]) == count
    assert set(first["question_ids"]) <= set(manifest["question_ids"])
    assert len(first["unused_question_ids"]) == 24 - count
    assert set(first["unused_question_ids"]).isdisjoint(first["question_ids"])
    assert len(first["database_counts"]) == 11 and min(first["database_counts"].values()) >= 1


def make_experiment(manifest_fixture, count=12):
    _, manifest, _, _, rows = manifest_fixture
    selected = runner.nested_selection(
        manifest,
        count,
        [row for row in rows if row["question_id"] in set(manifest["question_ids"])],
    )
    profiles = {
        name: runner.profile(
            name,
            protocol="sql_only",
            think=True,
            workflow="verified",
            context_mode="full",
            candidate_count=1,
        )
        for name in runner.ARMS
    }
    return {
        "manifest": manifest,
        "selection": selected,
        "holdout_manifest_sha256": "h" * 64,
        "profiles": profiles,
        "model": "qwen3:8b",
        "model_metadata": identity(),
        "num_ctx": 40960,
        "host": "http://127.0.0.1:11434",
        "source_fingerprint": {"sha256": "unit"},
        "budget": vars(Budget(max_request_seconds=90)),
        "global_deadline_utc": "2026-11-02T23:52:00+00:00",
    }


def test_run_benchmark_uses_same_caps_and_selected_ids_for_paired_strategies(
    manifest_fixture, tmp_path, monkeypatch
):
    item = make_experiment(manifest_fixture)
    calls = []
    monkeypatch.setattr(runner, "source_fingerprint", lambda: item["source_fingerprint"])
    monkeypatch.setattr(
        runner,
        "run_benchmark",
        lambda *args, **kwargs: (
            calls.append(kwargs)
            or {
                "scores": {"valid_evaluation": True},
                "operations": {"inference_usage_complete": True},
                "runs": [],
                "configuration": {},
            }
        ),
    )
    for name in runner.ARMS:
        runner.run_arm(name, item, tmp_path, tmp_path, 1000, 2000)
    assert [call["strategy"] for call in calls] == ["single_pass", "agent"]
    assert [call["workflow"] for call in calls] == ["grounded", "verified"]
    for call in calls:
        assert (
            call["question_ids"] == item["selection"]["question_ids"]
            and len(call["question_ids"]) == 12
        )
        assert vars(call["budget"]) == vars(Budget(max_request_seconds=90))
        assert call["preview_rows"] == 20 and call["preview_bytes"] == 8192
        assert call["run_metadata"]["selection_sha256"]
        assert call["run_metadata"]["holdout_manifest_sha256"] == "h" * 64
    with pytest.raises(FileExistsError):
        runner.run_arm("single_pass", item, tmp_path, tmp_path, 1000, 2000)
    assert len(calls) == 2


def test_factory_reserves_complete_question_and_preserves_sql_only_truth(
    manifest_fixture, monkeypatch
):
    item = make_experiment(manifest_fixture)
    monkeypatch.setattr(runner, "source_fingerprint", lambda: item["source_fingerprint"])
    monkeypatch.setattr(runner.verified, "remaining", lambda *_: 194)
    factory = runner.make_factory(item["profiles"]["agent"], item, 1000, 2000)
    with pytest.raises(runner.ExperimentDeadline):
        factory()
    monkeypatch.setattr(runner.verified, "remaining", lambda *_: 195)
    provider = factory()
    assert isinstance(provider, SQLOnlyOllamaProvider) and provider.think is True
    assert provider.metadata["require_plan"] is False
    provider.usage_unavailable_calls = 1
    with pytest.raises(RuntimeError):
        factory()


def save_scores(directory, item, name, complete=True, unknown=False):
    p = item["profiles"][name]
    ids = item["selection"]["question_ids"]
    configuration = {
        "question_ids": ids,
        "strategy": name,
        "workflow": p["workflow"],
        "grounding": "published",
        "model": "qwen3:8b",
        "provider_name": "ollama",
        "provider_options": runner.options(p, item),
        "budget": item["budget"],
        "preview_rows": 20,
        "preview_bytes": 8192,
        "metadata_bytes": 65536,
        "verification_options": p["verification_options"],
        "retrieval_options": p["retrieval_options"],
        "run_metadata": runner.metadata(p, item),
    }
    used = ids if complete else ids[:2]
    native = (
        runner.SQLOnlyOllamaProvider("qwen3:8b", think=p["think"], num_ctx=item["num_ctx"])
        if p["protocol"] == "sql_only"
        else runner.VerifiedStructuredOllamaProvider(
            "qwen3:8b",
            think=p["think"],
            num_ctx=item["num_ctx"],
            require_plan=True,
            allow_retrieval=configuration["provider_options"]["allow_retrieval"],
        )
    )
    native._verified = identity()
    runs = [
        {
            "question_id": identifier,
            "run": {
                "status": "failed",
                "metrics": {
                    "workflow": configuration["workflow"],
                    "strategy": configuration["strategy"],
                    "provider": "ollama",
                    "model": "qwen3:8b",
                    "provider_metadata": native.metadata,
                    "verification_options": configuration["verification_options"],
                    "turns": 1,
                    "tool_calls": 1,
                    "tool_errors": 0,
                    "repairs": 0,
                    "input_tokens": 10,
                    "output_tokens": 2,
                    "seconds": 1,
                    "usage_unavailable_calls": 0,
                },
            },
        }
        for identifier in used
    ]
    if unknown:
        runs[0]["run"]["metrics"]["usage_unavailable_calls"] = 1
    runner.publish(
        {"checkpoint_version": 1, "configuration": configuration, "runs": runs},
        directory / (name + ".partial.json"),
    )
    if complete:
        results = [
            {"question_id": identifier, "correct": False, "status": "missing_prediction"}
            for identifier in ids
        ]
        scores = {
            "valid_evaluation": True,
            "source_databases_unchanged": True,
            "questions": len(ids),
            "submitted_predictions": len(ids),
            "correct": 0,
            "execution_accuracy": 0.0,
            "outcomes": dict(Counter(row["status"] for row in results)),
            "results": results,
        }
        runner.publish(
            {
                "configuration": configuration,
                "runs": runs,
                "scores": scores,
                "operations": {"inference_usage_complete": not unknown},
            },
            directory / (name + ".json"),
        )


def test_partial_summary_does_not_invent_accuracy_or_pair_mismatched_counts(
    manifest_fixture, tmp_path
):
    item = make_experiment(manifest_fixture)
    save_scores(tmp_path, item, "single_pass")
    save_scores(tmp_path, item, "agent", complete=False)
    result = runner.summarize(tmp_path, item)
    assert result["arms"]["single_pass"]["strict_ex"] == 0
    assert result["arms"]["agent"]["strict_ex"] is None
    assert result["paired"] is None and not result["all_arms_complete"] and result["winner"] is None


def test_holdout_unknown_policy_is_frozen_and_only_allows_next_question(
    manifest_fixture, tmp_path, monkeypatch
):
    item = make_experiment(manifest_fixture)
    item["continue_on_unknown_usage"] = True
    monkeypatch.setattr(runner, "source_fingerprint", lambda: item["source_fingerprint"])
    monkeypatch.setattr(runner.verified, "remaining", lambda *_: 1000)
    factory = runner.make_factory(item["profiles"]["agent"], item, 1, 2)
    first = factory()
    first.usage_unavailable_calls = 1
    second = factory()
    assert second is not first
    second.integrity_failed = True
    with pytest.raises(RuntimeError):
        factory()
    save_scores(tmp_path / "fixture", item, "single_pass", unknown=True)
    report, _ = runner.saved(tmp_path / "fixture", item, "single_pass")
    assert report["operations"]["inference_usage_complete"] is False
    changed = {**item, "continue_on_unknown_usage": False}
    with pytest.raises(ValueError, match="configuration"):
        runner.saved(tmp_path / "fixture", changed, "single_pass")
    monkeypatch.setattr(runner, "run_benchmark", lambda *_args, **_kwargs: report)
    runner.run_arm("single_pass", item, tmp_path, tmp_path / "allowed", 1, 2)
    assert (tmp_path / "allowed/single_pass.json").exists()
    with pytest.raises(RuntimeError):
        runner.run_arm("single_pass", changed, tmp_path, tmp_path / "blocked", 1, 2)
    report["runs"][0]["run"]["metrics"]["provider_metadata"]["integrity_failed"] = True
    with pytest.raises(ValueError, match="integrity"):
        runner.run_arm("single_pass", item, tmp_path, tmp_path / "integrity", 1, 2)


def test_saved_holdout_validator_checks_each_run_identity(manifest_fixture, tmp_path):
    item = make_experiment(manifest_fixture)
    save_scores(tmp_path, item, "agent", complete=False)
    path = tmp_path / "agent.partial.json"
    checkpoint = runner.read_json(path)
    checkpoint["runs"][0]["run"]["metrics"]["provider_metadata"]["model_digest"] = "b" * 64
    path.write_text(runner.canonical(checkpoint))
    with pytest.raises(ValueError, match="identity"):
        runner.saved(tmp_path, item, "agent")


def test_complete_paired_denominator_is_nested_count_not_parent24(manifest_fixture, tmp_path):
    item = make_experiment(manifest_fixture)
    for name in runner.ARMS:
        save_scores(tmp_path, item, name)
    result = runner.summarize(tmp_path, item)
    assert result["paired"]["paired_questions"] == 12 and result["paired"]["both_incorrect"] == 12
    assert result["all_arms_complete"] and result["winner"] is None
    changed = copy.deepcopy(item)
    changed["profiles"]["agent"]["think"] = False
    with pytest.raises(ValueError):
        runner.saved(tmp_path, changed, "agent")


@pytest.mark.parametrize("mode", ["--prepare-only", "--allow-model-calls"])
def test_cli_requires_explicit_history_before_inspection_or_model(
    tmp_path, monkeypatch, capsys, mode
):
    def forbidden(*_args, **_kwargs):
        pytest.fail("Missing history arguments must fail before any inspection or model contact")

    for name in ("validate_manifest", "source_fingerprint", "ollama_model_metadata", "publish"):
        monkeypatch.setattr(runner, name, forbidden)
    monkeypatch.setattr(runner.holdout, "annotation_metadata", forbidden)
    monkeypatch.setattr(runner.holdout, "scan_history", forbidden)
    output = tmp_path / "uncreated"
    with pytest.raises(SystemExit) as error:
        runner.main(
            [
                "--manifest",
                "unused",
                "--protocol",
                "sql_only",
                "--think",
                "--workflow",
                "verified",
                "--output-dir",
                str(output),
                "--deadline-utc",
                "2040-01-01T00:00:00Z",
                mode,
            ]
        )
    assert error.value.code == 2
    assert "--history-checkout" in capsys.readouterr().err
    assert not output.exists()


def test_prepare_only_and_expired_global_deadline_do_not_contact_model(
    tmp_path, manifest_fixture, monkeypatch
):
    _, manifest, _, _, rows = manifest_fixture
    metadata = [row for row in rows if row["question_id"] in set(manifest["question_ids"])]
    checkouts = [tmp_path / "first-checkout", tmp_path / "second-checkout"]
    received = []

    def validate_manifest(*args):
        received.append(args[3])
        return manifest, "h" * 64, {"id_database_metadata": metadata}

    monkeypatch.setattr(runner, "validate_manifest", validate_manifest)
    monkeypatch.setattr(runner, "source_fingerprint", lambda: {"sha256": "unit"})
    monkeypatch.setattr(
        runner,
        "ollama_model_metadata",
        lambda *args, **kwargs: pytest.fail("No inference or preflight"),
    )
    monkeypatch.setattr(runner.verified.time, "time", lambda: 1_000_000)
    deadline = "1970-01-12T14:00:00Z"
    base = [
        "--manifest",
        "unused",
        "--history-checkout",
        str(checkouts[0]),
        "--history-checkout",
        str(checkouts[1]),
        "--count",
        "12",
        "--protocol",
        "sql_only",
        "--think",
        "--workflow",
        "verified",
        "--output-dir",
        str(tmp_path / "run"),
        "--deadline-utc",
        deadline,
    ]
    with pytest.raises(SystemExit):
        runner.main([*base[:-1], "1970-01-01T00:00:00Z", "--allow-model-calls"])
    assert runner.main([*base, "--prepare-only"]) == 0
    assert received == [checkouts]
    plan = runner.read_json(tmp_path / "run/plan.json")
    assert plan["selection"]["count"] == 12 and len(plan["selection"]["unused_question_ids"]) == 12
    assert not (tmp_path / "run/experiment.json").exists()
