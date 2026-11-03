"""Offline deadline/config/checkpoint mechanics; no benchmark text or model calls."""

from __future__ import annotations

import copy
import importlib.util
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pytest

from dcma.nlq.agent import Budget, ProviderError
from dcma.nlq.sql_provider import SQLOnlyOllamaProvider, VerifiedStructuredOllamaProvider

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_verified_experiments.py"
_SPEC = importlib.util.spec_from_file_location("verified_experiment_script", _SCRIPT)
runner = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runner)
_FIXED_NOW = datetime(2026, 11, 2, 21, 52, tzinfo=UTC).timestamp()
_DEADLINE = _FIXED_NOW + 7200


@pytest.fixture(autouse=True)
def fixed_operator_clock(monkeypatch):
    monkeypatch.setattr(runner.time, "time", lambda: _FIXED_NOW)


def identity():
    return {
        "provider": "ollama",
        "model": "qwen3:8b",
        "model_digest": "a" * 64,
        "ollama_version": "unit-transport",
        "num_ctx": 40960,
        "native_context_length": 40960,
        "remote": False,
        "preflight_verified": True,
        "capabilities": ["completion", "thinking"],
    }


def selection():
    return {
        "question_ids": list(range(12)),
        "count": 12,
        "seed": 42,
        "exposure": "metadata-only software fixture; no benchmark task content",
    }


def experiment(protocol="decision", think=False):
    return {
        "selection": selection(),
        "source_fingerprint": {"sha256": "unit-source"},
        "model": "qwen3:8b",
        "model_metadata": identity(),
        "num_ctx": 40960,
        "host": "http://127.0.0.1:11434",
        "protocol": protocol,
        "think": think,
        "budget": vars(Budget(max_request_seconds=90)),
        "pilot_plan_sha256": "b" * 64,
        "global_deadline_utc": "2026-11-02T23:52:00+00:00",
    }


@pytest.mark.parametrize(
    "value",
    [
        "2026-11-02T23:52:01Z",
        "2026-11-03T00:00:00Z",
        "2026-11-02T23:52:00",
        "2026-11-02T23:52:00-08:00",
        "not-a-date",
        None,
    ],
)
def test_global_deadline_cannot_be_extended_or_be_timezone_ambiguous(value):
    with pytest.raises(ValueError):
        runner.parse_deadline(value)


def test_deadline_accepts_exact_or_earlier_utc_and_uses_both_clocks(monkeypatch):
    assert runner.parse_deadline("2026-11-02T23:52:00Z") == _DEADLINE
    assert runner.parse_deadline("2026-11-02T23:51:59+00:00") < _DEADLINE
    monkeypatch.setattr(runner.time, "monotonic", lambda: 100)
    monkeypatch.setattr(runner.time, "time", lambda: 1000)
    assert runner.remaining(150, 1010) == 10
    assert runner.remaining(105, 1100) == 5


def test_arm_profiles_share_protocol_budget_and_only_rag_uses_retrieval():
    for protocol in ("decision", "sql_only"):
        profiles = [runner.arm_profile(name, protocol=protocol, think=True) for name in runner.ARMS]
        assert all(
            profile["strategy"] == "agent"
            and profile["grounding"] == "published"
            and profile["think"] is True
            for profile in profiles
        )
        assert profiles[0]["workflow"] == "grounded" and profiles[0]["verification_options"] is None
        assert [profile["verification_options"]["candidate_count"] for profile in profiles[1:]] == [
            1,
            1,
            3,
        ]
        assert profiles[2]["retrieval_options"]["backend"] == "bm25"
        assert [profile["verification_options"]["context_mode"] for profile in profiles[1:]] == [
            "full",
            "rag",
            "full",
        ]
        assert all(
            profile["retrieval_options"] is None for i, profile in enumerate(profiles) if i != 2
        )
        assert all(
            profile["model_plan_requested"] == (protocol == "decision") for profile in profiles
        )


@pytest.mark.parametrize(
    "protocol,cls",
    [("decision", VerifiedStructuredOllamaProvider), ("sql_only", SQLOnlyOllamaProvider)],
)
def test_factory_is_lazy_protocol_correct_and_reserves_full_next_question(
    monkeypatch, protocol, cls
):
    item = experiment(protocol)
    monkeypatch.setattr(runner, "source_fingerprint", lambda: item["source_fingerprint"])
    monkeypatch.setattr(runner, "remaining", lambda *_: 194)
    factory = runner.make_factory(
        runner.arm_profile("verified_rag", protocol=protocol, think=False),
        item,
        deadline=1,
        deadline_utc=2,
    )
    with pytest.raises(runner.ExperimentDeadline):
        factory()
    monkeypatch.setattr(runner, "remaining", lambda *_: 195)
    provider = factory()
    assert isinstance(provider, cls)
    assert provider.input_tokens == provider.output_tokens == 0
    assert provider.expected_metadata == identity()
    assert provider.allow_retrieval == (protocol == "decision")
    provider.usage_unavailable_calls = 1
    with pytest.raises(RuntimeError, match="Prior model usage"):
        factory()


def test_factory_rejects_source_drift_before_construction(monkeypatch):
    item = experiment()
    monkeypatch.setattr(runner, "source_fingerprint", lambda: {"sha256": "changed"})
    with pytest.raises(RuntimeError, match="source changed"):
        runner.make_factory(
            runner.arm_profile("grounded_control", protocol="decision", think=False),
            item,
            deadline=1,
            deadline_utc=2,
        )()


def test_run_benchmark_seam_binds_all_caps_profiles_and_same_original_ids(tmp_path, monkeypatch):
    item = experiment("sql_only", True)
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
        runner.run_arm(
            name, item, root=tmp_path, directory=tmp_path, deadline=1000, deadline_utc=2000
        )
    assert len(calls) == 4
    for index, call in enumerate(calls):
        assert call["question_ids"] == list(range(12))
        assert call["strategy"] == "agent" and call["grounding"] == "published"
        assert vars(call["budget"]) == vars(Budget(max_request_seconds=90))
        assert call["preview_rows"] == 20 and call["preview_bytes"] == 8192
        assert call["run_metadata"]["global_deadline_utc"] == item["global_deadline_utc"]
        assert call["run_metadata"]["experiment_profile"]["protocol"] == "sql_only"
        assert call["provider_options"]["allow_retrieval"] == (index == 2)
        assert ("retrieval_options" in call) == (index == 2)
        assert ("verification_options" in call) == (index != 0)
    with pytest.raises(FileExistsError):
        runner.run_arm(
            "grounded_control",
            item,
            root=tmp_path,
            directory=tmp_path,
            deadline=1000,
            deadline_utc=2000,
        )
    assert len(calls) == 4


def save_artifact(
    directory, item, name, correct=False, complete=True, unknown=False, integrity=False
):
    profile = runner.arm_profile(name, protocol=item["protocol"], think=item["think"])
    configuration = {
        "question_ids": item["selection"]["question_ids"],
        "model": item["model"],
        "provider_name": "ollama",
        "strategy": "agent",
        "workflow": profile["workflow"],
        "grounding": "published",
        "budget": item["budget"],
        "preview_rows": 20,
        "preview_bytes": 8192,
        "metadata_bytes": 65536,
        "provider_options": runner.provider_options(profile, item),
        "verification_options": profile["verification_options"],
        "retrieval_options": profile["retrieval_options"],
        "run_metadata": runner.run_metadata(profile, item),
    }
    ids = list(range(12)) if complete else [0, 1]
    native = (
        runner.SQLOnlyOllamaProvider("qwen3:8b", think=item["think"], num_ctx=item["num_ctx"])
        if item["protocol"] == "sql_only"
        else runner.VerifiedStructuredOllamaProvider(
            "qwen3:8b",
            think=item["think"],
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
                    "seconds": 1.0,
                    "usage_unavailable_calls": 0,
                },
            },
        }
        for identifier in ids
    ]
    checkpoint = {"checkpoint_version": 1, "configuration": configuration, "runs": runs}
    if unknown:
        runs[0]["run"]["metrics"]["usage_unavailable_calls"] = 1
    if integrity:
        runs[0]["run"]["metrics"]["provider_metadata"]["integrity_failed"] = True
    runner.publish(checkpoint, directory / (name + ".partial.json"))
    if not complete:
        return checkpoint
    rows = [
        {
            "question_id": identifier,
            "correct": correct,
            "status": "correct" if correct else "missing_prediction",
        }
        for identifier in ids
    ]
    scores = {
        "questions": 12,
        "submitted_predictions": 12,
        "valid_evaluation": True,
        "source_databases_unchanged": True,
        "correct": 12 if correct else 0,
        "execution_accuracy": 1.0 if correct else 0.0,
        "outcomes": dict(Counter(row["status"] for row in rows)),
        "results": rows,
    }
    report = {
        "configuration": configuration,
        "runs": runs,
        "scores": scores,
        "operations": {"inference_usage_complete": not unknown},
    }
    runner.publish(report, directory / (name + ".json"))
    return report


def test_partial_arms_are_not_scored_or_compared_as_accuracy(tmp_path):
    item = experiment()
    save_artifact(tmp_path, item, "grounded_control", complete=True)
    save_artifact(tmp_path, item, "verified_full", complete=False)
    summary = runner.summarize(tmp_path, item)
    assert summary["arms"]["grounded_control"]["strict_ex"] == 0
    assert summary["arms"]["verified_full"]["strict_ex"] is None
    assert summary["arms"]["verified_full"]["saved_outcomes"] == 2
    assert summary["arms"]["verified_full"]["recorded_usage_lower_bound"]["input_tokens"] == 20
    assert summary["paired"] == {} and summary["winner"] is None
    assert not summary["all_arms_complete"]


def test_unknown_usage_continuation_is_explicit_frozen_and_never_allows_identity_drift(
    tmp_path, monkeypatch
):
    item = experiment("sql_only", True)
    item["continue_on_unknown_usage"] = True
    monkeypatch.setattr(runner, "source_fingerprint", lambda: item["source_fingerprint"])
    monkeypatch.setattr(runner, "remaining", lambda *_: 1000)
    factory = runner.make_factory(
        runner.arm_profile("grounded_control", protocol="sql_only", think=True),
        item,
        deadline=1,
        deadline_utc=2,
    )
    first = factory()
    first.usage_unavailable_calls = 1
    second = factory()  # New question only, not a retry of the failed question.
    assert second is not first
    second.integrity_failed = True
    with pytest.raises(RuntimeError):
        factory()
    report = save_artifact(tmp_path / "fixture", item, "grounded_control", unknown=True)
    assert runner.validate_saved(tmp_path / "fixture", item, "grounded_control")[0] == report
    changed = {**item, "continue_on_unknown_usage": False}
    with pytest.raises(ValueError, match="configuration"):
        runner.validate_saved(tmp_path / "fixture", changed, "grounded_control")
    monkeypatch.setattr(runner, "run_benchmark", lambda *_args, **_kwargs: report)
    runner.run_arm(
        "grounded_control",
        item,
        root=tmp_path,
        directory=tmp_path / "allowed",
        deadline=1,
        deadline_utc=2,
    )
    assert (tmp_path / "allowed/grounded_control.json").exists()
    with pytest.raises(RuntimeError, match="incomplete usage"):
        runner.run_arm(
            "grounded_control",
            changed,
            root=tmp_path,
            directory=tmp_path / "blocked",
            deadline=1,
            deadline_utc=2,
        )
    report["runs"][0]["run"]["metrics"]["provider_metadata"]["integrity_failed"] = True
    with pytest.raises(ValueError, match="integrity"):
        runner.run_arm(
            "grounded_control",
            item,
            root=tmp_path,
            directory=tmp_path / "integrity",
            deadline=1,
            deadline_utc=2,
        )


def test_partial_unknown_failure_remains_unscored_and_cannot_resume_by_default(tmp_path):
    item = experiment("sql_only", True)
    checkpoint = save_artifact(tmp_path, item, "verified_full", complete=False, unknown=True)
    summary = runner.summarize(tmp_path, item)
    assert summary["arms"]["verified_full"]["strict_ex"] is None
    assert (
        summary["arms"]["verified_full"]["recorded_usage_lower_bound"]["usage_unavailable_calls"]
        == 1
    )
    with pytest.raises(ValueError):
        runner.helpers.ensure_resumable(checkpoint)


def test_saved_verified_validator_checks_each_run_not_only_parent_identity(tmp_path):
    item = experiment("sql_only", True)
    checkpoint = save_artifact(tmp_path, item, "verified_full", complete=False)
    checkpoint["runs"][0]["run"]["metrics"]["provider_metadata"]["model_digest"] = "b" * 64
    (tmp_path / "verified_full.partial.json").write_text(runner.canonical(checkpoint))
    with pytest.raises(ValueError, match="identity"):
        runner.validate_saved(tmp_path, item, "verified_full")


def test_complete_arms_have_paired_counts_without_automatic_winner(tmp_path):
    item = experiment()
    save_artifact(tmp_path, item, "grounded_control", correct=False)
    save_artifact(tmp_path, item, "verified_full", correct=True)
    summary = runner.summarize(tmp_path, item)
    pair = summary["paired"]["grounded_control__verified_full"]
    assert pair == {
        "paired_questions": 12,
        "both_correct": 0,
        "left_only_correct": 0,
        "right_only_correct": 12,
        "both_incorrect": 0,
    }
    assert summary["winner"] is None


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "other"),
        ("budget", {}),
        ("source_fingerprint", {"sha256": "changed"}),
        ("think", True),
        ("protocol", "sql_only"),
    ],
)
def test_saved_profile_changes_fail_closed(tmp_path, field, value):
    item = experiment()
    save_artifact(tmp_path, item, "grounded_control")
    changed = copy.deepcopy(item)
    changed[field] = value
    with pytest.raises((ValueError, ProviderError)):
        runner.validate_saved(tmp_path, changed, "grounded_control")


def test_pilot_plan_selection_is_verified_without_question_or_outcome_reads(tmp_path, monkeypatch):
    selected = {**selection(), "dataset": "unit", "revision": "rev", "annotation_sha256": "a" * 64}
    plan = {"model": "qwen3:8b", "num_ctx": 40960, "selection": selected}
    path = tmp_path / "pilot.json"
    runner.publish(plan, path)
    lock = {"dataset": "unit", "revision": "rev", "files": {"data/mini_dev_sqlite.jsonl": "a" * 64}}
    monkeypatch.setattr(runner, "read_lock", lambda: lock)
    calls = []
    monkeypatch.setattr(
        runner.helpers,
        "prepare_selection",
        lambda root, parent, **kwargs: calls.append((root, parent, kwargs)) or selected,
    )
    actual, digest, context = runner.pilot_selection(tmp_path, path, tmp_path / "original100.json")
    assert actual == selected and context == 40960 and len(digest) == 64
    assert calls[0][2] == {"count": 12, "seed": 42}


def test_prepare_and_consent_deadline_guards_do_not_contact_models(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "pilot_selection", lambda *args: (selection(), "p" * 64, 40960))
    monkeypatch.setattr(runner, "source_fingerprint", lambda: {"sha256": "fixture"})
    monkeypatch.setattr(
        runner,
        "ollama_model_metadata",
        lambda *args, **kwargs: pytest.fail("No model calls in preparation or invalid invocation"),
    )
    base = [
        "--pilot-plan",
        str(tmp_path / "pilot.json"),
        "--protocol",
        "sql_only",
        "--output-dir",
        str(tmp_path / "run"),
        "--deadline-utc",
        "2026-11-02T23:52:00Z",
    ]
    with pytest.raises(SystemExit):
        runner.main(base)
    assert runner.main([*base, "--prepare-only"]) == 0
    assert (tmp_path / "run/plan.json").exists()
    assert not (tmp_path / "run/experiment.json").exists()
    monkeypatch.setattr(runner.time, "time", lambda: _DEADLINE + 1)
    with pytest.raises(SystemExit):
        runner.main([*base, "--allow-model-calls"])


def test_extended_deadline_is_rejected_before_any_preparation(tmp_path, monkeypatch):
    monkeypatch.setattr(
        runner,
        "pilot_selection",
        lambda *args: pytest.fail("Do not read data for an unauthorized deadline"),
    )
    with pytest.raises(SystemExit):
        runner.main(
            [
                "--pilot-plan",
                "unused",
                "--protocol",
                "decision",
                "--output-dir",
                str(tmp_path),
                "--deadline-utc",
                "2026-11-03T00:00:00Z",
                "--prepare-only",
            ]
        )


def test_future_operators_can_use_new_deadlines_but_saved_plans_cannot_extend(
    tmp_path, monkeypatch
):
    future_now = datetime(2027, 1, 1, 10, tzinfo=UTC).timestamp()
    monkeypatch.setattr(runner.time, "time", lambda: future_now)
    assert runner.parse_deadline("2027-01-01T11:00:00Z") == future_now + 3600
    with pytest.raises(ValueError):
        runner.parse_deadline("2027-01-01T12:00:01Z")
    with pytest.raises(ValueError):
        runner.parse_deadline("2027-01-01T10:00:00Z")
    assert runner.parse_deadline("2027-01-01T09:00:00Z", allow_expired=True) < future_now
    monkeypatch.setattr(runner, "pilot_selection", lambda *args: (selection(), "p" * 64, 40960))
    monkeypatch.setattr(runner, "source_fingerprint", lambda: {"sha256": "fixture"})
    monkeypatch.setattr(
        runner,
        "ollama_model_metadata",
        lambda *args, **kwargs: pytest.fail("No inference or preflight in preparation"),
    )
    base = [
        "--pilot-plan",
        "unused",
        "--protocol",
        "sql_only",
        "--output-dir",
        str(tmp_path / "run"),
        "--prepare-only",
    ]
    assert runner.main([*base, "--deadline-utc", "2027-01-01T11:00:00Z"]) == 0
    with pytest.raises(SystemExit):
        runner.main([*base, "--deadline-utc", "2027-01-01T11:01:00Z", "--resume"])


def test_global_deadline_watchdog_terminates_worker_and_reports_unstarted_arms(
    tmp_path, monkeypatch
):
    class Clock:
        mono = 1000.0
        utc = _DEADLINE - 196

    clock = Clock()
    monkeypatch.setattr(runner.time, "monotonic", lambda: clock.mono)
    monkeypatch.setattr(runner.time, "time", lambda: clock.utc)
    monkeypatch.setattr(runner, "pilot_selection", lambda *args: (selection(), "p" * 64, 40960))
    monkeypatch.setattr(runner, "source_fingerprint", lambda: {"sha256": "fixture"})
    monkeypatch.setattr(runner, "ollama_model_metadata", lambda *args, **kwargs: identity())
    workers = []

    class Pipe:
        def close(self):
            pass

        def poll(self):
            return False

    class Worker:
        def __init__(self, **kwargs):
            self.alive = False
            self.terminated = False
            workers.append(self)

        def start(self):
            self.alive = True

        def is_alive(self):
            return self.alive

        def join(self, seconds):
            clock.mono += seconds
            clock.utc += seconds

        def terminate(self):
            self.alive = False
            self.terminated = True

        def kill(self):
            self.alive = False

    class Context:
        Process = Worker

        def Pipe(self, **kwargs):
            return Pipe(), Pipe()

    monkeypatch.setattr(runner.mp, "get_context", lambda *_: Context())
    output = tmp_path / "run"
    result = runner.main(
        [
            "--pilot-plan",
            "unused",
            "--protocol",
            "decision",
            "--output-dir",
            str(output),
            "--deadline-utc",
            "2026-11-02T23:52:00Z",
            "--wall-seconds",
            "200",
            "--allow-model-calls",
        ]
    )
    assert result == 2 and len(workers) == 1 and workers[0].terminated
    assert clock.utc <= _DEADLINE + 0.3
    summary = runner.read_json(output / "summary-0001.json")
    assert (
        summary["arms"]["grounded_control"]["state"]
        == "shared_deadline_interrupted_unsaved_attempt_possible"
    )
    assert summary["arms"]["verified_full"]["state"] == "not_started"
    assert not summary["all_arms_complete"] and summary["winner"] is None


@pytest.mark.parametrize(
    "mutation",
    [
        {"execution_accuracy": False},
        {"correct": True},
        {
            "results": [
                {"question_id": i, "correct": False, "status": "unknown_status"} for i in range(12)
            ]
        },
    ],
)
def test_saved_score_type_or_status_corruption_is_rejected(tmp_path, mutation):
    item = experiment()
    report = save_artifact(tmp_path, item, "grounded_control")
    report["scores"].update(mutation)
    # Corrupt only a software scorer fixture, not any saved benchmark report.
    (tmp_path / "grounded_control.json").write_text(runner.canonical(report))
    with pytest.raises(ValueError):
        runner.validate_saved(tmp_path, item, "grounded_control")
