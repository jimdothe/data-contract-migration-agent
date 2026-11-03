"""Offline runner/ID-manifest tests: metadata only, no benchmark content or model calls."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from dcma.nlq.dataset import read_lock


@pytest.fixture
def runner(monkeypatch):
    scripts = Path(__file__).parents[1] / "scripts"
    monkeypatch.syspath_prepend(str(scripts))
    spec = importlib.util.spec_from_file_location(
        "local_bird_runner", scripts / "run_local_bird_benchmark.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def selection(tmp_path):
    lock = read_lock()
    path = tmp_path / "selection.json"
    value = {
        "dataset": lock["dataset"],
        "revision": lock["revision"],
        "annotation_sha256": lock["files"]["data/mini_dev_sqlite.jsonl"],
        "count": 3,
        "question_ids": [1, 2, 3],
        "excluded_question_ids": [0, 49],
    }
    path.write_text(json.dumps(value))
    return path


def invoke(runner, monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["run_local_bird_benchmark.py", *map(str, arguments)])
    runner.main()


def forbid_network(runner, monkeypatch):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("A failing preflight must not contact a model or run questions")

    monkeypatch.setattr(runner, "ollama_model_metadata", forbidden)
    monkeypatch.setattr(runner, "run_benchmark", forbidden)


def test_model_opt_in_rejected_before_any_network(runner, monkeypatch, tmp_path, capsys):
    forbid_network(runner, monkeypatch)
    with pytest.raises(SystemExit) as error:
        invoke(runner, monkeypatch, "--selection", tmp_path / "missing.json")
    assert error.value.code == 2
    assert "--allow-model-calls" in capsys.readouterr().err


@pytest.mark.parametrize(
    "field,value",
    [
        ("dataset", "other-dataset"),
        ("revision", "other-revision"),
        ("annotation_sha256", "wrong-digest"),
        ("question_ids", []),
        ("question_ids", [1, 1, 2]),
        ("question_ids", [True, 2, 3]),
        ("question_ids", ["1", 2, 3]),
        ("question_ids", [-1, 2, 3]),
        ("question_ids", [500, 2, 3]),
        ("question_ids", [0, 2, 3]),
        ("count", 2),
        ("count", 3.0),
        ("count", True),
        ("excluded_question_ids", "not-a-list"),
        ("excluded_question_ids", [True]),
    ],
)
def test_invalid_selection_fails_before_network(
    runner, monkeypatch, selection, field, value, tmp_path
):
    manifest = json.loads(selection.read_text())
    manifest[field] = value
    selection.write_text(json.dumps(manifest))
    forbid_network(runner, monkeypatch)
    with pytest.raises((ValueError, TypeError)):
        invoke(
            runner,
            monkeypatch,
            "--allow-model-calls",
            "--selection",
            selection,
            "--output-dir",
            tmp_path / "run",
        )


@pytest.mark.parametrize("content", ["[1,2,3]", "{not valid JSON}", "x" * 131073])
def test_invalid_selection_file_fails_before_network(runner, monkeypatch, tmp_path, content):
    path = tmp_path / "invalid.json"
    path.write_text(content)
    forbid_network(runner, monkeypatch)
    with pytest.raises((ValueError, TypeError)):
        invoke(
            runner,
            monkeypatch,
            "--allow-model-calls",
            "--selection",
            path,
            "--output-dir",
            tmp_path / "run",
        )


def test_missing_selection_file_fails_before_network(runner, monkeypatch, tmp_path):
    forbid_network(runner, monkeypatch)
    with pytest.raises(ValueError):
        invoke(runner, monkeypatch, "--allow-model-calls", "--selection", tmp_path / "missing.json")


def install_offline_runner(runner, monkeypatch, *, metadata_hook=None):
    calls, reports = [], []

    def metadata(*_args, **_kwargs):
        if metadata_hook:
            metadata_hook()
        return {"fixture_model_digest": "pinned-local-digest"}

    def benchmark(root, **kwargs):
        calls.append((root, copy.deepcopy(kwargs)))
        return {
            "strategy": kwargs["strategy"],
            "scores": {"valid_evaluation": True, "execution_accuracy": 0.0},
        }

    monkeypatch.setattr(runner, "ollama_model_metadata", metadata)
    monkeypatch.setattr(runner, "run_benchmark", benchmark)
    monkeypatch.setattr(
        runner, "write_report", lambda value, output: reports.append((value, output))
    )
    monkeypatch.setattr(runner, "compare", lambda baseline, agent: {"paired_fixture": True})
    return calls, reports


def test_identical_original_ids_manifest_hash_and_budgets_pass_to_both_strategies(
    runner, monkeypatch, selection, tmp_path
):
    calls, reports = install_offline_runner(runner, monkeypatch)
    digest = hashlib.sha256(selection.read_bytes()).hexdigest()
    output_dir, root = tmp_path / "sample-run", tmp_path / "published-cache"
    invoke(
        runner,
        monkeypatch,
        "--allow-model-calls",
        "--selection",
        selection,
        "--root",
        root,
        "--output-dir",
        output_dir,
    )
    assert len(calls) == 2
    for (selected_root, kwargs), strategy in zip(calls, ("single_pass", "agent"), strict=True):
        assert selected_root == root
        assert kwargs["question_ids"] == [1, 2, 3]
        assert kwargs["provider_name"] == "ollama"
        assert kwargs["model"] == "qwen3:8b"
        assert kwargs["strategy"] == strategy
        assert kwargs["run_metadata"]["selection_manifest_sha256"] == digest
        assert kwargs["run_metadata"]["fixture_model_digest"] == "pinned-local-digest"
        assert kwargs["checkpoint"] == output_dir / f"{strategy}.partial.json"
        assert kwargs["resume"] is False
        budget = kwargs["budget"]
        assert (budget.max_turns, budget.max_tool_calls, budget.max_tokens) == (10, 64, 60000)
        assert (budget.max_seconds, budget.max_request_seconds, budget.max_output_tokens) == (
            180,
            90,
            2400,
        )
    assert reports[-1][1] == output_dir / "comparison.json"
    assert reports[-1][0]["execution_order"] == ["single_pass", "agent"]
    assert "not randomized or cache-controlled" in reports[-1][0]["latency_note"]


def test_selection_hash_is_frozen_before_native_model_preflight(
    runner, monkeypatch, selection, tmp_path
):
    original_digest = hashlib.sha256(selection.read_bytes()).hexdigest()

    def concurrent_change():
        changed = json.loads(selection.read_text())
        changed["question_ids"] = [4, 5, 6]
        selection.write_text(json.dumps(changed))

    calls, _reports = install_offline_runner(runner, monkeypatch, metadata_hook=concurrent_change)
    invoke(
        runner,
        monkeypatch,
        "--allow-model-calls",
        "--selection",
        selection,
        "--output-dir",
        tmp_path / "run",
    )
    assert all(kwargs["question_ids"] == [1, 2, 3] for _root, kwargs in calls)
    assert all(
        kwargs["run_metadata"]["selection_manifest_sha256"] == original_digest
        for _root, kwargs in calls
    )


def test_unselected_all_500_mode_is_only_explicit_manual_invocation(runner, monkeypatch, tmp_path):
    calls, _reports = install_offline_runner(runner, monkeypatch)
    invoke(runner, monkeypatch, "--allow-model-calls", "--output-dir", tmp_path / "full")
    assert len(calls) == 2
    assert all("question_ids" not in kwargs for _root, kwargs in calls)
    assert all("selection_manifest_sha256" not in kwargs["run_metadata"] for _root, kwargs in calls)


@pytest.mark.parametrize(
    "saved_name",
    [
        "single_pass.json",
        "agent.json",
        "comparison.json",
        "single_pass.partial.json",
        "agent.partial.json",
    ],
)
def test_new_run_refuses_existing_outputs_before_network(runner, monkeypatch, tmp_path, saved_name):
    output = tmp_path / "run"
    output.mkdir()
    saved = output / saved_name
    saved.write_text('{"fixture_metadata": true}')
    forbid_network(runner, monkeypatch)
    with pytest.raises(SystemExit) as error:
        invoke(runner, monkeypatch, "--allow-model-calls", "--output-dir", output)
    assert error.value.code == 2
    assert saved.read_text() == '{"fixture_metadata": true}'


@pytest.mark.parametrize("saved_name", ["single_pass.json", "agent.json"])
def test_resume_refuses_final_report_without_original_checkpoint(
    runner, monkeypatch, tmp_path, saved_name, capsys
):
    output = tmp_path / "run"
    output.mkdir()
    (output / saved_name).write_text("{}")
    forbid_network(runner, monkeypatch)
    with pytest.raises(SystemExit) as error:
        invoke(runner, monkeypatch, "--allow-model-calls", "--resume", "--output-dir", output)
    assert error.value.code == 2
    assert "no checkpoint" in capsys.readouterr().err


@pytest.mark.parametrize(
    "available_checkpoint", [None, "single_pass.partial.json", "agent.partial.json"]
)
def test_resume_refuses_summary_without_both_original_checkpoints(
    runner, monkeypatch, tmp_path, available_checkpoint, capsys
):
    output = tmp_path / "run"
    output.mkdir()
    (output / "comparison.json").write_text("{}")
    if available_checkpoint:
        (output / available_checkpoint).write_text("{}")
    forbid_network(runner, monkeypatch)
    with pytest.raises(SystemExit) as error:
        invoke(runner, monkeypatch, "--allow-model-calls", "--resume", "--output-dir", output)
    assert error.value.code == 2
    assert "both original checkpoints" in capsys.readouterr().err


def test_resume_delegates_both_preserved_checkpoints_without_replacing_selection(
    runner, monkeypatch, tmp_path, selection
):
    output = tmp_path / "run"
    output.mkdir()
    for strategy in ("single_pass", "agent"):
        (output / f"{strategy}.partial.json").write_text("{}")
    calls, _reports = install_offline_runner(runner, monkeypatch)
    invoke(
        runner,
        monkeypatch,
        "--allow-model-calls",
        "--resume",
        "--selection",
        selection,
        "--output-dir",
        output,
    )
    assert all(kwargs["resume"] is True for _root, kwargs in calls)
    assert all(kwargs["question_ids"] == [1, 2, 3] for _root, kwargs in calls)
