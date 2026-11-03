"""Offline CLI wiring tests; fixtures are metadata, never benchmark content."""

from __future__ import annotations

import json
import sys

import pytest

from dcma.nlq import cli


def invoke(monkeypatch, *arguments):
    monkeypatch.setattr(sys, "argv", ["bird-agent", *map(str, arguments)])
    cli.main()


@pytest.mark.parametrize("command", ["benchmark", "query"])
def test_model_call_opt_in_is_checked_before_provider_or_database_work(
    command, monkeypatch, tmp_path, capsys
):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("No dataset/provider operation may happen without opt-in")

    monkeypatch.setattr("dcma.nlq.evaluation.run_benchmark", forbidden)
    monkeypatch.setattr("dcma.nlq.agent.run_query", forbidden)
    monkeypatch.setattr("dcma.nlq.database.SQLiteDatabase", forbidden)
    arguments = [command, "--provider", "ollama", "--model", "local-model"]
    if command == "query":
        arguments += ["--database", tmp_path / "unopened.sqlite", "--question", "CLI fixture"]
    with pytest.raises(SystemExit) as error:
        invoke(monkeypatch, *arguments)
    assert error.value.code == 2
    assert "--allow-model-calls" in capsys.readouterr().err


def test_resume_requires_durable_output_before_any_model_call(monkeypatch, capsys):
    with pytest.raises(SystemExit) as error:
        invoke(
            monkeypatch, "benchmark", "--model", "local-model", "--resume", "--allow-model-calls"
        )
    assert error.value.code == 2
    assert "--resume requires --output" in capsys.readouterr().err


def test_existing_final_report_cannot_be_overwritten(monkeypatch, tmp_path, capsys):
    output = tmp_path / "completed.json"
    output.write_text('{"sentinel": true}\n')
    with pytest.raises(SystemExit) as error:
        invoke(
            monkeypatch,
            "benchmark",
            "--model",
            "local-model",
            "--allow-model-calls",
            "--output",
            output,
        )
    assert error.value.code == 2
    assert "already exists" in capsys.readouterr().err
    assert output.read_text() == '{"sentinel": true}\n'


def test_local_benchmark_passes_provider_selection_budgets_and_checkpoint(monkeypatch, tmp_path):
    calls = []
    metadata_calls = []
    metadata = {"provider": "ollama", "model_digest": "fixture-digest"}

    def native_metadata(*args, **kwargs):
        metadata_calls.append((args, kwargs))
        return metadata

    def benchmark(root, **kwargs):
        calls.append((root, kwargs))
        return {"scores": {"valid_evaluation": True}}

    monkeypatch.setattr("dcma.nlq.providers.ollama_model_metadata", native_metadata)
    monkeypatch.setattr("dcma.nlq.evaluation.run_benchmark", benchmark)
    root, output = tmp_path / "published-cache", tmp_path / "reports" / "run.json"
    invoke(
        monkeypatch,
        "benchmark",
        "--provider",
        "ollama",
        "--model",
        "local-model",
        "--ollama-host",
        "http://127.0.0.1:11434",
        "--num-ctx",
        8192,
        "--root",
        root,
        "--output",
        output,
        "--strategy",
        "single_pass",
        "--question-id",
        7,
        "--question-id",
        11,
        "--limit",
        2,
        "--max-turns",
        4,
        "--max-tokens",
        50000,
        "--max-seconds",
        90,
        "--max-request-seconds",
        20,
        "--max-output-tokens",
        1600,
        "--preview-rows",
        8,
        "--preview-bytes",
        4096,
        "--resume",
        "--allow-model-calls",
    )
    assert metadata_calls == [(("local-model", "http://127.0.0.1:11434"), {"num_ctx": 8192})]
    selected_root, kwargs = calls[0]
    assert selected_root == root
    assert kwargs["provider_name"] == "ollama"
    assert kwargs["provider_options"] == {"ollama_host": "http://127.0.0.1:11434", "num_ctx": 8192}
    assert kwargs["run_metadata"] == metadata
    assert kwargs["question_ids"] == [7, 11]
    assert kwargs["limit"] == 2
    assert kwargs["strategy"] == "single_pass"
    assert kwargs["model"] == "local-model"
    assert kwargs["checkpoint"] == output.with_suffix(".partial.json")
    assert kwargs["resume"] is True
    assert kwargs["preview_rows"] == 8
    assert kwargs["preview_bytes"] == 4096
    budget = kwargs["budget"]
    assert (budget.max_turns, budget.max_tokens, budget.max_seconds) == (4, 50000, 90)
    assert (budget.max_request_seconds, budget.max_output_tokens) == (20, 1600)
    assert json.loads(output.read_text()) == {"scores": {"valid_evaluation": True}}


def test_openai_benchmark_does_not_probe_local_model(monkeypatch, capsys):
    def forbidden(*_args, **_kwargs):
        raise AssertionError("OpenAI selection must not inspect Ollama")

    calls = []
    monkeypatch.setattr("dcma.nlq.providers.ollama_model_metadata", forbidden)
    monkeypatch.setattr(
        "dcma.nlq.evaluation.run_benchmark",
        lambda root, **kwargs: calls.append(kwargs) or {"scores": {"valid_evaluation": True}},
    )
    invoke(
        monkeypatch,
        "benchmark",
        "--provider",
        "openai",
        "--model",
        "hosted-model",
        "--question-id",
        17,
        "--allow-model-calls",
    )
    assert calls[0]["provider_name"] == "openai"
    assert calls[0]["provider_options"] == {}
    assert calls[0]["run_metadata"] == {}
    assert calls[0]["question_ids"] == [17]
    assert json.loads(capsys.readouterr().out)["scores"]["valid_evaluation"] is True


def test_local_query_selects_only_local_factory_without_openai_credentials(monkeypatch, tmp_path):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    calls = []
    database = object()
    provider = object()
    monkeypatch.setattr("dcma.nlq.database.SQLiteDatabase", lambda path: database)
    monkeypatch.setattr("dcma.nlq.providers.ollama_model_metadata", lambda *a, **kw: {})
    monkeypatch.setattr(
        "dcma.nlq.providers.create_provider",
        lambda *a, **kw: calls.append((a, kw)) or provider,
    )

    def run_query(selected_database, request, strategy, selected_provider):
        assert selected_database is database
        assert selected_provider is provider
        assert request.database_id == "registered"
        assert request.question == "CLI fixture"
        assert strategy == "agent"
        return {"status": "completed"}

    monkeypatch.setattr("dcma.nlq.agent.run_query", run_query)
    invoke(
        monkeypatch,
        "query",
        "--database",
        tmp_path / "never-opened.sqlite",
        "--database-id",
        "registered",
        "--question",
        "CLI fixture",
        "--provider",
        "ollama",
        "--model",
        "local-model",
        "--num-ctx",
        8192,
        "--allow-model-calls",
    )
    assert calls == [(("ollama", "local-model"), {"ollama_host": None, "num_ctx": 8192})]


def test_invalid_evaluation_is_written_but_returns_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(
        "dcma.nlq.evaluation.run_benchmark",
        lambda *a, **kw: {"scores": {"valid_evaluation": False}},
    )
    output = tmp_path / "invalid.json"
    with pytest.raises(SystemExit) as error:
        invoke(
            monkeypatch,
            "benchmark",
            "--model",
            "hosted-model",
            "--allow-model-calls",
            "--output",
            output,
        )
    assert error.value.code == 1
    assert json.loads(output.read_text())["scores"]["valid_evaluation"] is False
