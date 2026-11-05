"""Offline CLI selection, limits and failure reporting."""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import pytest

from dcma import cli
from dcma.agent import ProviderError
from dcma.policy import compatibility_policy
from dcma.workspace import Project


@pytest.fixture
def request_file(tmp_path):
    path = tmp_path / "request.json"
    path.write_text(
        json.dumps(
            {
                "request_id": "cli-test",
                "project_id": "mrr001",
                "table": "subscription_periods",
                "column": "customer_id",
                "kind": "rename",
                "new_name": "new_customer_id",
            }
        )
    )
    return path


def test_rules_cli_never_constructs_a_provider(monkeypatch, request_file, capsys):
    monkeypatch.setattr(sys, "argv", ["dcma", "investigate", "--request", str(request_file)])
    monkeypatch.setattr(
        cli, "create_provider", lambda *a, **k: pytest.fail("Rules cannot call a model")
    )
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["strategy"] == "rules"
    assert result["metrics"]["input_tokens"] == 0
    assert result["review"]["migration_execution_authorized"] is False
    assert result["compatibility_policy"] == compatibility_policy(Project.benchmark("mrr001"))


@pytest.mark.parametrize("allow_widening", [True, False])
def test_cli_widening_exports_the_policy_that_constrains_the_findings(
    monkeypatch, request_file, capsys, allow_widening
):
    project = Project.benchmark("mrr001")
    project.allow_lossless_integer_widening = allow_widening
    request = json.loads(request_file.read_text())
    request.pop("new_name")
    request.update(kind="type", new_type="BIGINT")
    request_file.write_text(json.dumps(request))
    monkeypatch.setattr(cli, "load_projects", lambda _config: {"mrr001": project})
    monkeypatch.setattr(sys, "argv", ["dcma", "investigate", "--request", str(request_file)])
    cli.main()
    result = json.loads(capsys.readouterr().out)
    assert result["compatibility_policy"] == compatibility_policy(project)
    findings = [f for f in result["assessment"]["findings"] if f["dependency_path"]]
    assert any(f["classification"] == "compatible" for f in findings) is allow_widening
    if not allow_widening:
        assert all(f["classification"] == "unknown" for f in findings)
        assert result["checks"]["value_probe"] is None


def test_workflow_defaults_to_local_qwen_and_passes_budgets(monkeypatch, request_file, capsys):
    calls = []
    provider = SimpleNamespace()

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return provider

    def run(investigation, strategy, actual_provider, budget, *, evidence_mode):
        assert actual_provider is provider and strategy == "workflow"
        assert budget.max_request_seconds == 4 and budget.max_output_tokens == 200
        assert evidence_mode == "full"
        return {"assessment": "offline stub, not a model result"}

    monkeypatch.setattr(cli, "create_provider", factory)
    monkeypatch.setattr(cli, "run_agent", run)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dcma",
            "investigate",
            "--request",
            str(request_file),
            "--strategy",
            "workflow",
            "--max-request-seconds",
            "4",
            "--max-output-tokens",
            "200",
            "--evidence-mode",
            "full",
        ],
    )
    cli.main()
    assert calls == [(("ollama", None), {"ollama_host": None, "num_ctx": 16384, "think": False})]
    assert "offline stub" in capsys.readouterr().out


def test_cli_failed_usage_returns_nonzero_and_preserves_metrics(monkeypatch, request_file, capsys):
    def fail(*args, **kwargs):
        error = ProviderError("USAGE_UNAVAILABLE", "Private provider diagnostic")
        error.metrics = {"input_tokens": 100, "output_tokens": 20, "usage_complete": False}
        error.trace = [{"kind": "started"}]
        raise error

    monkeypatch.setattr(cli, "run_agent", fail)
    monkeypatch.setattr(sys, "argv", ["dcma", "investigate", "--request", str(request_file)])
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["input_tokens"] == 100
    assert result["metrics"]["usage_complete"] is False
    assert "Private provider" not in str(result)


def test_invalid_cli_budget_prevents_provider_construction(monkeypatch, request_file):
    monkeypatch.setattr(cli, "create_provider", lambda *a, **k: pytest.fail("Invalid budget"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "dcma",
            "investigate",
            "--request",
            str(request_file),
            "--strategy",
            "workflow",
            "--max-seconds",
            "nan",
        ],
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2


def test_existing_assessment_output_is_preserved_before_any_work(
    monkeypatch, request_file, tmp_path
):
    frozen = tmp_path / "assessment.json"
    frozen.write_text("frozen output")
    monkeypatch.setattr(
        cli, "create_provider", lambda *a, **k: pytest.fail("No provider construction")
    )
    monkeypatch.setattr(cli, "run_agent", lambda *a, **k: pytest.fail("No investigation"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["dcma", "investigate", "--request", str(request_file), "--output", str(frozen)],
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2 and frozen.read_text() == "frozen output"


def test_assessment_output_is_atomic_and_create_only(monkeypatch, request_file, tmp_path):
    path = tmp_path / "assessment.json"
    monkeypatch.setattr(
        sys, "argv", ["dcma", "investigate", "--request", str(request_file), "--output", str(path)]
    )
    monkeypatch.setattr(cli, "run_agent", lambda *a, **k: {"status": "offline stub"})
    cli.main()
    assert json.loads(path.read_text()) == {"status": "offline stub"}
    assert not list(tmp_path.glob(".dcma-assessment-*.tmp"))


def test_assessment_serialization_failure_creates_no_empty_output(
    monkeypatch, request_file, tmp_path
):
    path = tmp_path / "assessment.json"
    monkeypatch.setattr(
        sys, "argv", ["dcma", "investigate", "--request", str(request_file), "--output", str(path)]
    )
    monkeypatch.setattr(cli, "run_agent", lambda *a, **k: {"invalid": {"set"}})
    with pytest.raises(TypeError):
        cli.main()
    assert not path.exists()
