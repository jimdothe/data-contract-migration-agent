"""An expired setup budget must never produce a validated assessment."""

from __future__ import annotations

import asyncio
import json
import sys
from types import SimpleNamespace

import pytest

from dcma import adapters, agent, cli, deadlines
from dcma.workspace import Project


def slow_database_hash(monkeypatch, *entrypoints):
    clock = {"now": 100.0}
    fake_time = SimpleNamespace(monotonic=lambda: clock["now"])
    for module in (deadlines, agent, *entrypoints):
        monkeypatch.setattr(module, "time", fake_time)
    original = adapters.sha256_file

    def delayed(path, **kwargs):
        if path.suffix == ".duckdb":
            clock["now"] += 2.0
        return original(path, **kwargs)

    monkeypatch.setattr(adapters, "sha256_file", delayed)


def test_cli_setup_hash_uses_budget_and_returns_only_sanitized_failure(
    monkeypatch, tmp_path, capsys
):
    request = tmp_path / "request.json"
    request.write_text(
        json.dumps(
            {
                "request_id": "expired-cli-setup",
                "project_id": "mrr001",
                "table": "subscription_periods",
                "column": "customer_id",
                "kind": "rename",
                "new_name": "new_customer_id",
            }
        )
    )
    slow_database_hash(monkeypatch, cli)
    monkeypatch.setattr(cli, "run_agent", lambda *a, **k: pytest.fail("Setup already expired"))
    monkeypatch.setattr(
        sys,
        "argv",
        ["dcma", "investigate", "--request", str(request), "--max-seconds", "1"],
    )
    with pytest.raises(SystemExit) as failure:
        cli.main()
    assert failure.value.code == 2
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "failed"
    assert "assessment" not in result and "review" not in result
    assert str(Project.benchmark("mrr001").root) not in json.dumps(result)


def test_mcp_setup_hash_uses_tool_deadline_before_assessment(monkeypatch):
    pytest.importorskip("mcp")
    from mcp import Client

    from dcma import mcp_server
    from dcma.investigation import Investigation

    slow_database_hash(monkeypatch, mcp_server)
    monkeypatch.setattr(
        Investigation, "baseline", lambda *a, **k: pytest.fail("Setup already expired")
    )

    async def exercise():
        server = mcp_server.create_mcp_server(
            {"mrr001": Project.benchmark("mrr001")}, timeout_seconds=1
        )
        async with Client(server, raise_exceptions=True) as client:
            result = await client.call_tool(
                "assess_change",
                {
                    "request": {
                        "request_id": "expired-mcp-setup",
                        "project_id": "mrr001",
                        "table": "subscription_periods",
                        "column": "customer_id",
                        "kind": "rename",
                        "new_name": "new_customer_id",
                    }
                },
            )
            assert result.is_error
            assert "Inspection rejected or incomplete" in str(result)
            assert str(Project.benchmark("mrr001").root) not in str(result)

    asyncio.run(exercise())
