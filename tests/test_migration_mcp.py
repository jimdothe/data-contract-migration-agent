"""Official MCP transport tests against existing original migration fixtures."""

from __future__ import annotations

import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters

from dcma.adapters import sha256_file
from dcma.agent import run_agent
from dcma.contracts import ChangeRequest
from dcma.investigation import Investigation
from dcma.mcp_server import create_mcp_server
from dcma.workspace import Project, Workspace

REQUEST = ChangeRequest(
    request_id="mcp-interface-test",
    project_id="mrr001",
    table="subscription_periods",
    column="customer_id",
    kind="rename",
    new_name="subscriber_id",
).model_dump()
WIDENING = {key: value for key, value in REQUEST.items() if key != "new_name"}
WIDENING.update(kind="type", new_type="BIGINT")


def test_sdk_discovers_migration_only_tools_and_assesses_without_model_calls():
    project = Project.benchmark("mrr001")
    before = sha256_file(project.database.path)

    async def exercise():
        async with Client(create_mcp_server({"mrr001": project}), raise_exceptions=True) as client:
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {
                "list_projects",
                "inspect_schema",
                "lineage",
                "read_model",
                "trace_column",
                "retrieve_evidence",
                "assess_change",
            }
            assert all(tool.annotations.read_only_hint is True for tool in tools)
            assert all(tool.annotations.destructive_hint is False for tool in tools)
            info = await client.call_tool("list_projects", {})
            assert info.structured_content["model_calls_available"] is False
            assert info.structured_content["current_source_reads_enabled"] is False
            assert info.structured_content["metadata_only_tools_available"] is True
            assert (
                info.structured_content["projects"][0]["compatibility_policy"][
                    "allow_lossless_integer_widening"
                ]
                is True
            )
            assert str(project.root) not in json.dumps(info.structured_content)
            context = await client.call_tool("retrieve_evidence", {"request": REQUEST})
            assert not context.is_error, context
            assert context.structured_content["model_scope_complete"] is True
            assert len(context.structured_content["models"]) == 3
            result = await client.call_tool("assess_change", {"request": REQUEST})
            assert not result.is_error, result
            assert result.structured_content["review"]["verdict"] == "block"
            assert result.structured_content["model_inference_calls"] == 0
            assert result.structured_content["review"]["migration_execution_authorized"] is False

    asyncio.run(exercise())
    assert sha256_file(project.database.path) == before


@pytest.mark.parametrize("allow_widening", [True, False])
def test_mcp_discovery_and_assessment_export_the_same_policy_as_the_agent(allow_widening):
    project = Project.benchmark("mrr001")
    project.allow_lossless_integer_widening = allow_widening
    expected = run_agent(Investigation(Workspace(project), ChangeRequest.model_validate(REQUEST)))[
        "compatibility_policy"
    ]

    async def exercise():
        async with Client(create_mcp_server({"mrr001": project}), raise_exceptions=True) as client:
            info = (await client.call_tool("list_projects", {})).structured_content
            result = await client.call_tool("assess_change", {"request": REQUEST})
            assert not result.is_error, result
            assert info["projects"][0]["compatibility_policy"] == expected
            assert result.structured_content["compatibility_policy"] == expected

    asyncio.run(exercise())


def test_tools_reject_paths_unknown_projects_and_implicit_profiling():
    async def exercise():
        async with Client(
            create_mcp_server({"mrr001": Project.benchmark("mrr001")}), raise_exceptions=True
        ) as client:
            for name, arguments in [
                ("read_model", {"request": REQUEST, "model_name": "../../benchmarks/cases.json"}),
                ("assess_change", {"request": {**REQUEST, "project_id": "unregistered"}}),
                ("assess_change", {"request": {**REQUEST, "connection": "do-not-accept"}}),
                ("retrieve_evidence", {"request": REQUEST, "max_chars": True}),
            ]:
                result = await client.call_tool(name, arguments)
                assert result.is_error is True
            tightening = {**REQUEST, "kind": "nullability", "nullable": False}
            tightening.pop("new_name")
            result = await client.call_tool("assess_change", {"request": tightening})
            assert result.is_error is True
            assert "operator consent" in str(result)

    asyncio.run(exercise())


def test_profile_counts_are_explicit_operator_opt_in():
    async def exercise():
        async with Client(
            create_mcp_server({"mrr001": Project.benchmark("mrr001")}, allow_source_profile=True),
            raise_exceptions=True,
        ) as client:
            assert "profile_source" in {tool.name for tool in (await client.list_tools()).tools}
            result = await client.call_tool("profile_source", {"request": REQUEST})
            assert not result.is_error
            assert "null_rows" in result.structured_content
            assert "rows" not in result.structured_content
            assert "warning" in result.structured_content

    asyncio.run(exercise())


def test_real_stdio_discovery_and_migration_review():
    async def exercise():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "dcma.mcp_server"],
            cwd=Path(__file__).resolve().parents[1],
        )
        async with Client(parameters, read_timeout_seconds=30) as client:
            assert "assess_change" in {tool.name for tool in (await client.list_tools()).tools}
            result = await client.call_tool("assess_change", {"request": REQUEST})
            assert not result.is_error, result
            assert result.structured_content["migration_executed"] is False

    asyncio.run(exercise())


def test_implicit_value_comparison_requires_consent_before_any_value_query(monkeypatch):
    attempted = []

    def forbidden_values(self):
        attempted.append(True)
        raise AssertionError("No current-value probe may run without operator consent")

    monkeypatch.setattr(Investigation, "probe_values", forbidden_values)

    async def exercise():
        async with Client(
            create_mcp_server({"mrr001": Project.benchmark("mrr001")}), raise_exceptions=True
        ) as client:
            for tool, arguments in (
                ("inspect_schema", {"request": WIDENING}),
                ("lineage", {"request": WIDENING}),
                ("read_model", {"request": WIDENING, "model_name": "customer_revenue_by_month"}),
                ("trace_column", {"request": WIDENING, "model_name": "customer_revenue_by_month"}),
            ):
                result = await client.call_tool(tool, arguments)
                assert not result.is_error, result
            for tool in ("assess_change", "retrieve_evidence"):
                result = await client.call_tool(tool, {"request": WIDENING})
                assert result.is_error is True
                assert "operator consent" in str(result)
                assert "--allow-source-profile" in str(result)

    asyncio.run(exercise())
    assert attempted == []


def test_operator_opt_in_allows_implicit_value_probe_boundary_with_mocked_facts(monkeypatch):
    from dcma.value_probe import ModelValueProbe, ValueProbeResult

    attempted = []

    def offline_values(self):
        if self.value_probe_result is None:
            attempted.append(True)
            self.value_probe_result = ValueProbeResult(
                supported=False,
                reason="Offline MCP consent-boundary fixture; no value query executed.",
                models={
                    name: ModelValueProbe("unsupported", "Offline boundary fixture.")
                    for name in self.workspace.models
                },
                manifest_sha256=self.workspace.manifest_hash,
                catalog_sha256=self.workspace.catalog_hash,
                database_sha256=self.workspace.database_hash,
                request_sha256=sha256(
                    json.dumps(self.request.model_dump(), sort_keys=True).encode()
                ).hexdigest(),
            )
        return self.value_probe_result

    monkeypatch.setattr(Investigation, "probe_values", offline_values)

    async def exercise():
        async with Client(
            create_mcp_server({"mrr001": Project.benchmark("mrr001")}, allow_source_profile=True),
            raise_exceptions=True,
        ) as client:
            info = (await client.call_tool("list_projects", {})).structured_content
            assert info["current_source_reads_enabled"] is True
            assert (
                info["source_read_consent_scope"]
                == "counts_not_null_and_registered_current_value_comparison"
            )
            result = await client.call_tool("assess_change", {"request": WIDENING})
            assert not result.is_error, result
            assert (
                result.structured_content["checks"]["value_probe"]["raw_values_returned"] is False
            )
            assert result.structured_content["model_inference_calls"] == 0
            context = await client.call_tool("retrieve_evidence", {"request": WIDENING})
            assert not context.is_error, context
            assert any(
                model["value_check"] is not None for model in context.structured_content["models"]
            )

    asyncio.run(exercise())
    assert len(attempted) == 2


def test_strict_output_contract_policy_does_not_require_value_read_consent(monkeypatch):
    attempted = []

    def forbidden_values(self):
        attempted.append(True)
        raise AssertionError("Strict output-contract review must not probe values")

    monkeypatch.setattr(Investigation, "probe_values", forbidden_values)
    project = Project.benchmark("mrr001")
    project.allow_lossless_integer_widening = False

    async def exercise():
        async with Client(create_mcp_server({"mrr001": project}), raise_exceptions=True) as client:
            info = (await client.call_tool("list_projects", {})).structured_content
            assert info["current_source_reads_enabled"] is False
            assert info["projects"][0]["compatibility_policy"]["name"] == "strict_output_contract"
            assert info["projects"][0]["current_value_comparison_policy_enabled"] is False
            for tool in ("assess_change", "retrieve_evidence"):
                result = await client.call_tool(tool, {"request": WIDENING})
                assert not result.is_error, result

    asyncio.run(exercise())
    assert attempted == []


@pytest.mark.parametrize("allow_reads", [False, True])
def test_real_stdio_widening_consent_gate_and_read_only_outcome(allow_reads):
    project = Project.benchmark("mrr001")
    before = sha256_file(project.database.path)

    async def exercise():
        args = ["-m", "dcma.mcp_server"]
        if allow_reads:
            args.append("--allow-source-profile")
        parameters = StdioServerParameters(
            command=sys.executable, args=args, cwd=Path(__file__).resolve().parents[1]
        )
        async with Client(parameters, read_timeout_seconds=30) as client:
            info = (await client.call_tool("list_projects", {})).structured_content
            assert info["current_source_reads_enabled"] is allow_reads
            assert str(project.root) not in json.dumps(info)
            metadata = await client.call_tool("inspect_schema", {"request": WIDENING})
            assert not metadata.is_error, metadata
            for tool in ("assess_change", "retrieve_evidence"):
                result = await client.call_tool(tool, {"request": WIDENING})
                if allow_reads:
                    assert not result.is_error, result
                    if tool == "assess_change":
                        assert result.structured_content["checks"]["value_probe"] is not None
                        assert result.structured_content["model_inference_calls"] == 0
                        assert result.structured_content["migration_executed"] is False
                else:
                    assert result.is_error is True
                    assert "operator consent" in str(result)

    asyncio.run(exercise())
    assert sha256_file(project.database.path) == before


def test_retrieved_context_rejects_policy_change_before_return(monkeypatch):
    from dcma import mcp_server

    original = mcp_server.build_evidence_context

    def changed_policy(investigation, **kwargs):
        context = original(investigation, **kwargs)
        investigation.workspace.project.allow_lossless_integer_widening = False
        return context

    monkeypatch.setattr(mcp_server, "build_evidence_context", changed_policy)

    async def exercise():
        async with Client(
            create_mcp_server({"mrr001": Project.benchmark("mrr001")}), raise_exceptions=True
        ) as client:
            result = await client.call_tool("retrieve_evidence", {"request": REQUEST})
            assert result.is_error is True
            assert "rejected or incomplete" in str(result)

    asyncio.run(exercise())
