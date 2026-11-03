"""Official SDK in-memory and stdio protocol tests; no model inference."""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import pytest

pytest.importorskip("mcp")
from mcp import Client, StdioServerParameters

from dcma.nlq.database import SQLiteDatabase
from dcma.nlq.mcp_server import create_mcp_server


@pytest.fixture
def database(tmp_path):
    path = tmp_path / "mcp-mechanics.sqlite"
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE customers(id INTEGER PRIMARY KEY, status TEXT)")
        connection.executemany("INSERT INTO customers VALUES(?,?)", [(1, "Banned"), (2, "Active")])
    return SQLiteDatabase(path)


def test_sdk_discovers_metadata_tools_with_safety_annotations_and_resource(database):
    async def exercise():
        server = create_mcp_server({"customer": database})
        async with Client(server, raise_exceptions=True) as client:
            tools = (await client.list_tools()).tools
            names = {tool.name for tool in tools}
            assert names == {
                "list_databases",
                "list_tables",
                "describe_table",
                "retrieve_context",
                "validate_sql",
            }
            for tool in tools:
                assert tool.annotations.read_only_hint is True
                assert tool.annotations.destructive_hint is False
                assert tool.output_schema is not None
            result = await client.call_tool("list_databases", {})
            assert result.is_error is False
            assert result.structured_content["databases"] == ["customer"]
            assert str(database.path) not in str(result)
            resources = (await client.list_resources()).resources
            assert [str(resource.uri) for resource in resources] == ["bird://databases"]
            content = await client.read_resource("bird://databases")
            assert "customer" in content.contents[0].text

    asyncio.run(exercise())


def test_actual_tools_retrieve_validate_and_opt_in_read_rows(database):
    async def exercise():
        server = create_mcp_server({"customer": database}, allow_data_access=True)
        async with Client(server, raise_exceptions=True) as client:
            result = await client.call_tool(
                "describe_table", {"database_id": "customer", "table": "customers"}
            )
            assert result.is_error is False, result
            assert result.structured_content["table"] == "customers"
            result = await client.call_tool(
                "retrieve_context",
                {"database_id": "customer", "query": "customer status", "limit": 2},
            )
            assert result.is_error is False, result
            assert "customers" in result.structured_content["tables"]
            assert result.structured_content["citations"]
            valid = await client.call_tool(
                "validate_sql", {"database_id": "customer", "sql": "SELECT status FROM customers"}
            )
            assert valid.structured_content["valid"] is True
            matches = await client.call_tool(
                "lookup_values",
                {
                    "database_id": "customer",
                    "table": "customers",
                    "column": "status",
                    "term": "banned",
                    "limit": 1,
                },
            )
            assert "Banned" in str(matches.structured_content)
            rows = await client.call_tool(
                "execute_sql", {"database_id": "customer", "sql": "SELECT count(*) FROM customers"}
            )
            assert rows.structured_content["rows"] == [[2]]
            for sql in [
                "DELETE FROM customers",
                "PRAGMA query_only=OFF",
                "ATTACH DATABASE '/tmp/elsewhere' AS bad",
                "SELECT readfile('/etc/passwd')",
            ]:
                rejected = await client.call_tool(
                    "execute_sql", {"database_id": "customer", "sql": sql}
                )
                assert rejected.is_error is True
                assert str(database.path) not in str(rejected)
            check = await client.call_tool(
                "execute_sql", {"database_id": "customer", "sql": "SELECT count(*) FROM customers"}
            )
            assert check.structured_content["rows"] == [[2]]

    asyncio.run(exercise())


def test_wrong_database_and_tool_arguments_never_escape_registry(database):
    async def exercise():
        server = create_mcp_server({"customer": database}, allow_data_access=True)
        async with Client(server, raise_exceptions=True) as client:
            for arguments in [
                {"database_id": "other", "table": "customers"},
                {"database_id": "../private", "table": "customers"},
                {"database_id": str(database.path), "table": "customers"},
            ]:
                result = await client.call_tool("describe_table", arguments)
                assert result.is_error is True
            bad = await client.call_tool(
                "lookup_values",
                {
                    "database_id": "customer",
                    "table": "customers",
                    "column": "status",
                    "term": "Active",
                    "limit": 999,
                },
            )
            assert bad.is_error is True
            hidden = await client.call_tool(
                "describe_table", {"database_id": "customer", "table": "/Users/private/secret"}
            )
            assert hidden.is_error is True
            assert "/Users/private/secret" not in str(hidden)

    asyncio.run(exercise())


def test_construction_has_no_embedding_calls_and_hybrid_requires_consent(database, monkeypatch):
    from dcma.nlq import embeddings

    monkeypatch.setattr(embeddings, "_request_json", lambda *_a: pytest.fail("No model calls"))
    with pytest.raises(ValueError, match="consent"):
        create_mcp_server(
            {"customer": database},
            retrieval_options={"backend": "hybrid", "embedding_model": "fixture-embed"},
        )
    create_mcp_server(
        {"customer": database},
        allow_embedding_calls=True,
        retrieval_options={"backend": "hybrid", "embedding_model": "fixture-embed"},
    )


def test_real_stdio_client_initializes_and_calls_tools(database, tmp_path):
    config = tmp_path / "registry.json"
    config.write_text(json.dumps({"databases": [{"id": "customer", "path": str(database.path)}]}))

    async def exercise():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "dcma.nlq.mcp_server", "--config", str(config)],
            cwd=Path(__file__).parents[1],
        )
        async with Client(parameters, read_timeout_seconds=15) as client:
            result = await client.call_tool("list_tables", {"database_id": "customer"})
            assert result.is_error is False
            assert result.structured_content["tables"][0]["name"] == "customers"
            assert "execute_sql" not in {tool.name for tool in (await client.list_tools()).tools}

    asyncio.run(exercise())
