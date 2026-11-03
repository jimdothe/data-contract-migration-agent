"""Exercise actual stdio MCP discovery/retrieval/compilation without model inference."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--database-id", required=True)
    parser.add_argument(
        "--query", required=True, help="A user-supplied metadata search, not gold SQL"
    )
    parser.add_argument("--grounding", choices=["none", "published"], default="none")
    parser.add_argument("--metadata-root", type=Path)
    args = parser.parse_args()
    if (args.grounding == "published") != (args.metadata_root is not None):
        parser.error("Published grounding requires an explicit metadata root")

    async def exercise():
        from mcp import Client, StdioServerParameters

        command = [
            "-m",
            "dcma.nlq.mcp_server",
            "--config",
            str(args.config.resolve()),
            "--grounding",
            args.grounding,
        ]
        if args.metadata_root is not None:
            command.extend(["--metadata-root", str(args.metadata_root.resolve())])
        parameters = StdioServerParameters(
            command=sys.executable, args=command, cwd=Path(__file__).resolve().parents[1]
        )
        async with Client(parameters, read_timeout_seconds=30) as client:
            tools = (await client.list_tools()).tools
            retrieval = await client.call_tool(
                "retrieve_context",
                {"database_id": args.database_id, "query": args.query, "limit": 4},
            )
            checked = await client.call_tool(
                "validate_sql", {"database_id": args.database_id, "sql": "SELECT 1"}
            )
            if retrieval.is_error or checked.is_error:
                raise RuntimeError(
                    "MCP retrieval or validation failed; inspect the server configuration"
                )
            context = retrieval.structured_content
            return {
                "transport": "stdio",
                "tools": sorted(tool.name for tool in tools),
                "retrieved_tables": context["tables"],
                "citation_count": len(context["citations"]),
                "metadata": context["metadata"],
                "select_compile_valid": checked.structured_content["valid"],
                "model_inference_calls": 0,
                "accuracy_measured": False,
            }

    print(json.dumps(asyncio.run(exercise()), indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
