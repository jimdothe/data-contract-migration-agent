"""Drive the read-only DCMA MCP server over stdio with the official MCP Python client.

Usage: uv run python examples/mcp_client.py examples/rename-request.json
"""

import asyncio
import json
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parents[1]


async def main(request_path: str) -> None:
    request = json.loads(Path(request_path).read_text())
    params = StdioServerParameters(command="uv", args=["run", "dcma-mcp"], cwd=str(ROOT))
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = (await session.list_tools()).tools
        print("tools:", [tool.name for tool in tools])
        print("all read-only:", all(t.annotations and t.annotations.read_only_hint for t in tools))
        lineage = (await session.call_tool("lineage", {"request": request})).structured_content
        for model, path in lineage["paths"].items():
            print(f"lineage {model}: {' -> '.join(path)}")
        evidence = (
            await session.call_tool("retrieve_evidence", {"request": request})
        ).structured_content
        for item in evidence["models"]:
            print(f"retrieved {item['model']}: {len(item['citations'])} cited lines")
        result = await session.call_tool("assess_change", {"request": request})
        assessment = result.structured_content.get("assessment", result.structured_content)
        for finding in assessment["findings"]:
            print(f"finding {finding['model']}: {finding['classification']}")


if __name__ == "__main__":
    asyncio.run(
        main(sys.argv[1] if len(sys.argv) > 1 else str(ROOT / "examples/rename-request.json"))
    )
