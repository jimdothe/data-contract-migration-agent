"""CLI entry point for a single investigation or the local web application."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

from dcma import iceberg as iceberg_rules
from dcma.agent import Budget, run_agent
from dcma.contracts import ChangeRequest
from dcma.investigation import Investigation
from dcma.providers import create_provider
from dcma.workspace import Workspace, load_projects


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    investigate = commands.add_parser("investigate")
    investigate.add_argument("--request", type=Path, required=True)
    investigate.add_argument("--config", type=Path)
    investigate.add_argument(
        "--strategy", choices=["rules", "react", "workflow", "grounded"], default="rules"
    )
    investigate.add_argument("--model")
    investigate.add_argument("--provider", choices=["ollama", "openai"], default="ollama")
    investigate.add_argument("--ollama-host")
    investigate.add_argument("--num-ctx", type=int, default=16384)
    investigate.add_argument("--think", action="store_true", help="Opt in to local model thinking")
    investigate.add_argument("--evidence-mode", choices=["full", "retrieved"], default="retrieved")
    investigate.add_argument("--output", type=Path)
    investigate.add_argument("--max-turns", type=int, default=16)
    investigate.add_argument("--max-tool-calls", type=int, default=32)
    investigate.add_argument("--max-tokens", type=int, default=60000)
    investigate.add_argument("--max-seconds", type=float, default=180)
    investigate.add_argument("--max-request-seconds", type=float, default=90)
    investigate.add_argument("--max-output-tokens", type=int, default=2400)
    investigate.add_argument("--max-repairs", type=int, default=1)
    investigate.add_argument("--max-context-chars", type=int, default=140000)
    iceberg = investigate.add_argument_group(
        "Iceberg source", "Also check the change against the source table's Iceberg rules"
    )
    iceberg.add_argument("--iceberg-metadata", type=Path, help="Path to vN.metadata.json")
    iceberg.add_argument("--iceberg-catalog", help="PyIceberg catalog name (iceberg extra)")
    iceberg.add_argument("--iceberg-table", help="Table identifier in the PyIceberg catalog")
    readiness = commands.add_parser(
        "iceberg-readiness", help="Assess Hive Metastore tables for migration to Iceberg"
    )
    readiness.add_argument("--hms-export", type=Path, required=True)
    readiness.add_argument(
        "--project-id", help="Emit downstream type-change requests for this dbt project"
    )
    readiness.add_argument("--dialect", default="duckdb", help="dbt project SQL dialect")
    readiness.add_argument("--output", type=Path)
    serve = commands.add_parser("serve")
    serve.add_argument("--config", type=Path)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.command == "serve":
        import uvicorn

        from dcma.api import create_app

        if args.host not in ("127.0.0.1", "localhost", "::1"):
            parser.error("This release is local-only; remote hosting requires a security review")
        uvicorn.run(create_app(args.config), host=args.host, port=args.port)
        return
    if args.output and (args.output.exists() or args.output.is_symlink()):
        parser.error("Assessment output is create-only; choose a fresh --output path")
    if args.command == "iceberg-readiness":
        try:
            if args.hms_export.stat().st_size > iceberg_rules.MAX_METADATA_BYTES:
                raise ValueError("Hive Metastore export exceeds 32 MiB limit")
            report = iceberg_rules.assess_hive_export(
                json.loads(args.hms_export.read_text()),
                project_id=args.project_id,
                dialect=args.dialect,
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        _write(json.dumps(report, indent=2, ensure_ascii=False) + "\n", args.output)
        return
    request = ChangeRequest.model_validate_json(args.request.read_text())
    projects = load_projects(args.config)
    if request.project_id not in projects:
        parser.error("Project is not registered")
    try:
        budget = Budget(
            max_turns=args.max_turns,
            max_tool_calls=args.max_tool_calls,
            max_tokens=args.max_tokens,
            max_seconds=args.max_seconds,
            max_request_seconds=args.max_request_seconds,
            max_output_tokens=args.max_output_tokens,
            max_repairs=args.max_repairs,
            max_context_chars=args.max_context_chars,
        )
        provider = (
            create_provider(
                args.provider,
                args.model,
                ollama_host=args.ollama_host,
                num_ctx=args.num_ctx,
                think=args.think,
            )
            if args.strategy != "rules"
            else None
        )
        iceberg_table = None
        if args.iceberg_metadata and (args.iceberg_catalog or args.iceberg_table):
            raise ValueError("Use either --iceberg-metadata or --iceberg-catalog/--iceberg-table")
        if args.iceberg_metadata:
            iceberg_table = iceberg_rules.load_table_metadata(args.iceberg_metadata)
        elif args.iceberg_catalog or args.iceberg_table:
            if not (args.iceberg_catalog and args.iceberg_table):
                raise ValueError("--iceberg-catalog and --iceberg-table are used together")
            iceberg_table = iceberg_rules.load_catalog_table(
                args.iceberg_catalog, args.iceberg_table
            )
    except (ValueError, TypeError, OSError) as exc:
        parser.error(str(exc))
    failed = False
    try:
        deadline = time.monotonic() + budget.max_seconds
        workspace = Workspace(projects[request.project_id], deadline=deadline)
        result = run_agent(
            Investigation(workspace, request),
            args.strategy,
            provider,
            budget,
            evidence_mode=args.evidence_mode,
        )
        if iceberg_table is not None:
            attach_iceberg_check(result, workspace, request, iceberg_table)
    except Exception as exc:  # noqa: BLE001 - emit sanitized failure with preserved usage counters
        failed = True
        result = {
            "status": "failed",
            "error": "Migration assessment failed; no validated assessment was returned.",
            "metrics": getattr(exc, "metrics", {}),
            "trace": getattr(exc, "trace", []),
        }
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    _write(text, args.output)
    if failed:
        raise SystemExit(2)


def attach_iceberg_check(result: dict, workspace: Workspace, request, table) -> None:
    """Add the table-format check and the stricter of the two verdicts to a result."""
    uid, _ = workspace.source(request)
    cached = workspace.catalog.get("sources", {}).get(uid, {}).get("columns", {})
    source_type = next((c["type"] for c in cached.values() if c["name"] == request.column), None)
    check = iceberg_rules.check_schema_evolution(
        request, table, dialect=workspace.project.dialect, source_type=source_type
    )
    result["table_format_check"] = check
    result["combined_verdict"] = iceberg_rules.combined_verdict(
        result["review"]["verdict"], check["gate"]
    )


def _write(text: str, output: Path | None) -> None:
    """Print, or write a create-only file atomically."""
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=output.parent,
                prefix=".dcma-assessment-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    else:
        print(text)


if __name__ == "__main__":
    main()
