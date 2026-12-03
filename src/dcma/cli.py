"""CLI entry point for a single investigation or the local web application."""

from __future__ import annotations

import argparse
import json
import os
import tempfile
import time
from pathlib import Path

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
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    failed = False
    try:
        deadline = time.monotonic() + budget.max_seconds
        result = run_agent(
            Investigation(Workspace(projects[request.project_id], deadline=deadline), request),
            args.strategy,
            provider,
            budget,
            evidence_mode=args.evidence_mode,
        )
    except Exception as exc:  # noqa: BLE001 - emit sanitized failure with preserved usage counters
        failed = True
        result = {
            "status": "failed",
            "error": "Migration assessment failed; no validated assessment was returned.",
            "metrics": getattr(exc, "metrics", {}),
            "trace": getattr(exc, "trace", []),
        }
    text = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=args.output.parent,
                prefix=".dcma-assessment-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
            os.link(temporary, args.output)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    else:
        print(text)
    if failed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
