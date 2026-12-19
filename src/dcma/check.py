"""Render a deterministic contract review as a Markdown CI job summary."""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
import time
from pathlib import Path

from dcma.agent import Budget, run_agent
from dcma.contracts import ChangeRequest
from dcma.demo import build_project
from dcma.investigation import Investigation
from dcma.workspace import Workspace, load_projects


def label(value: str) -> str:
    # Never emit markdown, workflow commands or HTML from untrusted identifiers.
    return re.sub(r"[^a-zA-Z0-9_.-]", "_", value)[:128]


def assess(path, projects):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("Expected a regular request file of at most 64 KiB")
    request = ChangeRequest.model_validate_json(path.read_bytes())
    budget = Budget()
    workspace = Workspace(
        projects[request.project_id], deadline=time.monotonic() + budget.max_seconds
    )
    result = run_agent(Investigation(workspace, request), "rules", budget=budget)
    review = result["review"]
    verdict = review["verdict"]
    target = request.new_name or request.new_type or ("NULL" if request.nullable else "NOT NULL")
    lines = [
        f"### {label(request.project_id)} · {label(request.request_id)}",
        (
            f"**{verdict.replace('_', ' ').upper()}** · {request.kind} "
            f"`{label(request.table)}.{label(request.column)}` → `{label(target)}`"
        ),
        f"Source constraint: {review['source_constraint_status'].replace('_', ' ')}",
        "| Model | Classification | First SQL citation |\n|---|---|---|",
    ]
    for finding in result["assessment"]["findings"]:
        ref = finding["evidence"][0]
        lines[-1] += (
            f"\n| `{label(finding['model'])}` | {finding['classification'].replace('_', ' ')} "
            f"| `{label(Path(ref['path']).name)}:{ref['start_line']}` |"
        )
    lines.append(review["recommended_action"])
    lines.append(
        f"{len(result['assessment']['findings'])} models inspected in "
        f"{result['metrics']['seconds']:.2f}s · Read-only review. No deployment authorized."
    )
    return verdict, "\n\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--demo", action="store_true", help="Use the synthetic subscriptions fixture"
    )
    source.add_argument("--config", type=Path, help="Trusted server-side project registry")
    parser.add_argument("requests", type=Path, nargs="+")
    args = parser.parse_args(argv)
    failed = 0
    with tempfile.TemporaryDirectory() as directory:
        projects = (
            {"demo": build_project(Path(directory) / "demo")}
            if args.demo
            else load_projects(args.config)
        )
        for index, path in enumerate(args.requests, 1):
            try:
                verdict, summary = assess(path, projects)
            except Exception:  # noqa: BLE001 - withhold private server details from PR summaries
                # The request, SQL, database error and server paths can contain private data.
                print(
                    f"### Request {index} failed\n\nCheck the request and registered project. "
                    "No validated assessment was returned.\n"
                )
                failed = 2
                continue
            print(summary, end="\n\n")
            if verdict != "within_scope_compatible":
                failed = max(1, failed)
    return failed


if __name__ == "__main__":
    sys.exit(main())
