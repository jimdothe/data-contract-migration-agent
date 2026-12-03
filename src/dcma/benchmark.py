"""Evaluation host. Labels stay here, never in agent tools or model context."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import duckdb

from dcma.adapters import Database, identifier, sha256_file
from dcma.agent import Budget, run_agent
from dcma.contracts import ChangeRequest
from dcma.evaluate import score_suite
from dcma.investigation import Investigation
from dcma.oracle import load_cases
from dcma.providers import create_provider
from dcma.workspace import ROOT, Project, Workspace, load_projects

COMPATIBILITY_POLICY = {
    "name": "verified_lossless_current_signed_integer_widening",
    "version": 1,
    "configuration_field": "allow_lossless_integer_widening",
    "default": True,
    "compatible_requires": [
        "The source change is a lossless widening between signed integer types.",
        "Completed output-schema verification finds no change other than lossless signed integer widening.",
        "Completed read-only comparison verifies equivalent complete current query-result bags.",
    ],
    "opt_out": "A project with allow_lossless_integer_widening=false retains strict output-type contract review even when current values compare equal.",
    "scope": "Registered current snapshot only; future values and fixed external consumer type contracts are not certified.",
    "fixture_boundary": "Runtime compatibility policy, recorded separately from preserved database preparation recipes, case labels and data bytes.",
    "comparison_boundary": "Historical strict-policy scores remain preserved measurements of a different compatibility definition, not an unchanged-policy accuracy baseline.",
}


def _project_policies(projects: dict[str, Project]) -> dict:
    """Copy validated runtime policy without adding it to fixture recipe identity."""
    policies = {}
    for project_id, project in sorted(projects.items()):
        # Legacy test doubles without the field have the same registered default.
        allow_widening = getattr(project, "allow_lossless_integer_widening", True)
        if type(allow_widening) is not bool:
            raise ValueError("allow_lossless_integer_widening must be a boolean")
        policies[project_id] = {"allow_lossless_integer_widening": allow_widening}
    return policies


def _observe_project_policies(projects: dict[str, Project]) -> dict:
    try:
        return {"valid": True, "policies": _project_policies(projects)}
    except (AttributeError, TypeError, ValueError):
        return {"valid": False, "error": "Invalid registered project compatibility policy"}


def _canonical_hash(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def source_provenance() -> dict:
    """Hash the named checkout files; this is not a hermetic runtime attestation."""
    paths = sorted(
        path
        for path in (ROOT / "src/dcma").rglob("*")
        if path.is_file() and path.suffix in {".py", ".js", ".css", ".html"}
    )
    paths.extend(path for path in (ROOT / "pyproject.toml", ROOT / "uv.lock") if path.is_file())
    files = {str(path.relative_to(ROOT)): sha256_file(path) for path in paths}

    def git(*arguments):
        result = subprocess.run(
            ["git", *arguments], cwd=ROOT, capture_output=True, text=True, timeout=5, check=False
        )
        return result.stdout.strip() if result.returncode == 0 else None

    try:
        head, dirty = git("rev-parse", "HEAD"), git("status", "--porcelain", "--untracked-files=no")
    except (OSError, subprocess.SubprocessError):
        head = dirty = None
    return {
        "scope": "All Python and web source files under src/dcma plus pyproject.toml and uv.lock; excludes data, reports, tests, model weights and external services.",
        "limitation": "File hashes and installed distribution versions are provenance, not a hermetic environment or proof of which code executed.",
        "files": files,
        "aggregate_sha256": _canonical_hash(files),
        "git_head": head,
        "tracked_checkout_dirty": bool(dirty) if dirty is not None else None,
    }


def dependency_provenance() -> dict:
    return {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "installed_distributions": dict(
            sorted(
                (distribution.metadata["Name"], distribution.version)
                for distribution in importlib.metadata.distributions()
                if distribution.metadata["Name"]
            )
        ),
    }


def publish_json_outputs(outputs: list[tuple[Path, dict]]) -> None:
    """Serialize every report first, then atomically publish each fresh file.

    Each destination is create-only, including symlinks. There is no atomic
    multi-file transaction: if a competing writer claims a later destination,
    any already published complete report is preserved rather than rolled back.
    """
    if len({path.resolve() for path, _ in outputs}) != len(outputs):
        raise ValueError("Report destinations must be distinct fresh files")
    serialized = [
        (path, json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        for path, value in outputs
    ]
    if any(path.exists() or path.is_symlink() for path, _ in serialized):
        raise FileExistsError("Benchmark outputs are create-only")
    staged = []
    try:
        for path, text in serialized:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=path.parent,
                prefix=".dcma-report-",
                suffix=".tmp",
                delete=False,
            ) as stream:
                temporary = Path(stream.name)
                staged.append((path, temporary))
                stream.write(text)
                stream.flush()
                os.fsync(stream.fileno())
        for path, temporary in staged:
            # Hard-link publication is atomic and fails if destination exists.
            # Staging in the same directory keeps it on the same filesystem.
            os.link(temporary, path)
    finally:
        for _, temporary in staged:
            temporary.unlink(missing_ok=True)


def verify_catalog_build(cases: list[dict], records: list[dict], lock: dict) -> dict:
    """Bind existing prepared inputs to their historical lock, not today's runtime."""
    from dcma.catalog_prepare import recipe_sha256

    identity_path = ROOT / "benchmarks/catalog-build-runtime.json"
    identity = json.loads(identity_path.read_text())
    if (
        identity.get("version") != 1
        or identity.get("recipe_algorithm") != "macro-free-complete-subgraph-v1"
    ):
        raise ValueError("Unsupported frozen catalog preparation identity")
    dependency = identity["dependency_lock"]
    preparation = identity["preparation_report"]
    if (
        dependency.get("path") != "benchmarks/catalog-build-uv.lock"
        or preparation.get("path") != "reports/catalog-preparation.json"
    ):
        raise ValueError(
            "Catalog preparation identity must use the specific registered metadata files"
        )
    declared_files = {
        "benchmarks/catalog-build-uv.lock": dependency["sha256"],
        "benchmarks/catalog-lock.json": identity["catalog_lock_sha256"],
        "benchmarks/catalog-cases.json": identity["cases_sha256"],
        "benchmarks/catalog-requests.json": identity["requests_sha256"],
        "reports/catalog-preparation.json": preparation["sha256"],
    }
    for relative, expected in declared_files.items():
        if sha256_file(ROOT / relative) != expected:
            raise ValueError("Frozen catalog preparation metadata checksum differs: " + relative)
    if (
        lock["cases_sha256"] != identity["cases_sha256"]
        or lock["requests_sha256"] != identity["requests_sha256"]
    ):
        raise ValueError("Catalog lock and historical preparation identity disagree")
    by_project = {record["project_id"]: record for record in records}
    if len(by_project) != len(records):
        raise ValueError("Duplicate prepared catalog project records")
    selected_ids = {case["request"]["project_id"] for case in cases}
    recipes = {}
    for project_id in sorted(selected_ids):
        record = by_project[project_id]
        actual = recipe_sha256(record, dependency_lock_sha256=dependency["sha256"])
        if actual != lock["projects"][project_id]["input_recipe_sha256"]:
            raise ValueError("Prepared project differs from its frozen input recipe: " + project_id)
        recipes[project_id] = actual
    if any(
        case.get("input_recipe_sha256") != recipes[case["request"]["project_id"]] for case in cases
    ):
        raise ValueError("Selected case differs from its frozen prepared project recipe")
    return {
        "identity": identity,
        "identity_file_sha256": sha256_file(identity_path),
        "verified_preparation_dependency_lock_sha256": dependency["sha256"],
        "selected_project_recipes": recipes,
        "current_dependency_lock_sha256": sha256_file(ROOT / "uv.lock"),
        "historical_runtime_executed_for_this_measurement": False,
        "boundary": "Historical lock identifies preserved fixture preparation only; current installed dependencies and current solver code are separately recorded, not claimed equivalent to the historical execution environment.",
    }


def run_suite(
    cases: list[dict],
    projects: dict[str, Project],
    strategy: str,
    model: str | None = None,
    budget: Budget | None = None,
    input_price: float | None = None,
    output_price: float | None = None,
    *,
    provider_name: str = "ollama",
    ollama_host: str | None = None,
    num_ctx: int = 16384,
    think: bool = False,
    evidence_mode: str = "retrieved",
    allow_model_calls: bool = False,
) -> dict:
    if strategy not in {"rules", "react", "workflow", "grounded"}:
        raise ValueError("Unknown migration strategy")
    if provider_name not in {"ollama", "openai"}:
        raise ValueError("provider_name must be ollama or openai")
    if type(allow_model_calls) is not bool:
        raise ValueError("allow_model_calls must be boolean")
    if strategy != "rules" and not allow_model_calls:
        raise ValueError("LLM benchmarking requires explicit allow_model_calls=True")
    if evidence_mode not in {"full", "retrieved"}:
        raise ValueError("evidence_mode must be full or retrieved")
    if (input_price is None) != (output_price is None) or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in (input_price, output_price)
        if value is not None
    ):
        raise ValueError("Provide both finite, nonnegative token prices, or neither")
    budget = Budget(**vars(budget)) if budget is not None else Budget(max_turns=20)
    ids = [ChangeRequest.model_validate(case["request"]).request_id for case in cases]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Select a nonempty suite with unique request IDs")
    policies_before = _project_policies(projects)
    policy_observations = []
    policy_violation = False
    started_at = datetime.now(UTC).isoformat()
    source_before = source_provenance()
    dependencies = dependency_provenance()
    reports, runs, workspaces = [], [], {}
    fingerprints = {}
    provider_records = []
    observed_models = set()
    with tempfile.TemporaryDirectory(prefix="dcma-evaluation-") as directory:
        for index, case in enumerate(cases):
            request = ChangeRequest.model_validate(case["request"])
            events = []
            provider = None
            started = time.monotonic()
            try:
                policy_observation = _observe_project_policies(projects)
                policy_observations.append({"case_id": request.request_id, **policy_observation})
                if (
                    not policy_observation["valid"]
                    or policy_observation["policies"] != policies_before
                ):
                    policy_violation = True
                    raise ValueError("Registered project policy changed between benchmark cases")
                project = projects[request.project_id]
                if (
                    case.get("input_recipe_sha256")
                    and case["input_recipe_sha256"] != project.input_recipe_sha256
                ):
                    raise ValueError("Case recipe differs from registered benchmark inputs")
                if request.project_id not in fingerprints:
                    fingerprints[request.project_id] = {
                        "manifest": sha256_file(project.manifest_path),
                        "catalog": sha256_file(project.catalog_path),
                        "database": sha256_file(project.database.path)
                        if project.database.path
                        else None,
                    }
                baseline = fingerprints[request.project_id]
                current = {
                    "manifest": sha256_file(project.manifest_path),
                    "catalog": sha256_file(project.catalog_path),
                    "database": sha256_file(project.database.path)
                    if project.database.path
                    else None,
                }
                if current != baseline:
                    raise ValueError("Registered project changed between benchmark cases")
                if (
                    case.get("manifest_sha256", baseline["manifest"]) != baseline["manifest"]
                    or case.get("baseline_database_sha256", baseline["database"])
                    != baseline["database"]
                ):
                    raise ValueError("Case provenance differs from registered benchmark inputs")
                if case.get("precondition"):
                    if case["precondition"] != "not_null" or project.database.kind != "duckdb":
                        raise ValueError("Unsupported evaluation precondition")
                    # The evaluator prepares a scenario; the agent only gets a
                    # read-only capability for the resulting public starting state.
                    path = Path(directory) / f"scenario-{index}.duckdb"
                    shutil.copyfile(project.database.path, path)
                    with duckdb.connect(str(path)) as con:
                        con.execute(
                            f"ALTER TABLE {identifier(request.schema_name)}.{identifier(request.table)} "
                            f"ALTER COLUMN {identifier(request.column)} SET NOT NULL"
                        )
                    project = replace(project, database=Database("duckdb://" + str(path)))
                workspace = Workspace(project)
                workspaces[request.request_id] = workspace
                provider = (
                    create_provider(
                        provider_name, model, ollama_host=ollama_host, num_ctx=num_ctx, think=think
                    )
                    if strategy != "rules"
                    else None
                )
                if provider is not None:
                    observed_models.add(provider.model)
                result = run_agent(
                    Investigation(workspace, request),
                    strategy,
                    provider,
                    budget,
                    on_event=events.append,
                    evidence_mode=evidence_mode,
                )
                metrics = result["metrics"]
                metrics["end_to_end_seconds"] = round(time.monotonic() - started, 3)
                if strategy != "rules" and input_price is not None and output_price is not None:
                    metrics["cost_usd"] = (
                        metrics["input_tokens"] * input_price
                        + metrics["output_tokens"] * output_price
                    ) / 1_000_000
                reports.append(result["assessment"])
                runs.append({"case_id": request.request_id, **result})
            except Exception as exc:  # noqa: BLE001 -- isolate cases and redact provider errors
                # Do not serialize connection/provider error messages that may contain secrets.
                runs.append(
                    {
                        "case_id": request.request_id,
                        "error_type": type(exc).__name__,
                        "failure_code": getattr(exc, "code", "INVESTIGATION_FAILED"),
                        "trace": getattr(exc, "trace", events),
                        "failed_usage": {
                            "seconds": round(time.monotonic() - started, 3),
                            "input_tokens": provider.input_tokens if provider else 0,
                            "output_tokens": provider.output_tokens if provider else 0,
                            "usage_unavailable_calls": getattr(
                                provider, "usage_unavailable_calls", 0
                            ),
                            "usage_complete": getattr(provider, "usage_unavailable_calls", 0) == 0,
                            "warning": "Known counters are lower bounds whenever usage_complete is false; failed requests are not retried.",
                        },
                    }
                )
            finally:
                runs[-1]["project_policy_before_case"] = policy_observations[-1]
                policy_after_case = _observe_project_policies(projects)
                runs[-1]["registered_project_policies_after_case"] = policy_after_case
                if (
                    not policy_after_case["valid"]
                    or policy_after_case["policies"] != policies_before
                ):
                    policy_violation = True
                if provider is not None:
                    record = getattr(
                        provider, "metadata", {"provider": provider_name, "model": provider.model}
                    )
                    runs[-1]["provider_metadata"] = record
                    if record not in provider_records:
                        provider_records.append(record)
        scores = score_suite(reports, cases, workspaces)
        split_scores = {}
        for split in sorted({case["split"] for case in cases if "split" in case}):
            selected = [case for case in cases if case.get("split") == split]
            split_ids = {case["request"]["request_id"] for case in selected}
            split_scores[split] = score_suite(
                [report for report in reports if report["request"]["request_id"] in split_ids],
                selected,
                workspaces,
            )
    successful = [r for r in runs if "metrics" in r]
    prices_known = len(successful) == len(runs) and all(
        r["metrics"]["cost_usd"] is not None for r in successful
    )
    source_after = source_provenance()
    policy_after = _observe_project_policies(projects)
    policies_unchanged = (
        not policy_violation
        and policy_after["valid"]
        and policies_before == policy_after.get("policies")
    )
    unknown_calls = sum(
        run.get("metrics", run.get("failed_usage", {})).get("usage_unavailable_calls", 0)
        for run in runs
    )
    identities = {
        (
            record.get("model"),
            record.get("model_digest"),
            record.get("ollama_version"),
            record.get("num_ctx"),
        )
        for record in provider_records
        if record.get("preflight_verified") is True
    }
    project_after = {}
    for project_id in fingerprints:
        project = projects[project_id]
        try:
            project_after[project_id] = {
                "manifest": sha256_file(project.manifest_path),
                "catalog": sha256_file(project.catalog_path),
                "database": sha256_file(project.database.path) if project.database.path else None,
            }
        except (OSError, ValueError):
            project_after[project_id] = {"error": "Registered project fingerprint unavailable"}
    source_unchanged = source_before["files"] == source_after["files"]
    projects_unchanged = fingerprints == project_after
    model_consistent = len(identities) <= 1 and len(observed_models) <= 1
    database_hashes_available = bool(fingerprints) and all(
        value["database"] is not None for value in fingerprints.values()
    )
    return {
        "schema_version": 2,
        "purpose": "Agent predictions on project-authored cases; not official Spider scores",
        "strategy": strategy,
        "classification_policy": "Mechanical rules constrain final labels; scores measure the guarded application, not independent LLM prediction.",
        "model": next(iter(observed_models))
        if len(observed_models) == 1
        else model
        if strategy != "rules"
        else None,
        "provider": provider_name if strategy != "rules" else None,
        "provider_metadata": provider_records,
        "settings": {
            "budget": vars(budget),
            "evidence_mode": evidence_mode,
            "provider": provider_name if strategy != "rules" else None,
            "model_requested": model if strategy != "rules" else None,
            "num_ctx": num_ctx if strategy != "rules" and provider_name == "ollama" else None,
            "think": think if strategy != "rules" and provider_name == "ollama" else None,
            "allow_model_calls": allow_model_calls,
            "budget_scope": "Per case; no automatic suite-level wall-clock or spending cap.",
            "failure_policy": "Preserve each failed case without retry, then continue the next selected case; unknown request usage remains a lower bound.",
            "input_price_per_million": input_price,
            "output_price_per_million": output_price,
            "compatibility_policy": COMPATIBILITY_POLICY.copy(),
            "registered_project_policies": policies_before,
        },
        "provenance": {
            "started_at_utc": started_at,
            "finished_at_utc": datetime.now(UTC).isoformat(),
            "source": source_before,
            "source_after_sha256": source_after["aggregate_sha256"],
            "source_unchanged": source_unchanged,
            "dependencies": dependencies,
            "selection": {
                "case_ids": ids,
                "case_count": len(cases),
                "canonical_cases_sha256": _canonical_hash(cases),
            },
            "registered_projects": fingerprints,
            "registered_projects_after": project_after,
            "registered_projects_unchanged": projects_unchanged,
            "registered_project_policies": policies_before,
            "registered_project_policies_before_cases": policy_observations,
            "registered_project_policies_after": policy_after,
            "registered_project_policies_unchanged": policies_unchanged,
            "database_byte_hashes_available": database_hashes_available,
            "model_identity_consistent": model_consistent,
            "measurement_integrity_valid": source_unchanged
            and projects_unchanged
            and policies_unchanged
            and model_consistent
            and database_hashes_available,
            "inference_reference_boundary": "Only ChangeRequest and registered project evidence are passed to Investigation; case expected labels and evaluator fields remain in the host.",
        },
        "scores": scores,
        "split_scores": split_scores,
        "operations": {
            "completed_cases": len(successful),
            "failed_cases": len(runs) - len(successful),
            "median_seconds_completed": statistics.median(
                r["metrics"]["seconds"] for r in successful
            )
            if successful
            else None,
            "median_end_to_end_seconds_completed": statistics.median(
                r["metrics"]["end_to_end_seconds"] for r in successful
            )
            if successful
            else None,
            "completed_input_tokens": sum(r["metrics"]["input_tokens"] for r in successful),
            "completed_output_tokens": sum(r["metrics"]["output_tokens"] for r in successful),
            "failed_observed_input_tokens": sum(
                r.get("failed_usage", {}).get("input_tokens", 0) for r in runs
            ),
            "failed_observed_output_tokens": sum(
                r.get("failed_usage", {}).get("output_tokens", 0) for r in runs
            ),
            "usage_unavailable_calls": unknown_calls,
            "usage_complete": unknown_calls == 0,
            "external_api_cost_usd": 0
            if strategy == "rules" or provider_name == "ollama"
            else None,
            "total_cost_usd": sum(r["metrics"]["cost_usd"] for r in successful)
            if prices_known
            else None,
            "first_attempt_successful_cases": sum(
                r["metrics"]["first_attempt_valid"]
                and any(s["case_id"] == r["case_id"] and s["success"] for s in scores["results"])
                for r in successful
            ),
            "failure_cost_warning": "Failed runs may consume tokens; unknown costs are never treated as zero.",
        },
        "runs": runs,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--strategy", choices=["rules", "react", "workflow", "grounded"], default="rules"
    )
    parser.add_argument("--model")
    parser.add_argument("--provider", choices=["ollama", "openai"], default="ollama")
    parser.add_argument("--ollama-host")
    parser.add_argument("--num-ctx", type=int, default=16384)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--evidence-mode", choices=["full", "retrieved"], default="retrieved")
    parser.add_argument(
        "--allow-model-calls",
        action="store_true",
        help="Explicitly permit local or paid provider inference for this benchmark",
    )
    parser.add_argument("--max-turns", type=int, default=20)
    parser.add_argument("--max-tool-calls", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=60000, help="Per-case token budget")
    parser.add_argument("--max-seconds", type=float, default=180, help="Per-case wall-clock budget")
    parser.add_argument("--max-request-seconds", type=float, default=90)
    parser.add_argument("--max-output-tokens", type=int, default=2400)
    parser.add_argument("--max-repairs", type=int, default=1)
    parser.add_argument("--max-context-chars", type=int, default=140000)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--cases", type=Path, help="Custom labeled suite; keep held-out families separate"
    )
    parser.add_argument("--case")
    parser.add_argument(
        "--catalog-split",
        choices=["all", "development", "validation", "held_out_family"],
        help="Use the expanded, execution-labeled Spider2 catalog suite",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--summary-output",
        type=Path,
        help="Write compact, shareable metrics without assessment text",
    )
    parser.add_argument("--input-price-per-million", type=float)
    parser.add_argument("--output-price-per-million", type=float)
    args = parser.parse_args()
    if args.strategy != "rules" and not args.allow_model_calls:
        parser.error("LLM benchmarking requires --allow-model-calls; rules make no model calls")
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
    except (ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.output is None:
        stem = (
            f"catalog-{args.catalog_split}-{args.strategy}"
            if args.catalog_split
            else f"benchmark-{args.strategy}"
        )
        args.output = ROOT / ".runs" / (stem + ".json")
    outputs = [path for path in (args.output, args.summary_output) if path is not None]
    if len({path.resolve() for path in outputs}) != len(outputs):
        parser.error("--output and --summary-output must be different fresh files")
    if any(path.exists() or path.is_symlink() for path in outputs):
        parser.error(
            "Benchmark outputs are create-only; select fresh --output/--summary-output paths"
        )
    if args.catalog_split and (args.cases or args.config):
        parser.error("--catalog-split cannot be combined with --cases or --config")
    suite = (
        json.loads((ROOT / "benchmarks/catalog-cases.json").read_text())
        if args.catalog_split
        else json.loads(args.cases.read_text())
        if args.cases
        else {"split": "development", "cases": load_cases()}
    )
    cases = suite["cases"]
    if args.catalog_split and args.catalog_split != "all":
        cases = [case for case in cases if case["split"] == args.catalog_split]
    if args.case:
        cases = [case for case in cases if case["request"]["request_id"] == args.case]
    if not cases:
        parser.error("No cases selected")
    if args.catalog_split:
        from dcma.catalog_prepare import project_from_record

        lock = json.loads((ROOT / "benchmarks/catalog-lock.json").read_text())
        if sha256_file(ROOT / "benchmarks/catalog-cases.json") != lock["cases_sha256"]:
            parser.error("Frozen catalog suite checksum differs; verify benchmark version")
        records = json.loads((ROOT / "reports/catalog-preparation.json").read_text())["projects"]
        selected_ids = {case["request"]["project_id"] for case in cases}
        try:
            build_identity = verify_catalog_build(cases, records, lock)
        except (ValueError, KeyError, OSError) as exc:
            parser.error(str(exc))
        projects = {
            record["project_id"]: project_from_record(
                record,
                dependency_lock_sha256=build_identity[
                    "verified_preparation_dependency_lock_sha256"
                ],
            )
            for record in records
            if record["project_id"] in selected_ids
        }
    else:
        projects = load_projects(args.config)
    result = run_suite(
        cases,
        projects,
        args.strategy,
        args.model,
        budget,
        input_price=args.input_price_per_million,
        output_price=args.output_price_per_million,
        provider_name=args.provider,
        ollama_host=args.ollama_host,
        num_ctx=args.num_ctx,
        think=args.think,
        evidence_mode=args.evidence_mode,
        allow_model_calls=args.allow_model_calls,
    )
    result["split"] = args.catalog_split or suite.get("split", "unspecified")
    if args.catalog_split:
        result["suite_sha256"] = lock["cases_sha256"]
        result["catalog_lock_version"] = lock["version"]
        result["provenance"]["catalog_build_identity"] = build_identity
    outputs = [(args.output, result)]
    if args.summary_output:
        compact = {
            key: result[key]
            for key in (
                "purpose",
                "strategy",
                "model",
                "split",
                "operations",
                "classification_policy",
                "provider",
                "provider_metadata",
                "settings",
                "provenance",
            )
        }
        compact["scores"] = {
            key: value for key, value in result["scores"].items() if key != "results"
        }
        compact["split_scores"] = {
            split: {key: value for key, value in values.items() if key != "results"}
            for split, values in result["split_scores"].items()
        }
        if args.catalog_split:
            selected = [record for record in records if record["project_id"] in selected_ids]
            compact.update(
                suite_sha256=lock["cases_sha256"],
                upstream_revision=selected[0]["revision"],
                project_families=len({r["family"] for r in selected}),
                selected_models=sum(len(r["model_order"]) for r in selected),
                source_rows=sum(sum(r["source_row_counts"].values()) for r in selected),
            )
        outputs.append((args.summary_output, compact))
    publish_json_outputs(outputs)
    print(
        json.dumps(
            {
                "split": result["split"],
                "strategy": result["strategy"],
                "scores": {k: v for k, v in result["scores"].items() if k != "results"},
                "operations": result["operations"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
