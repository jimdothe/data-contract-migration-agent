"""Reproduce a pinned public dbt-project smoke check outside the frozen suite.

The checked-in lock declares all requests and expectations before assessment.
Official SQL, CSVs, configuration and LICENSE are verified against Git blobs.
dbt executes only this reviewed selection, using its installed adapter macros.
The assessment receives only project artifacts and the request; the independent
oracle mutates disposable database copies and compares rebuilt output bags.

Run with .venv/bin/python scripts/validate_external_project.py.
This is a five-case, project-authored smoke check, not blind evaluation evidence.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.request import urlopen

import duckdb
import yaml

from dcma.acquire import ROOT, digest
from dcma.adapters import Database
from dcma.benchmark import dependency_provenance, publish_json_outputs, source_provenance
from dcma.contracts import ChangeRequest
from dcma.investigation import Investigation
from dcma.oracle import compare_model, mutation_sql
from dcma.policy import compatibility_policy
from dcma.prepare import quote
from dcma.review import build_review
from dcma.workspace import Project, Workspace

LOCK = ROOT / "benchmarks/external-jaffle-shop-classic.lock.json"


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2) + "\n")


def load_plan(path: Path = LOCK) -> dict:
    plan = json.loads(path.read_text())
    names = set(plan["model_order"])
    identifiers = []
    for case in plan["cases"]:
        request = ChangeRequest.model_validate(case["request"])
        if request.project_id != plan["project_id"]:
            raise ValueError("Case project does not match the locked external project")
        if (
            set(case["expected_classifications"]) != names
            or set(case["expected_observations"]) != names
        ):
            raise ValueError("Every locked case must cover the complete model scope")
        identifiers.append(request.request_id)
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate external case identifiers")
    return plan


def acquire(plan: dict, destination: Path) -> list[dict]:
    """Never execute upstream installers or accept a modified cached input."""
    records = []
    for relative, expected in plan["files"].items():
        target = destination / relative
        if not target.exists():
            url = (
                f"https://raw.githubusercontent.com/{plan['repository']}/"
                f"{plan['revision']}/{relative}"
            )
            with urlopen(url, timeout=30) as response:
                data = response.read(2 * 1024 * 1024 + 1)
            if len(data) > 2 * 1024 * 1024:
                raise ValueError("Pinned external input exceeds 2 MiB")
        else:
            data = target.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != expected:
            raise ValueError(f"Pinned Git blob mismatch: {relative}")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.write_bytes(data)
        records.append({"path": relative, "git_blob": blob, "sha256": digest(target)})
    return records


def adapt_seed_sources(manifest: dict, catalog: dict) -> tuple[dict, dict, dict]:
    """Expose seed tables to DCMA without rewriting SQL or original dbt artifacts."""
    manifest, catalog = copy.deepcopy(manifest), copy.deepcopy(catalog)
    replacements = {}
    for uid, node in list(manifest["nodes"].items()):
        if node["resource_type"] != "seed":
            continue
        source_uid = f"source.{node['package_name']}.{node['name']}"
        replacements[uid] = source_uid
        manifest["nodes"].pop(uid)
        manifest.setdefault("sources", {})[source_uid] = {
            "unique_id": source_uid,
            "resource_type": "source",
            "name": node["name"],
            "identifier": node.get("alias", node["name"]),
            "schema": node["schema"],
            "database": node["database"],
            "description": "Evaluation adapter: unchanged official dbt seed registered as source",
        }
        catalog.setdefault("sources", {})[source_uid] = catalog["nodes"].pop(uid)
    if not replacements:
        raise ValueError("External project contains no cataloged dbt seeds")
    for node in manifest["nodes"].values():
        dependencies = node.get("depends_on", {}).get("nodes", [])
        node.setdefault("depends_on", {})["nodes"] = [
            replacements.get(uid, uid) for uid in dependencies
        ]
    for graph in ("child_map", "parent_map"):
        manifest[graph] = {
            replacements.get(uid, uid): [replacements.get(child, child) for child in children]
            for uid, children in manifest.get(graph, {}).items()
        }
    return manifest, catalog, replacements


def run_dbt(project: Path, command: str) -> dict:
    args = [str(Path(sys.executable).parent / "dbt"), command]
    if command == "docs":
        args.append("generate")
    args.extend(["--project-dir", str(project), "--profiles-dir", str(project)])
    completed = subprocess.run(
        args,
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
        env=dict(os.environ, DBT_SEND_ANONYMOUS_USAGE_STATS="false", DBT_USE_COLORS="false"),
    )
    log = project / (command + ".log")
    log.write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"dbt {command} failed; inspect {log}")
    return {"arguments": args, "exit_code": completed.returncode, "log": str(log)}


def prepare(plan: dict, root: Path, plan_sha256: str) -> tuple[Path, dict]:
    upstream = root / "upstream"
    records = acquire(plan, upstream)
    project = root / "project"
    provenance_path = project / "external-provenance.json"
    if provenance_path.exists():
        provenance = json.loads(provenance_path.read_text())
        if provenance["plan_sha256"] != plan_sha256:
            raise ValueError("Existing external baseline belongs to a different frozen plan")
        validate_prepared(project, provenance)
        return project, provenance
    if project.exists():
        raise FileExistsError(
            f"Incomplete external baseline preserved at {project}; use --work-dir"
        )
    project.mkdir(parents=True)
    for item in records:
        target = project / item["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(upstream / item["path"], target)
    (project / "profiles.yml").write_text(
        yaml.safe_dump(
            {
                "jaffle_shop": {
                    "target": "dev",
                    "outputs": {
                        "dev": {
                            "type": "duckdb",
                            "path": str(project / "jaffle.duckdb"),
                            "schema": "main",
                            "threads": 1,
                            "settings": {"threads": 1},
                        }
                    },
                }
            },
            sort_keys=False,
        )
    )
    commands = []
    for command in ("seed", "run", "docs"):
        print(f"Preparing official external project: dbt {command}", flush=True)
        commands.append(run_dbt(project, command))
    original_manifest = project / "target/manifest.json"
    original_catalog = project / "target/catalog.json"
    manifest, catalog, replacements = adapt_seed_sources(
        json.loads(original_manifest.read_text()), json.loads(original_catalog.read_text())
    )
    write_json(project / "target/dcma-manifest.json", manifest)
    write_json(project / "target/dcma-catalog.json", catalog)
    # Establish an actual NOT NULL-to-nullable contract for the future witness.
    with duckdb.connect(str(project / "jaffle.duckdb")) as connection:
        for sql in plan["preparation_sql"]:
            connection.execute(sql)
    # Snapshot views into tables before attaching reference outputs to a
    # mutated database. View SQL must never resolve into the mutated sources.
    snapshots = project / "reference-outputs.duckdb"
    with duckdb.connect(str(snapshots)) as connection:
        baseline = str(project / "jaffle.duckdb").replace("'", "''")
        connection.execute(f"ATTACH '{baseline}' AS jaffle (READ_ONLY)")
        for model in plan["model_order"]:
            connection.execute(
                f"CREATE TABLE main.{quote(model)} AS SELECT * FROM jaffle.main.{quote(model)}"
            )
    files = [item["path"] for item in records] + [
        "profiles.yml",
        "target/manifest.json",
        "target/catalog.json",
        "target/dcma-manifest.json",
        "target/dcma-catalog.json",
        "jaffle.duckdb",
        "reference-outputs.duckdb",
    ]
    provenance = {
        "purpose": plan["purpose"],
        "repository": plan["repository"],
        "revision": plan["revision"],
        "plan_sha256": plan_sha256,
        "upstream_files": records,
        "original_sql_and_config_preserved": True,
        "adaptation": {
            "description": "Separate generated manifest/catalog expose unchanged seed tables as registered sources. Original dbt artifacts and SQL are preserved.",
            "seed_to_source_ids": replacements,
            "preparation_sql": plan["preparation_sql"],
        },
        "commands": commands,
        "versions": {
            name: importlib.metadata.version(name) for name in ("dbt-core", "dbt-duckdb", "duckdb")
        },
        "prepared_file_sha256": {relative: digest(project / relative) for relative in files},
    }
    write_json(provenance_path, provenance)
    validate_prepared(project, provenance)
    return project, provenance


def validate_prepared(project: Path, provenance: dict) -> None:
    for relative, expected in provenance["prepared_file_sha256"].items():
        if digest(project / relative) != expected:
            raise ValueError(f"External baseline integrity mismatch: {relative}")
    for item in provenance["upstream_files"]:
        if digest(project / item["path"]) != item["sha256"]:
            raise ValueError(f"Prepared external source differs from upstream: {item['path']}")


def rebuild_copy(connection, manifest: dict, model_order: list[str]) -> dict:
    nodes = {
        node["name"]: node
        for node in manifest["nodes"].values()
        if node["resource_type"] == "model"
    }
    for model in reversed(model_order):
        relation = connection.execute(
            "SELECT table_type FROM information_schema.tables "
            "WHERE table_catalog=current_database() AND table_schema='main' AND table_name=?",
            [model],
        ).fetchone()
        if relation:
            kind = "VIEW" if relation[0] == "VIEW" else "TABLE"
            connection.execute(f"DROP {kind} main.{quote(model)}")
    outcomes = {}
    for model in model_order:
        node = nodes[model]
        parents = [
            manifest["nodes"][uid]["name"]
            for uid in node["depends_on"]["nodes"]
            if uid in manifest["nodes"] and manifest["nodes"][uid]["resource_type"] == "model"
        ]
        if any(outcomes[parent]["status"] in {"failed", "blocked"} for parent in parents):
            outcomes[model] = {"status": "blocked", "parents": parents}
            continue
        try:
            connection.execute(
                f"CREATE TABLE main.{quote(model)} AS {node['compiled_code'].rstrip(';')}"
            )
        except duckdb.Error as exc:
            outcomes[model] = {"status": "failed", "error": str(exc)}
            continue
        outcomes[model] = compare_model(connection, model)
    return outcomes


def observe_case(case: dict, plan: dict, project: Path, work_root: Path) -> dict:
    """Evaluator-only DDL/rebuild execution, never exposed to the assessment."""
    request = ChangeRequest.model_validate(case["request"])
    manifest = json.loads((project / "target/dcma-manifest.json").read_text())
    with tempfile.TemporaryDirectory(prefix=request.request_id + "-", dir=work_root) as temporary:
        database = Path(temporary) / "jaffle.duckdb"
        shutil.copyfile(project / database.name, database)
        with duckdb.connect(str(database)) as connection:
            connection.execute("SET threads=1")
            connection.execute("SET memory_limit='1GB'")
            reference = str(project / "reference-outputs.duckdb").replace("'", "''")
            connection.execute(f"ATTACH '{reference}' AS reference (READ_ONLY)")
            control = rebuild_copy(connection, manifest, plan["model_order"])
            if any(item["status"] != "unchanged" for item in control.values()):
                raise ValueError("External project's unchanged rebuild control failed")
            sql = mutation_sql(request)
            connection.execute(sql)
            ddl_only = rebuild_copy(connection, manifest, plan["model_order"])
            outcomes = ddl_only
            challenge = None
            if case.get("challenge_sql"):
                changed = connection.execute(case["challenge_sql"]).fetchone()[0]
                if changed <= 0:
                    raise ValueError("Frozen future-value witness changed no source rows")
                challenge = {"sql": case["challenge_sql"], "changed_source_rows": changed}
                outcomes = rebuild_copy(connection, manifest, plan["model_order"])
    observations = {model: item["status"] for model, item in outcomes.items()}
    return {
        "unchanged_rebuild_control": control,
        "mutation_sql": sql,
        "ddl_only_outcomes": ddl_only,
        "challenge": challenge,
        "outcomes": outcomes,
        "observations": observations,
        "expected_observations_match": observations == case["expected_observations"],
        "ddl_only_preserves_rows_before_future_witness": (
            all(item["status"] == "unchanged" for item in ddl_only.values()) if challenge else None
        ),
    }


def assess_request(request: ChangeRequest, plan: dict, project: Path) -> dict:
    workspace = Workspace(
        Project(
            plan["project_id"],
            project,
            project / "target/dcma-manifest.json",
            project / "target/dcma-catalog.json",
            Database("duckdb://" + str(project / "jaffle.duckdb")),
            allow_lossless_integer_widening=plan["compatibility_policy"][
                "allow_lossless_integer_widening"
            ],
        )
    )
    investigation = Investigation(workspace, request)
    assessment = investigation.baseline()
    investigation.validate_assessment(assessment)
    checks = investigation.verification_checks()
    review = build_review(assessment, source_check=checks["not_null_check"])
    return {
        "assessment": assessment.model_dump(),
        "compatibility_policy": compatibility_policy(investigation),
        "checks": checks,
        "review": review.model_dump(),
        "classifications": {
            finding.model: finding.classification for finding in assessment.findings
        },
    }


def fixture_fingerprints(project: Path, provenance: dict) -> dict:
    files = {
        "project/" + relative: digest(project / relative)
        for relative in provenance["prepared_file_sha256"]
    }
    files.update(
        {
            "upstream/" + item["path"]: digest(project.parent / "upstream" / item["path"])
            for item in provenance["upstream_files"]
        }
    )
    files["project/external-provenance.json"] = digest(project / "external-provenance.json")
    return files


def shareable_summary(report: dict, plan: dict) -> dict:
    """Summarize a measured run without local paths, connection strings or SQL errors."""
    runtime = report["runtime_provenance"]
    return {
        "schema_version": 1,
        "purpose": report["purpose"],
        "repository": plan["repository"],
        "revision": plan["revision"],
        "upstream_source_url": f"https://github.com/{plan['repository']}/tree/{plan['revision']}",
        "upstream_license_url": (
            f"https://github.com/{plan['repository']}/blob/{plan['revision']}/LICENSE"
        ),
        "method": report["method"],
        "limitations": report["limitations"],
        "total_cases": report["total_cases"],
        "all_predeclared_checks_match": report["all_predeclared_checks_match"],
        "measurement_integrity_valid": report["measurement_integrity_valid"],
        "provenance": {
            "source_before_sha256": runtime["source_before"]["aggregate_sha256"],
            "source_after_sha256": runtime["source_after"]["aggregate_sha256"],
            "solver_git_head": runtime["source_before"]["git_head"],
            "solver_tracked_checkout_dirty": runtime["source_before"]["tracked_checkout_dirty"],
            "runner_before_sha256": runtime["runner_before_sha256"],
            "runner_after_sha256": runtime["runner_after_sha256"],
            "plan_before_sha256": runtime["plan_before_sha256"],
            "plan_after_sha256": runtime["plan_after_sha256"],
            "prepared_database_sha256": report["provenance"]["prepared_file_sha256"][
                "jaffle.duckdb"
            ],
            "prepared_manifest_sha256": report["provenance"]["prepared_file_sha256"][
                "target/dcma-manifest.json"
            ],
            "prepared_catalog_sha256": report["provenance"]["prepared_file_sha256"][
                "target/dcma-catalog.json"
            ],
            "dependencies": runtime["dependencies_before"],
            "integrity_checks": runtime["integrity_checks"],
            "source_boundary": runtime["source_before"]["limitation"],
        },
        "compatibility_policy": report["results"][0]["compatibility_policy"],
        "results": [
            {
                "case_id": item["case_id"],
                "request": item["predeclared_expectations"]["request"],
                "expected_classifications": item["predeclared_expectations"][
                    "expected_classifications"
                ],
                "observed_classifications": item["classifications"],
                "expected_observations": item["predeclared_expectations"]["expected_observations"],
                "observed_rebuild_statuses": item["observations"],
                "expected_classifications_match": item["expected_classifications_match"],
                "expected_observations_match": item["expected_observations_match"],
                "known_false_safe_models": item["known_false_safe_models"],
                "review_verdict": item["review"]["verdict"],
                "ddl_only_preserves_rows_before_future_witness": item[
                    "ddl_only_preserves_rows_before_future_witness"
                ],
            }
            for item in report["results"]
        ],
    }


def run(
    plan_path: Path, work_root: Path, output: Path, *, summary_output: Path | None = None
) -> dict:
    outputs = [output] + ([summary_output] if summary_output is not None else [])
    # Refuse occupied destinations before reading the plan, downloading, dbt,
    # or database work. Keep final-path symlinks visible to this check.
    if any(path.exists() or path.is_symlink() for path in outputs):
        raise FileExistsError("External validation outputs are create-only")
    if len({path.resolve() for path in outputs}) != len(outputs):
        raise ValueError("External validation outputs must be distinct fresh files")
    plan = load_plan(plan_path)
    plan_sha256 = digest(plan_path)
    runner_path = Path(__file__).resolve()
    runner_before = digest(runner_path)
    source_before = source_provenance()
    dependencies_before = dependency_provenance()
    work_root.mkdir(parents=True, exist_ok=True)
    project, provenance = prepare(plan, work_root, plan_sha256)
    fixtures_before = fixture_fingerprints(project, provenance)
    results = []
    for case in plan["cases"]:
        if digest(plan_path) != plan_sha256:
            raise ValueError("Frozen external case plan changed during execution")
        validate_prepared(project, provenance)
        request = ChangeRequest.model_validate(case["request"])
        prediction = assess_request(request, plan, project)
        observation = observe_case(case, plan, project, work_root)
        validate_prepared(project, provenance)
        matched = prediction["classifications"] == case["expected_classifications"]
        result = {
            "case_id": request.request_id,
            "predeclared_expectations": case,
            **prediction,
            **observation,
            "expected_classifications_match": matched,
            "known_false_safe_models": [
                model
                for model, status in observation["observations"].items()
                if status != "unchanged" and prediction["classifications"][model] == "compatible"
            ],
        }
        results.append(result)
        print(
            f"{request.request_id}: classifications={matched}, "
            f"execution={observation['expected_observations_match']}",
            flush=True,
        )
    validate_prepared(project, provenance)
    fixtures_after = fixture_fingerprints(project, provenance)
    source_after = source_provenance()
    dependencies_after = dependency_provenance()
    runner_after = digest(runner_path)
    plan_after = digest(plan_path)
    integrity_checks = {
        "solver_source_unchanged": source_before["files"] == source_after["files"],
        "runner_unchanged": runner_before == runner_after,
        "plan_unchanged": plan_sha256 == plan_after,
        "fixtures_unchanged": fixtures_before == fixtures_after,
        "dependencies_unchanged": dependencies_before == dependencies_after,
    }
    report = {
        "purpose": plan["purpose"],
        "method": "deterministic rules assessed against predeclared requests; independent disposable DuckDB mutations, rebuilds and exact bag comparisons",
        "limitations": [
            "One small public tutorial project, five project-authored cases, and one local adapter.",
            "Source and case design were inspected; this is not blind, held-out customer validation.",
            "No LLM is evaluated, no deployment is exercised, and no population accuracy is estimated.",
            "NOT NULL observations cover current seed rows; nullable relaxation uses one explicit future-value witness.",
            "INTEGER-to-BIGINT output widening is accepted by the declared compatibility policy.",
        ],
        "frozen_plan": {"path": str(plan_path), "sha256": plan_sha256},
        "provenance": provenance,
        "runtime_provenance": {
            "source_before": source_before,
            "source_after": source_after,
            "runner_before_sha256": runner_before,
            "runner_after_sha256": runner_after,
            "plan_before_sha256": plan_sha256,
            "plan_after_sha256": plan_after,
            "fixtures_before": fixtures_before,
            "fixtures_after": fixtures_after,
            "dependencies_before": dependencies_before,
            "dependencies_after": dependencies_after,
            "integrity_checks": integrity_checks,
        },
        "measurement_integrity_valid": all(integrity_checks.values()),
        "total_cases": len(results),
        "all_predeclared_checks_match": all(
            item["expected_classifications_match"]
            and item["expected_observations_match"]
            and item["ddl_only_preserves_rows_before_future_witness"] is not False
            for item in results
        ),
        "results": results,
    }
    publications = [(output, report)]
    if summary_output is not None:
        publications.append((summary_output, shareable_summary(report, plan)))
    publish_json_outputs(publications)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / ".runs/external-validation/jaffle-shop-classic.json"
    )
    parser.add_argument("--summary-output", type=Path)
    args = parser.parse_args()
    plan = load_plan()
    root = args.work_dir or ROOT / ".data/external-validation" / (
        "jaffle-shop-classic-" + plan["revision"][:12]
    )
    report = run(
        LOCK,
        root.resolve(),
        args.output.absolute(),
        summary_output=args.summary_output.absolute() if args.summary_output is not None else None,
    )
    print(f"External smoke report: {args.output}", flush=True)
    if not report["all_predeclared_checks_match"] or not report["measurement_integrity_valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
