"""Prepare source-only DuckDB baselines and execute the selected dbt subgraphs."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import duckdb
import yaml

from dcma.acquire import ROOT, digest


def quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def configuration() -> dict:
    return json.loads((ROOT / "benchmarks/environment.json").read_text())


def dbt_command(project: Path, command: str) -> dict:
    env = dict(os.environ, DBT_SEND_ANONYMOUS_USAGE_STATS="false")
    args = [
        str(Path(sys.executable).parent / "dbt"),
        command,
        "--project-dir",
        str(project),
        "--profiles-dir",
        str(project),
    ]
    if command == "docs":
        args.insert(2, "generate")
    completed = subprocess.run(
        args, check=False, env=env, capture_output=True, text=True, timeout=180
    )
    log = project / f"{command}.log"
    log.write_text(completed.stdout + completed.stderr)
    if completed.returncode:
        raise RuntimeError(f"dbt {command} failed; see {log}:\n{completed.stdout[-4500:]}")
    return {"command": args, "exit_code": completed.returncode, "log": str(log.relative_to(ROOT))}


def prepare_project(project_id: str, config: dict, as_of_date: str) -> dict:
    upstream = ROOT / ".data/upstream/spider2-dbt/examples" / project_id
    starting = ROOT / ".data/starting" / project_id / config["database_file"]
    baseline = ROOT / ".data/baselines" / project_id
    if baseline.exists():
        raise FileExistsError(
            f"Baseline already exists: {baseline}; use a fresh checkout to rebuild."
        )
    baseline.mkdir(parents=True)
    changes = []
    for relative in config["files"]:
        source = upstream / relative
        target = baseline / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        text = source.read_text()
        replacement = config.get("sql_replacements", {}).get(relative)
        if replacement:
            if text.count(replacement["before"]) != 1:
                raise ValueError(f"Expected one preparation replacement in {relative}")
            text = text.replace(replacement["before"], replacement["after"])
        if relative.endswith("util_months.sql"):
            text = text.replace("current_date", f"DATE '{as_of_date}'")
        target.write_text(text)
        changes.append(
            {
                "path": relative,
                "upstream_sha256": digest(source),
                "prepared_sha256": digest(target),
                "modified": text != source.read_text(),
            }
        )
    # The full source declaration names more tables than the selected TPCH subgraph needs.
    sources_path = baseline / (
        "models/source_configs.yml" if project_id == "tpch001" else "models/schema.yml"
    )
    source_config = yaml.safe_load(sources_path.read_text())
    for entry in source_config["sources"]:
        entry["tables"] = [t for t in entry["tables"] if t["name"] in config["source_tables"]]
    sources_path.write_text(yaml.safe_dump(source_config, sort_keys=False))
    for record in changes:
        record["prepared_sha256"] = digest(baseline / record["path"])
        record["modified"] = record["upstream_sha256"] != record["prepared_sha256"]
    dbt_config = {
        "name": config["dbt_project_name"],
        "version": "1.0.0",
        "config-version": 2,
        "profile": "benchmark",
        "model-paths": ["models"],
        "models": {config["dbt_project_name"]: {"+materialized": "table"}},
    }
    (baseline / "dbt_project.yml").write_text(yaml.safe_dump(dbt_config, sort_keys=False))
    profile = {
        "benchmark": {
            "target": "dev",
            "outputs": {
                "dev": {
                    "type": "duckdb",
                    "path": str(baseline / config["database_file"]),
                    "schema": "main",
                    "threads": 1,
                    "settings": {"threads": 1},
                }
            },
        }
    }
    (baseline / "profiles.yml").write_text(yaml.safe_dump(profile, sort_keys=False))
    database = baseline / config["database_file"]
    counts = {}
    with duckdb.connect(str(database)) as con:
        con.execute("SET threads=1")
        con.execute(
            f"ATTACH '{str(starting).replace(chr(39), chr(39) * 2)}' AS original (READ_ONLY)"
        )
        for table in config["source_tables"]:
            con.execute(
                f"CREATE TABLE {quote(table)} AS SELECT * FROM original.main.{quote(table)}"
            )
            counts[table] = con.execute(f"SELECT COUNT(*) FROM {quote(table)}").fetchone()[0]
        con.execute("DETACH original")
    commands = [dbt_command(baseline, "build"), dbt_command(baseline, "docs")]
    outputs = {}
    with duckdb.connect(str(database), read_only=True) as con:
        for model in config["model_order"]:
            outputs[model] = {
                "rows": con.execute(f"SELECT COUNT(*) FROM {quote(model)}").fetchone()[0],
                "columns": con.execute(f"DESCRIBE {quote(model)}").fetchall(),
            }
    result = {
        "project": project_id,
        "scope": config,
        "as_of_date": as_of_date,
        "source_database_sha256": digest(starting),
        "source_row_counts": counts,
        "prepared_files": changes,
        "commands": commands,
        "outputs": outputs,
        "manifest_sha256": digest(baseline / "target/manifest.json"),
        "catalog_sha256": digest(baseline / "target/catalog.json"),
        "baseline_database_sha256": digest(database),
    }
    (baseline / "provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", choices=("tpch001", "mrr001"))
    args = parser.parse_args()
    config = configuration()
    results = {}
    for project, details in config["projects"].items():
        if args.project and project != args.project:
            continue
        provenance = ROOT / ".data/baselines" / project / "provenance.json"
        if provenance.exists():
            from dcma.oracle import validate_baseline

            validate_baseline(project)
            result = json.loads(provenance.read_text())
            if result["scope"] != details or result["as_of_date"] != config["as_of_date"]:
                raise ValueError(
                    f"Preparation recipe changed for {project}; preserve and rebuild its baseline."
                )
        else:
            result = prepare_project(project, details, config["as_of_date"])
        results[project] = result
        print(
            f"{project}: {result['source_row_counts']} -> "
            f"{ {k: v['rows'] for k, v in result['outputs'].items()} }",
            flush=True,
        )
    reports = ROOT / "reports"
    reports.mkdir(exist_ok=True)
    (reports / "baseline.json").write_text(json.dumps(results, indent=2) + "\n")
    shutil.copyfile(ROOT / ".data/source-lock.json", reports / "source-lock.json")


if __name__ == "__main__":
    main()
