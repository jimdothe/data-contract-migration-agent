"""Execute benchmark-derived changes in disposable databases and check case labels.

This is an evaluator oracle, not an impact-prediction agent. It never infers
expected labels from the same parser or dependency analysis an agent would use.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import duckdb

from dcma.acquire import ROOT, digest
from dcma.contracts import ChangeRequest
from dcma.prepare import configuration, quote


def load_cases() -> list[dict]:
    cases = json.loads((ROOT / "benchmarks/cases.json").read_text())["cases"]
    identifiers = []
    for case in cases:
        request = ChangeRequest.model_validate(case["request"])
        identifiers.append(request.request_id)
        expected_models = set(configuration()["projects"][request.project_id]["model_order"])
        if set(case["expected"]) != expected_models or set(case["observations"]) != expected_models:
            raise ValueError(f"Incomplete case: {request.request_id}")
    if len(identifiers) != len(set(identifiers)):
        raise ValueError("Duplicate case IDs")
    return cases


def validate_baseline(project: str) -> tuple[Path, dict, dict]:
    config = configuration()["projects"][project]
    path = ROOT / ".data/baselines" / project
    provenance = json.loads((path / "provenance.json").read_text())
    expected = {
        path / config["database_file"]: provenance["baseline_database_sha256"],
        path / "target/manifest.json": provenance["manifest_sha256"],
        path / "target/catalog.json": provenance["catalog_sha256"],
    }
    expected.update(
        {path / item["path"]: item["prepared_sha256"] for item in provenance["prepared_files"]}
    )
    for file, sha in expected.items():
        if digest(file) != sha:
            raise ValueError(f"Baseline integrity failure: {file}")
    manifest = json.loads((path / "target/manifest.json").read_text())
    return path, config, manifest


def schema(con: duckdb.DuckDBPyConnection, table: str) -> list:
    return [list(row) for row in con.execute(f"DESCRIBE {quote(table)}").fetchall()]


def compare_model(con: duckdb.DuckDBPyConnection, table: str) -> dict:
    before = con.execute(f"DESCRIBE reference.main.{quote(table)}").fetchall()
    after = con.execute(f"DESCRIBE main.{quote(table)}").fetchall()
    compatible_shape = len(before) == len(after) and all(
        a[0] == b[0] and (a[1] == b[1] or (a[1], b[1]) == ("INTEGER", "BIGINT"))
        for a, b in zip(before, after)
    )
    if not compatible_shape:
        return {
            "status": "changed",
            "shape_compatible": False,
            "before_columns": before,
            "after_columns": after,
        }
    # EXCEPT ALL preserves duplicate multiplicity; no reliance on row ordering or hashes.
    differences = con.execute(f"""
        SELECT COUNT(*) FROM (
            (SELECT * FROM reference.main.{quote(table)} EXCEPT ALL
             SELECT * FROM main.{quote(table)})
            UNION ALL
            (SELECT * FROM main.{quote(table)} EXCEPT ALL
             SELECT * FROM reference.main.{quote(table)})
        )
    """).fetchone()[0]
    return {
        "status": "unchanged" if differences == 0 else "changed",
        "shape_compatible": True,
        "differing_rows_with_multiplicity": differences,
        "before_columns": before,
        "after_columns": after,
    }


def rebuild(con: duckdb.DuckDBPyConnection, config: dict, manifest: dict) -> dict:
    nodes = {
        node["name"]: node
        for node in manifest["nodes"].values()
        if node["resource_type"] == "model"
    }
    # Remove every materialized output first so failed builds cannot read stale results.
    for model in reversed(config["model_order"]):
        con.execute(f"DROP TABLE IF EXISTS main.{quote(model)}")
    outcomes = {}
    for model in config["model_order"]:
        node = nodes[model]
        parents = [
            manifest["nodes"][uid]["name"]
            for uid in node["depends_on"]["nodes"]
            if uid in manifest["nodes"] and manifest["nodes"][uid]["resource_type"] == "model"
        ]
        if any(
            outcomes.get(parent, {}).get("status") in ("failed", "blocked") for parent in parents
        ):
            outcomes[model] = {"status": "blocked", "parents": parents}
            continue
        try:
            con.execute(f"CREATE TABLE main.{quote(model)} AS {node['compiled_code'].rstrip(';')}")
        except duckdb.Error as exc:
            outcomes[model] = {"status": "failed", "error": str(exc)}
            continue
        outcomes[model] = compare_model(con, model)
    return outcomes


def mutation_sql(request: ChangeRequest) -> str:
    target = f"{quote(request.schema_name)}.{quote(request.table)}"
    column = quote(request.column)
    if request.kind == "rename":
        return f"ALTER TABLE {target} RENAME COLUMN {column} TO {quote(request.new_name)}"
    if request.kind == "type":
        # Evaluator-only mutations are restricted to the explicitly supported pilot types.
        if request.new_type not in ("VARCHAR", "BIGINT"):
            raise ValueError(f"Unsupported evaluator mutation type: {request.new_type}")
        return f"ALTER TABLE {target} ALTER COLUMN {column} SET DATA TYPE {request.new_type}"
    action = "DROP" if request.nullable else "SET"
    return f"ALTER TABLE {target} ALTER COLUMN {column} {action} NOT NULL"


def run_case(case: dict, work_root: Path) -> dict:
    request = ChangeRequest.model_validate(case["request"])
    baseline, config, manifest = validate_baseline(request.project_id)
    baseline_db = baseline / config["database_file"]
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix=request.request_id + "-", dir=work_root) as directory:
        copy = Path(directory) / config["database_file"]
        shutil.copyfile(baseline_db, copy)
        with duckdb.connect(str(copy)) as con:
            con.execute("SET threads=1")
            con.execute("SET memory_limit='1GB'")
            reference = str(baseline_db).replace("'", "''")
            con.execute(f"ATTACH '{reference}' AS reference (READ_ONLY)")
            preparation = None
            if case.get("precondition") == "not_null":
                preparation = (
                    f"ALTER TABLE {quote(request.table)} ALTER COLUMN "
                    f"{quote(request.column)} SET NOT NULL"
                )
                con.execute(preparation)
            before_schema = schema(con, request.table)
            sql = mutation_sql(request)
            con.execute(sql)
            after_schema = schema(con, request.table)
            ddl_only = rebuild(con, config, manifest)
            challenge = None
            outcomes = ddl_only
            if case.get("challenge"):
                if case["challenge"] == "returned_order_keys_null":
                    challenge_sql = "UPDATE lineitem SET l_orderkey=NULL WHERE l_returnflag='R'"
                elif case["challenge"] == "first_subscription_amount_null":
                    challenge_sql = (
                        "UPDATE subscription_periods SET monthly_amount=NULL "
                        "WHERE subscription_id=(SELECT MIN(subscription_id) "
                        "FROM subscription_periods)"
                    )
                else:
                    raise ValueError("Unknown challenge")
                changed = con.execute(challenge_sql).fetchone()[0]
                if changed == 0:
                    raise ValueError("Challenge changed no rows")
                challenge = {"sql": challenge_sql, "changed_source_rows": changed}
                outcomes = rebuild(con, config, manifest)
    actual = {model: outcome["status"] for model, outcome in outcomes.items()}
    ddl_only_valid = not challenge or all(x["status"] == "unchanged" for x in ddl_only.values())
    return {
        "case_id": request.request_id,
        "project": request.project_id,
        "request": request.model_dump(),
        "preparation_sql": preparation,
        "before_source_schema": before_schema,
        "mutation_sql": sql,
        "after_source_schema": after_schema,
        "challenge": challenge,
        "ddl_only_outcomes": ddl_only,
        "outcomes": outcomes,
        "expected_observations": case["observations"],
        "passed": actual == case["observations"] and ddl_only_valid,
        "seconds": round(time.monotonic() - started, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case")
    args = parser.parse_args()
    root = ROOT / ".runs/oracle"
    root.mkdir(parents=True, exist_ok=True)
    cases = [
        case
        for case in load_cases()
        if args.case is None or case["request"]["request_id"] == args.case
    ]
    if not cases:
        parser.error("No matching case")
    results = []
    for case in cases:
        result = run_case(case, root)
        results.append(result)
        print(
            f"{result['case_id']}: {'PASS' if result['passed'] else 'FAIL'} "
            f"{ {k: v['status'] for k, v in result['outcomes'].items()} }",
            flush=True,
        )
    output = ROOT / "reports" / ("oracle.json" if args.case is None else "oracle-single.json")
    output.write_text(
        json.dumps(
            {
                "purpose": "case-label verification, not agent performance",
                "passed": sum(r["passed"] for r in results),
                "total": len(results),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )
    if not all(result["passed"] for result in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
