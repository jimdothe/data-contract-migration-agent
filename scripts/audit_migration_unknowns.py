"""Audit saved compatible-vs-unknown findings without inference or relabeling.

Run with .venv/bin/python scripts/audit_migration_unknowns.py. Only the separate
audit output is written. Frozen requests, labels, scores and databases are inputs.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
from collections import deque
from pathlib import Path

import sqlglot
from sqlglot import exp

ROOT = Path(__file__).resolve().parents[1]
HISTORICAL_RUN = ".runs/migration-verified-widening-final/rules320.json"


def compatible_unknowns(report: dict, suite: dict) -> list[dict]:
    """Match saved requests, allowing serialized optional None defaults only."""

    def comparable(request):
        return {
            key: value
            for key, value in request.items()
            if not (key in {"new_name", "new_type", "nullable"} and value is None)
        }

    cases = {case["request"]["request_id"]: case for case in suite["cases"]}
    if len(cases) != len(suite["cases"]):
        raise ValueError("Duplicate frozen case ID")
    found, seen = [], set()
    for run in report["runs"]:
        case_id = run["case_id"]
        if case_id in seen or case_id not in cases:
            raise ValueError("Duplicate or unknown saved run ID")
        seen.add(case_id)
        assessment = run.get("assessment")
        if assessment is None:
            continue
        case = cases[case_id]
        if comparable(assessment["request"]) != comparable(case["request"]):
            raise ValueError("Saved assessment request differs from frozen input")
        for finding in assessment["findings"]:
            model = finding["model"]
            if model not in case["expected"]:
                raise ValueError("Saved finding has no frozen reference")
            if finding["classification"] == "compatible" and case["expected"][model] == "unknown":
                found.append({"case": case, "finding": finding})
    if len(found) != report["scores"]["unwarranted_safe_count"]:
        raise ValueError("Saved unwarranted-safe count differs from matched findings")
    return found


def _reachable(manifest: dict, source_uid: str, model_uid: str) -> bool:
    pending, visited = deque([source_uid]), {source_uid}
    while pending:
        for child in manifest.get("child_map", {}).get(pending.popleft(), []):
            if child not in visited:
                visited.add(child)
                pending.append(child)
    return model_uid in visited


def build_audit(root: Path = ROOT, *, run_path: str = HISTORICAL_RUN) -> dict:
    """Inspect only saved artifacts and SQL syntax; no database is opened."""
    baseline = ".data/catalog/baselines/retail001"
    paths = [
        run_path,
        "benchmarks/catalog-cases.json",
        "benchmarks/catalog-lock.json",
        "reports/catalog-oracle.json",
        "src/dcma/catalog_oracle.py",
        f"{baseline}/target/manifest.json",
        f"{baseline}/target/catalog.json",
        f"{baseline}/models/transform/dim_datetime.sql",
    ]
    data = {path: (root / path).read_bytes() for path in paths}
    hashes = {path: hashlib.sha256(content).hexdigest() for path, content in data.items()}
    report, suite, lock, oracle = [json.loads(data[path]) for path in paths[:4]]
    if report["suite_sha256"] != hashes[paths[1]] or lock["cases_sha256"] != hashes[paths[1]]:
        raise ValueError("Historical run or lock does not match frozen suite bytes")
    registered = report["provenance"]["registered_projects"]["retail001"]
    if registered["manifest"] != hashes[paths[5]] or registered["catalog"] != hashes[paths[6]]:
        raise ValueError("Registered artifacts differ from the historical run")
    if report["provenance"]["source"]["files"][paths[4]] != hashes[paths[4]]:
        raise ValueError("Oracle source differs from the historical run")
    manifest, catalog = json.loads(data[paths[5]]), json.loads(data[paths[6]])
    model_uid, model = next(
        (uid, node)
        for uid, node in manifest["nodes"].items()
        if node.get("resource_type") == "model" and node["name"] == "dim_datetime"
    )
    if data[paths[7]].decode().strip() != model["raw_code"].strip():
        raise ValueError("Registered SQL source differs from the manifest")
    tree = sqlglot.parse_one(model["compiled_code"], read="duckdb")
    references = {column.name.casefold() for column in tree.find_all(exp.Column)}
    source_uid, source = next(
        (uid, node)
        for uid, node in manifest["sources"].items()
        if node.get("identifier", node["name"]) == "raw_invoices"
    )
    source_columns = [
        column["name"] for column in catalog["sources"][source_uid]["columns"].values()
    ]
    oracle_results = {item["case_id"]: item for item in oracle["results"]}
    records = []
    for match in compatible_unknowns(report, suite):
        case, finding = match["case"], match["finding"]
        request = case["request"]
        if request["project_id"] != "retail001" or finding["model"] != "dim_datetime":
            raise ValueError("Unexpected compatible-vs-unknown population; review audit scope")
        saved = oracle_results[request["request_id"]]
        if saved["expected"] != case["expected"] or saved["observations"] != case["observations"]:
            raise ValueError("Frozen case and saved oracle evidence disagree")
        if not saved["challenge_sql"] or not case.get("challenge"):
            raise ValueError("Unknown finding lacks the saved NULL-witness challenge")
        records.append(
            {
                "case_id": request["request_id"],
                "column": request["column"],
                "prediction": finding["classification"],
                "reference": case["expected"]["dim_datetime"],
                "saved_observation": saved["observations"]["dim_datetime"],
                "saved_challenge_sql": saved["challenge_sql"],
                "saved_differing_rows_with_multiplicity": saved["outcomes"]["dim_datetime"][
                    "differing_rows_with_multiplicity"
                ],
                "model_reachable_from_source": _reachable(manifest, source_uid, model_uid),
                "changed_column_explicitly_referenced": request["column"].casefold() in references,
            }
        )
    oracle_text = data[paths[4]].decode()
    function = next(
        node
        for node in ast.parse(oracle_text).body
        if isinstance(node, ast.FunctionDef) and node.name == "label_outcomes"
    )
    return {
        "schema_version": 1,
        "purpose": "Read-only explanation of historical compatible predictions against unknown references; no new inference or rescoring.",
        "audit_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "sqlglot_version": sqlglot.__version__,
        "input_sha256": hashes,
        "historical_scores_preserved": {
            key: report["scores"][key]
            for key in (
                "total_cases",
                "successful_cases",
                "false_safe_count",
                "unknown_ground_truth_count",
                "unwarranted_safe_count",
            )
        },
        "frozen_labels_edited": False,
        "database_or_model_calls": 0,
        "oracle_rule": {
            "path": paths[4],
            "function": "label_outcomes",
            "start_line": function.lineno,
            "end_line": function.end_lineno,
            "explanation": "A challenged model reachable from the source receives unknown when the saved witness output is unchanged. This rule uses model reachability, not changed-column consumption.",
        },
        "registered_model": {
            "project_id": "retail001",
            "model": "dim_datetime",
            "source_relation": f"{source['schema']}.raw_invoices",
            "raw_source_columns_explicitly_referenced": sorted(
                column for column in source_columns if column.casefold() in references
            ),
            "compiled_sql_sha256": hashlib.sha256(model["compiled_code"].encode()).hexdigest(),
            "source_path": paths[7],
        },
        "findings": records,
        "interpretation": "All five saved disagreements pair unchanged NULL-witness results with model-level reachability. The registered SQL references InvoiceDate and does not explicitly reference the five changed columns; this explains the static engine/reference-policy disagreement without resolving the unknown reference labels.",
        "limitations": [
            "One unchanged permitted-NULL witness does not establish future-data safety.",
            "A syntax reference inventory is explanatory evidence, not a general SQL-dependency proof or independent human adjudication.",
            "The saved unwarranted_safe_count remains 5; no case, label, prediction or score is modified.",
            "The historical run is a prior measurement. This audit does not remeasure the updated solver or establish live database behavior.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", default=HISTORICAL_RUN)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "reports/migration-review-unknown-audit.json"
    )
    args = parser.parse_args()
    result = build_audit(run_path=args.run)
    if args.output.resolve() in {(ROOT / path).resolve() for path in result["input_sha256"]}:
        raise ValueError("Audit output must not overwrite an input artifact")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        json.dumps(
            {
                "audited_findings": len(result["findings"]),
                "unwarranted_safe_count": result["historical_scores_preserved"][
                    "unwarranted_safe_count"
                ],
            }
        )
    )


if __name__ == "__main__":
    main()
