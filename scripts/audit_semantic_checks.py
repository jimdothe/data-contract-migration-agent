"""Offline publisher-reference compatibility audit, not semantic accuracy proof.

References remain evaluator-side and are only parsed/compiled read-only. No model
calls or query-result regrading occur. Output contains IDs/counts/check codes,
never reference SQL, question text, request evidence, or SQL fragments.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from dcma.nlq.contracts import QueryResult
from dcma.nlq.database import SQLiteDatabase
from dcma.nlq.dataset import DEFAULT_ROOT, BirdDataset, sha256
from dcma.nlq.evaluation import _validate_native_result, selected_rows
from dcma.nlq.semantics import check_semantics

if __package__:
    from .compare_verified_candidates import _read_report, _validate_scores
    from .run_local_bird_benchmark import _selection_snapshot
else:
    from compare_verified_candidates import _read_report, _validate_scores
    from run_local_bird_benchmark import _selection_snapshot

_REQUIREMENT_CODES = frozenset(
    {
        "CONFLICTING_ROUNDING_REQUIREMENTS",
        "FLOOR_VS_ROUND",
        "FLOOR_IMPLEMENTATION_UNVERIFIED",
        "EXPLICIT_FLOOR",
        "TIES_WITH_FIXED_LIMIT",
        "EXPLICIT_TIES",
        "CONFLICTING_OUTPUT_COUNTS",
        "OUTPUT_COUNT_UNRESOLVED",
        "EXPLICIT_OUTPUT_COUNT",
        "PER_KEY_GRAIN_COLLAPSED",
        "EXPLICIT_AGGREGATE_GRAIN",
        "ROW_DENOMINATOR_IS_DISTINCT",
        "ROW_DENOMINATOR_NULL_EXCLUSION",
        "ROW_DENOMINATOR_SCOPE",
        "EXPLICIT_ROW_DENOMINATOR",
        "EXPLICIT_ORDINAL",
        "ORDINAL_LIMIT_IS_PREFIX",
        "SCALAR_OUTPUT_COUNT",
        "DEGENERATE_RATIO",
    }
)


def _json(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    )


def summarize_check(analysis: dict | None) -> dict:
    """Deliberately do not copy evidence or SQL fragments into the audit artifact."""
    if analysis is None:
        return {
            "status": "no_sql",
            "supported_requirement_codes": [],
            "issues": [],
            "literal_probes": 0,
            "would_enforce_block": False,
        }
    active = sorted(
        {
            check["code"]
            for check in analysis["checks"]
            if check["code"] in _REQUIREMENT_CODES and check["status"] != "not_applicable"
        }
    )
    return {
        "status": analysis["status"],
        "supported_requirement_codes": active,
        "issues": [
            {"code": issue["code"], "severity": issue["severity"]} for issue in analysis["issues"]
        ],
        "literal_probes": len(analysis["literal_probes"]),
        "would_enforce_block": analysis["status"] == "unknown"
        or any(issue["severity"] == "contradiction" for issue in analysis["issues"]),
    }


def summarize_population(records: list[dict], field: str) -> dict:
    checked = [record[field] for record in records if record[field]["status"] != "no_sql"]
    return {
        "selected_denominator": len(records),
        "sql_present": len(checked),
        "no_sql": len(records) - len(checked),
        "statuses": dict(Counter(record[field]["status"] for record in records)),
        "would_enforce_block": sum(item["would_enforce_block"] for item in checked),
        "active_supported_requirement_questions": sum(
            bool(item["supported_requirement_codes"]) for item in checked
        ),
        "zero_supported_requirement_questions": sum(
            not item["supported_requirement_codes"] and item["status"] != "unknown"
            for item in checked
        ),
        "unknown_questions": sum(item["status"] == "unknown" for item in checked),
        "supported_requirement_codes": dict(
            Counter(code for item in checked for code in item["supported_requirement_codes"])
        ),
        "issue_codes": dict(Counter(issue["code"] for item in checked for issue in item["issues"])),
        "advisory_literal_only_questions": sum(
            bool(item["issues"])
            and all(
                issue["code"] in {"LITERAL_VALUES_UNVERIFIED", "LITERAL_PROBE_LIMIT"}
                for issue in item["issues"]
            )
            for item in checked
        ),
        "literal_probe_suggestions": sum(item["literal_probes"] for item in checked),
    }


def run_audit(root: Path, *, selection: Path, baseline: Path, agent: Path) -> dict:
    ids, selection_digest = _selection_snapshot(selection)
    dataset = BirdDataset(root)
    rows = selected_rows(dataset, ids, None)
    if [row["question_id"] for row in rows] != ids:
        raise ValueError("Selected IDs must follow pinned publisher order")
    reports, report_hashes, labels = {}, {}, {}
    for strategy, path in (("single_pass", baseline), ("agent", agent)):
        report, digest = _read_report(path)
        configuration = report.get("configuration", {})
        if (
            report.get("strategy") != strategy
            or configuration.get("question_ids") != ids
            or report.get("dataset") != dataset.lock["dataset"]
            or report.get("revision") != dataset.lock["revision"]
            or configuration.get("run_metadata", {}).get("selection_manifest_sha256")
            != selection_digest
            or configuration.get("dataset_lock_sha256")
            != hashlib.sha256(_json(dataset.lock).encode()).hexdigest()
        ):
            raise ValueError("Saved report differs from the pinned original selection/data")
        for key in ("dataset", "revision", "model", "strategy", "workflow", "grounding", "budget"):
            if report.get(key) != configuration.get(key):
                raise ValueError("Report header differs from frozen configuration")
        if report.get("provider") != configuration.get("provider_name"):
            raise ValueError("Report provider differs from frozen configuration")
        labels[strategy] = _validate_scores(
            report.get("scores"), ids, dataset.lock["dataset"], dataset.lock["revision"]
        )
        if report["scores"].get("evaluator_revision") != dataset.lock["evaluator"]["revision"]:
            raise ValueError("Saved score uses another evaluator revision")
        runs = report.get("runs")
        if not isinstance(runs, list) or len(runs) != len(ids):
            raise ValueError("Saved report does not contain the complete selected denominator")
        for row, entry in zip(rows, runs, strict=True):
            run = entry.get("run", {})
            QueryResult.model_validate(run)
            _validate_native_result(run, configuration)
            public = {
                "database_id": row["db_id"],
                "question": row["question"],
                "evidence": row.get("evidence") or "",
            }
            if (
                type(entry.get("question_id")) is not int
                or entry["question_id"] != row["question_id"]
                or entry.get("database_id") != row["db_id"]
                or run["request"] != public
                or entry.get("sql") != (run.get("sql") if run["status"] == "completed" else None)
                or labels[strategy][row["question_id"]].get("database_id") != row["db_id"]
            ):
                raise ValueError("Saved run routing/request/SQL differs from the original question")
        reports[strategy], report_hashes[strategy] = report, digest
    first, second = (
        dict(reports[strategy]["configuration"]) for strategy in ("single_pass", "agent")
    )
    first.pop("strategy"), second.pop("strategy")
    if first != second:
        raise ValueError("Paired saved reports differ beyond the strategy")
    paths = {db: dataset.database_path(db) for db in sorted({row["db_id"] for row in rows})}
    database_hashes = {db: sha256(path) for db, path in paths.items()}
    if first.get("database_sha256") != database_hashes:
        raise ValueError("Current database bytes differ from the original frozen run")
    code_paths = {
        name: Path(__file__).resolve().parents[1] / "src/dcma/nlq" / name
        for name in ("semantics.py", "database.py", "dataset.py", "contracts.py")
    }
    code_hashes = {name: sha256(path) for name, path in code_paths.items()}
    databases = {db: SQLiteDatabase(path, max_metadata_bytes=65536) for db, path in paths.items()}
    schemas = {
        db: {
            item["name"]: database.describe_table(item["name"])
            for item in database.list_tables()["tables"]
        }
        for db, database in databases.items()
    }
    records = []
    for index, row in enumerate(rows):
        public = {
            "database_id": row["db_id"],
            "question": row["question"],
            "evidence": row.get("evidence") or "",
        }
        reference = check_semantics(public, row["SQL"], schemas[row["db_id"]])
        record = {
            "question_id": row["question_id"],
            "database_id": row["db_id"],
            "publisher_reference": summarize_check(reference),
            "publisher_reference_compiles_readonly": databases[row["db_id"]].validate_sql(
                row["SQL"]
            )["valid"],
        }
        for strategy, report in reports.items():
            entry = report["runs"][index]
            run = entry["run"]
            retained = run.get("sql")
            analysis = (
                check_semantics(public, retained, schemas[row["db_id"]], run["metrics"].get("plan"))
                if retained
                else None
            )
            record[strategy + "_retained_final"] = summarize_check(analysis)
            record[strategy + "_submitted"] = summarize_check(
                analysis if entry.get("sql") else None
            )
            score = labels[strategy][row["question_id"]]
            record[strategy + "_selected_correct"] = score["correct"]
            record[strategy + "_run_status"] = run["status"]
            record[strategy + "_wrong_empty_result"] = (
                score["correct"] is False
                and bool(entry.get("sql"))
                and (run.get("execution") or {}).get("truncated") is False
                and (run.get("execution") or {}).get("rows") == []
                and score.get("reference_nonempty") is True
            )
        records.append(record)
    unchanged = all(sha256(path) == database_hashes[db] for db, path in paths.items())
    code_unchanged = all(sha256(path) == code_hashes[name] for name, path in code_paths.items())
    if not unchanged or not code_unchanged:
        raise ValueError("Database or checker code changed during the audit")
    populations = [
        "publisher_reference",
        "single_pass_submitted",
        "agent_submitted",
        "single_pass_retained_final",
        "agent_retained_final",
    ]
    return {
        "purpose": "Publisher-reference compatibility and coverage audit, not proof of semantic truth or measured new-workflow accuracy",
        "configuration": {
            "dataset": dataset.lock["dataset"],
            "revision": dataset.lock["revision"],
            "selection_manifest_sha256": selection_digest,
            "question_ids": ids,
            "database_sha256": database_hashes,
            "source_report_sha256": report_hashes,
            "checker_source_sha256": code_hashes,
            "audit_script_sha256": sha256(Path(__file__)),
            "rule_coverage_definition": "Active explicit request/evidence-to-AST requirement checks; literal suggestions and parser/scope errors are not substantive semantic coverage",
        },
        "summary": {name: summarize_population(records, name) for name in populations},
        "publisher_reference_policy_conflicts": [
            {
                "question_id": item["question_id"],
                "database_id": item["database_id"],
                "status": item["publisher_reference"]["status"],
                "issue_codes": [issue["code"] for issue in item["publisher_reference"]["issues"]],
                "compiles_readonly": item["publisher_reference_compiles_readonly"],
                "interpretation": "Potential enforce-policy compatibility conflict; publisher reference is not automatically human-verified truth",
            }
            for item in records
            if item["publisher_reference"]["would_enforce_block"]
        ],
        "missed_selected_wrong_cases": {
            strategy: {
                "not_blocked_ids": [
                    item["question_id"]
                    for item in records
                    if item[strategy + "_submitted"]["status"] != "no_sql"
                    and not item[strategy + "_selected_correct"]
                    and not item[strategy + "_submitted"]["would_enforce_block"]
                ],
                "no_issue_ids": [
                    item["question_id"]
                    for item in records
                    if item[strategy + "_submitted"]["status"] == "no_detected_contradiction"
                    and not item[strategy + "_selected_correct"]
                ],
                "wrong_empty_result_ids": [
                    item["question_id"]
                    for item in records
                    if item[strategy + "_wrong_empty_result"]
                ],
                "interpretation": "Saved V2 strict-EX outcomes only; no root cause is inferred from absence of a checker warning",
            }
            for strategy in ("single_pass", "agent")
        },
        "source_databases_unchanged": unchanged,
        "checker_source_unchanged": code_unchanged,
        "model_calls": 0,
        "reference_queries_executed": 0,
        "limitations": [
            "Compatibility with publisher references does not prove natural-language semantics; references can be imperfect or use equivalent formulations.",
            "No label or SQL fragment is passed to a solver or added to a retrieval corpus.",
            "Retained SQL in failed runs is not a submitted prediction; the original saved label is never used to grade that retained SQL.",
            "Generic literal lookup suggestions are advisory and are not counted as supported semantic requirements.",
            "No new model behavior, EX accuracy, repair benefit, recall of semantic errors, or human-validated false-positive rate is established.",
        ],
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--agent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Choose a fresh immutable audit output path")
    report = run_audit(
        args.root, selection=args.selection, baseline=args.baseline, agent=args.agent
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(
        json.dumps(
            {
                "summary": report["summary"],
                "publisher_reference_policy_conflicts": report[
                    "publisher_reference_policy_conflicts"
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
