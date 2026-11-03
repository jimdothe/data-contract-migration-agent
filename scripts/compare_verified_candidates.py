"""Evaluator-only oracle diagnostic for a completed, frozen verified-workflow run.

No models run. Candidate SQL is compiled against its original pinned database
before the existing BIRD scorer receives it. Reference SQL stays inside that
scorer and is never returned in this report or sent to a solver. An oracle is a
retrospective ceiling for the saved pool, not a deployable selection algorithm.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from dcma.nlq.contracts import QueryResult
from dcma.nlq.database import SQLiteDatabase
from dcma.nlq.dataset import DEFAULT_ROOT, BirdDataset, sha256
from dcma.nlq.evaluation import _validate_native_result, score_predictions, selected_rows

POOL_INTEGRITY_ERRORS = {
    "USAGE_UNAVAILABLE",
    "MODEL_IDENTITY_CHANGED",
    "EMBEDDING_IDENTITY_CHANGED",
    "RETRIEVAL_INTEGRITY",
}


def _json(value):
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _validate_scores(scores: dict, ids: list[int], dataset: str, revision: str) -> dict[int, dict]:
    if (
        not isinstance(scores, dict)
        or scores.get("valid_evaluation") is not True
        or scores.get("source_databases_unchanged") is not True
        or scores.get("dataset") != dataset
        or scores.get("revision") != revision
        or type(scores.get("questions")) is not int
        or scores["questions"] != len(ids)
        or type(scores.get("submitted_predictions")) is not int
        or scores["submitted_predictions"] != len(ids)
    ):
        raise ValueError("Scores must cover the unchanged, valid selected dataset")
    results = scores.get("results")
    if not isinstance(results, list) or len(results) != len(ids):
        raise ValueError("Scores do not cover every configured question")
    mapping = {}
    for item in results:
        if (
            not isinstance(item, dict)
            or type(item.get("question_id")) is not int
            or item["question_id"] not in ids
            or item["question_id"] in mapping
            or type(item.get("correct")) is not bool
        ):
            raise ValueError("Scores contain duplicate, foreign or unknown outcomes")
        if (item.get("status") == "correct") is not item["correct"]:
            raise ValueError("Scoring status contradicts its correctness label")
        mapping[item["question_id"]] = item
    correct = sum(item["correct"] for item in results)
    if (
        type(scores.get("correct")) is not int
        or scores["correct"] != correct
        or isinstance(scores.get("execution_accuracy"), bool)
        or scores.get("execution_accuracy") != correct / len(ids)
    ):
        raise ValueError("Aggregate accuracy differs from recorded outcomes")
    if scores.get("outcomes") != dict(Counter(item.get("status") for item in results)):
        raise ValueError("Aggregate scoring outcomes differ from per-question statuses")
    return mapping


def compare_candidates(report: dict, root: Path = DEFAULT_ROOT, *, timeout: float = 30) -> dict:
    """Validate and re-score saved slots; retain the entire selected denominator.

    The feasible oracle uses only safe, completed, eligible candidates whose
    entire question pool retained valid usage/model/retrieval integrity. The
    generated-executable oracle additionally evaluates safely compiled SQL from
    blocked/abstained/failed candidates, explicitly separated from deployable
    selections. Missing and failed slots never disappear from the denominator.
    """
    if (
        isinstance(timeout, bool)
        or not isinstance(timeout, (int, float))
        or not math.isfinite(timeout)
        or not 0 < timeout <= 30
    ):
        raise ValueError("Evaluation timeout must be finite and in (0,30] seconds")
    if not isinstance(report, dict):
        raise TypeError("Expected a completed report object")
    _json(report)  # Reject non-finite and non-JSON arbitrary metadata.
    configuration = report.get("configuration")
    if not isinstance(configuration, dict) or configuration.get("workflow") != "verified":
        raise ValueError("Only completed verified-workflow reports are supported")
    if "provider_factory" not in configuration:
        raise ValueError("Report lacks its frozen provider provenance")
    for key in ("dataset", "revision", "model", "strategy", "workflow", "grounding", "budget"):
        if report.get(key) != configuration.get(key):
            raise ValueError("Report header differs from its frozen configuration")
    if report.get("provider") != configuration.get("provider_name"):
        raise ValueError("Report provider differs from its frozen configuration")
    ids = configuration.get("question_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or len(ids) > 500
        or any(type(i) is not int or not 0 <= i < 500 for i in ids)
        or len(set(ids)) != len(ids)
    ):
        raise ValueError("Configured question IDs must be unique original question IDs")
    verification = configuration.get("verification_options")
    k = verification.get("candidate_count") if isinstance(verification, dict) else None
    if type(k) is not int or k not in {1, 3}:
        raise ValueError("Report lacks a supported configured candidate count")
    dataset = BirdDataset(root)
    if (
        report["dataset"] != dataset.lock["dataset"]
        or report["revision"] != dataset.lock["revision"]
        or configuration.get("dataset_lock_sha256")
        != hashlib.sha256(_json(dataset.lock).encode()).hexdigest()
    ):
        raise ValueError("Report data identity differs from the pinned release")
    rows = selected_rows(dataset, ids, None)
    if [row["question_id"] for row in rows] != ids:
        raise ValueError("Question selection is not in pinned publisher order")
    saved_scores = _validate_scores(
        report.get("scores"), ids, report["dataset"], report["revision"]
    )
    if report["scores"].get("evaluator_revision") != dataset.lock["evaluator"]["revision"]:
        raise ValueError("Saved scores use a different evaluator revision")
    runs = report.get("runs")
    if not isinstance(runs, list) or len(runs) != len(ids):
        raise ValueError("Report is incomplete; every selected question needs an outcome")
    paths = {db: dataset.database_path(db) for db in sorted({row["db_id"] for row in rows})}
    before = {db: sha256(path) for db, path in paths.items()}
    if configuration.get("database_sha256") != before:
        raise ValueError("Current databases differ from the report's frozen database bytes")
    databases = {db: SQLiteDatabase(path, timeout=timeout) for db, path in paths.items()}
    saved_candidates, per_question = {}, []
    for identifier, row, entry in zip(ids, rows, runs, strict=True):
        if (
            not isinstance(entry, dict)
            or type(entry.get("question_id")) is not int
            or entry["question_id"] != identifier
            or entry.get("database_id") != row["db_id"]
        ):
            raise ValueError("Runs contain duplicate, out-of-order or mismatched question IDs")
        run = entry.get("run")
        QueryResult.model_validate(run)
        _validate_native_result(run, configuration)
        public = {
            "database_id": row["db_id"],
            "question": row["question"],
            "evidence": row.get("evidence") or "",
        }
        if run["request"] != public or run["metrics"].get("workflow") != "verified":
            raise ValueError("Recorded solver input/workflow differs from the selected question")
        selected_sql = run.get("sql") if run["status"] == "completed" else None
        if entry.get("sql") != selected_sql or (
            run["status"] == "completed" and (not selected_sql or run.get("execution") is None)
        ):
            raise ValueError("Recorded selected SQL differs from the completed run")
        if saved_scores[identifier].get("database_id") != row["db_id"]:
            raise ValueError("Saved scoring database differs from its selected question")
        review = run["metrics"].get("semantic_review")
        candidates = review.get("candidates") if isinstance(review, dict) else None
        if (
            not isinstance(candidates, list)
            or len(candidates) > k
            or type(review.get("candidate_count_requested")) is not int
            or review.get("candidate_count_requested") != k
            or type(review.get("candidates_attempted")) is not int
            or review["candidates_attempted"] != len(candidates)
            or type(review.get("pool_complete")) is not bool
            or review["pool_complete"] != (len(candidates) == k)
            or type(review.get("pool_integrity_valid")) is not bool
        ):
            raise ValueError("Candidate pool metadata is inconsistent with its frozen budget")
        unknown_usage = []
        for name in ("usage_unavailable_calls", "embedding_usage_unavailable_calls"):
            value = run["metrics"].get(name, 0)
            if type(value) is not int or value < 0:
                raise ValueError("Question usage accounting is invalid")
            unknown_usage.append(value > 0)
        usage_complete = not any(unknown_usage)
        pool_valid = review["pool_integrity_valid"]
        if (pool_valid and (not usage_complete or run.get("error") in POOL_INTEGRITY_ERRORS)) or (
            not pool_valid
            and (run["status"] != "failed" or run.get("error") not in POOL_INTEGRITY_ERRORS)
        ):
            raise ValueError("Question pool integrity contradicts its saved outcome or usage")
        generated = sum(bool(c.get("sql")) for c in candidates if isinstance(c, dict))
        if (
            type(review.get("candidates_generated")) is not int
            or review["candidates_generated"] != generated
        ):
            raise ValueError("Generated candidate count differs from the saved pool")
        details = []
        for slot, candidate in enumerate(candidates):
            if (
                not isinstance(candidate, dict)
                or type(candidate.get("id")) is not int
                or candidate["id"] != slot
                or candidate.get("status") not in {"completed", "abstained", "failed"}
                or type(candidate.get("eligible")) is not bool
            ):
                raise ValueError("Candidate identities, statuses or eligibility are invalid")
            candidate_sql = candidate.get("sql")
            if candidate_sql is not None and (
                not isinstance(candidate_sql, str)
                or not candidate_sql.strip()
                or len(candidate_sql) > 30000
                or len(candidate_sql.encode()) > 100000
            ):
                raise ValueError("Candidate SQL is outside the bounded generation contract")
            locally_eligible = candidate["status"] == "completed" and candidate["eligible"]
            feasible = pool_valid and locally_eligible
            if candidate["eligible"] and candidate["status"] != "completed":
                raise ValueError("Only completed candidates may be eligible")
            checked = (
                databases[row["db_id"]].validate_sql(candidate_sql, timeout_seconds=timeout)
                if candidate_sql
                else {"valid": False, "error_code": "NO_SQL"}
            )
            valid = checked.get("valid") is True
            if locally_eligible and not valid:
                raise ValueError("An eligible completed candidate failed read-only SQL preflight")
            if candidate["status"] == "completed" and not candidate_sql:
                raise ValueError("Completed candidates require SQL")
            saved_candidates[(identifier, slot)] = {
                "sql": candidate_sql if valid else None,
                "feasible": feasible and valid,
            }
            details.append(
                {
                    "id": slot,
                    "status": candidate["status"],
                    "eligible": candidate["eligible"],
                    "in_feasible_pool": feasible and valid,
                    "preflight": "valid" if valid else "rejected" if candidate_sql else "no_sql",
                    "preflight_error_code": None
                    if valid
                    else str(checked.get("error_code", "UNKNOWN"))[:80],
                    "sql_sha256": hashlib.sha256(candidate_sql.encode()).hexdigest()
                    if candidate_sql
                    else None,
                }
            )
        selected_id = review.get("selected_candidate_id")
        if run["status"] == "completed":
            if (
                type(selected_id) is not int
                or not 0 <= selected_id < len(candidates)
                or not saved_candidates[(identifier, selected_id)]["feasible"]
                or candidates[selected_id]["sql"] != selected_sql
            ):
                raise ValueError("Selected SQL is not the exact eligible saved candidate")
        elif selected_id is not None:
            raise ValueError("Failed or abstained runs cannot declare a selected candidate")
        per_question.append(
            {
                "question_id": identifier,
                "database_id": row["db_id"],
                "pool_integrity_valid": pool_valid,
                "pool_integrity_error": None if pool_valid else run["error"],
                "inference_usage_complete": usage_complete,
                "attempted_candidates": len(candidates),
                "generated_sql_candidates": generated,
                "valid_generated_candidates": sum(c["preflight"] == "valid" for c in details),
                "feasible_candidates": sum(c["in_feasible_pool"] for c in details),
                "unique_valid_sql_texts": len(
                    {c["sql_sha256"] for c in details if c["preflight"] == "valid"}
                ),
                "selected_candidate_id": selected_id,
                "selected_correct": saved_scores[identifier]["correct"],
                "candidates": details,
            }
        )
    slot_scores = []
    for slot in range(k):
        predictions = [
            {
                "question_id": identifier,
                "database_id": row["db_id"],
                "sql": saved_candidates.get((identifier, slot), {}).get("sql"),
                "run": {"request": entry["run"]["request"]},
            }
            for identifier, row, entry in zip(ids, rows, runs, strict=True)
        ]
        scored = score_predictions(predictions, root, question_ids=ids, timeout=timeout)
        mapping = _validate_scores(scored, ids, report["dataset"], report["revision"])
        if scored.get("evaluator_revision") != report["scores"]["evaluator_revision"] or scored.get(
            "evaluation"
        ) != report["scores"].get("evaluation"):
            raise ValueError(
                "Candidate scoring method differs from the saved selected-score method"
            )
        slot_scores.append(mapping)
    for item in per_question:
        identifier = item["question_id"]
        feasible_correct = generated_correct = blocked_correct = False
        for candidate in item["candidates"]:
            scored = slot_scores[candidate["id"]][identifier]
            correct = scored["correct"]
            candidate["correct"] = correct if candidate["preflight"] == "valid" else None
            candidate["evaluation_status"] = scored["status"]
            candidate["execution_succeeded"] = candidate["preflight"] == "valid" and scored[
                "status"
            ] in {"correct", "incorrect"}
            generated_correct |= correct and candidate["preflight"] == "valid"
            feasible_correct |= correct and candidate["in_feasible_pool"]
            blocked_correct |= (
                correct and candidate["preflight"] == "valid" and not candidate["in_feasible_pool"]
            )
        selected_id = item["selected_candidate_id"]
        if (
            selected_id is not None
            and slot_scores[selected_id][identifier]["correct"] != item["selected_correct"]
        ):
            raise ValueError("Fresh selected-candidate correctness differs from the frozen report")
        if selected_id is None and item["selected_correct"]:
            raise ValueError("A missing selected prediction cannot have a correct saved score")
        item.update(
            feasible_oracle_correct=feasible_correct,
            generated_executable_oracle_correct=generated_correct,
            blocked_candidate_correct=blocked_correct,
            selection_gap=feasible_correct and not item["selected_correct"],
            executable_candidates=sum(
                candidate["execution_succeeded"] for candidate in item["candidates"]
            ),
            executable_feasible_candidates=sum(
                candidate["execution_succeeded"] and candidate["in_feasible_pool"]
                for candidate in item["candidates"]
            ),
        )
    unchanged = all(sha256(path) == before[db] for db, path in paths.items())
    if not unchanged:
        raise ValueError("Database bytes changed during evaluator-only scoring")
    total = len(ids)
    feasible_correct = sum(item["feasible_oracle_correct"] for item in per_question)
    generated_correct = sum(item["generated_executable_oracle_correct"] for item in per_question)
    selected_correct = sum(item["selected_correct"] for item in per_question)
    complete = all(item["executable_candidates"] == k for item in per_question)
    name = f"oracle@{k}" if complete else f"oracle@up_to_{k}"
    return {
        "purpose": "Evaluator-only saved-candidate ceiling and selection-gap diagnostic; not a deployable selector",
        "dataset": report["dataset"],
        "revision": report["revision"],
        "model": report["model"],
        "strategy": report["strategy"],
        "configuration": configuration,
        "questions": total,
        "requested_candidate_count": k,
        "metric_name": name,
        "candidate_pool_complete_across_questions": complete,
        "attempted_pool_complete_across_questions": all(
            item["attempted_candidates"] == k for item in per_question
        ),
        "actual_selected": {
            "correct": selected_correct,
            "execution_accuracy": selected_correct / total,
        },
        "feasible_oracle": {
            "correct": feasible_correct,
            "execution_accuracy": feasible_correct / total,
            "scope": "Only completed, eligible, safely compiled saved candidates from globally valid question pools",
        },
        "generated_executable_oracle": {
            "correct": generated_correct,
            "execution_accuracy": generated_correct / total,
            "scope": "All safely compiled saved SQL, including blocked/abstained and invalid-pool candidates; diagnostic only, not deployable eligibility or verified inference usage/model identity",
        },
        "pool_integrity": {
            "valid_questions": sum(item["pool_integrity_valid"] for item in per_question),
            "invalid_questions": sum(not item["pool_integrity_valid"] for item in per_question),
            "invalid_pool_errors": dict(
                sorted(
                    Counter(
                        item["pool_integrity_error"]
                        for item in per_question
                        if not item["pool_integrity_valid"]
                    ).items()
                )
            ),
            "unknown_inference_usage_questions": sum(
                not item["inference_usage_complete"] for item in per_question
            ),
        },
        "selection_gap": {
            "questions": sum(item["selection_gap"] for item in per_question),
            "percentage_points": 100 * (feasible_correct - selected_correct) / total,
            "limitation": "Includes no-selection/aborted runs as well as wrong selections; not all gap is attributable to ranking",
        },
        "paired_outcomes": {
            "selected_correct": selected_correct,
            "selected_wrong_feasible_correct": sum(
                item["selection_gap"] and item["selected_candidate_id"] is not None
                for item in per_question
            ),
            "no_selection_feasible_correct": sum(
                item["selection_gap"] and item["selected_candidate_id"] is None
                for item in per_question
            ),
            "no_feasible_correct_candidate": sum(
                not item["feasible_oracle_correct"] for item in per_question
            ),
        },
        "blocked_candidate_correct_questions": sum(
            item["blocked_candidate_correct"] for item in per_question
        ),
        "feasible_candidate_count_distribution": dict(
            sorted(Counter(item["feasible_candidates"] for item in per_question).items())
        ),
        "valid_generated_candidate_count_distribution": dict(
            sorted(Counter(item["valid_generated_candidates"] for item in per_question).items())
        ),
        "executable_candidate_count_distribution": dict(
            sorted(Counter(item["executable_candidates"] for item in per_question).items())
        ),
        "source_databases_unchanged": True,
        "valid_evaluation": True,
        "metric_limitations": report["scores"].get("metric_limitations"),
        "scope_note": "Entire configured public development selection; retrospective oracle access is evaluator-only and does not establish blind-test or customer performance.",
        "results": per_question,
    }


def _read_report(path: Path) -> tuple[dict, str]:
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024**2:
        raise ValueError("Input must be a regular completed JSON report below 128 MiB")
    with path.open("rb") as stream:
        snapshot = stream.read(128 * 1024**2 + 1)
    if len(snapshot) > 128 * 1024**2:
        raise ValueError("Input report exceeded its bounded snapshot size")

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key in report")
            result[key] = value
        return result

    report = json.loads(snapshot, object_pairs_hook=unique_object)
    return report, hashlib.sha256(snapshot).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Output already exists; choose a fresh immutable report path")
    report, digest = _read_report(args.report)
    summary = compare_candidates(report, args.root, timeout=args.timeout)
    summary["source_report_sha256"] = digest
    summary["analysis_script_sha256"] = sha256(Path(__file__))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive create also closes the preflight-to-write overwrite race.
    with args.output.open("x") as stream:
        stream.write(json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    print(
        json.dumps(
            {
                key: summary[key]
                for key in (
                    "questions",
                    "metric_name",
                    "actual_selected",
                    "feasible_oracle",
                    "generated_executable_oracle",
                    "selection_gap",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
