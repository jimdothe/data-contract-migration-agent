"""Evaluator bookkeeping software doubles; no benchmark data, inference or gold SQL."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import sqlite3
import sys
from collections import Counter
from pathlib import Path

import pytest


@pytest.fixture
def evaluator(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "compare_verified_candidates",
        Path(__file__).parents[1] / "scripts/compare_verified_candidates.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    lock = {
        "dataset": "software-fixture-not-benchmark",
        "revision": "fixture",
        "evaluator": {"revision": "fixture-evaluator"},
    }
    rows = [
        {
            "question_id": i,
            "db_id": "routing_a" if i < 3 else "routing_b",
            "question": "Opaque software fixture request " + str(i),
            "evidence": "",
        }
        for i in (1, 2, 3)
    ]
    preflights, scores = [], []

    class Dataset:
        def __init__(self, root):
            self.root, self.lock = root, lock

        def rows(self):
            return copy.deepcopy(rows)

        def database_path(self, database_id):
            return Path("/software-fixture") / (database_id + ".sqlite")

    class Database:
        def __init__(self, path, timeout):
            self.path = path

        def validate_sql(self, sql, timeout_seconds):
            preflights.append((self.path.stem, sql))
            valid = sql != "SELECT dangerous()"
            return {"valid": valid, "error_code": None if valid else "QUERY_REJECTED"}

    def score(predictions, root, *, question_ids, timeout):
        scores.append(copy.deepcopy(predictions))
        result = [
            {
                "question_id": row["question_id"],
                "database_id": row["db_id"],
                "correct": prediction["sql"] == f"SELECT {row['question_id']}",
            }
            for row, prediction in zip(rows, predictions, strict=True)
        ]
        for item, prediction in zip(result, predictions, strict=True):
            item["status"] = (
                "correct"
                if item["correct"]
                else "incorrect"
                if prediction["sql"]
                else "missing_prediction"
            )
        count = sum(item["correct"] for item in result)
        return {
            "dataset": lock["dataset"],
            "revision": lock["revision"],
            "evaluator_revision": lock["evaluator"]["revision"],
            "evaluation": "fixture scorer",
            "metric_limitations": "Software fixture only",
            "questions": 3,
            "submitted_predictions": len(predictions),
            "correct": count,
            "execution_accuracy": count / 3,
            "valid_evaluation": True,
            "source_databases_unchanged": True,
            "outcomes": dict(Counter(item["status"] for item in result)),
            "results": result,
        }

    monkeypatch.setattr(module, "BirdDataset", Dataset)
    monkeypatch.setattr(module, "SQLiteDatabase", Database)
    monkeypatch.setattr(module, "score_predictions", score)
    monkeypatch.setattr(module, "sha256", lambda path: "bytes-" + path.stem)
    return module, lock, rows, preflights, scores


def candidate(identifier, sql, *, status="completed", eligible=True):
    return {"id": identifier, "sql": sql, "status": status, "eligible": eligible}


@pytest.fixture
def report(evaluator):
    module, lock, rows, _, _ = evaluator
    pools = [
        [candidate(0, "SELECT 0"), candidate(1, "SELECT 1"), candidate(2, "SELECT 2")],
        [candidate(0, "SELECT 2"), candidate(1, None, status="failed", eligible=False)],
        [candidate(0, "SELECT 3", status="abstained", eligible=False)],
    ]
    runs = []
    for row, pool in zip(rows, pools, strict=True):
        completed = row["question_id"] != 3
        sql = pool[0]["sql"] if completed else None
        run = {
            "request": {"database_id": row["db_id"], "question": row["question"], "evidence": ""},
            "status": "completed" if completed else "abstained",
            "sql": sql,
            "explanation": "Software fixture",
            "assumptions": [],
            "execution": {"columns": ["value"], "rows": [], "truncated": False}
            if completed
            else None,
            "trace": [],
            "error": None,
            "metrics": {
                "workflow": "verified",
                "semantic_review": {
                    "candidate_count_requested": 3,
                    "candidates_attempted": len(pool),
                    "candidates_generated": sum(bool(c["sql"]) for c in pool),
                    "pool_complete": len(pool) == 3,
                    "pool_integrity_valid": True,
                    "selected_candidate_id": 0 if completed else None,
                    "candidates": pool,
                },
            },
        }
        runs.append(
            {"question_id": row["question_id"], "database_id": row["db_id"], "sql": sql, "run": run}
        )
    configuration = {
        "dataset": lock["dataset"],
        "revision": lock["revision"],
        "dataset_lock_sha256": hashlib.sha256(module._json(lock).encode()).hexdigest(),
        "model": "offline-software-fixture",
        "strategy": "agent",
        "workflow": "verified",
        "grounding": "none",
        "provider_name": "ollama",
        "provider_factory": "offline-software-fixture-not-inference",
        "question_ids": [1, 2, 3],
        "budget": {"max_tokens": 60000},
        "verification_options": {"candidate_count": 3},
        "database_sha256": {db: "bytes-" + db for db in ("routing_a", "routing_b")},
    }
    predictions = [
        {"question_id": item["question_id"], "database_id": item["database_id"], "sql": item["sql"]}
        for item in runs
    ]
    scores = module.score_predictions(
        predictions, Path("/software-fixture"), question_ids=[1, 2, 3], timeout=30
    )
    evaluator[-1].clear()
    return {
        **{
            key: configuration[key]
            for key in (
                "dataset",
                "revision",
                "model",
                "strategy",
                "workflow",
                "grounding",
                "budget",
            )
        },
        "provider": "ollama",
        "configuration": configuration,
        "runs": runs,
        "scores": scores,
    }


def test_oracle_keeps_full_denominator_and_blocked_candidates_separate(evaluator, report):
    module, _, _, preflights, scores = evaluator
    snapshot = copy.deepcopy(report)
    result = module.compare_candidates(report, Path("/software-fixture"))
    assert result["questions"] == 3
    assert result["actual_selected"] == {"correct": 1, "execution_accuracy": 1 / 3}
    assert result["feasible_oracle"]["correct"] == 2
    assert result["generated_executable_oracle"]["correct"] == 3
    assert result["blocked_candidate_correct_questions"] == 1
    assert result["selection_gap"]["questions"] == 1
    assert result["selection_gap"]["percentage_points"] == pytest.approx(100 / 3)
    assert result["metric_name"] == "oracle@up_to_3"
    assert result["paired_outcomes"] == {
        "selected_correct": 1,
        "selected_wrong_feasible_correct": 1,
        "no_selection_feasible_correct": 0,
        "no_feasible_correct_candidate": 1,
    }
    assert len(scores) == 3 and all(
        [p["question_id"] for p in batch] == [1, 2, 3] for batch in scores
    )
    assert ("routing_b", "SELECT 3") in preflights
    assert report == snapshot
    rendered = json.dumps(result)
    assert all(sql not in rendered for sql in ("SELECT 0", "SELECT 1", "SELECT 2", "SELECT 3"))


def test_complete_three_sql_pools_can_use_exact_oracle_at_three_label(evaluator, report):
    for entry in report["runs"]:
        review = entry["run"]["metrics"]["semantic_review"]
        review.update(
            candidates=[candidate(i, f"SELECT {i}") for i in range(3)],
            candidates_attempted=3,
            candidates_generated=3,
            pool_complete=True,
        )
        if entry["run"]["status"] == "completed":
            slot = int(entry["sql"].split()[-1])
            review["selected_candidate_id"] = slot
    result = evaluator[0].compare_candidates(report)
    assert result["metric_name"] == "oracle@3"
    assert result["candidate_pool_complete_across_questions"]


def test_no_selection_gap_is_not_misreported_as_only_ranking_error(evaluator, report):
    entry = report["runs"][0]
    entry["sql"] = entry["run"]["sql"] = None
    entry["run"].update(status="failed", execution=None)
    entry["run"]["metrics"]["semantic_review"]["selected_candidate_id"] = None
    result = evaluator[0].compare_candidates(report)
    assert result["paired_outcomes"]["no_selection_feasible_correct"] == 1
    assert result["paired_outcomes"]["selected_wrong_feasible_correct"] == 0


@pytest.mark.parametrize(
    "error,unknown_usage",
    [("USAGE_UNAVAILABLE", 1), ("MODEL_IDENTITY_CHANGED", 0)],
)
def test_invalid_whole_pool_excludes_prior_eligible_candidate_from_feasible_oracle(
    evaluator, report, error, unknown_usage
):
    entry = report["runs"][0]
    entry["sql"] = entry["run"]["sql"] = None
    entry["run"].update(status="failed", error=error, execution=None)
    entry["run"]["metrics"].update(usage_unavailable_calls=unknown_usage)
    review = entry["run"]["metrics"]["semantic_review"]
    review.update(pool_integrity_valid=False, selected_candidate_id=None)
    # The saved completed candidate remains locally eligible and safe; only the
    # globally valid question-pool policy prevents deployment of that answer.
    assert review["candidates"][1]["eligible"] is True
    result = evaluator[0].compare_candidates(report)
    first = result["results"][0]
    assert first["pool_integrity_valid"] is False
    assert first["inference_usage_complete"] is (not unknown_usage)
    assert first["feasible_candidates"] == 0
    assert all(not item["in_feasible_pool"] for item in first["candidates"])
    assert first["generated_executable_oracle_correct"] is True
    assert first["feasible_oracle_correct"] is False
    assert result["feasible_oracle"]["correct"] == 1
    assert result["generated_executable_oracle"]["correct"] == 3
    assert result["selection_gap"]["questions"] == 0
    assert result["pool_integrity"] == {
        "valid_questions": 2,
        "invalid_questions": 1,
        "invalid_pool_errors": {error: 1},
        "unknown_inference_usage_questions": unknown_usage,
    }


def test_unsafe_blocked_candidate_is_not_sent_to_scorer(evaluator, report):
    pool = report["runs"][2]["run"]["metrics"]["semantic_review"]["candidates"]
    pool[0]["sql"] = "SELECT dangerous()"
    result = evaluator[0].compare_candidates(report)
    assert result["results"][2]["candidates"][0]["preflight"] == "rejected"
    assert all(
        all(item["sql"] != "SELECT dangerous()" for item in batch) for batch in evaluator[-1]
    )


def test_actual_sqlite_preflight_cannot_mutate_unit_fixture_database(
    evaluator, report, tmp_path, monkeypatch
):
    from dcma.nlq.database import SQLiteDatabase
    from dcma.nlq.dataset import sha256

    module, _, _, _, _ = evaluator
    paths = {}
    for name in ("routing_a", "routing_b"):
        path = tmp_path / (name + ".sqlite")
        with sqlite3.connect(path) as connection:
            connection.execute("CREATE TABLE sentinel(id INTEGER)")
        paths[name] = path
    monkeypatch.setattr(module.BirdDataset, "database_path", lambda self, name: paths[name])
    monkeypatch.setattr(module, "SQLiteDatabase", SQLiteDatabase)
    monkeypatch.setattr(module, "sha256", sha256)
    report["configuration"]["database_sha256"] = {
        name: sha256(path) for name, path in paths.items()
    }
    report["runs"][2]["run"]["metrics"]["semantic_review"]["candidates"][0]["sql"] = (
        "SELECT 1; DROP TABLE sentinel"
    )
    result = module.compare_candidates(report)
    assert result["results"][2]["candidates"][0]["preflight"] == "rejected"
    assert result["source_databases_unchanged"]
    for path in paths.values():
        with sqlite3.connect(path) as connection:
            assert connection.execute(
                "SELECT name FROM sqlite_master WHERE name='sentinel'"
            ).fetchone() == ("sentinel",)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda r: r["configuration"].update(question_ids=[1, 1, 3]),
        lambda r: r["configuration"].update(question_ids=[True, 2, 3]),
        lambda r: r["configuration"].update(question_ids=[2, 1, 3]),
        lambda r: r["runs"].pop(),
        lambda r: r["runs"][1].update(question_id=1),
        lambda r: r["scores"].update(valid_evaluation=1),
        lambda r: r["scores"].update(source_databases_unchanged=False),
        lambda r: r["scores"]["results"][0].update(correct=None),
        lambda r: r["scores"].update(correct=2),
        lambda r: r["scores"].update(execution_accuracy=1),
        lambda r: r["scores"].update(outcomes={}),
        lambda r: r["configuration"]["database_sha256"].update(routing_a="changed-bytes"),
        lambda r: r["configuration"].update(dataset_lock_sha256="changed"),
        lambda r: r["runs"][0]["run"]["request"].update(question="changed request"),
        lambda r: r["runs"][0].update(database_id="routing_b"),
        lambda r: r.update(model="different-model"),
        lambda r: r["scores"].update(evaluator_revision="changed-evaluator"),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"].update(candidates_generated=99),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"].update(pool_complete=False),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"].pop("pool_integrity_valid"),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"].update(pool_integrity_valid=1),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"].update(
            pool_integrity_valid=False
        ),
        lambda r: r["runs"][0]["run"]["metrics"].update(usage_unavailable_calls=1),
        lambda r: r["runs"][0]["run"]["metrics"].update(embedding_usage_unavailable_calls=1),
        lambda r: r["runs"][0]["run"].update(error="MODEL_IDENTITY_CHANGED"),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"].update(selected_candidate_id=2),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"]["candidates"][0].update(
            eligible=1
        ),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"]["candidates"][0].update(
            id=True
        ),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"]["candidates"][0].update(
            status="abstained"
        ),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"]["candidates"][0].update(
            sql="SELECT dangerous()"
        ),
        lambda r: r["runs"][0]["run"]["metrics"]["semantic_review"]["candidates"][0].update(sql=12),
    ],
)
def test_invalid_report_bindings_fail_before_scoring(evaluator, report, mutation):
    mutation(report)
    with pytest.raises((ValueError, TypeError)):
        evaluator[0].compare_candidates(report)
    assert evaluator[-1] == []


def test_changed_fresh_selected_score_is_not_silently_reinterpreted(evaluator, report, monkeypatch):
    module = evaluator[0]
    original = module.score_predictions

    def wrong(*args, **kwargs):
        scored = original(*args, **kwargs)
        item = scored["results"][1]
        item.update(correct=False, status="incorrect")
        scored.update(
            correct=sum(i["correct"] for i in scored["results"]),
            outcomes=dict(Counter(i["status"] for i in scored["results"])),
        )
        scored["execution_accuracy"] = scored["correct"] / 3
        return scored

    monkeypatch.setattr(module, "score_predictions", wrong)
    with pytest.raises(ValueError, match="Fresh selected-candidate correctness"):
        module.compare_candidates(report)


def test_unknown_candidate_evaluation_is_not_counted_as_wrong(evaluator, report, monkeypatch):
    module = evaluator[0]
    original = module.score_predictions

    def invalid(*args, **kwargs):
        scored = original(*args, **kwargs)
        scored["valid_evaluation"] = False
        return scored

    monkeypatch.setattr(module, "score_predictions", invalid)
    with pytest.raises(ValueError, match="unchanged, valid"):
        module.compare_candidates(report)


def test_database_drift_after_scoring_aborts_diagnostic(evaluator, report, monkeypatch):
    module = evaluator[0]
    original = module.score_predictions

    def mutate_hash(*args, **kwargs):
        scored = original(*args, **kwargs)
        monkeypatch.setattr(module, "sha256", lambda path: "changed")
        return scored

    monkeypatch.setattr(module, "score_predictions", mutate_hash)
    with pytest.raises(ValueError, match="Database bytes changed"):
        module.compare_candidates(report)


@pytest.mark.parametrize("timeout", [0, -1, 31, True, float("nan"), float("inf")])
def test_invalid_timeout_fails_before_database_or_scoring(evaluator, report, timeout):
    with pytest.raises(ValueError):
        evaluator[0].compare_candidates(report, timeout=timeout)
    assert evaluator[-1] == [] and evaluator[-2] == []


def test_json_reader_rejects_duplicates_and_symlinks(evaluator, tmp_path):
    module = evaluator[0]
    path = tmp_path / "report.json"
    path.write_text('{"workflow":"verified","workflow":"legacy"}')
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        module._read_report(path)
    link = tmp_path / "link.json"
    link.symlink_to(path)
    with pytest.raises(ValueError, match="regular completed"):
        module._read_report(link)


def test_cli_existing_output_is_preserved_without_scoring(evaluator, tmp_path, monkeypatch):
    path = tmp_path / "existing.json"
    path.write_text("preserve")
    monkeypatch.setattr(
        sys, "argv", ["compare_verified_candidates.py", "missing-input.json", "--output", str(path)]
    )
    with pytest.raises(SystemExit):
        evaluator[0].main()
    assert path.read_text() == "preserve" and not evaluator[-1]


def test_cli_creates_new_output_and_binds_input_snapshot(evaluator, report, tmp_path, monkeypatch):
    module = evaluator[0]
    path, output = tmp_path / "input.json", tmp_path / "new.json"
    path.write_text(json.dumps(report))
    monkeypatch.setattr(
        sys, "argv", ["compare_verified_candidates.py", str(path), "--output", str(output)]
    )
    module.main()
    saved = json.loads(output.read_text())
    assert saved["source_report_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert saved["questions"] == 3 and saved["valid_evaluation"]
