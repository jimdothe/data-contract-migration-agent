"""Offline evaluator-only integrity audit and independent strict-EX re-scoring.

No provider is constructed, no model is called, and existing artifacts are never
modified. Gold stays inside the evaluator; output contains no questions or SQL.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import itertools
import json
import math
import os
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path

from dcma.nlq.dataset import BirdDataset, sha256
from dcma.nlq.evaluation import (
    _load_checkpoint,
    _solver_fingerprint,
    score_predictions,
    selected_rows,
)
from dcma.nlq.grounding import PublishedCatalog


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024**2:
        raise ValueError("Expected a bounded regular audit input")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key")
            result[key] = value
        return result

    return json.loads(
        path.read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
    )


def publish(value, path):
    """Atomic create-only output even when another process races publication."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".audit-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(canonical(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def verify_fingerprint(fingerprint, snapshot, *, solver=False):
    """Verify all named bytes and the aggregate, never trusting a digest alone."""
    if not isinstance(fingerprint, dict) or not isinstance(fingerprint.get("files"), dict):
        raise TypeError("Missing source fingerprint")
    files = fingerprint["files"]
    if not files:
        raise ValueError("Empty source fingerprint")
    snapshot = Path(snapshot).resolve()
    for name, expected in files.items():
        relative = Path("src/dcma/nlq") / name if solver else Path(name)
        path = snapshot / relative
        if relative.is_absolute() or ".." in relative.parts or path.is_symlink():
            raise ValueError("Unsafe frozen source path")
        if (
            not path.resolve().is_relative_to(snapshot)
            or not path.is_file()
            or sha256(path) != expected
        ):
            raise ValueError("Frozen source file hash mismatch: " + name)
    if solver and "project_files" in fingerprint:
        for name, expected in fingerprint["project_files"].items():
            path = snapshot / name
            if Path(name).is_absolute() or ".." in Path(name).parts or path.is_symlink():
                raise ValueError("Unsafe frozen project path")
            if expected is None:
                if path.exists():
                    raise ValueError("Unexpected frozen project file")
            elif not path.is_file() or sha256(path) != expected:
                raise ValueError("Frozen project file hash mismatch")
        inputs = {key: fingerprint[key] for key in ("files", "project_files", "runtime")}
    else:
        inputs = files
    if digest(inputs) != fingerprint.get("sha256"):
        raise ValueError("Source aggregate hash mismatch")


def load_runner(snapshot, stage):
    name = {
        "protocol": "run_sql_experiments.py",
        "verified": "run_verified_experiments.py",
        "holdout": "run_bird_holdout.py",
    }[stage]
    path = Path(snapshot) / "scripts" / name
    spec = importlib.util.spec_from_file_location("audit_frozen_" + name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_holdout_profiles(experiment, runner):
    profiles = experiment["profiles"]
    if set(profiles) != set(runner.ARMS):
        raise ValueError("Holdout arms differ from the fixed paired comparison")
    control, agent = profiles["single_pass"], profiles["agent"]
    if any(control[field] != agent[field] for field in ("protocol", "think")):
        raise ValueError("Holdout paired arms use different protocol/thinking settings")
    verification = agent.get("verification_options") or {}
    for name in runner.ARMS:
        expected = runner.profile(
            name,
            protocol=agent["protocol"],
            think=agent["think"],
            workflow=agent["workflow"],
            context_mode=verification.get("context_mode", "full"),
            candidate_count=verification.get("candidate_count", 1),
        )
        if profiles[name] != expected:
            raise ValueError("Holdout profile differs from its frozen runner contract")


def holdout_selection(experiment, runner, snapshot, root, parent):
    """Check exact frozen manifest bytes, exclusions and nested ID-only allocation."""
    manifest = experiment["manifest"]
    matches = [
        path
        for path in (snapshot / "benchmarks").glob("*.json")
        if not path.is_symlink()
        and path.is_file()
        and path.stat().st_size <= 1048576
        and sha256(path) == experiment["holdout_manifest_sha256"]
    ]
    if len(matches) != 1 or read_json(matches[0]) != manifest:
        raise ValueError("Exact frozen holdout manifest bytes are missing or ambiguous")
    if manifest.get("parent_development_manifest_sha256") != sha256(
        snapshot / "benchmarks/bird-qwen3-sample100.json"
    ) or manifest.get("preparation_script_sha256") != sha256(
        snapshot / "scripts/prepare_bird_holdout.py"
    ):
        raise ValueError("Holdout preparation/development provenance changed")
    lock = BirdDataset(root).lock
    if (
        manifest.get("dataset") != lock["dataset"]
        or manifest.get("revision") != lock["revision"]
        or manifest.get("annotation_sha256") != lock["files"]["data/mini_dev_sqlite.jsonl"]
        or manifest.get("count") != 24
        or len(manifest.get("question_ids", [])) != 24
    ):
        raise ValueError("Holdout manifest differs from pinned original release")
    groups = manifest["exclusion_groups"]
    if groups.get("original_development100") != sorted(parent["question_ids"]) or groups.get(
        "explicit_debug_ids"
    ) != sorted(set(parent["excluded_question_ids"])):
        raise ValueError("Holdout original development/debug exclusions differ")
    excluded = set().union(
        *(
            set(groups[key])
            for key in (
                "original_development100",
                "explicit_debug_ids",
                "observed_model_attempt_ids",
            )
        )
    )
    if sorted(excluded) != manifest["excluded_question_ids"] or excluded & set(
        manifest["question_ids"]
    ):
        raise ValueError("Holdout selected IDs overlap recorded exposure exclusions")
    rows, _ = runner.holdout.annotation_metadata(root, lock)
    ids, counts, eligible = runner.holdout.select(rows, excluded, 24, manifest["seed"])
    if (
        ids != manifest["question_ids"]
        or counts != manifest["database_counts"]
        or eligible != manifest["eligible_counts"]
    ):
        raise ValueError("Holdout metadata-only allocation differs")
    claims = manifest["claims"]
    if (
        claims.get("model_training_contamination") != "unknown"
        or claims.get("official_blind_test") is not False
        or claims.get("holdout_inference_performed") is not False
        or claims.get("holdout_grading_performed") is not False
    ):
        raise ValueError("Holdout preparation claims are invalid")
    history = manifest["exclusion_audit"]
    if history["observed_model_attempt_question_ids"] != groups[
        "observed_model_attempt_ids"
    ] or set().union(*(set(source["question_ids"]) for source in history["sources"])) != set(
        groups["observed_model_attempt_ids"]
    ):
        raise ValueError("Recorded history source IDs do not cover exposure exclusions")
    source_checks = Counter()
    checkouts = runner.holdout._DEFAULT_CHECKOUTS
    if history["checkout_labels"] != [path.name for path in checkouts]:
        raise ValueError("Recorded history checkout identity differs")
    for source in history["sources"]:
        index, relative = source["checkout"], Path(source["path"])
        if (
            type(index) is not int
            or not 0 <= index < len(checkouts)
            or relative.is_absolute()
            or ".." in relative.parts
        ):
            raise ValueError("Unsafe recorded history source")
        path = checkouts[index] / relative
        if path.is_symlink():
            raise ValueError("Recorded history source became a symlink")
        if not path.is_file():
            source_checks["unavailable_historical_source"] += 1
        elif "snapshot_sha256" in source:
            matches_snapshot = sha256(path) == source["snapshot_sha256"]
            if not matches_snapshot and not (
                path.name.endswith(".partial.json")
                or source["kind"] == "single_query_model_attempt"
            ):
                raise ValueError("Immutable recorded history source hash changed")
            source_checks[
                "exact_snapshot_match" if matches_snapshot else "mutable_historical_snapshot_only"
            ] += 1
        else:
            source_checks["mutable_jobstore_historical_snapshot_only"] += 1
    return runner.nested_selection(manifest, experiment["selection"]["count"], rows), dict(
        source_checks
    )


def _integer(metrics, field, default=None):
    value = metrics.get(field, default)
    if type(value) is not int or value < 0:
        raise ValueError("Missing or invalid recorded counter: " + field)
    return value


def continuation_policy(experiment, plan, configuration=None):
    """Parent and run metadata freeze one policy; older artifacts omit every copy."""
    key = "continue_on_unknown_usage"
    records = [experiment, plan]
    if configuration is not None:
        metadata = configuration["run_metadata"]
        records.append(metadata)
    present = [key in record for record in records]
    if any(present) and not all(present):
        raise ValueError("Continuation policy is missing from frozen parent/metadata")
    values = [record.get(key, False) for record in records]
    if any(type(value) is not bool for value in values) or any(
        value != values[0] for value in values
    ):
        raise ValueError("Continuation policy differs across frozen parent/metadata")
    profiles = [*experiment.get("arms", []), *experiment.get("profiles", {}).values()]
    if configuration is not None:
        profiles.append(configuration["run_metadata"]["experiment_profile"])
    if any(
        key in profile and (type(profile[key]) is not bool or profile[key] != values[0])
        for profile in profiles
    ):
        raise ValueError("Optional profile continuation policy contradicts shared parent policy")
    return values[0]


def validate_provider(run, configuration, profile, expected, *, allow_unknown=False):
    """Factories bypass native checks; audit every used attempt, including failure."""
    metrics = run["metrics"]
    for field in ("input_tokens", "output_tokens", "usage_unavailable_calls"):
        _integer(metrics, field)
    unknown = _integer(metrics, "usage_unavailable_calls") or _integer(
        metrics, "embedding_usage_unavailable_calls", 0
    )
    if unknown:
        if not allow_unknown:
            raise ValueError("Unknown model usage invalidates the experiment audit")
        if (
            run["status"] != "failed"
            or run.get("sql") is not None
            or run.get("execution") is not None
        ):
            raise ValueError("Unknown-usage question must remain failed without SQL or execution")
    for field in ("strategy", "workflow", "model"):
        if metrics.get(field) != configuration[field]:
            raise ValueError("Run identity differs from frozen configuration")
    if metrics.get("provider") != "ollama":
        raise ValueError("Run provider differs from frozen local provider")
    if metrics.get("correctness_verified") is not False:
        raise ValueError("Run must not claim semantic correctness verification")
    if configuration["workflow"] == "verified" and metrics.get(
        "verification_options"
    ) != configuration.get("verification_options"):
        raise ValueError("Run verification settings differ from frozen configuration")
    measured = metrics.get("provider_metadata")
    if metrics.get("integrity_failed") or (
        isinstance(measured, dict) and measured.get("integrity_failed")
    ):
        raise ValueError("Provider integrity failure is fatal regardless of usage policy")
    if (
        run["status"] == "failed"
        and not metrics["input_tokens"]
        and not metrics["output_tokens"]
        and not metrics["usage_unavailable_calls"]
        and isinstance(measured, dict)
        and measured.get("preflight_verified") is not True
    ):
        # model_started marks entry to the adapter, before its metadata-only
        # preflight. A known-zero unattested failure is not evidence of inference.
        return False
    used = bool(
        metrics["input_tokens"]
        or metrics["output_tokens"]
        or any(event.get("kind") == "model_started" for event in run.get("trace", []))
    )
    if not used:
        return False
    if not isinstance(measured, dict):
        raise TypeError("Used model attempt lacks provider metadata")
    for field in (
        "provider",
        "model",
        "model_digest",
        "ollama_version",
        "num_ctx",
        "native_context_length",
        "remote",
        "capabilities",
        "preflight_verified",
    ):
        if measured.get(field) != expected.get(field):
            raise ValueError("Used model identity mismatch: " + field)
    if measured.get("preflight_verified") is not True or measured.get("remote") is not False:
        raise ValueError("Used model identity is not verified local")
    sql_only = profile["protocol"] == "sql_only"
    options = configuration["provider_options"]
    settings = {
        "think": profile["think"],
        "require_plan": not sql_only,
        "allow_retrieval": False if sql_only else options.get("allow_retrieval", False),
        "temperature": options.get("temperature", 0),
        "seed": 42,
    }
    for field, value in settings.items():
        if measured.get(field) != value or (
            type(value) is bool and type(measured.get(field)) is not bool
        ):
            raise ValueError("Used provider setting mismatch: " + field)
    for field in ("top_p", "top_k"):
        if measured.get(field) != options.get(field):
            raise ValueError("Used sampling setting mismatch: " + field)
    if sql_only and measured.get("protocol") != "sql_only":
        raise ValueError("SQL-only protocol identity missing")
    return True


def aggregate(runs):
    metrics = [entry["run"]["metrics"] for entry in runs]
    seconds = [row.get("seconds") for row in metrics]
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
        for value in seconds
    ):
        raise ValueError("Invalid recorded run latency")
    counters = {
        field: sum(_integer(row, field, 0) for row in metrics)
        for field in (
            "input_tokens",
            "output_tokens",
            "usage_unavailable_calls",
            "embedding_input_tokens",
            "embedding_calls",
            "embedding_usage_unavailable_calls",
            "tool_calls",
            "tool_errors",
            "repairs",
        )
    }
    errors = Counter()
    for entry in runs:
        run = entry["run"]
        if run["status"] != "completed":
            error = run.get("error")
            errors[
                error
                if isinstance(error, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,79}", error)
                else "UNCLASSIFIED_" + run["status"].upper()
            ] += 1
    statuses = dict(Counter(entry["run"]["status"] for entry in runs))
    return {
        "saved_outcomes": len(runs),
        "run_statuses": statuses,
        "failed_runs": statuses.get("failed", 0),
        "abstained_runs": statuses.get("abstained", 0),
        **counters,
        "total_inference_tokens": counters["input_tokens"]
        + counters["output_tokens"]
        + counters["embedding_input_tokens"],
        "reported_run_seconds": round(sum(seconds), 3),
        "median_seconds": statistics.median(seconds) if seconds else None,
        "p95_seconds": sorted(seconds)[max(0, math.ceil(len(seconds) * 0.95) - 1)]
        if seconds
        else None,
        "error_codes": dict(sorted(errors.items())),
    }


def compare_score(saved, scored, ids):
    """Compare every outcome, not only a potentially misleading aggregate count."""
    for score in (saved, scored):
        if (
            score.get("valid_evaluation") is not True
            or score.get("source_databases_unchanged") is not True
            or score.get("questions") != len(ids)
            or score.get("submitted_predictions") != len(ids)
            or [row.get("question_id") for row in score.get("results", [])] != ids
            or any(type(row.get("correct")) is not bool for row in score["results"])
        ):
            raise ValueError("Incomplete or invalid strict-EX outcome set")
    for field in (
        "dataset",
        "revision",
        "evaluation",
        "evaluator_revision",
        "correct",
        "execution_accuracy",
        "outcomes",
        "breakdown",
    ):
        if saved.get(field) != scored.get(field):
            raise ValueError("Independent strict-EX aggregate differs: " + field)
    fields = (
        "question_id",
        "database_id",
        "difficulty",
        "status",
        "correct",
        "reference_rows",
        "reference_nonempty",
        "error_type",
    )
    if [[row.get(field) for field in fields] for row in saved["results"]] != [
        [row.get(field) for field in fields] for row in scored["results"]
    ]:
        raise ValueError("Independent strict-EX per-ID outcomes differ")


def audit(directory, snapshot, root):
    directory, snapshot, root = Path(directory), Path(snapshot), Path(root)
    audit_source_sha = sha256(Path(__file__))
    experiment_path = directory / "experiment.json"
    experiment = read_json(experiment_path)
    plan = read_json(directory / "plan.json")
    if {key: experiment.get(key) for key in plan} != plan:
        raise ValueError("Experiment differs from its original prepared plan")
    continue_unknown = continuation_policy(experiment, plan)
    verify_fingerprint(experiment["source_fingerprint"], snapshot)
    stage = (
        "holdout"
        if "manifest" in experiment
        else "verified"
        if "protocol" in experiment
        else "protocol"
    )
    runner = load_runner(snapshot, stage)
    selection = experiment["selection"]
    parent_selection = read_json(snapshot / "benchmarks/bird-qwen3-sample100.json")
    history_checks = None
    if stage == "holdout":
        validate_holdout_profiles(experiment, runner)
        expected_selection, history_checks = holdout_selection(
            experiment, runner, snapshot, root, parent_selection
        )
    else:
        helper = runner.helpers if stage == "verified" else runner
        expected_selection = helper.prepare_selection(
            root,
            snapshot / "benchmarks/bird-qwen3-sample100.json",
            count=selection["count"],
            seed=selection["seed"],
        )
    if selection != expected_selection:
        raise ValueError("Selection differs from original deterministic IDs")
    ids = selection["question_ids"]
    dataset = BirdDataset(root)
    rows = selected_rows(dataset, ids, None)
    if [row["question_id"] for row in rows] != ids:
        raise ValueError("Selection is not exact original source order")
    paths = {row["db_id"]: dataset.database_path(row["db_id"]) for row in rows}
    database_hashes = {name: sha256(path) for name, path in paths.items()}
    catalog_provenance = {name: PublishedCatalog.from_bird(root, name).provenance for name in paths}
    identity = experiment["model_metadata"]
    if (
        identity.get("preflight_verified") is not True
        or identity.get("remote") is not False
        or identity.get("model") != experiment["model"]
        or identity.get("num_ctx") != experiment["num_ctx"]
        or not re.fullmatch(r"[0-9a-f]{64}", identity.get("model_digest", ""))
    ):
        raise ValueError("Invalid frozen local model identity")
    arms, complete, artifacts = (
        {},
        {},
        {"experiment.json": sha256(experiment_path), "plan.json": sha256(directory / "plan.json")},
    )
    for name in runner.ARMS:
        report, checkpoint = (runner.saved if stage == "holdout" else runner.validate_saved)(
            directory, experiment, name
        )
        if checkpoint is None:
            arms[name] = {
                "state": "not_started",
                "saved_outcomes": 0,
                "correct": None,
                "strict_ex": None,
            }
            continue
        configuration = checkpoint["configuration"]
        continuation_policy(experiment, plan, configuration)
        verify_fingerprint(configuration["solver_code"], snapshot, solver=True)
        runtime = configuration["solver_code"].get("runtime")
        if runtime is not None and runtime != _solver_fingerprint()["runtime"]:
            raise ValueError("Audit runtime/dependency versions differ from the frozen solver")
        if configuration.get("extension_code") is not None:
            verify_fingerprint(configuration["extension_code"], snapshot, solver=True)
        if (
            configuration.get("dataset") != dataset.lock["dataset"]
            or configuration.get("revision") != dataset.lock["revision"]
            or configuration.get("dataset_lock_sha256") != digest(dataset.lock)
            or configuration.get("database_sha256") != database_hashes
            or configuration.get("catalog_provenance") != catalog_provenance
        ):
            raise ValueError("Recorded dataset, database or catalog hashes differ")
        runs = _load_checkpoint(directory / (name + ".partial.json"), configuration, rows)
        profile = configuration["run_metadata"]["experiment_profile"]
        for entry in runs:
            metrics = entry["run"]["metrics"]
            if (
                metrics.get("usage_unavailable_calls", 0)
                or metrics.get("embedding_usage_unavailable_calls", 0)
            ) and entry.get("sql") is not None:
                raise ValueError("Unknown-usage question must not submit a prediction")
        used = sum(
            validate_provider(
                entry["run"],
                configuration,
                profile,
                identity,
                allow_unknown=report is None or continue_unknown,
            )
            for entry in runs
        )
        operations = aggregate(runs)
        artifacts[name + ".partial.json"] = sha256(directory / (name + ".partial.json"))
        arms[name] = {
            "state": "complete" if report else "partial",
            "quality_complete": report is not None,
            "configuration_sha256": digest(configuration),
            "configuration": configuration,
            "model_used_runs": used,
            **operations,
            "correct": None,
            "strict_ex": None,
            "recorded_usage_is_lower_bound": bool(
                operations["usage_unavailable_calls"]
                or operations["embedding_usage_unavailable_calls"]
            ),
            "inference_usage_complete": not bool(
                operations["usage_unavailable_calls"]
                or operations["embedding_usage_unavailable_calls"]
            ),
        }
        if report is None:
            continue
        scored = score_predictions(runs, root, question_ids=ids)
        compare_score(report["scores"], scored, ids)
        for field in (
            "reported_run_seconds",
            "median_seconds",
            "p95_seconds",
            "usage_unavailable_calls",
            "embedding_input_tokens",
            "embedding_calls",
            "embedding_usage_unavailable_calls",
            "total_inference_tokens",
            "tool_calls",
            "tool_errors",
            "repairs",
            "run_statuses",
            "failed_runs",
            "abstained_runs",
        ):
            if report["operations"].get(field) != operations[field]:
                raise ValueError("Saved operations differ from summed run counters: " + field)
        for saved, calculated in (
            ("reported_input_tokens", "input_tokens"),
            ("reported_output_tokens", "output_tokens"),
        ):
            if report["operations"].get(saved) != operations[calculated]:
                raise ValueError("Saved token totals differ from summed run counters")
        if (
            report["operations"].get("inference_usage_complete")
            is not arms[name]["inference_usage_complete"]
        ):
            raise ValueError(
                "Saved inference usage completeness differs from recorded unknown calls"
            )
        arms[name].update(
            correct=scored["correct"],
            strict_ex=scored["execution_accuracy"],
            scored_questions=len(ids),
            strict_outcomes=scored["outcomes"],
            score_outcomes=[
                {key: row[key] for key in ("question_id", "database_id", "status", "correct")}
                for row in scored["results"]
            ],
        )
        complete[name] = scored
        artifacts[name + ".json"] = sha256(directory / (name + ".json"))
    if any(sha256(path) != database_hashes[name] for name, path in paths.items()):
        raise ValueError("Database changed during independent scoring")
    verify_fingerprint(experiment["source_fingerprint"], snapshot)
    if sha256(Path(__file__)) != audit_source_sha:
        raise ValueError("Audit source changed while re-scoring")
    if any(sha256(directory / name) != value for name, value in artifacts.items()):
        raise ValueError("Experiment artifacts changed during audit")
    paired = {}
    for left, right in itertools.combinations(complete, 2):
        first, second = complete[left], complete[right]
        counts = Counter(
            "both_correct"
            if a["correct"] and b["correct"]
            else "left_only_correct"
            if a["correct"]
            else "right_only_correct"
            if b["correct"]
            else "both_incorrect"
            for a, b in zip(first["results"], second["results"], strict=True)
        )
        paired[left + "__" + right] = {
            "questions": len(ids),
            **{
                key: counts[key]
                for key in (
                    "both_correct",
                    "left_only_correct",
                    "right_only_correct",
                    "both_incorrect",
                )
            },
            "right_minus_left_percentage_points": 100
            * (second["execution_accuracy"] - first["execution_accuracy"]),
        }
    global_usage = {
        field: sum(arm.get(field, 0) for arm in arms.values())
        for field in (
            "input_tokens",
            "output_tokens",
            "embedding_input_tokens",
            "total_inference_tokens",
            "usage_unavailable_calls",
            "embedding_usage_unavailable_calls",
            "reported_run_seconds",
        )
    }
    return {
        "audit": "offline-independent-sql-experiment-v2",
        "stage": stage,
        "model_calls": 0,
        "dataset": dataset.lock["dataset"],
        "revision": dataset.lock["revision"],
        "selection": selection,
        "selection_sha256": digest(selection),
        "source_fingerprint": experiment["source_fingerprint"],
        "artifact_sha256": artifacts,
        "audit_script_sha256": audit_source_sha,
        "scorer_sha256": sha256(
            Path(__import__("dcma.nlq.evaluation", fromlist=["__file__"]).__file__)
        ),
        "audit_runtime": _solver_fingerprint()["runtime"],
        "model_metadata": identity,
        "database_sha256": database_hashes,
        "catalog_provenance": catalog_provenance,
        "arms": arms,
        "paired": paired,
        "all_arms_complete": len(complete) == len(runner.ARMS),
        "all_quality_complete": len(complete) == len(runner.ARMS),
        "continue_on_unknown_usage": continue_unknown,
        "inference_usage_complete": not any(
            arm.get("recorded_usage_is_lower_bound", False) for arm in arms.values()
        ),
        "recorded_usage_is_lower_bound": any(
            arm.get("recorded_usage_is_lower_bound", False) for arm in arms.values()
        ),
        "global_recorded_usage": global_usage,
        "excluded_question_ids": experiment["manifest"]["excluded_question_ids"]
        if stage == "holdout"
        else parent_selection.get("excluded_question_ids", []),
        "history_source_validation": history_checks,
        "selection_scope": {
            "parent_count": 24 if stage == "holdout" else parent_selection["count"],
            "selected_count": len(ids),
            "parent_ids_not_selected": (
                24 if stage == "holdout" else len(parent_selection["question_ids"])
            )
            - len(ids),
        },
        "limitations": [
            "Public development project-holdout selected against recorded history; pretraining and unrecorded exposure remain unknown; not an official blind test."
            if stage == "holdout"
            else "Public development selection with prior project exposure; not unseen performance or an official leaderboard score.",
            "Strict result-set EX ignores row order and duplicate rows; one database snapshot cannot prove semantic equivalence.",
            "Partial arms retain status/token counts but have no accuracy and are excluded from paired comparisons.",
            "Explicit continue-on-unknown-usage allows only later questions to proceed: timed-out questions remain failed/missing predictions and count incorrect in a completed quality denominator. Complete quality does not imply complete resource accounting; token totals remain lower bounds when usage is unknown.",
            "Recorded latency includes sequential cache, load and thermal effects; output tokens include thinking when enabled.",
            "Unsaved interrupted requests may have consumed unreported resources; no claim of total daemon cost or instantaneous cancellation.",
            "Local model API fee is zero; hardware, electricity and runtime costs were not measured.",
            "SQL-only typed plans are syntactically derived metadata, not independently declared business intent.",
            "Historical mutable checkpoints/jobstores can append after exposure selection; their frozen manifest hashes are historical evidence, not claims that current bytes remain identical. Unrecorded external exposure and pretraining contamination remain unknown.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error("Audit output exists; select a new create-only path")
    try:
        result = audit(args.directory, args.snapshot, args.root)
        publish(result, args.output)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(
        canonical(
            {
                "audit": result["audit"],
                "all_arms_complete": result["all_arms_complete"],
                "model_calls": 0,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
