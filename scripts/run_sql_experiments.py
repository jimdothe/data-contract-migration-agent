"""Opt-in, bounded Qwen protocol/thinking pilot on original public-dev IDs.

Preparation selects metadata only; no questions, SQL, labels or outcomes affect
selection. Four single-pass grounded arms isolate output protocol and thinking.
Every arm uses the same published metadata, question IDs and resource caps.
Checkpoints preserve failures; immutable final reports are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import math
import multiprocessing as mp
import os
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from dcma.nlq.agent import Budget
from dcma.nlq.dataset import DEFAULT_ROOT, read_lock, sha256
from dcma.nlq.evaluation import run_benchmark
from dcma.nlq.providers import ollama_model_metadata, validate_ollama_host
from dcma.nlq.sql_provider import (
    SQLOnlyOllamaProvider,
    VerifiedStructuredOllamaProvider,
    verify_identity,
)

ARMS = ("direct_off", "direct_on", "structured_grounded_off", "structured_grounded_on")


class ExperimentDeadline(RuntimeError):
    """Stop before starting a question that cannot fit the suite wall allowance."""


def canonical(value):
    return json.dumps(
        value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )


def read_json(path: Path, maximum=128 * 1024**2):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("Expected a bounded regular experiment JSON file")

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
        parse_constant=lambda _value: (_ for _ in ()).throw(ValueError("Nonfinite JSON")),
    )


def publish(value, path: Path):
    """Atomic create-only publication, including if another runner races us."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=".experiment-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w") as stream:
            stream.write(canonical(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    if (
        Path(inspect.getfile(SQLOnlyOllamaProvider)).resolve()
        != root / "src/dcma/nlq/sql_provider.py"
        or Path(inspect.getfile(run_benchmark)).resolve() != root / "src/dcma/nlq/evaluation.py"
    ):
        raise ValueError(
            "Imported solver does not belong to this experiment checkout; set PYTHONPATH=src"
        )
    names = [
        "scripts/run_sql_experiments.py",
        "src/dcma/nlq/sql_provider.py",
        "src/dcma/nlq/agent.py",
        "src/dcma/nlq/providers.py",
        "src/dcma/nlq/workflow.py",
        "src/dcma/nlq/evaluation.py",
        "src/dcma/nlq/database.py",
        "src/dcma/nlq/grounding.py",
        "src/dcma/nlq/token_accounting.py",
        "src/dcma/nlq/dataset.py",
        "src/dcma/nlq/contracts.py",
        "src/dcma/nlq/verified.py",
        "src/dcma/nlq/semantics.py",
        "pyproject.toml",
        "uv.lock",
    ]
    files = {name: sha256(root / name) for name in names}
    return {"files": files, "sha256": hashlib.sha256(canonical(files).encode()).hexdigest()}


def prepare_selection(root: Path, manifest: Path, *, count=12, seed=42):
    """Project only ID/database metadata from integrity-checked original annotations."""
    lock = read_lock()
    source = read_json(manifest, 131072)
    if (
        not isinstance(source, dict)
        or source.get("dataset") != lock["dataset"]
        or source.get("revision") != lock["revision"]
        or source.get("annotation_sha256") != lock["files"]["data/mini_dev_sqlite.jsonl"]
    ):
        raise ValueError("Original selection manifest belongs to a different dataset release")
    ids = source.get("question_ids")
    if (
        not isinstance(ids, list)
        or len(ids) != 100
        or source.get("count") != 100
        or any(type(item) is not int or not 0 <= item < 500 for item in ids)
        or len(set(ids)) != 100
        or set(ids) & set(source.get("excluded_question_ids", []))
    ):
        raise ValueError("Expected the frozen unique original100 selection")
    if type(count) is not int or not 1 <= count <= 100 or type(seed) is not int:
        raise ValueError("Pilot count and seed must be bounded integers")
    annotations = Path(root) / "upstream/data/mini_dev_sqlite.jsonl"
    if (
        annotations.is_symlink()
        or not annotations.is_file()
        or annotations.stat().st_size > 16 * 1024**2
    ):
        raise ValueError("Expected the existing bounded original annotation file")
    snapshot = annotations.read_bytes()
    if hashlib.sha256(snapshot).hexdigest() != source["annotation_sha256"]:
        raise ValueError("Original annotation integrity failure")
    # JSON necessarily decodes the published line; only these two metadata keys
    # escape the decoder. No question/evidence/SQL/difficulty/outcome is accessed.
    project = lambda pairs: {key: value for key, value in pairs if key in {"question_id", "db_id"}}
    metadata = [
        json.loads(line, object_pairs_hook=project)
        for line in snapshot.splitlines()
        if line.strip()
    ]
    if (
        len(metadata) != 500
        or [row.get("question_id") for row in metadata] != list(range(500))
        or any(
            not isinstance(row.get("db_id"), str)
            or row["db_id"] not in lock["database_source"]["images"]
            for row in metadata
        )
    ):
        raise ValueError("Expected pinned ordered original ID/database metadata")
    groups = defaultdict(list)
    for row in metadata:
        if row["question_id"] in ids:
            groups[row["db_id"]].append(row["question_id"])
    if count < len(groups):
        raise ValueError("Pilot count must retain at least one ID per selected database")
    if dict(
        sorted(Counter(row["db_id"] for row in metadata if row["question_id"] in ids).items())
    ) != source.get("database_counts"):
        raise ValueError("Original selection database counts do not match metadata")
    # One guaranteed ID/database, then Hamilton allocation of remaining slots
    # proportional to each database's remaining eligible IDs.
    available = {name: len(group) - 1 for name, group in groups.items()}
    remaining = count - len(groups)
    total = sum(available.values())
    quotas = {
        name: 1 + (remaining * size // total if total else 0) for name, size in available.items()
    }
    order = sorted(
        groups, key=lambda name: (-(remaining * available[name] % total) if total else 0, name)
    )
    for name in order[: count - sum(quotas.values())]:
        quotas[name] += 1
    selected = set()
    for name, group in groups.items():
        ranked = sorted(
            group,
            key=lambda identifier: (
                hashlib.sha256(
                    f"dcma-sql-protocol-pilot-v1:{seed}:{name}:{identifier}".encode()
                ).digest(),
                identifier,
            ),
        )
        selected.update(ranked[: quotas[name]])
    return {
        "dataset": lock["dataset"],
        "revision": lock["revision"],
        "annotation_sha256": source["annotation_sha256"],
        "parent_selection_sha256": sha256(manifest),
        "parent_count": 100,
        "count": count,
        "seed": seed,
        "question_ids": [row["question_id"] for row in metadata if row["question_id"] in selected],
        "database_counts": dict(sorted(quotas.items())),
        "method": "ID/database-only; minimum1/database then Hamilton over remaining eligible IDs; SHA256(seed,database_id,question_id) rank; original source order",
        "exposure": "Subset of already inspected/tuned public development100; not unseen, blind, or an official leaderboard score",
    }


def arm_profile(name):
    if name not in ARMS:
        raise ValueError("Unknown experiment arm")
    return {
        "arm": name,
        "protocol": "sql_only" if name.startswith("direct_") else "native_decision_json",
        "think": name.endswith("_on"),
        "strategy": "single_pass",
        "workflow": "grounded",
        "grounding": "published",
        "plan_origin": "syntactically_derived_sql_ast_not_model_intent"
        if name.startswith("direct_")
        else "model_declared_not_semantically_verified",
    }


def validate_recorded_run(
    record, configuration, *, allow_unknown=False, allow_integrity_failure=False
):
    """Validate an injected provider's actual run, not merely the frozen label.

    SQL-only generation truthfully has no native plan/tool-action grammar. Its
    wrapper still derives a typed plan; that is not a reason to rewrite the
    measured provider settings. Unknown usage can be retained as a failed
    prediction under an explicit suite policy, never as a completed answer.
    Integrity failures may be retained only in unscored partial checkpoints.
    """

    def finite_number(value):
        try:
            return (
                not isinstance(value, bool)
                and isinstance(value, (int, float))
                and math.isfinite(value)
            )
        except OverflowError:
            return False

    if not isinstance(record, dict) or not isinstance(configuration, dict):
        raise ValueError("Invalid recorded run or configuration")  # noqa: TRY004 - corrupt saved evidence
    run = record.get("run", record)
    if not isinstance(run, dict) or run.get("status") not in {"completed", "failed", "abstained"}:
        raise ValueError("Invalid recorded run status")
    metrics = run.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("Missing recorded run metrics")  # noqa: TRY004 - corrupt saved evidence
    for field, expected in (
        ("workflow", configuration.get("workflow")),
        ("strategy", configuration.get("strategy")),
        ("model", configuration.get("model")),
        ("provider", configuration.get("provider_name")),
    ):
        if not isinstance(expected, str) or metrics.get(field) != expected:
            raise ValueError("Recorded workflow/provider differs from frozen configuration")
    if configuration.get("provider_name") != "ollama":
        raise ValueError("Experiment evidence requires the frozen local provider")
    if configuration["workflow"] == "verified" and metrics.get(
        "verification_options"
    ) != configuration.get("verification_options"):
        raise ValueError("Recorded verification settings differ from frozen configuration")
    counts = {}
    for field in (
        "input_tokens",
        "output_tokens",
        "usage_unavailable_calls",
        "turns",
        "tool_calls",
        "tool_errors",
        "repairs",
        "embedding_input_tokens",
        "embedding_calls",
        "embedding_usage_unavailable_calls",
    ):
        value = metrics.get(field, 0) if field.startswith("embedding_") else metrics.get(field)
        if type(value) is not int or value < 0:
            raise ValueError("Recorded usage/counters must be nonnegative integers")
        counts[field] = value
    seconds = metrics.get("seconds")
    if not finite_number(seconds) or seconds < 0:
        raise ValueError("Recorded latency must be finite and nonnegative")
    measured = metrics.get("provider_metadata")
    options = configuration.get("provider_options")
    frozen = configuration.get("run_metadata")
    if not all(isinstance(item, dict) for item in (measured, options, frozen)):
        raise ValueError("Missing frozen or measured provider identity")
    profile = frozen.get("experiment_profile")
    protocol = profile.get("protocol") if isinstance(profile, dict) else None
    if protocol not in {"sql_only", "decision", "native_decision_json"}:
        raise ValueError("Unknown frozen generation protocol")
    for field, expected in (
        ("provider", "ollama"),
        ("model", configuration["model"]),
        ("seed", 42),
        ("keep_alive", "10m"),
        ("token_accounting", "observed_prompt_prefix_with_utf8_suffix_bound"),
    ):
        if measured.get(field) != expected or (
            field == "seed" and type(measured.get(field)) is not int
        ):
            raise ValueError("Recorded provider settings differ from frozen configuration")
    if type(measured.get("num_ctx")) is not int or measured["num_ctx"] != options.get("num_ctx"):
        raise ValueError("Recorded context differs from frozen configuration")
    for field, expected in (
        ("think", options.get("think", False)),
        ("require_plan", False if protocol == "sql_only" else options.get("require_plan", False)),
        (
            "allow_retrieval",
            False if protocol == "sql_only" else options.get("allow_retrieval", False),
        ),
    ):
        if type(measured.get(field)) is not bool or measured[field] != expected:
            raise ValueError("Recorded native grammar/thinking settings differ")
    for field, expected in (
        ("temperature", options.get("temperature", 0)),
        ("top_p", options.get("top_p")),
        ("top_k", options.get("top_k")),
    ):
        value = measured.get(field)
        if (
            value != expected
            or isinstance(value, bool)
            or (value is not None and not finite_number(value))
        ):
            raise ValueError("Recorded sampling settings differ from frozen configuration")
    if protocol == "sql_only" and (
        measured.get("protocol") != "sql_only"
        or measured.get("plan_origin") != "syntactically_derived_sql_ast_not_model_intent"
    ):
        raise ValueError("Recorded SQL-only provenance is missing")
    if protocol != "sql_only" and measured.get("protocol") == "sql_only":
        raise ValueError("Recorded native protocol differs from frozen configuration")
    unknown = counts["usage_unavailable_calls"] + counts["embedding_usage_unavailable_calls"]
    integrity = measured.get("integrity_failed", False)
    if type(integrity) is not bool:
        raise ValueError("Recorded provider integrity flag is invalid")
    if unknown and (not allow_unknown or run["status"] != "failed"):
        raise ValueError("Unknown usage/provider integrity failure cannot be scored or resumed")
    if integrity and (not allow_integrity_failure or run["status"] != "failed"):
        raise ValueError("Provider integrity failure cannot be scored or resumed")
    if (unknown or integrity) and (run.get("sql") is not None or run.get("execution") is not None):
        raise ValueError("Unknown-usage/identity failure must not retain an answer")
    consumed = counts["input_tokens"] + counts["output_tokens"] + counts["embedding_input_tokens"]
    if measured.get("preflight_verified") is True:
        if type(measured.get("native_context_length")) is not int:
            raise ValueError("Recorded native context length is invalid")
        try:
            verify_identity(measured, frozen)
        except RuntimeError:
            raise ValueError("Recorded model identity differs from frozen attestation") from None
    elif (
        measured.get("preflight_verified") is not False
        or run["status"] != "failed"
        or consumed
        or unknown
    ):
        raise ValueError("Recorded consumed inference lacks frozen model attestation")
    # Failed calls can honestly record an overrun; preserve their consumed usage
    # rather than deleting it. A completed answer must fit the declared caps.
    if run["status"] == "completed":
        budget = Budget(**configuration["budget"])
        if (
            consumed > budget.max_tokens
            or counts["turns"] > budget.max_turns
            or counts["tool_calls"] > budget.max_tool_calls
            or counts["repairs"] > budget.max_repairs
        ):
            raise ValueError("Completed run exceeds frozen resource caps")


def ensure_resumable(checkpoint, *, allow_unknown=False):
    """Saved failures never retry; continuation after unknown usage is opt-in."""
    if checkpoint is None:
        return
    for record in checkpoint["runs"]:
        metrics = record["run"]["metrics"]
        if (
            not allow_unknown
            and (
                metrics["usage_unavailable_calls"]
                or metrics.get("embedding_usage_unavailable_calls", 0)
            )
        ) or metrics["provider_metadata"].get("integrity_failed", False):
            raise ValueError("Partial arm has unknown usage or identity; retain it without retry")


def make_factory(profile, experiment, *, host, deadline):
    """Only called after explicit model consent; no retries or hidden downloads."""

    previous = None

    def factory():
        nonlocal previous
        if previous is not None and (previous.usage_unavailable_calls or previous.integrity_failed):
            raise RuntimeError("Prior model usage or identity is unverified; stop the arm")
        if source_fingerprint() != experiment["source_fingerprint"]:
            raise RuntimeError("Experiment source changed after freezing")
        if deadline - time.monotonic() < experiment["budget"]["max_seconds"] + 5:
            raise ExperimentDeadline("Insufficient suite wall allowance for a full next question")
        cls = (
            SQLOnlyOllamaProvider
            if profile["protocol"] == "sql_only"
            else VerifiedStructuredOllamaProvider
        )
        previous = cls(
            experiment["model"],
            host=host,
            num_ctx=experiment["num_ctx"],
            think=profile["think"],
            require_plan=profile["protocol"] != "sql_only",
            expected_metadata=experiment["model_metadata"],
        )
        return previous

    return factory


def run_arm(name, experiment, *, root, directory, host, deadline, resume=False):
    """Use the existing scorer/checkpointer; injected identity checks are explicit."""
    final_path = directory / (name + ".json")
    if final_path.exists() or final_path.is_symlink():
        raise FileExistsError("Final arm report already exists; never rerun or overwrite it")
    profile = arm_profile(name)
    checkpoint = directory / (name + ".partial.json")
    result = run_benchmark(
        root,
        strategy="single_pass",
        workflow="grounded",
        grounding="published",
        provider_name="ollama",
        model=experiment["model"],
        question_ids=experiment["selection"]["question_ids"],
        budget=Budget(**experiment["budget"]),
        provider_factory=make_factory(profile, experiment, host=host, deadline=deadline),
        provider_options={
            "ollama_host": host,
            "num_ctx": experiment["num_ctx"],
            "think": profile["think"],
            "require_plan": True,
            "temperature": 0,
        },
        checkpoint=checkpoint,
        resume=resume and checkpoint.exists(),
        preview_rows=20,
        preview_bytes=8192,
        run_metadata={
            **experiment["model_metadata"],
            "experiment": "sql-protocol-thinking-pilot-v1",
            "experiment_profile": profile,
            "source_fingerprint": experiment["source_fingerprint"],
            "selection_sha256": hashlib.sha256(
                canonical(experiment["selection"]).encode()
            ).hexdigest(),
            "provider_factory_identity_validation": "Explicit adapter preflight against frozen model identity; evaluator native-factory checks bypassed",
        },
    )
    if source_fingerprint() != experiment["source_fingerprint"]:
        raise RuntimeError("Experiment source changed during measurement")
    if result["scores"].get("valid_evaluation") is not True:
        raise RuntimeError("Evaluation is invalid; preserve checkpoint and investigate")
    if result.get("operations", {}).get("inference_usage_complete") is False:
        raise RuntimeError("Model usage is incomplete; preserve checkpoint and investigate")
    for record in result["runs"]:
        validate_recorded_run(record, result["configuration"])
    publish(result, final_path)
    return result


def _arm_worker(name, experiment, root, directory, host, deadline, resume, pipe):
    try:
        run_arm(
            name,
            experiment,
            root=Path(root),
            directory=Path(directory),
            host=host,
            deadline=deadline,
            resume=resume,
        )
        pipe.send({"arm": name, "state": "complete"})
    except ExperimentDeadline:
        pipe.send({"arm": name, "state": "wall_budget_before_next_question"})
    except Exception as exc:  # noqa: BLE001 - child reports no raw model/database/host errors.
        pipe.send({"arm": name, "state": "failed", "error_type": type(exc).__name__})
    finally:
        pipe.close()


def validate_saved_configuration(configuration, experiment, name):
    expected = {
        "question_ids": experiment["selection"]["question_ids"],
        "model": experiment["model"],
        "provider_name": "ollama",
        "strategy": "single_pass",
        "workflow": "grounded",
        "grounding": "published",
        "budget": experiment["budget"],
        "preview_rows": 20,
        "preview_bytes": 8192,
        "metadata_bytes": 65536,
        "provider_options": {
            "ollama_host": experiment["host"],
            "num_ctx": experiment["num_ctx"],
            "think": arm_profile(name)["think"],
            "require_plan": True,
            "temperature": 0,
        },
    }
    metadata = configuration.get("run_metadata", {})
    if (
        any(configuration.get(key) != value for key, value in expected.items())
        or metadata.get("source_fingerprint") != experiment["source_fingerprint"]
        or metadata.get("experiment_profile") != arm_profile(name)
        or metadata.get("selection_sha256")
        != hashlib.sha256(canonical(experiment["selection"]).encode()).hexdigest()
    ):
        raise ValueError("Saved configuration differs from the frozen experiment")
    verify_identity(metadata, experiment["model_metadata"])


def validate_saved(directory: Path, experiment: dict, name):
    """Validate reusable artifacts without model/network calls or score rewriting."""
    final, partial = directory / (name + ".json"), directory / (name + ".partial.json")
    checkpoint = read_json(partial) if partial.exists() else None
    selected = experiment["selection"]["question_ids"]
    if checkpoint is not None:
        validate_saved_configuration(checkpoint["configuration"], experiment, name)
        if (
            checkpoint.get("checkpoint_version") != 1
            or [row["question_id"] for row in checkpoint["runs"]]
            != selected[: len(checkpoint["runs"])]
        ):
            raise ValueError("Checkpoint is not the saved original selection prefix")
        for record in checkpoint["runs"]:
            validate_recorded_run(
                record,
                checkpoint["configuration"],
                allow_unknown=True,
                allow_integrity_failure=True,
            )
    if not final.exists():
        return None, checkpoint
    if checkpoint is None:
        raise ValueError("Final arm report has no original checkpoint")
    report = read_json(final)
    validate_saved_configuration(report["configuration"], experiment, name)
    for record in report["runs"]:
        validate_recorded_run(record, report["configuration"])
    if (
        report["configuration"] != checkpoint["configuration"]
        or report["runs"] != checkpoint["runs"]
        or len(report["runs"]) != len(selected)
    ):
        raise ValueError("Final arm report differs from its complete original checkpoint")
    scores = report["scores"]
    results = scores["results"]
    if (
        scores.get("valid_evaluation") is not True
        or scores.get("source_databases_unchanged") is not True
        or scores.get("questions") != len(selected)
        or scores.get("submitted_predictions") != len(selected)
        or [row["question_id"] for row in results] != selected
        or any(type(row.get("correct")) is not bool for row in results)
    ):
        raise ValueError("Saved strict-EX score is invalid or incomplete")
    correct = sum(row["correct"] is True for row in results)
    if (
        type(scores.get("correct")) is not int
        or scores["correct"] != correct
        or scores.get("execution_accuracy") != correct / len(selected)
        or scores.get("outcomes") != dict(Counter(row["status"] for row in results))
    ):
        raise ValueError("Saved strict-EX score counts are inconsistent")
    return report, checkpoint


def summarize(directory: Path, experiment: dict, states=None):
    """No winner from incomplete arms; preserve paired counts and resource limits."""
    reports, arms = {}, {}
    for name in ARMS:
        report, checkpoint = validate_saved(directory, experiment, name)
        runs = report["runs"] if report else checkpoint["runs"] if checkpoint else []
        metrics = [entry["run"]["metrics"] for entry in runs]
        if report is not None:
            reports[name] = report
            arms[name] = {
                "state": "complete",
                "questions": report["scores"]["questions"],
                "correct": report["scores"]["correct"],
                "strict_ex": report["scores"]["execution_accuracy"],
                "valid_evaluation": report["scores"]["valid_evaluation"],
                "outcomes": report["scores"]["outcomes"],
                "input_tokens": sum(item.get("input_tokens", 0) for item in metrics),
                "output_tokens_including_thinking": sum(
                    item.get("output_tokens", 0) for item in metrics
                ),
                "usage_unavailable_calls": sum(
                    item.get("usage_unavailable_calls", 0) for item in metrics
                ),
                "median_seconds": statistics.median(item["seconds"] for item in metrics)
                if metrics
                else None,
                "reported_total_seconds": sum(item.get("seconds", 0) for item in metrics),
            }
        else:
            arms[name] = {
                "state": (states or {}).get(name, "partial" if checkpoint else "not_started"),
                "saved_outcomes": len(checkpoint["runs"]) if checkpoint else 0,
                "accuracy": None,
                "recorded_usage_lower_bound": {
                    field: sum(row.get(field, 0) for row in metrics)
                    for field in ("input_tokens", "output_tokens", "usage_unavailable_calls")
                },
            }
    paired = {}
    for left, right in (
        (ARMS[0], ARMS[1]),
        (ARMS[2], ARMS[3]),
        (ARMS[0], ARMS[2]),
        (ARMS[1], ARMS[3]),
    ):
        if left not in reports or right not in reports:
            continue
        first = {row["question_id"]: row for row in reports[left]["scores"]["results"]}
        second = {row["question_id"]: row for row in reports[right]["scores"]["results"]}
        shared = sorted(set(first) & set(second))
        paired[left + "__" + right] = {
            "paired_questions": len(shared),
            "both_correct": sum(
                first[i]["correct"] is True and second[i]["correct"] is True for i in shared
            ),
            "left_only_correct": sum(
                first[i]["correct"] is True and second[i]["correct"] is False for i in shared
            ),
            "right_only_correct": sum(
                first[i]["correct"] is False and second[i]["correct"] is True for i in shared
            ),
            "both_incorrect": sum(
                first[i]["correct"] is False and second[i]["correct"] is False for i in shared
            ),
        }
    return {
        "experiment": "sql-protocol-thinking-pilot-v1",
        "selection": experiment["selection"],
        "arms": arms,
        "paired": paired,
        "all_arms_complete": len(reports) == len(ARMS),
        "winner": None,
        "limitations": [
            "Small exposed/tuned public-dev pilot, not unseen generalization or official accuracy",
            "SQL-only plans are AST-derived adapter metadata, not independent intent verification",
            "All arms single-pass with identical published schema/preview caps; no exploration or repair turns",
            "Thinking shares the output-token cap; extra thinking can truncate final SQL",
            "Sequential non-cache-controlled arm order; cold loads and thermal state confound latency",
            "Output token totals include provider-reported thinking; no separate thinking-token count is asserted",
            "Interrupted unsaved requests may have consumed unreported tokens and may retry on resume; saved failures never retry",
            "Wall cap bounds this client invocation; disconnected local-daemon work may not stop instantly",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--selection", type=Path, default=Path("benchmarks/bird-qwen3-sample100.json")
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pilot-count", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    parser.add_argument("--num-ctx", type=int, default=40960)
    parser.add_argument("--wall-seconds", type=float, default=2700)
    parser.add_argument("--request-seconds", type=float, default=90)
    parser.add_argument("--question-seconds", type=float, default=180)
    parser.add_argument("--max-output-tokens", type=int, default=2400)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if not args.prepare_only and not args.allow_model_calls:
        parser.error("Pass --prepare-only or explicitly authorize --allow-model-calls")
    started = time.monotonic()
    try:
        if not math.isfinite(args.wall_seconds) or not 1 <= args.wall_seconds <= 7200:
            raise ValueError("Suite wall allowance must be in [1,7200] seconds")
        if args.model != "qwen3:8b":
            raise ValueError("This authorized pilot supports qwen3:8b only; no model downloads")
        host = validate_ollama_host(args.ollama_host)
        if type(args.num_ctx) is not int or not 1024 <= args.num_ctx <= 40960:
            raise ValueError("Pilot context must be in [1024,40960]")
        budget = Budget(
            max_request_seconds=args.request_seconds,
            max_seconds=args.question_seconds,
            max_output_tokens=args.max_output_tokens,
            max_turns=1,
            max_repairs=0,
        )
        if (
            budget.max_request_seconds > 90
            or budget.max_seconds > 180
            or not 128 <= budget.max_output_tokens <= 2400
        ):
            raise ValueError(
                "Pilot request/question/output caps may only be lowered from90s/180s/2400"
            )
        fingerprint = source_fingerprint()
        selection = prepare_selection(
            args.root, args.selection, count=args.pilot_count, seed=args.seed
        )
        plan = {
            "selection": selection,
            "source_fingerprint": fingerprint,
            "model": args.model,
            "num_ctx": args.num_ctx,
            "host": host,
            "budget": vars(budget),
            "arms": [arm_profile(name) for name in ARMS],
            "wall_seconds_per_invocation": args.wall_seconds,
        }
        plan_path = args.output_dir / "plan.json"
        for name in ARMS:
            final, checkpoint = (
                args.output_dir / (name + ".json"),
                args.output_dir / (name + ".partial.json"),
            )
            if (final.exists() or checkpoint.exists()) and not args.resume:
                raise ValueError("Existing outcomes cannot be overwritten; use --resume")
            if final.exists() and not checkpoint.exists():
                raise ValueError("Saved final report lacks its original checkpoint")
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError("Prepared experiment configuration changed; use a new directory")
        else:
            if any(args.output_dir.glob("*.json")):
                raise ValueError("Existing experiment files have no compatible frozen plan")
            publish(plan, plan_path)
        experiment_path = args.output_dir / "experiment.json"
        if experiment_path.exists():
            existing = read_json(experiment_path)
            if {key: existing.get(key) for key in plan} != plan:
                raise ValueError("Frozen experiment plan differs from invocation")
            for name in ARMS:
                _, checkpoint = validate_saved(args.output_dir, existing, name)
                if not args.prepare_only:
                    ensure_resumable(checkpoint)
        elif any(
            (args.output_dir / (name + suffix)).exists()
            for name in ARMS
            for suffix in (".json", ".partial.json")
        ):
            raise ValueError("Saved outcomes have no original frozen model identity")
        if args.prepare_only:
            print(
                canonical(
                    {
                        "prepared": True,
                        "model_calls": 0,
                        "plan": str(plan_path),
                        "question_ids": selection["question_ids"],
                        "database_counts": selection["database_counts"],
                    }
                ),
                flush=True,
            )
            return 0
        deadline = started + args.wall_seconds
        if deadline - time.monotonic() < budget.max_seconds + 5:
            raise ValueError("Suite wall allowance cannot reserve a full next question")
        metadata = ollama_model_metadata(
            args.model,
            host,
            num_ctx=args.num_ctx,
            timeout_seconds=min(10, deadline - time.monotonic()),
        )
        verify_identity(metadata, None)
        if "thinking" not in metadata.get("capabilities", []):
            raise ValueError("All four arms require a model advertising thinking capability")
        experiment = {**plan, "model_metadata": metadata}
        if experiment_path.exists():
            if read_json(experiment_path) != experiment:
                raise ValueError("Verified model identity differs from frozen experiment")
        else:
            publish(experiment, experiment_path)
        states = {}
        context = mp.get_context("spawn")
        for name in ARMS:
            if (args.output_dir / (name + ".json")).exists():
                continue
            if deadline - time.monotonic() < budget.max_seconds + 5:
                states[name] = "wall_budget_before_next_arm"
                break
            print(f"Starting {name}: {selection['count']} exposed original questions", flush=True)
            receive, send = context.Pipe(duplex=False)
            worker = context.Process(
                target=_arm_worker,
                args=(
                    name,
                    experiment,
                    str(args.root),
                    str(args.output_dir),
                    host,
                    deadline,
                    args.resume,
                    send,
                ),
            )
            worker.start()
            send.close()
            worker.join(max(0, deadline - time.monotonic()))
            if worker.is_alive():
                worker.terminate()
                worker.join(3)
                if worker.is_alive():
                    worker.kill()
                    worker.join()
                states[name] = "wall_cap_interrupted_unsaved_attempt_possible"
                receive.close()
                break
            try:
                state = (
                    receive.recv() if receive.poll() else {"state": "worker_failed_without_status"}
                )
            except EOFError:
                state = {"state": "worker_failed_without_status"}
            receive.close()
            states[name] = state["state"]
            if state["state"] != "complete":
                break
        summary = summarize(args.output_dir, experiment, states)
        summary["seconds_this_invocation"] = round(time.monotonic() - started, 3)
        index = 1
        while (args.output_dir / f"summary-{index:04d}.json").exists():
            index += 1
        publish(summary, args.output_dir / f"summary-{index:04d}.json")
        print(canonical(summary), flush=True)
        return 0 if summary["all_arms_complete"] else 2
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.error(
            str(exc) if isinstance(exc, ValueError) else "Invalid local experiment files/settings"
        )


if __name__ == "__main__":
    raise SystemExit(main())
