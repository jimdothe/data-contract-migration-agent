"""Opt-in verified-workflow ablations under one fixed, non-extendable UTC deadline.

Run only after the protocol pilot and explicit operator authorization. Original
published question IDs are reused, never generated. All arms share one protocol,
thinking mode and per-question budget; saved failures are never retried.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import inspect
import itertools
import math
import multiprocessing as mp
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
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

# Reuse the same shared deadline across all phases of one authorization. A saved
# plan binds it and cannot resume with a new deadline or a fresh two-hour window.
MAX_WALL_SECONDS = 7200
ARMS = ("grounded_control", "verified_full", "verified_rag", "verified_three")
SCORING_MARGIN = 15


def _helpers():
    # File-relative import also works when invoked directly from a frozen copy
    # without adding the repository root or an unrelated scripts/ to sys.path.
    path = Path(__file__).with_name("run_sql_experiments.py")
    spec = importlib.util.spec_from_file_location("dcma_sql_experiment_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helpers = _helpers()
canonical, read_json, publish = helpers.canonical, helpers.read_json, helpers.publish


class ExperimentDeadline(RuntimeError):
    """No full next question fits inside the remaining shared allowance."""


def parse_deadline(value: str, *, allow_expired: bool = False) -> float:
    try:
        parsed = datetime.fromisoformat(value)
        if parsed.tzinfo is None or parsed.utcoffset().total_seconds() != 0:
            raise ValueError
        result = parsed.timestamp()
        now = time.time()
        if (
            not math.isfinite(result)
            or result > now + MAX_WALL_SECONDS
            or (not allow_expired and result <= now)
        ):
            raise ValueError
        return result
    except (ValueError, TypeError, AttributeError, OverflowError):
        raise ValueError(
            "UTC deadline must be timezone-aware, within two hours, and future for model execution"
        ) from None


def remaining(deadline: float, deadline_utc: float) -> float:
    return min(deadline - time.monotonic(), deadline_utc - time.time())


def source_fingerprint():
    root = Path(__file__).resolve().parents[1]
    for obj, relative in (
        (SQLOnlyOllamaProvider, "src/dcma/nlq/sql_provider.py"),
        (run_benchmark, "src/dcma/nlq/evaluation.py"),
    ):
        if Path(inspect.getfile(obj)).resolve() != root / relative:
            raise ValueError("Imported solver is outside this frozen checkout; set PYTHONPATH=src")
    names = [
        "scripts/run_verified_experiments.py",
        "scripts/run_sql_experiments.py",
        "src/dcma/nlq/sql_provider.py",
        "src/dcma/nlq/agent.py",
        "src/dcma/nlq/providers.py",
        "src/dcma/nlq/workflow.py",
        "src/dcma/nlq/verified.py",
        "src/dcma/nlq/semantics.py",
        "src/dcma/nlq/retrieval.py",
        "src/dcma/nlq/embeddings.py",
        "src/dcma/nlq/evaluation.py",
        "src/dcma/nlq/database.py",
        "src/dcma/nlq/grounding.py",
        "src/dcma/nlq/token_accounting.py",
        "src/dcma/nlq/dataset.py",
        "src/dcma/nlq/contracts.py",
        "benchmarks/bird-mini-dev.lock.json",
        "benchmarks/bird-qwen3-sample100.json",
        "pyproject.toml",
        "uv.lock",
    ]
    files = {name: sha256(root / name) for name in names}
    return {"files": files, "sha256": hashlib.sha256(canonical(files).encode()).hexdigest()}


def pilot_selection(root: Path, path: Path, parent_selection: Path):
    before = sha256(path)
    pilot = read_json(path, 131072)
    if sha256(path) != before:
        raise ValueError("Pilot plan changed while reading")
    if (
        not isinstance(pilot, dict)
        or pilot.get("model") != "qwen3:8b"
        or type(pilot.get("num_ctx")) is not int
        or not 1024 <= pilot["num_ctx"] <= 40960
    ):
        raise ValueError("Expected the frozen Qwen3:8b protocol pilot plan")
    selection = pilot.get("selection")
    lock = read_lock()
    if (
        not isinstance(selection, dict)
        or selection.get("count") != 12
        or selection.get("dataset") != lock["dataset"]
        or selection.get("revision") != lock["revision"]
        or selection.get("annotation_sha256") != lock["files"]["data/mini_dev_sqlite.jsonl"]
    ):
        raise ValueError("Pilot does not contain the pinned original12 selection")
    expected = helpers.prepare_selection(
        root, parent_selection, count=12, seed=selection.get("seed")
    )
    if selection != expected:
        raise ValueError("Pilot IDs differ from the deterministic original ID/database selection")
    return selection, before, pilot["num_ctx"]


def arm_profile(name, *, protocol: str, think: bool):
    if name not in ARMS or protocol not in {"decision", "sql_only"} or type(think) is not bool:
        raise ValueError("Unknown verified experiment profile")
    verified = name != "grounded_control"
    rag = name == "verified_rag"
    return {
        "arm": name,
        "protocol": protocol,
        "think": think,
        "strategy": "agent",
        "workflow": "verified" if verified else "grounded",
        "grounding": "published",
        "verification_options": {
            "candidate_count": 3 if name == "verified_three" else 1,
            "context_mode": "rag" if rag else "full",
            "semantic_policy": "enforce",
            "value_probe_limit": 2,
        }
        if verified
        else None,
        "retrieval_options": {
            "backend": "bm25",
            "top_k": 4,
            "max_context_bytes": 24000,
            "embedding_model": None,
            "ollama_host": None,
        }
        if rag
        else None,
        "model_plan_requested": protocol == "decision",
        "plan_origin": "model_declared_not_semantically_verified"
        if protocol == "decision"
        else "syntactically_derived_sql_ast_not_model_intent",
    }


def provider_options(profile, experiment):
    # require_plan describes the workflow's final Decision wrapper, not whether
    # a SQL-only model was asked to produce a plan. Profile metadata says that.
    return {
        "ollama_host": experiment["host"],
        "num_ctx": experiment["num_ctx"],
        "think": profile["think"],
        "require_plan": True,
        "allow_retrieval": profile["arm"] == "verified_rag",
        "temperature": 0,
    }


def make_factory(profile, experiment, *, deadline, deadline_utc):
    previous = None

    def factory():
        nonlocal previous
        if previous is not None and (
            previous.integrity_failed
            or (
                previous.usage_unavailable_calls
                and not experiment.get("continue_on_unknown_usage", False)
            )
        ):
            raise RuntimeError("Prior model usage or identity is unverified; stop the arm")
        if source_fingerprint() != experiment["source_fingerprint"]:
            raise RuntimeError("Experiment source changed after freezing")
        if remaining(deadline, deadline_utc) < experiment["budget"]["max_seconds"] + SCORING_MARGIN:
            raise ExperimentDeadline("No full next question fits inside the shared deadline")
        cls = (
            SQLOnlyOllamaProvider
            if profile["protocol"] == "sql_only"
            else VerifiedStructuredOllamaProvider
        )
        kwargs = (
            {}
            if profile["protocol"] == "sql_only"
            else {"require_plan": True, "allow_retrieval": profile["arm"] == "verified_rag"}
        )
        previous = cls(
            experiment["model"],
            host=experiment["host"],
            num_ctx=experiment["num_ctx"],
            think=profile["think"],
            expected_metadata=experiment["model_metadata"],
            **kwargs,
        )
        return previous

    return factory


def run_metadata(profile, experiment):
    return {
        **experiment["model_metadata"],
        "experiment": "verified-local-ablation-v1",
        "experiment_profile": profile,
        "source_fingerprint": experiment["source_fingerprint"],
        "pilot_plan_sha256": experiment["pilot_plan_sha256"],
        "selection_sha256": hashlib.sha256(canonical(experiment["selection"]).encode()).hexdigest(),
        "global_deadline_utc": experiment["global_deadline_utc"],
        "continue_on_unknown_usage": experiment.get("continue_on_unknown_usage", False),
        "provider_factory_identity_validation": "Explicit per-request adapter attestation against frozen identity; native evaluator-factory attestation bypassed",
    }


def run_arm(name, experiment, *, root, directory, deadline, deadline_utc, resume=False):
    final, partial = directory / (name + ".json"), directory / (name + ".partial.json")
    if final.exists() or final.is_symlink():
        raise FileExistsError("Final report exists; never rerun or overwrite it")
    profile = arm_profile(name, protocol=experiment["protocol"], think=experiment["think"])
    report = run_benchmark(
        root,
        strategy="agent",
        workflow=profile["workflow"],
        grounding="published",
        provider_name="ollama",
        model=experiment["model"],
        question_ids=experiment["selection"]["question_ids"],
        budget=Budget(**experiment["budget"]),
        provider_factory=make_factory(
            profile, experiment, deadline=deadline, deadline_utc=deadline_utc
        ),
        provider_options=provider_options(profile, experiment),
        checkpoint=partial,
        resume=resume and partial.exists(),
        preview_rows=20,
        preview_bytes=8192,
        run_metadata=run_metadata(profile, experiment),
        **(
            {"verification_options": profile["verification_options"]}
            if profile["verification_options"]
            else {}
        ),
        **(
            {"retrieval_options": profile["retrieval_options"]}
            if profile["retrieval_options"]
            else {}
        ),
    )
    if source_fingerprint() != experiment["source_fingerprint"]:
        raise RuntimeError("Source changed during measurement")
    if report["scores"].get("valid_evaluation") is not True or (
        report.get("operations", {}).get("inference_usage_complete") is False
        and not experiment.get("continue_on_unknown_usage", False)
    ):
        raise RuntimeError(
            "Invalid scoring or incomplete usage; preserve checkpoint and investigate"
        )
    for record in report["runs"]:
        helpers.validate_recorded_run(
            record,
            report["configuration"],
            allow_unknown=experiment.get("continue_on_unknown_usage", False),
        )
    publish(report, final)
    return report


def validate_saved(directory, experiment, name):
    final, partial = directory / (name + ".json"), directory / (name + ".partial.json")
    checkpoint = read_json(partial) if partial.exists() else None
    report = read_json(final) if final.exists() else None
    profile = arm_profile(name, protocol=experiment["protocol"], think=experiment["think"])
    selected = experiment["selection"]["question_ids"]
    expected = {
        "question_ids": selected,
        "model": experiment["model"],
        "provider_name": "ollama",
        "strategy": "agent",
        "workflow": profile["workflow"],
        "grounding": "published",
        "budget": experiment["budget"],
        "preview_rows": 20,
        "preview_bytes": 8192,
        "metadata_bytes": 65536,
        "provider_options": provider_options(profile, experiment),
        "verification_options": profile["verification_options"],
        "retrieval_options": profile["retrieval_options"],
        "run_metadata": run_metadata(profile, experiment),
    }
    for artifact in (checkpoint, report):
        if artifact is None:
            continue
        configuration = artifact["configuration"]
        if any(configuration.get(key) != value for key, value in expected.items()):
            raise ValueError("Saved arm configuration differs from the frozen experiment")
        verify_identity(configuration["run_metadata"], experiment["model_metadata"])
        for record in artifact["runs"]:
            helpers.validate_recorded_run(
                record,
                configuration,
                allow_unknown=artifact is checkpoint
                or experiment.get("continue_on_unknown_usage", False),
                allow_integrity_failure=artifact is checkpoint,
            )
        if [entry["question_id"] for entry in artifact["runs"]] != selected[
            : len(artifact["runs"])
        ]:
            raise ValueError("Saved outcomes are not the original question prefix")
    if checkpoint is not None and (
        type(checkpoint.get("checkpoint_version")) is not int
        or checkpoint["checkpoint_version"] != 1
    ):
        raise ValueError("Invalid original checkpoint version")
    if report is None:
        return None, checkpoint
    if (
        checkpoint is None
        or report["configuration"] != checkpoint["configuration"]
        or report["runs"] != checkpoint["runs"]
        or len(report["runs"]) != len(selected)
    ):
        raise ValueError("Final report requires its identical complete original checkpoint")
    scores = report["scores"]
    rows = scores["results"]
    if (
        scores.get("valid_evaluation") is not True
        or scores.get("source_databases_unchanged") is not True
        or scores.get("questions") != len(selected)
        or scores.get("submitted_predictions") != len(selected)
        or [row["question_id"] for row in rows] != selected
        or any(type(row.get("correct")) is not bool for row in rows)
    ):
        raise ValueError("Saved strict-EX evaluation is invalid or incomplete")
    correct = sum(row["correct"] is True for row in rows)
    if (
        type(scores.get("correct")) is not int
        or scores["correct"] != correct
        or isinstance(scores.get("execution_accuracy"), bool)
        or not isinstance(scores.get("execution_accuracy"), (int, float))
        or scores.get("execution_accuracy") != correct / len(selected)
        or scores.get("outcomes") != dict(Counter(row["status"] for row in rows))
        or any(
            row.get("status")
            not in {
                "correct",
                "incorrect",
                "missing_prediction",
                "prediction_error",
                "prediction_worker_timeout",
                "prediction_worker_error",
            }
            or row["correct"] != (row["status"] == "correct")
            for row in rows
        )
    ):
        raise ValueError("Saved strict-EX score counts are inconsistent")
    return report, checkpoint


def summarize(directory, experiment, states=None):
    reports, arms, paired = {}, {}, {}
    for name in ARMS:
        report, checkpoint = validate_saved(directory, experiment, name)
        runs = report["runs"] if report else checkpoint["runs"] if checkpoint else []
        metrics = [entry["run"].get("metrics", {}) for entry in runs]
        usage = {
            field: sum(row.get(field, 0) for row in metrics)
            for field in (
                "input_tokens",
                "output_tokens",
                "usage_unavailable_calls",
                "embedding_input_tokens",
            )
        }
        seconds = [
            row["seconds"]
            for row in metrics
            if isinstance(row.get("seconds"), (float, int)) and not isinstance(row["seconds"], bool)
        ]
        arms[name] = {
            "state": "complete"
            if report
            else (states or {}).get(name, "partial" if checkpoint else "not_started"),
            "saved_outcomes": len(runs),
            "strict_ex": report["scores"]["execution_accuracy"] if report else None,
            "correct": report["scores"]["correct"] if report else None,
            "scored_questions": report["scores"]["questions"] if report else 0,
            "outcomes": report["scores"]["outcomes"] if report else None,
            "recorded_usage_lower_bound": usage,
            "inference_usage_complete": not usage["usage_unavailable_calls"]
            and not any(row.get("embedding_usage_unavailable_calls", 0) for row in metrics),
            "median_recorded_seconds": statistics.median(seconds) if seconds else None,
            "total_recorded_seconds": sum(seconds),
        }
        if report:
            reports[name] = report
    for left, right in itertools.combinations(reports, 2):
        first = {row["question_id"]: row["correct"] for row in reports[left]["scores"]["results"]}
        second = {row["question_id"]: row["correct"] for row in reports[right]["scores"]["results"]}
        ids = sorted(set(first) & set(second))
        paired[left + "__" + right] = {
            "paired_questions": len(ids),
            "both_correct": sum(first[i] and second[i] for i in ids),
            "left_only_correct": sum(first[i] and not second[i] for i in ids),
            "right_only_correct": sum(not first[i] and second[i] for i in ids),
            "both_incorrect": sum(not first[i] and not second[i] for i in ids),
        }
    return {
        "experiment": "verified-local-ablation-v1",
        "protocol": experiment["protocol"],
        "think": experiment["think"],
        "selection": experiment["selection"],
        "global_deadline_utc": experiment["global_deadline_utc"],
        "arms": arms,
        "paired": paired,
        "all_arms_complete": len(reports) == 4,
        "winner": None,
        "continue_on_unknown_usage": experiment.get("continue_on_unknown_usage", False),
        "limitations": [
            "Exposed twelve-question public-dev pilot; not unseen, blind, official or statistically decisive",
            "All arms share one overall per-question budget, including three-candidate generation",
            "Semantic checks/preview agreement are heuristics, not an answer oracle",
            "SQL-only plan metadata is AST-derived, not independent model intent",
            "Partial arms are unscored; do not compare their saved counts as accuracy",
            "Sequential cache/thermal effects confound latency; thinking is included in reported output tokens",
            "Unsaved interrupted attempts may have unreported cost and can retry on resume; saved failures never retry",
            "Client/process wall cap does not attest instantaneous cancellation inside a local model daemon",
        ],
    }


def _arm_worker(name, experiment, root, directory, deadline, deadline_utc, resume, pipe):
    try:
        run_arm(
            name,
            experiment,
            root=Path(root),
            directory=Path(directory),
            deadline=deadline,
            deadline_utc=deadline_utc,
            resume=resume,
        )
        pipe.send({"state": "complete"})
    except ExperimentDeadline:
        pipe.send({"state": "shared_deadline_before_next_question"})
    except Exception as exc:  # noqa: BLE001 - never return model/request/database error contents.
        pipe.send({"state": "failed", "error_type": type(exc).__name__})
    finally:
        pipe.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--pilot-plan", type=Path, required=True)
    parser.add_argument(
        "--parent-selection",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmarks/bird-qwen3-sample100.json",
    )
    parser.add_argument("--protocol", choices=["decision", "sql_only"], required=True)
    parser.add_argument("--think", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    parser.add_argument("--wall-seconds", type=float, default=1800)
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-unknown-usage", action="store_true")
    args = parser.parse_args(argv)
    if not args.prepare_only and not args.allow_model_calls:
        parser.error("Use --prepare-only or explicitly authorize --allow-model-calls")
    started = time.monotonic()
    try:
        deadline_utc = parse_deadline(args.deadline_utc, allow_expired=args.prepare_only)
        if not math.isfinite(args.wall_seconds) or not 1 <= args.wall_seconds <= MAX_WALL_SECONDS:
            raise ValueError(
                "Wall allowance must be in [1,7200] seconds and cannot extend the global deadline"
            )
        deadline = min(started + args.wall_seconds, started + deadline_utc - time.time())
        if not args.prepare_only and remaining(deadline, deadline_utc) < 180 + SCORING_MARGIN:
            raise ValueError("Shared deadline cannot reserve a full next question")
        host = validate_ollama_host(args.ollama_host)
        selection, pilot_sha, num_ctx = pilot_selection(
            args.root, args.pilot_plan, args.parent_selection
        )
        plan = {
            "selection": selection,
            "pilot_plan_sha256": pilot_sha,
            "source_fingerprint": source_fingerprint(),
            "model": "qwen3:8b",
            "num_ctx": num_ctx,
            "host": host,
            "protocol": args.protocol,
            "think": args.think,
            "continue_on_unknown_usage": args.continue_on_unknown_usage,
            "budget": vars(Budget(max_request_seconds=90)),
            "arms": [arm_profile(name, protocol=args.protocol, think=args.think) for name in ARMS],
            "global_deadline_utc": datetime.fromtimestamp(deadline_utc, UTC).isoformat(),
            "wall_seconds_per_invocation": args.wall_seconds,
            "scoring_margin_seconds": SCORING_MARGIN,
        }
        plan_path, experiment_path = (
            args.output_dir / "plan.json",
            args.output_dir / "experiment.json",
        )
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError("Prepared configuration changed; use a new output directory")
        else:
            if any(args.output_dir.glob("*.json")):
                raise ValueError("Existing experiment files have no frozen plan")
            publish(plan, plan_path)
        existing = read_json(experiment_path) if experiment_path.exists() else None
        if existing and {key: existing.get(key) for key in plan} != plan:
            raise ValueError("Frozen experiment differs from this invocation")
        for name in ARMS:
            final, partial = (
                args.output_dir / (name + ".json"),
                args.output_dir / (name + ".partial.json"),
            )
            if (final.exists() or partial.exists()) and not args.resume:
                raise ValueError("Existing outcomes require --resume and are never overwritten")
            if (final.exists() or partial.exists()) and existing is None:
                raise ValueError("Saved outcomes have no original frozen model identity")
            if existing is not None:
                _, checkpoint = validate_saved(args.output_dir, existing, name)
                if not args.prepare_only:
                    helpers.ensure_resumable(
                        checkpoint, allow_unknown=args.continue_on_unknown_usage
                    )
        if args.prepare_only:
            print(
                canonical(
                    {
                        "prepared": True,
                        "model_calls": 0,
                        "plan": str(plan_path),
                        "question_ids": selection["question_ids"],
                        "deadline_utc": plan["global_deadline_utc"],
                    }
                ),
                flush=True,
            )
            return 0
        metadata = ollama_model_metadata(
            "qwen3:8b",
            host,
            num_ctx=num_ctx,
            timeout_seconds=min(10, remaining(deadline, deadline_utc)),
        )
        verify_identity(metadata, None)
        if args.think and "thinking" not in metadata.get("capabilities", []):
            raise ValueError("Thinking mode requires an advertised local thinking capability")
        experiment = {**plan, "model_metadata": metadata}
        if existing is not None:
            if existing != experiment:
                raise ValueError("Actual local model identity changed from the frozen experiment")
        else:
            publish(experiment, experiment_path)
        states = {}
        context = mp.get_context("spawn")
        for name in ARMS:
            if (args.output_dir / (name + ".json")).exists():
                continue
            if remaining(deadline, deadline_utc) < 180 + SCORING_MARGIN:
                states[name] = "shared_deadline_before_next_arm"
                break
            print(
                f"Starting {name}:12 exposed original questions; protocol={args.protocol}, think={args.think}",
                flush=True,
            )
            receive, send = context.Pipe(duplex=False)
            worker = context.Process(
                target=_arm_worker,
                args=(
                    name,
                    experiment,
                    str(args.root),
                    str(args.output_dir),
                    deadline,
                    deadline_utc,
                    args.resume,
                    send,
                ),
            )
            worker.start()
            send.close()
            while worker.is_alive() and remaining(deadline, deadline_utc) > 0:
                worker.join(min(1, max(0, remaining(deadline, deadline_utc))))
            if worker.is_alive():
                worker.terminate()
                worker.join(0.2)
                if worker.is_alive():
                    worker.kill()
                    worker.join(0.2)
                receive.close()
                states[name] = "shared_deadline_interrupted_unsaved_attempt_possible"
                break
            try:
                status = (
                    receive.recv() if receive.poll() else {"state": "worker_failed_without_status"}
                )
            except EOFError:
                status = {"state": "worker_failed_without_status"}
            receive.close()
            states[name] = status["state"]
            if status["state"] != "complete":
                break
        summary = summarize(args.output_dir, experiment, states)
        summary["seconds_this_invocation"] = round(time.monotonic() - started, 3)
        index = 1
        while (args.output_dir / f"summary-{index:04d}.json").exists():
            index += 1
        publish(summary, args.output_dir / f"summary-{index:04d}.json")
        print(canonical(summary), flush=True)
        return 0 if summary["all_arms_complete"] else 2
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        parser.error(
            "Invalid frozen experiment, local identity, resource allowance or saved artifacts; no automatic retries"
        )


if __name__ == "__main__":
    raise SystemExit(main())
