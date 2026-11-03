"""Paired project-holdout measurement, only with explicit local-model consent.

No questions/SQL/outcomes influence selection. The metadata-only frozen manifest
is checked against publisher IDs and recorded project exposure before inference.
This is public-dev project holdout evidence, not an official blind test.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import statistics
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from dcma.nlq.agent import Budget
from dcma.nlq.dataset import DEFAULT_ROOT, read_lock
from dcma.nlq.evaluation import run_benchmark
from dcma.nlq.providers import ollama_model_metadata, validate_ollama_host
from dcma.nlq.sql_provider import (
    SQLOnlyOllamaProvider,
    VerifiedStructuredOllamaProvider,
    verify_identity,
)


def load_helper(filename, name):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verified = load_helper("run_verified_experiments.py", "dcma_verified_experiment_helpers")
holdout = load_helper("prepare_bird_holdout.py", "dcma_holdout_preparation_helpers")
canonical, read_json, publish = verified.canonical, verified.read_json, verified.publish
ARMS = ("single_pass", "agent")


class ExperimentDeadline(RuntimeError):
    """No full next question fits the shared wall allowance."""


def source_fingerprint():
    result = verified.source_fingerprint()
    files = dict(result["files"])
    for name in ("scripts/run_bird_holdout.py", "scripts/prepare_bird_holdout.py"):
        path = Path(__file__).resolve().parents[1] / name
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {"files": files, "sha256": hashlib.sha256(canonical(files).encode()).hexdigest()}


def validate_manifest(path, root, development, checkouts, output):
    snapshot = holdout.regular_bytes(path, 1048576)
    manifest = read_json(path, 1048576)
    if snapshot != path.read_bytes():
        raise ValueError("Holdout manifest changed while reading")
    lock = read_lock()
    ids = manifest.get("question_ids")
    excluded = manifest.get("excluded_question_ids")
    if (
        manifest.get("dataset") != lock["dataset"]
        or manifest.get("revision") != lock["revision"]
        or manifest.get("annotation_sha256") != lock["files"]["data/mini_dev_sqlite.jsonl"]
        or type(manifest.get("count")) is not int
        or manifest["count"] != 24
        or not isinstance(ids, list)
        or len(ids) != 24
        or ids != sorted(set(ids))
        or any(type(item) is not int or not 0 <= item < 500 for item in ids)
        or not isinstance(excluded, list)
        or any(type(item) is not int or not 0 <= item < 500 for item in excluded)
        or set(ids) & set(excluded)
    ):
        raise ValueError("Expected a pinned unique original24 holdout manifest")
    if hashlib.sha256(Path(holdout.__file__).read_bytes()).hexdigest() != manifest.get(
        "preparation_script_sha256"
    ):
        raise ValueError("Holdout preparation source differs from the frozen manifest")
    if hashlib.sha256(holdout.regular_bytes(development, 131072)).hexdigest() != manifest.get(
        "parent_development_manifest_sha256"
    ):
        raise ValueError("Original development selection changed")
    original = read_json(development, 131072)
    groups = manifest.get("exclusion_groups", {})
    if groups.get("original_development100") != sorted(original["question_ids"]) or groups.get(
        "explicit_debug_ids"
    ) != sorted(set(original["excluded_question_ids"])):
        raise ValueError("Holdout exclusions do not bind original development/debug IDs")
    group_union = (
        set(groups["original_development100"])
        | set(groups["explicit_debug_ids"])
        | set(groups.get("observed_model_attempt_ids", []))
    )
    audit = manifest.get("exclusion_audit", {})
    if (
        group_union != set(excluded)
        or audit.get("observed_model_attempt_question_ids")
        != groups.get("observed_model_attempt_ids")
        or audit.get("checkout_labels") != [checkout.name for checkout in checkouts]
        or not isinstance(audit.get("sources"), list)
    ):
        raise ValueError("Holdout exclusion/history provenance is inconsistent")
    claims = manifest.get("claims", {})
    if (
        claims.get("model_training_contamination") != "unknown"
        or claims.get("official_blind_test") is not False
        or claims.get("holdout_inference_performed") is not False
        or claims.get("holdout_grading_performed") is not False
    ):
        raise ValueError("Holdout claim/provenance flags are invalid")
    rows, fingerprints = holdout.annotation_metadata(root, lock)
    chosen, counts, eligible = holdout.select(rows, set(excluded), 24, manifest.get("seed"))
    if (
        chosen != ids
        or counts != manifest.get("database_counts")
        or eligible != manifest.get("eligible_counts")
        or set(counts) != set(lock["database_source"]["images"])
    ):
        raise ValueError("Holdout IDs/database coverage/allocation differ from pinned metadata")
    fresh_ids, fresh_audit = holdout.scan_history(checkouts, lock, rows, fingerprints)
    historical_ids = set(groups.get("observed_model_attempt_ids", []))
    if (
        not historical_ids <= set(fresh_ids)
        or set().union(*(set(source["question_ids"]) for source in audit["sources"]))
        != historical_ids
    ):
        raise ValueError("Recorded history exclusions cannot be revalidated from project artifacts")
    allowed = {
        str((output / (name + suffix)).resolve())
        for name in ARMS
        for suffix in (".json", ".partial.json")
    }
    external_overlap = set()
    for source in fresh_audit["sources"]:
        absolute = checkouts[source["checkout"]] / source["path"]
        if str(absolute.resolve()) not in allowed:
            external_overlap.update(set(source["question_ids"]) & set(ids))
    if external_overlap:
        raise ValueError("Holdout IDs already appear in external project inference history")
    if (set(fresh_ids) & set(ids)) and not fresh_audit["sources"]:
        raise ValueError("Holdout exposure has no auditable source binding")
    # Freeze exact input bytes, not a recomputed or regenerated holdout selection.
    return (
        manifest,
        hashlib.sha256(snapshot).hexdigest(),
        {
            "fresh_history_ids": sorted(fresh_ids),
            "fresh_history_snapshot_sha256": hashlib.sha256(
                canonical(fresh_audit).encode()
            ).hexdigest(),
            "external_selected_overlap": sorted(external_overlap),
            "id_database_metadata": [row for row in rows if row["question_id"] in set(ids)],
        },
    )


def nested_selection(manifest, count, id_database_metadata):
    if type(count) is not int or count not in {12, 24}:
        raise ValueError("Holdout count must be12 or24")
    rows = [
        row for row in id_database_metadata if row["question_id"] in set(manifest["question_ids"])
    ]
    if len(rows) != 24 or [row["question_id"] for row in rows] != manifest["question_ids"]:
        raise ValueError("Nested selection requires all frozen parent ID/database metadata")
    ids, quotas, _ = holdout.select(rows, set(), count, manifest["seed"])
    return {
        "parent_count": 24,
        "count": count,
        "seed": manifest["seed"],
        "question_ids": ids,
        "database_counts": quotas,
        "unused_question_ids": [
            identifier for identifier in manifest["question_ids"] if identifier not in set(ids)
        ],
        "method": "Nested within frozen24; ID/database only; minimum1 per11 DBs then Hamilton remaining slots and original SHA256 rank; no question/SQL/outcome inputs",
    }


def profile(name, *, protocol, think, workflow, context_mode="full", candidate_count=1):
    if (
        name not in ARMS
        or protocol not in {"decision", "sql_only"}
        or type(think) is not bool
        or workflow not in {"grounded", "verified"}
        or context_mode not in {"full", "rag"}
        or type(candidate_count) is not int
        or candidate_count not in {1, 3}
    ):
        raise ValueError("Invalid frozen holdout profile")
    if workflow == "grounded" and (context_mode != "full" or candidate_count != 1):
        raise ValueError("Grounded holdout profiles require full context and one candidate")
    selected_workflow = "grounded" if name == "single_pass" else workflow
    is_verified = selected_workflow == "verified"
    rag = is_verified and context_mode == "rag"
    return {
        "arm": name,
        "strategy": name,
        "workflow": selected_workflow,
        "grounding": "published",
        "protocol": protocol,
        "think": think,
        "verification_options": {
            "candidate_count": candidate_count,
            "context_mode": context_mode,
            "semantic_policy": "enforce",
            "value_probe_limit": 2,
        }
        if is_verified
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


def options(item, experiment):
    return {
        "ollama_host": experiment["host"],
        "num_ctx": experiment["num_ctx"],
        "think": item["think"],
        "require_plan": True,
        "allow_retrieval": item["retrieval_options"] is not None,
        "temperature": 0,
    }


def metadata(item, experiment):
    return {
        **experiment["model_metadata"],
        "experiment": "bird-project-holdout-v1",
        "experiment_profile": item,
        "source_fingerprint": experiment["source_fingerprint"],
        "holdout_manifest_sha256": experiment["holdout_manifest_sha256"],
        "selection_sha256": hashlib.sha256(canonical(experiment["selection"]).encode()).hexdigest(),
        "global_deadline_utc": experiment["global_deadline_utc"],
        "continue_on_unknown_usage": experiment.get("continue_on_unknown_usage", False),
        "provider_factory_identity_validation": "Per-request native attestation against frozen identity; evaluator injected-factory identity checks bypassed",
    }


def make_factory(item, experiment, deadline, deadline_utc):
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
            raise RuntimeError("Prior model usage or identity is unknown")
        if source_fingerprint() != experiment["source_fingerprint"]:
            raise RuntimeError("Frozen holdout source changed")
        if (
            verified.remaining(deadline, deadline_utc)
            < experiment["budget"]["max_seconds"] + verified.SCORING_MARGIN
        ):
            raise ExperimentDeadline("No full next holdout question fits the shared deadline")
        cls = (
            SQLOnlyOllamaProvider
            if item["protocol"] == "sql_only"
            else VerifiedStructuredOllamaProvider
        )
        kwargs = (
            {}
            if item["protocol"] == "sql_only"
            else {"require_plan": True, "allow_retrieval": item["retrieval_options"] is not None}
        )
        previous = cls(
            experiment["model"],
            host=experiment["host"],
            num_ctx=experiment["num_ctx"],
            think=item["think"],
            expected_metadata=experiment["model_metadata"],
            **kwargs,
        )
        return previous

    return factory


def run_arm(name, experiment, root, directory, deadline, deadline_utc, resume=False):
    final, partial = directory / (name + ".json"), directory / (name + ".partial.json")
    if final.exists() or final.is_symlink():
        raise FileExistsError("Final holdout report cannot be overwritten")
    item = experiment["profiles"][name]
    report = run_benchmark(
        root,
        strategy=name,
        workflow=item["workflow"],
        grounding="published",
        provider_name="ollama",
        model=experiment["model"],
        question_ids=experiment["selection"]["question_ids"],
        budget=Budget(**experiment["budget"]),
        provider_factory=make_factory(item, experiment, deadline, deadline_utc),
        provider_options=options(item, experiment),
        checkpoint=partial,
        resume=resume and partial.exists(),
        preview_rows=20,
        preview_bytes=8192,
        run_metadata=metadata(item, experiment),
        **(
            {"verification_options": item["verification_options"]}
            if item["verification_options"]
            else {}
        ),
        **({"retrieval_options": item["retrieval_options"]} if item["retrieval_options"] else {}),
    )
    if (
        source_fingerprint() != experiment["source_fingerprint"]
        or report["scores"].get("valid_evaluation") is not True
        or (
            report.get("operations", {}).get("inference_usage_complete") is False
            and not experiment.get("continue_on_unknown_usage", False)
        )
    ):
        raise RuntimeError("Holdout source/scoring/usage validation failed; preserve checkpoint")
    for record in report["runs"]:
        verified.helpers.validate_recorded_run(
            record,
            report["configuration"],
            allow_unknown=experiment.get("continue_on_unknown_usage", False),
        )
    publish(report, final)


def saved(directory, experiment, name):
    final, partial = directory / (name + ".json"), directory / (name + ".partial.json")
    checkpoint = read_json(partial) if partial.exists() else None
    report = read_json(final) if final.exists() else None
    item = experiment["profiles"][name]
    ids = experiment["selection"]["question_ids"]
    expected = {
        "question_ids": ids,
        "strategy": name,
        "workflow": item["workflow"],
        "grounding": "published",
        "model": experiment["model"],
        "provider_name": "ollama",
        "provider_options": options(item, experiment),
        "budget": experiment["budget"],
        "preview_rows": 20,
        "preview_bytes": 8192,
        "metadata_bytes": 65536,
        "verification_options": item["verification_options"],
        "retrieval_options": item["retrieval_options"],
        "run_metadata": metadata(item, experiment),
    }
    for artifact in (checkpoint, report):
        if artifact is None:
            continue
        if (
            any(artifact["configuration"].get(key) != value for key, value in expected.items())
            or [row["question_id"] for row in artifact["runs"]] != ids[: len(artifact["runs"])]
        ):
            raise ValueError("Saved holdout configuration or prefix differs")
        verify_identity(artifact["configuration"]["run_metadata"], experiment["model_metadata"])
        for record in artifact["runs"]:
            verified.helpers.validate_recorded_run(
                record,
                artifact["configuration"],
                allow_unknown=artifact is checkpoint
                or experiment.get("continue_on_unknown_usage", False),
                allow_integrity_failure=artifact is checkpoint,
            )
    if checkpoint is not None and (
        type(checkpoint.get("checkpoint_version")) is not int
        or checkpoint["checkpoint_version"] != 1
    ):
        raise ValueError("Invalid saved holdout checkpoint")
    if report is None:
        return None, checkpoint
    if (
        checkpoint is None
        or report["configuration"] != checkpoint["configuration"]
        or report["runs"] != checkpoint["runs"]
        or len(report["runs"]) != len(ids)
    ):
        raise ValueError("Complete holdout report requires identical original checkpoint")
    scores = report["scores"]
    rows = scores["results"]
    if (
        scores.get("valid_evaluation") is not True
        or scores.get("source_databases_unchanged") is not True
        or scores.get("questions") != len(ids)
        or scores.get("submitted_predictions") != len(ids)
        or [row["question_id"] for row in rows] != ids
        or any(
            type(row.get("correct")) is not bool
            or row.get("status")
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
        raise ValueError("Saved holdout evaluation is invalid")
    count = sum(row["correct"] is True for row in rows)
    if (
        type(scores.get("correct")) is not int
        or scores["correct"] != count
        or isinstance(scores.get("execution_accuracy"), bool)
        or scores.get("execution_accuracy") != count / len(ids)
        or scores.get("outcomes") != dict(Counter(row["status"] for row in rows))
    ):
        raise ValueError("Saved holdout score counts differ")
    return report, checkpoint


def summarize(directory, experiment, states=None):
    arms, reports = {}, {}
    for name in ARMS:
        report, checkpoint = saved(directory, experiment, name)
        runs = report["runs"] if report else checkpoint["runs"] if checkpoint else []
        metrics = [row["run"].get("metrics", {}) for row in runs]
        seconds = [
            row["seconds"]
            for row in metrics
            if isinstance(row.get("seconds"), (int, float)) and not isinstance(row["seconds"], bool)
        ]
        arms[name] = {
            "state": "complete"
            if report
            else (states or {}).get(name, "partial" if checkpoint else "not_started"),
            "saved_outcomes": len(runs),
            "correct": report["scores"]["correct"] if report else None,
            "strict_ex": report["scores"]["execution_accuracy"] if report else None,
            "outcomes": report["scores"]["outcomes"] if report else None,
            "recorded_usage_lower_bound": {
                key: sum(row.get(key, 0) for row in metrics)
                for key in ("input_tokens", "output_tokens", "usage_unavailable_calls")
            },
            "inference_usage_complete": not any(
                row.get("usage_unavailable_calls", 0)
                or row.get("embedding_usage_unavailable_calls", 0)
                for row in metrics
            ),
            "median_recorded_seconds": statistics.median(seconds) if seconds else None,
        }
        if report:
            reports[name] = report
    paired = None
    if len(reports) == 2:
        left, right = (
            {row["question_id"]: row["correct"] for row in reports[name]["scores"]["results"]}
            for name in ARMS
        )
        paired = {
            "paired_questions": len(experiment["selection"]["question_ids"]),
            "both_correct": sum(left[i] and right[i] for i in left),
            "baseline_only_correct": sum(left[i] and not right[i] for i in left),
            "agent_only_correct": sum(not left[i] and right[i] for i in left),
            "both_incorrect": sum(not left[i] and not right[i] for i in left),
        }
    return {
        "experiment": "bird-project-holdout-v1",
        "holdout_manifest_sha256": experiment["holdout_manifest_sha256"],
        "selection": experiment["selection"],
        "question_ids": experiment["selection"]["question_ids"],
        "profiles": experiment["profiles"],
        "global_deadline_utc": experiment["global_deadline_utc"],
        "arms": arms,
        "paired": paired,
        "all_arms_complete": len(reports) == 2,
        "winner": None,
        "continue_on_unknown_usage": experiment.get("continue_on_unknown_usage", False),
        "limitations": [
            "Public original-dev project holdout, not official blind testing; model pretraining exposure unknown",
            "Baseline single-pass/grounded versus explicitly frozen chosen agent workflow; same caps, not equal realized cost",
            "Semantic checks/consensus and AST-derived plans do not establish intent correctness",
            "Partial arms are unscored; paired counts only after both valid complete reports",
            "Sequential cache and thermal effects confound latency",
            "Unsaved interrupted requests may consume unknown tokens or retry on resume; saved outcomes never retry",
            "Client deadline does not attest instantaneous daemon-side cancellation",
        ],
    }


def worker(name, experiment, root, directory, deadline, deadline_utc, resume, pipe):
    try:
        run_arm(name, experiment, Path(root), Path(directory), deadline, deadline_utc, resume)
        pipe.send({"state": "complete"})
    except ExperimentDeadline:
        pipe.send({"state": "shared_deadline_before_next_question"})
    except Exception as exc:  # noqa: BLE001 - no SQL/model/request error data crosses this channel.
        pipe.send({"state": "failed", "error_type": type(exc).__name__})
    finally:
        pipe.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--count", type=int, choices=[12, 24], default=24)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--development-manifest",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "benchmarks/bird-qwen3-sample100.json",
    )
    parser.add_argument(
        "--history-checkout",
        type=Path,
        action="append",
        required=True,
        help=(
            "Project checkout whose .runs history is audited; repeat for every relevant "
            "checkout. Required even for --prepare-only; no automatic history discovery."
        ),
    )
    parser.add_argument("--protocol", choices=["decision", "sql_only"], required=True)
    parser.add_argument("--think", action=argparse.BooleanOptionalAction, required=True)
    parser.add_argument("--workflow", choices=["grounded", "verified"], required=True)
    parser.add_argument("--context-mode", choices=["full", "rag"], default="full")
    parser.add_argument("--candidate-count", type=int, choices=[1, 3], default=1)
    parser.add_argument("--num-ctx", type=int, default=40960)
    parser.add_argument("--ollama-host", default="http://127.0.0.1:11434")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--deadline-utc", required=True)
    parser.add_argument("--wall-seconds", type=float, default=1800)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--allow-model-calls", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--continue-on-unknown-usage", action="store_true")
    args = parser.parse_args(argv)
    if not args.prepare_only and not args.allow_model_calls:
        parser.error("Use --prepare-only or explicitly authorize --allow-model-calls")
    started = time.monotonic()
    try:
        import math

        deadline_utc = verified.parse_deadline(args.deadline_utc, allow_expired=args.prepare_only)
        if (
            not math.isfinite(args.wall_seconds)
            or not 1 <= args.wall_seconds <= 7200
            or not 1024 <= args.num_ctx <= 40960
        ):
            raise ValueError("Invalid holdout wall/context allowance")
        deadline = min(started + args.wall_seconds, started + deadline_utc - time.time())
        if (
            not args.prepare_only
            and verified.remaining(deadline, deadline_utc) < 180 + verified.SCORING_MARGIN
        ):
            raise ValueError("No full next question fits the global deadline")
        profiles = {
            name: profile(
                name,
                protocol=args.protocol,
                think=args.think,
                workflow=args.workflow,
                context_mode=args.context_mode,
                candidate_count=args.candidate_count,
            )
            for name in ARMS
        }
        manifest, manifest_sha, audit = validate_manifest(
            args.manifest,
            args.root,
            args.development_manifest,
            args.history_checkout,
            args.output_dir,
        )
        selection = nested_selection(manifest, args.count, audit["id_database_metadata"])
        plan = {
            "manifest": manifest,
            "selection": selection,
            "holdout_manifest_sha256": manifest_sha,
            "source_fingerprint": source_fingerprint(),
            "model": "qwen3:8b",
            "num_ctx": args.num_ctx,
            "host": validate_ollama_host(args.ollama_host),
            "profiles": profiles,
            "continue_on_unknown_usage": args.continue_on_unknown_usage,
            "budget": vars(Budget(max_request_seconds=90)),
            "global_deadline_utc": datetime.fromtimestamp(deadline_utc, UTC).isoformat(),
            "wall_seconds_per_invocation": args.wall_seconds,
        }
        plan_path, experiment_path = (
            args.output_dir / "plan.json",
            args.output_dir / "experiment.json",
        )
        if plan_path.exists():
            if read_json(plan_path) != plan:
                raise ValueError(
                    "Frozen holdout plan changed; do not extend or retune this holdout"
                )
        else:
            if any(args.output_dir.glob("*.json")):
                raise ValueError("Existing outputs lack a frozen holdout plan")
            publish(plan, plan_path)
        existing = read_json(experiment_path) if experiment_path.exists() else None
        if existing is not None and {key: existing.get(key) for key in plan} != plan:
            raise ValueError("Frozen holdout experiment changed")
        for name in ARMS:
            exists = any(
                (args.output_dir / (name + suffix)).exists()
                for suffix in (".json", ".partial.json")
            )
            if exists and (not args.resume or existing is None):
                raise ValueError("Original holdout outcomes require bound identity and --resume")
            if existing is not None:
                _, checkpoint = saved(args.output_dir, existing, name)
                if not args.prepare_only:
                    verified.helpers.ensure_resumable(
                        checkpoint, allow_unknown=args.continue_on_unknown_usage
                    )
        if args.prepare_only:
            print(
                canonical(
                    {
                        "prepared": True,
                        "model_calls": 0,
                        "holdout_manifest_sha256": manifest_sha,
                        "question_ids": selection["question_ids"],
                        "unused_question_ids": selection["unused_question_ids"],
                        "exposure_audit": audit,
                    }
                ),
                flush=True,
            )
            return 0
        actual = ollama_model_metadata(
            "qwen3:8b",
            plan["host"],
            num_ctx=args.num_ctx,
            timeout_seconds=min(10, verified.remaining(deadline, deadline_utc)),
        )
        verify_identity(actual, None)
        if args.think and "thinking" not in actual.get("capabilities", []):
            raise ValueError("Thinking capability is unavailable")
        experiment = {**plan, "model_metadata": actual}
        if existing is not None:
            if existing != experiment:
                raise ValueError("Actual local model identity changed")
        else:
            publish(experiment, experiment_path)
        states = {}
        context = verified.mp.get_context("spawn")
        for name in ARMS:
            if (args.output_dir / (name + ".json")).exists():
                continue
            if verified.remaining(deadline, deadline_utc) < 180 + verified.SCORING_MARGIN:
                states[name] = "shared_deadline_before_next_arm"
                break
            print(f"Starting holdout {name}:{selection['count']} original questions", flush=True)
            receive, send = context.Pipe(duplex=False)
            process = context.Process(
                target=worker,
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
            process.start()
            send.close()
            while process.is_alive() and verified.remaining(deadline, deadline_utc) > 0:
                process.join(min(1, max(0, verified.remaining(deadline, deadline_utc))))
            if process.is_alive():
                process.terminate()
                process.join(0.2)
                if process.is_alive():
                    process.kill()
                    process.join(0.2)
                receive.close()
                states[name] = "shared_deadline_interrupted_unsaved_attempt_possible"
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
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        parser.error(
            "Invalid frozen holdout provenance/profile/history, model identity or deadline; no automatic retries"
        )


if __name__ == "__main__":
    raise SystemExit(main())
