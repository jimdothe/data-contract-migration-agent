"""Run or resume both BIRD workflows locally, then write their paired summary.

This uses only the 500 original pinned questions; it never creates benchmark data.
Run from the repository root. Interrupted questions without a saved outcome may
be requested again; every saved failure or abstention is retained on resumption.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from dcma.nlq.agent import Budget
from dcma.nlq.cli import write_report
from dcma.nlq.dataset import DEFAULT_ROOT, read_lock
from dcma.nlq.evaluation import run_benchmark
from dcma.nlq.providers import ollama_model_metadata

if __package__:
    from .compare_bird_runs import compare
else:
    from compare_bird_runs import compare


def _selection_snapshot(path: Path) -> tuple[list[int], str]:
    if not path.is_file() or path.stat().st_size > 131072:
        raise ValueError("Selection must be a regular manifest below 128 KiB")
    snapshot = path.read_bytes()
    manifest = json.loads(snapshot)
    if not isinstance(manifest, dict):
        raise TypeError("Selection must be an ID metadata object")
    lock = read_lock()
    if (
        manifest.get("dataset") != lock["dataset"]
        or manifest.get("revision") != lock["revision"]
        or manifest.get("annotation_sha256") != lock["files"]["data/mini_dev_sqlite.jsonl"]
    ):
        raise ValueError("Question selection belongs to a different dataset release")
    ids = manifest.get("question_ids")
    if (
        not isinstance(ids, list)
        or not ids
        or any(type(value) is not int or not 0 <= value < 500 for value in ids)
        or len(ids) != len(set(ids))
        or type(manifest.get("count")) is not int
        or manifest["count"] != len(ids)
    ):
        raise ValueError("Selection must contain unique original question IDs matching its count")
    excluded = manifest.get("excluded_question_ids", [])
    if not isinstance(excluded, list) or any(type(value) is not int for value in excluded):
        raise ValueError("Invalid excluded question IDs")
    if set(ids) & set(excluded):
        raise ValueError("Selection includes an explicitly excluded question")
    return ids, hashlib.sha256(snapshot).hexdigest()


def selection_ids(path: Path) -> list[int]:
    return _selection_snapshot(path)[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--selection", type=Path, help="Frozen original-question ID manifest; otherwise all 500"
    )
    parser.add_argument("--output-dir", type=Path, default=Path(".runs/qwen3-8b-full"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workflow", choices=["legacy", "grounded", "rag"], default="legacy")
    parser.add_argument("--retrieval-backend", choices=["bm25", "hybrid"])
    parser.add_argument("--embedding-model")
    parser.add_argument("--retrieval-top-k", type=int)
    parser.add_argument("--retrieval-max-bytes", type=int)
    parser.add_argument("--grounding", choices=["none", "published"], default="none")
    parser.add_argument("--allow-model-calls", action="store_true")
    args = parser.parse_args()
    if not args.allow_model_calls:
        parser.error("Pass --allow-model-calls to authorize local inference")
    raw_retrieval = {
        key: value
        for key, value in (
            ("backend", args.retrieval_backend),
            ("embedding_model", args.embedding_model),
            ("top_k", args.retrieval_top_k),
            ("max_context_bytes", args.retrieval_max_bytes),
        )
        if value is not None
    }
    retrieval_options = None
    if args.workflow != "rag" and raw_retrieval:
        parser.error("Retrieval options require --workflow rag")
    if args.workflow == "rag":
        from dcma.nlq.embeddings import validate_retrieval_options

        try:
            retrieval_options = validate_retrieval_options(raw_retrieval)
        except (TypeError, ValueError) as exc:
            parser.error(str(exc))
    paths = {name: args.output_dir / (name + ".json") for name in ("single_pass", "agent")}
    summary_path = args.output_dir / "comparison.json"
    existing_runs = any(
        path.exists() or path.with_suffix(".partial.json").exists() for path in paths.values()
    )
    if not args.resume and (existing_runs or summary_path.exists()):
        parser.error("Existing run files found; use --resume or a different output directory")
    if args.resume and any(
        path.exists() and not path.with_suffix(".partial.json").exists() for path in paths.values()
    ):
        parser.error(
            "A saved report has no checkpoint; recover its checkpoint or use a new directory"
        )
    if (
        args.resume
        and summary_path.exists()
        and not all(path.with_suffix(".partial.json").exists() for path in paths.values())
    ):
        parser.error("The saved comparison cannot resume without both original checkpoints")
    ids, selection_digest = _selection_snapshot(args.selection) if args.selection else (None, None)
    metadata = ollama_model_metadata(args.model)
    if args.workflow != "legacy" or args.grounding != "none":
        metadata["experiment"] = "rag-mcp-v1" if args.workflow == "rag" else "grounding-v2"
    if args.selection:
        metadata["selection_manifest_sha256"] = selection_digest
    budget = Budget(max_request_seconds=90)
    reports = {}
    for strategy, path in paths.items():
        print(
            f"Starting {strategy}: {len(ids) if ids else 500} original questions, local {args.model}",
            flush=True,
        )
        checkpoint = path.with_suffix(".partial.json")
        reports[strategy] = run_benchmark(
            args.root,
            strategy=strategy,
            model=args.model,
            provider_name="ollama",
            budget=budget,
            checkpoint=checkpoint,
            resume=args.resume and checkpoint.exists(),
            run_metadata=metadata,
            **({"retrieval_options": retrieval_options} if args.workflow == "rag" else {}),
            **(
                {"workflow": args.workflow, "grounding": args.grounding}
                if args.workflow != "legacy" or args.grounding != "none"
                else {}
            ),
            **({"question_ids": ids} if ids is not None else {}),
        )
        write_report(reports[strategy], path)
        if not reports[strategy]["scores"]["valid_evaluation"]:
            raise RuntimeError("Invalid evaluation; preserved results require investigation")
    summary = compare(reports["single_pass"], reports["agent"])
    summary["execution_order"] = ["single_pass", "agent"]
    summary["latency_note"] = (
        "Sequential workflows; not randomized or cache-controlled. Wall-clock latency includes "
        "local service overhead and any model loads. Caching and thermal conditions can differ."
    )
    write_report(summary, summary_path)
    print(
        json.dumps(
            {name: report["scores"]["execution_accuracy"] for name, report in reports.items()}
        )
    )


if __name__ == "__main__":
    main()
