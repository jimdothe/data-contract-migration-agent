"""BIRD SQL Agent commands. Acquisition and reference checks never call an LLM."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from dcma.nlq.dataset import DEFAULT_ROOT, acquire, audit


def write_report(value: dict, output: Path | None):
    rendered = json.dumps(value, indent=2) + "\n"
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered)
        print(f"Report: {output}")
    else:
        print(rendered)


def _retrieval_arguments(parser):
    parser.add_argument("--retrieval-backend", choices=["bm25", "hybrid"])
    parser.add_argument("--embedding-model")
    parser.add_argument("--retrieval-top-k", type=int)
    parser.add_argument("--retrieval-max-bytes", type=int)


def _verification_arguments(parser):
    parser.add_argument("--candidate-count", type=int, choices=[1, 3])
    parser.add_argument("--context-mode", choices=["full", "rag"])
    parser.add_argument("--semantic-policy", choices=["audit", "enforce"])
    parser.add_argument("--value-probe-limit", type=int)


def _request_deadline(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or not 0 < value <= 90
    ):
        raise ValueError("Request deadline must be finite and in (0,90] seconds")
    return float(value)


def _cli_verification_options(args, parser):
    raw = {
        name: getattr(args, name)
        for name in ("candidate_count", "context_mode", "semantic_policy", "value_probe_limit")
        if getattr(args, name) is not None
    }
    if args.workflow != "verified":
        if raw:
            parser.error("Verification options require --workflow verified")
        return None
    from dcma.nlq.verified import validate_verification_options

    try:
        return validate_verification_options(raw)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))


def _cli_retrieval_options(args, parser, verification_options=None):
    raw = {
        key: value
        for key, value in (
            ("backend", args.retrieval_backend),
            ("embedding_model", args.embedding_model),
            ("top_k", args.retrieval_top_k),
            ("max_context_bytes", args.retrieval_max_bytes),
        )
        if value is not None
    }
    enabled = args.workflow == "rag" or (
        args.workflow == "verified" and verification_options["context_mode"] == "rag"
    )
    if not enabled:
        if raw:
            parser.error("Retrieval options require --workflow rag or verified --context-mode rag")
        return None
    if raw.get("backend") == "hybrid" and args.ollama_host is not None:
        raw["ollama_host"] = args.ollama_host
    from dcma.nlq.embeddings import validate_retrieval_options

    try:
        return validate_retrieval_options(raw)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("acquire", "audit", "reference-check", "score", "benchmark"):
        command = commands.add_parser(name)
        command.add_argument("--root", type=Path, default=DEFAULT_ROOT)
        command.add_argument("--output", type=Path)
        if name == "acquire":
            command.add_argument("--database-id", action="append")
        if name in ("reference-check", "score", "benchmark"):
            command.add_argument("--question-id", type=int, action="append")
            command.add_argument("--limit", type=int)
        if name in ("reference-check", "score"):
            command.add_argument("--timeout", type=float, default=30)
        if name == "reference-check":
            command.add_argument("--workers", type=int, default=2)
        if name == "score":
            command.add_argument("--predictions", type=Path, required=True)
        if name == "benchmark":
            command.add_argument("--strategy", choices=["agent", "single_pass"], default="agent")
            command.add_argument(
                "--workflow", choices=["legacy", "grounded", "rag", "verified"], default="legacy"
            )
            _retrieval_arguments(command)
            _verification_arguments(command)
            command.add_argument("--grounding", choices=["none", "published"], default="none")
            command.add_argument("--model", required=True)
            command.add_argument("--provider", choices=["openai", "ollama"], default="openai")
            command.add_argument(
                "--response-mode",
                choices=["decision", "sql_only"],
                default="decision",
                help="Direct benchmark supports decision only; SQL-only profiles use the experiment scripts",
            )
            command.add_argument("--ollama-host")
            command.add_argument("--num-ctx", type=int, default=40960)
            command.add_argument("--think", action="store_true")
            command.add_argument("--temperature", type=float)
            command.add_argument("--top-p", type=float)
            command.add_argument("--top-k", type=int)
            command.add_argument("--allow-model-calls", action="store_true")
            command.add_argument("--max-turns", type=int, default=10)
            command.add_argument("--max-tokens", type=int, default=60000)
            command.add_argument("--max-seconds", type=float, default=180)
            command.add_argument("--max-request-seconds", type=float, default=45)
            command.add_argument("--max-output-tokens", type=int, default=2400)
            command.add_argument("--preview-rows", type=int, default=20)
            command.add_argument("--preview-bytes", type=int, default=8192)
            command.add_argument("--resume", action="store_true")
    query = commands.add_parser("query")
    query.add_argument("--database", type=Path, required=True)
    query.add_argument("--database-id")
    query.add_argument("--question", required=True)
    query.add_argument("--evidence", default="")
    query.add_argument("--strategy", choices=["agent", "single_pass"], default="agent")
    query.add_argument(
        "--workflow", choices=["legacy", "grounded", "rag", "verified"], default="legacy"
    )
    _retrieval_arguments(query)
    _verification_arguments(query)
    query.add_argument("--grounding", choices=["none", "published"], default="none")
    query.add_argument("--metadata-root", type=Path)
    query.add_argument("--model", required=True)
    query.add_argument("--provider", choices=["openai", "ollama"], default="openai")
    query.add_argument("--response-mode", choices=["decision", "sql_only"], default="decision")
    query.add_argument(
        "--max-request-seconds",
        type=float,
        help="Per-request deadline in (0,90] seconds; default 45",
    )
    query.add_argument("--ollama-host")
    query.add_argument("--num-ctx", type=int, default=40960)
    query.add_argument("--think", action="store_true")
    query.add_argument("--temperature", type=float)
    query.add_argument("--top-p", type=float)
    query.add_argument("--top-k", type=int)
    query.add_argument("--allow-model-calls", action="store_true")
    query.add_argument("--output", type=Path)
    serve = commands.add_parser("serve")
    serve.add_argument("--config", type=Path)
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    generation_options = {}
    retrieval_options = None
    verification_options = None
    if args.command in {"benchmark", "query"}:
        try:
            if args.max_request_seconds is not None:
                _request_deadline(args.max_request_seconds)
        except ValueError as exc:
            parser.error(str(exc))
        if args.response_mode == "sql_only":
            if args.command == "benchmark":
                parser.error(
                    "Use scripts/run_sql_experiments.py or scripts/run_verified_experiments.py for SQL-only benchmark profiles"
                )
            if args.provider != "ollama" or args.workflow == "legacy":
                parser.error(
                    "SQL-only responses require --provider ollama and grounded, rag, or verified workflow"
                )
        verification_options = _cli_verification_options(args, parser)
        retrieval_options = _cli_retrieval_options(args, parser, verification_options)
        if args.think:
            generation_options["think"] = True
        for name in ("temperature", "top_p", "top_k"):
            if getattr(args, name) is not None:
                generation_options[name] = getattr(args, name)
        if args.provider == "openai" and (
            args.think
            or (args.temperature is not None and args.temperature != 0)
            or args.top_p is not None
            or args.top_k is not None
        ):
            parser.error("Generation controls are supported only with --provider ollama")
    if args.command == "acquire":
        write_report(acquire(args.root, args.database_id), args.output)
    elif args.command == "audit":
        write_report(audit(args.root), args.output)
    elif args.command == "reference-check":
        from dcma.nlq.evaluation import check_references

        report = check_references(
            args.root,
            question_ids=args.question_id,
            limit=args.limit,
            timeout=args.timeout,
            workers=args.workers,
        )
        write_report(report, args.output)
        if report["reference_queries_executed"] != report["questions_checked"]:
            raise SystemExit(1)
    elif args.command == "score":
        from dcma.nlq.evaluation import score_predictions

        predictions = json.loads(args.predictions.read_text())
        if isinstance(predictions, dict):
            from dcma.nlq.dataset import read_lock

            if predictions.get("revision", read_lock()["revision"]) != read_lock()["revision"]:
                parser.error("Predictions belong to a different dataset revision")
            if "runs" not in predictions and "predictions" not in predictions:
                parser.error("Prediction report must contain runs or predictions")
            predictions = predictions.get("runs", predictions.get("predictions"))
        if not isinstance(predictions, list):
            parser.error("Predictions must be a list")
        report = score_predictions(
            predictions,
            args.root,
            question_ids=args.question_id,
            limit=args.limit,
            timeout=args.timeout,
        )
        write_report(report, args.output)
        if not report["valid_evaluation"]:
            raise SystemExit(1)
    elif args.command == "benchmark":
        if not args.allow_model_calls:
            parser.error("Benchmarking invokes a model; pass --allow-model-calls explicitly")
        if args.resume and not args.output:
            parser.error("--resume requires --output for a durable checkpoint")
        if args.output and args.output.exists():
            parser.error("Output report already exists; select a new output path")
        from dcma.nlq.agent import Budget
        from dcma.nlq.evaluation import run_benchmark

        provider_options = dict(generation_options)
        run_metadata = {}
        if args.provider == "ollama":
            from dcma.nlq.providers import ollama_model_metadata

            provider_options.update({"ollama_host": args.ollama_host, "num_ctx": args.num_ctx})
            run_metadata = ollama_model_metadata(args.model, args.ollama_host, num_ctx=args.num_ctx)
        report = run_benchmark(
            args.root,
            strategy=args.strategy,
            model=args.model,
            question_ids=args.question_id,
            limit=args.limit,
            budget=Budget(
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                max_seconds=args.max_seconds,
                max_request_seconds=args.max_request_seconds,
                max_output_tokens=args.max_output_tokens,
            ),
            checkpoint=args.output.with_suffix(".partial.json") if args.output else None,
            provider_name=args.provider,
            provider_options=provider_options,
            preview_rows=args.preview_rows,
            preview_bytes=args.preview_bytes,
            resume=args.resume,
            run_metadata=run_metadata,
            workflow=args.workflow,
            grounding=args.grounding,
            **({"retrieval_options": retrieval_options} if retrieval_options is not None else {}),
            **(
                {"verification_options": verification_options}
                if args.workflow == "verified"
                else {}
            ),
        )
        write_report(report, args.output)
        if not report["scores"]["valid_evaluation"]:
            raise SystemExit(1)
    elif args.command == "query":
        if not args.allow_model_calls:
            parser.error("Querying invokes a model; pass --allow-model-calls explicitly")
        if args.grounding == "published" and (not args.metadata_root or not args.database_id):
            parser.error("Published grounding requires explicit --metadata-root and --database-id")
        if args.metadata_root and args.grounding != "published":
            parser.error("Use --grounding published when supplying --metadata-root")
        from dcma.nlq.agent import run_query
        from dcma.nlq.contracts import QueryRequest
        from dcma.nlq.database import SQLiteDatabase
        from dcma.nlq.providers import create_provider, ollama_model_metadata

        provider_options = dict(generation_options)
        if args.workflow == "verified":
            from dcma.nlq.verified import run_verified_query

            selected_runner = run_verified_query
            provider_options["require_plan"] = True
            if retrieval_options is not None:
                provider_options["allow_retrieval"] = True
        elif args.workflow in {"grounded", "rag"}:
            provider_options["require_plan"] = True
            if args.workflow == "rag":
                from dcma.nlq.workflow import run_rag_query

                selected_runner = run_rag_query
                provider_options["allow_retrieval"] = True
            else:
                from dcma.nlq.workflow import run_grounded_query

                selected_runner = run_grounded_query
        else:
            selected_runner = run_query
        catalog_options = {}
        if args.grounding == "published":
            from dcma.nlq.grounding import PublishedCatalog

            try:
                catalog = PublishedCatalog.from_bird(args.metadata_root, args.database_id)
                catalog.verify_database(args.database)
            except (ValueError, OSError):
                parser.error(
                    "Published grounding requires the pinned metadata and exact original database snapshot"
                )
            catalog_options["catalog"] = catalog
        if args.provider == "ollama":
            local_metadata = ollama_model_metadata(
                args.model, args.ollama_host, num_ctx=args.num_ctx
            )
            provider_options.update({"ollama_host": args.ollama_host, "num_ctx": args.num_ctx})

        if args.response_mode == "sql_only":
            from dcma.nlq.sql_provider import SQLOnlyOllamaProvider

            sql_options = {key: value for key, value in generation_options.items()}
            provider = SQLOnlyOllamaProvider(
                args.model,
                host=args.ollama_host,
                num_ctx=args.num_ctx,
                expected_metadata=local_metadata,
                **sql_options,
            )
        else:
            provider = create_provider(args.provider, args.model, **provider_options)
        budget_options = {}
        if (
            args.workflow == "verified"
            or args.max_request_seconds is not None
            or args.response_mode == "sql_only"
        ):
            from dcma.nlq.agent import Budget

            budget_options["budget"] = Budget(max_request_seconds=args.max_request_seconds or 45)

        report = selected_runner(
            SQLiteDatabase(args.database, **catalog_options),
            QueryRequest(
                database_id=args.database_id or args.database.stem,
                question=args.question,
                evidence=args.evidence,
            ),
            args.strategy,
            provider,
            **budget_options,
            **({"retrieval_options": retrieval_options} if retrieval_options is not None else {}),
            **(
                {"verification_options": verification_options}
                if args.workflow == "verified"
                else {}
            ),
        )
        if isinstance(report.get("metrics"), dict):
            report["metrics"]["execution_profile"] = {
                "response_mode": args.response_mode,
                "think": bool(args.think),
                "max_request_seconds": args.max_request_seconds or 45,
            }
        write_report(report, args.output)
        if report["status"] != "completed":
            raise SystemExit(1)
    elif args.command == "serve":
        if args.host not in {"127.0.0.1", "localhost", "::1"}:
            parser.error("Local-only: remote hosting needs authentication and deployment review")
        import uvicorn

        from dcma.nlq.api import create_app

        default_config = DEFAULT_ROOT / "connections.json"
        config = args.config or (default_config if default_config.exists() else None)
        uvicorn.run(create_app(config), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
