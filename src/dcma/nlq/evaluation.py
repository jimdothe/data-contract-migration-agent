"""BIRD strict-EX scoring separated from solver inputs and preview execution.

The publisher's checksum-pinned calculate_ex function is loaded without running
its CLI/imports. It compares sets of complete row tuples, not SQL text. Resource
limits fail explicitly; truncated previews are never accepted for scoring.
"""

from __future__ import annotations

import ast
import fcntl
import hashlib
import json
import math
import multiprocessing as mp
import os
import queue
import sqlite3
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib import metadata as importlib_metadata
from pathlib import Path

from dcma.nlq.dataset import DEFAULT_ROOT, BirdDataset, sha256


def publisher_comparator(root: Path = DEFAULT_ROOT):
    dataset = BirdDataset(root)
    path = dataset.root / "upstream/evaluation_ex.py"
    if sha256(path) != dataset.lock["evaluator"]["sha256"]:
        raise ValueError("Publisher evaluator integrity failure")
    tree = ast.parse(path.read_text())
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "calculate_ex"
    )
    module = ast.Module(body=[function], type_ignores=[])
    namespace = {"set": set}
    # Only a checksum-pinned function AST is compiled; upstream imports/CLI never run.
    exec(compile(module, str(path), "exec"), {"__builtins__": {}}, namespace)  # noqa: S102
    # Function globals need the single explicitly permitted builtin.
    return type(namespace["calculate_ex"])(namespace["calculate_ex"].__code__, {"set": set})


def _tuple_rows(result: dict) -> list[tuple]:
    if result["truncated"]:
        raise ValueError("Full evaluation result exceeded resource limits")
    rows = []
    for row in result["rows"]:
        # Never silently normalize BLOB/NaN wrappers or alter publisher EX semantics.
        if any(isinstance(cell, (dict, list)) for cell in row):
            raise ValueError("Non-native evaluation value requires explicit scorer support")
        rows.append(tuple(row))
    return rows


def _worker(
    path: str,
    reference: str,
    prediction: str | None,
    root: str,
    timeout: float,
    out,
    reference_ready,
):
    from dcma.nlq.database import SQLiteDatabase

    started = time.monotonic()
    try:
        database = SQLiteDatabase(
            Path(path), timeout=timeout, max_rows=1_000_000, max_result_bytes=64 * 1024**2
        )
        result = database.execute(reference)
        reference_rows = _tuple_rows(result)
    except Exception as exc:  # noqa: BLE001 -- worker reports sanitized infrastructure errors
        out.put({"status": "reference_error", "correct": None, "error_type": type(exc).__name__})
        return
    base = {"reference_rows": len(reference_rows), "reference_nonempty": bool(reference_rows)}
    if prediction is None:
        out.put(
            {
                **base,
                "status": "reference_executed",
                "correct": None,
                "seconds": round(time.monotonic() - started, 3),
            }
        )
        return
    if not prediction.strip():
        out.put({**base, "status": "missing_prediction", "correct": False})
        return
    reference_ready.set()
    try:
        predicted = _tuple_rows(database.execute(prediction))
    except Exception as exc:  # noqa: BLE001 -- rejected/failed predictions count incorrect
        out.put(
            {
                **base,
                "status": "prediction_error",
                "correct": False,
                "error_type": type(exc).__name__,
                "seconds": round(time.monotonic() - started, 3),
            }
        )
        return
    try:
        compare = publisher_comparator(Path(root))
        correct = bool(compare(predicted, reference_rows))
    except (OSError, ValueError, TypeError, StopIteration) as exc:
        out.put({"status": "comparator_error", "correct": None, "error_type": type(exc).__name__})
        return
    out.put(
        {
            **base,
            "status": "correct" if correct else "incorrect",
            "correct": correct,
            "seconds": round(time.monotonic() - started, 3),
        }
    )


def execute_case(
    root: Path, database: Path, reference: str, prediction: str | None, timeout: float = 30
) -> dict:
    if isinstance(timeout, bool) or not math.isfinite(timeout) or timeout <= 0 or timeout > 30:
        raise ValueError("Evaluation timeout must be in (0,30] seconds")
    # Each query is interrupted internally; the parent also kills a stuck worker.
    context = mp.get_context("spawn")
    out = context.Queue(maxsize=1)
    reference_ready = context.Event()
    worker = context.Process(
        target=_worker,
        args=(str(database), reference, prediction, str(root), timeout, out, reference_ready),
        daemon=True,
    )
    worker.start()
    try:
        worker.join(timeout * (2 if prediction is not None else 1) + 5)
        if worker.is_alive():
            worker.terminate()
            worker.join(3)
            if worker.is_alive():
                worker.kill()
                worker.join()
            return {
                "status": "prediction_worker_timeout"
                if reference_ready.is_set()
                else "reference_worker_timeout",
                "correct": False if reference_ready.is_set() else None,
            }
        try:
            return out.get(timeout=1)
        except queue.Empty:
            return {
                "status": "prediction_worker_error"
                if reference_ready.is_set()
                else "reference_worker_error",
                "correct": False if reference_ready.is_set() else None,
            }
    finally:
        out.close()
        out.join_thread()


def selected_rows(dataset: BirdDataset, question_ids: list[int] | None, limit: int | None):
    rows = dataset.rows()
    if question_ids is not None:
        if any(isinstance(item, bool) or not isinstance(item, int) for item in question_ids):
            raise TypeError("Question IDs must be integers")
        if len(set(question_ids)) != len(question_ids):
            raise ValueError("Duplicate requested question IDs")
        if not set(question_ids) <= {r["question_id"] for r in rows}:
            raise ValueError("Requested question ID does not exist")
        rows = [r for r in rows if r["question_id"] in set(question_ids)]
    if limit is not None:
        if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
            raise ValueError("Limit must be positive")
        rows = rows[:limit]
    return rows


def check_references(
    root: Path = DEFAULT_ROOT,
    *,
    question_ids: list[int] | None = None,
    limit: int | None = None,
    timeout: float = 30,
    workers: int = 2,
) -> dict:
    dataset = BirdDataset(root)
    rows = selected_rows(dataset, question_ids, limit)
    paths = {name: dataset.database_path(name) for name in {r["db_id"] for r in rows}}
    publisher_comparator(root)

    def check(row):
        outcome = execute_case(root, paths[row["db_id"]], row["SQL"], None, timeout)
        print(f"Reference {row['question_id']}: {outcome['status']}", flush=True)
        return {"question_id": row["question_id"], "database_id": row["db_id"], **outcome}

    before = {name: sha256(path) for name, path in paths.items()}
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=min(max(workers, 1), 4)) as pool:
        results = list(pool.map(check, rows))
    unchanged = all(sha256(path) == before[name] for name, path in paths.items())
    return {
        "purpose": "Reference/environment validation ONLY; not agent accuracy",
        "dataset": dataset.lock["dataset"],
        "revision": dataset.lock["revision"],
        "questions_checked": len(rows),
        "reference_queries_executed": sum(r["status"] == "reference_executed" for r in results),
        "nonempty_reference_results": sum(r.get("reference_nonempty", False) for r in results),
        "source_databases_unchanged": unchanged,
        "seconds": round(time.monotonic() - started, 3),
        "results": results,
    }


def score_predictions(
    predictions: list[dict],
    root: Path = DEFAULT_ROOT,
    *,
    question_ids: list[int] | None = None,
    limit: int | None = None,
    timeout: float = 30,
) -> dict:
    dataset = BirdDataset(root)
    publisher_comparator(root)
    rows = selected_rows(dataset, question_ids, limit)
    allowed = {row["question_id"] for row in rows}
    by_id = {}
    for prediction in predictions:
        identifier = prediction.get("question_id")
        if (
            isinstance(identifier, bool)
            or not isinstance(identifier, int)
            or identifier not in allowed
        ):
            raise ValueError("Unknown prediction question_id")
        if identifier in by_id:
            raise ValueError("Duplicate prediction question_id")
        by_id[identifier] = prediction
    paths = {name: dataset.database_path(name) for name in {r["db_id"] for r in rows}}
    before = {name: sha256(path) for name, path in paths.items()}
    results = []
    for row in rows:
        prediction = by_id.get(row["question_id"], {})
        if prediction and prediction.get("database_id", row["db_id"]) != row["db_id"]:
            raise ValueError("Prediction database does not match question")
        recorded = prediction.get("run", {}).get("request")
        if recorded is not None:
            public = {
                "database_id": row["db_id"],
                "question": row["question"],
                "evidence": row.get("evidence") or "",
            }
            if recorded != public:
                raise ValueError("Recorded solver input differs from the pinned question")
        sql = prediction.get("sql")
        if sql is not None and not isinstance(sql, str):
            raise TypeError("Prediction SQL must be a string or null")
        sql = sql or ""
        outcome = execute_case(root, paths[row["db_id"]], row["SQL"], sql, timeout)
        results.append(
            {
                "question_id": row["question_id"],
                "database_id": row["db_id"],
                "difficulty": row["difficulty"],
                **outcome,
            }
        )
    valid = all(result["correct"] is not None for result in results)
    unchanged = all(sha256(path) == before[name] for name, path in paths.items())
    valid = valid and unchanged
    groups = defaultdict(list)
    for result in results:
        groups["database:" + result["database_id"]].append(result)
        groups["difficulty:" + result["difficulty"]].append(result)
    return {
        "dataset": dataset.lock["dataset"],
        "revision": dataset.lock["revision"],
        "evaluation": "BIRD publisher strict-EX comparator in bounded read-only harness",
        "metric_limitations": "Strict result-set equality ignores ordering and duplicates; one database snapshot cannot prove general SQL equivalence.",
        "evaluator_revision": dataset.lock["evaluator"]["revision"],
        "questions": len(rows),
        "submitted_predictions": len(by_id),
        "correct": sum(r["correct"] is True for r in results),
        "execution_accuracy": sum(r["correct"] is True for r in results) / len(rows)
        if valid and rows
        else None,
        "valid_evaluation": valid,
        "source_databases_unchanged": unchanged,
        "outcomes": dict(Counter(r["status"] for r in results)),
        "breakdown": {
            group: {"questions": len(items), "correct": sum(r["correct"] is True for r in items)}
            for group, items in sorted(groups.items())
        },
        "results": results,
    }


def _canonical_json(value) -> str:
    """Reject non-finite/non-JSON checkpoint inputs instead of silently changing them."""
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def _solver_fingerprint() -> dict:
    directory = Path(__file__).parent
    files = {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in (
            "agent.py",
            "providers.py",
            "database.py",
            "contracts.py",
            "evaluation.py",
            "dataset.py",
        )
    }
    project = directory.parents[2]
    project_files = {
        name: hashlib.sha256((project / name).read_bytes()).hexdigest()
        if (project / name).is_file()
        else None
        for name in ("uv.lock", "pyproject.toml")
    }
    versions = {}
    for package in ("sqlglot", "pydantic", "openai"):
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    runtime = {
        "python": sys.version,
        "python_implementation": sys.implementation.name,
        "sqlite": sqlite3.sqlite_version,
        "packages": versions,
    }
    inputs = {"files": files, "project_files": project_files, "runtime": runtime}
    return {**inputs, "sha256": hashlib.sha256(_canonical_json(inputs).encode()).hexdigest()}


def _validate_native_result(result: dict, configuration: dict) -> None:
    """Bind measured and resumed native runs to their declared provider identity."""
    if configuration["provider_factory"] is not None:
        return
    metrics = result.get("metrics", {})
    if (
        configuration.get("workflow") in {"grounded", "rag", "verified"}
        and metrics.get("workflow") != configuration["workflow"]
    ):
        raise ValueError("Recorded native workflow differs from frozen configuration")
    if configuration.get("workflow") == "verified" and metrics.get(
        "verification_options"
    ) != configuration.get("verification_options"):
        raise ValueError("Recorded verification settings differ from frozen configuration")
    for field, expected in (
        ("strategy", configuration["strategy"]),
        ("model", configuration["model"]),
        ("provider", configuration["provider_name"]),
    ):
        if metrics.get(field) != expected:
            raise ValueError("Recorded native run metadata differs from frozen configuration")
    if configuration["provider_name"] == "ollama":
        measured = metrics.get("provider_metadata", {})
        if not isinstance(measured, dict):
            raise ValueError("Recorded local model metadata is invalid")
        for setting, expected in (
            ("require_plan", configuration["provider_options"].get("require_plan", False)),
            ("think", configuration["provider_options"].get("think", False)),
            ("allow_retrieval", configuration["provider_options"].get("allow_retrieval", False)),
        ):
            if setting in measured and (
                type(measured[setting]) is not bool or measured[setting] != expected
            ):
                raise ValueError(
                    "Recorded local provider settings differ from frozen configuration"
                )
        for setting, expected in (
            ("temperature", configuration["provider_options"].get("temperature", 0)),
            ("top_p", configuration["provider_options"].get("top_p")),
            ("top_k", configuration["provider_options"].get("top_k")),
        ):
            if setting in measured and (
                isinstance(measured[setting], bool) or measured[setting] != expected
            ):
                raise ValueError(
                    "Recorded local sampling settings differ from frozen configuration"
                )
        if measured.get("preflight_verified") is True:
            for field in ("model_digest", "ollama_version", "model", "num_ctx"):
                if measured.get(field) != configuration["run_metadata"][field]:
                    raise ValueError("Local model identity changed during measurement")
        elif result["status"] == "completed":
            raise ValueError("Completed local inference lacks verified model identity")
    if (
        configuration.get("workflow") in {"rag", "verified"}
        and configuration.get("retrieval_options") is not None
        and configuration["retrieval_options"]["backend"] == "hybrid"
    ):
        calls = metrics.get("embedding_calls", 0)
        if type(calls) is not int or calls < 0:
            raise ValueError("Invalid recorded embedding call count")
        if result["status"] == "completed" and calls == 0:
            raise ValueError("Completed hybrid retrieval lacks embedding usage")
        if calls:
            expected = configuration["run_metadata"].get("embedding_model_metadata", {})
            if not expected.get("model_digest"):
                raise ValueError("Embedding inference lacks frozen model identity")
            if configuration.get("workflow") == "verified":
                candidates = metrics.get("semantic_review", {}).get("candidates", [])
                if not isinstance(candidates, list) or not 1 <= len(candidates) <= 3:
                    raise ValueError("Invalid recorded embedding candidate metadata")
                if any(
                    type(c.get("embedding_calls")) is not int or c["embedding_calls"] < 0
                    for c in candidates
                ):
                    raise ValueError("Invalid per-candidate embedding usage")
                if sum(c["embedding_calls"] for c in candidates) != calls:
                    raise ValueError("Candidate embedding calls differ from total usage")
                measured_records = [
                    c.get("embedding_metadata") for c in candidates if c["embedding_calls"]
                ]
            else:
                retrieval = metrics.get("retrieval", {})
                if not isinstance(retrieval, dict):
                    raise ValueError("Invalid recorded retrieval metadata")
                measured_records = [retrieval.get("embedding_metadata")]
            for measured in measured_records:
                if not isinstance(measured, dict):
                    raise ValueError("Embedding model identity changed during measurement")  # noqa: TRY004 - corrupt stored provenance is invalid evaluation evidence
                for field in ("model_digest", "model", "ollama_version"):
                    if measured.get(field) != expected.get(field):
                        raise ValueError("Embedding model identity changed during measurement")


@contextmanager
def _checkpoint_lock(path: Path | None):
    """Advisory locks are released by the OS on interruption; no stale lock recovery."""
    if path is None:
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_name(path.name + ".lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("This checkpoint is already in use by another benchmark") from None
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _atomic_checkpoint(path: Path, payload: dict, *, create: bool = False) -> None:
    """Publish complete JSON atomically; initial creation must never replace a file."""
    encoded = _canonical_json(payload) + "\n"
    descriptor, filename = tempfile.mkstemp(
        prefix="." + path.name + ".", suffix=".tmp", dir=path.parent
    )
    temporary = Path(filename)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        if create:
            # Unlike replace, link refuses an existing path even if another writer raced us.
            os.link(temporary, path)
        else:
            os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        temporary.unlink(missing_ok=True)


def _load_checkpoint(path: Path, configuration: dict, rows: list[dict]) -> list[dict]:
    from dcma.nlq.contracts import QueryResult

    def unique_object(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("Duplicate JSON key in checkpoint")
            result[key] = value
        return result

    if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024**2:
        raise ValueError("Checkpoint must be an existing regular JSON file below 128 MiB")
    try:
        payload = json.loads(path.read_text(), object_pairs_hook=unique_object)
        if not isinstance(payload, dict) or set(payload) != {
            "checkpoint_version",
            "configuration",
            "runs",
        }:
            raise ValueError("Unsupported checkpoint format")
        if type(payload["checkpoint_version"]) is not int or payload["checkpoint_version"] != 1:
            raise ValueError("Unsupported checkpoint version")
        if _canonical_json(payload["configuration"]) != _canonical_json(configuration):
            raise ValueError(
                "Checkpoint configuration mismatch; use a new checkpoint for changed runs"
            )
        runs = payload["runs"]
        if not isinstance(runs, list) or len(runs) > len(rows):
            raise ValueError("Invalid checkpoint run collection")
        seen = set()
        for index, recorded in enumerate(runs):
            if not isinstance(recorded, dict) or set(recorded) != {
                "question_id",
                "database_id",
                "sql",
                "run",
            }:
                raise ValueError("Invalid checkpoint run entry")
            identifier = recorded["question_id"]
            if (
                type(identifier) is not int
                or identifier in seen
                or identifier != rows[index]["question_id"]
            ):
                raise ValueError(
                    "Checkpoint contains duplicate, unknown, or out-of-order question IDs"
                )
            seen.add(identifier)
            public = _public_request(rows[index])
            result = recorded["run"]
            if not isinstance(result, dict) or result.get("request") != public:
                raise ValueError("Checkpoint solver request differs from the pinned question")
            QueryResult.model_validate(result)
            _validate_native_result(result, configuration)
            if recorded["database_id"] != public["database_id"]:
                raise ValueError("Checkpoint database differs from question")
            expected_sql = result.get("sql") if result["status"] == "completed" else None
            if recorded["sql"] != expected_sql:
                raise ValueError("Checkpoint prediction differs from its recorded run")
            if result["status"] == "completed" and (
                not isinstance(expected_sql, str)
                or not expected_sql.strip()
                or result.get("execution") is None
            ):
                raise ValueError("Completed checkpoint runs require executed SQL")
        # Detect NaN/Infinity in arbitrary metrics and preserve every original value.
        _canonical_json(runs)
        return runs
    except (KeyError, TypeError, UnicodeError) as exc:
        raise ValueError("Invalid checkpoint content") from exc


def _public_request(row: dict) -> dict:
    return {
        "database_id": row["db_id"],
        "question": row["question"],
        "evidence": row.get("evidence") or "",
    }


def _extension_fingerprint(workflow: str, grounding: str) -> dict | None:
    """Keep legacy fingerprint compatibility while binding every opted-in extension."""
    names = set()
    if grounding == "published":
        names.add("grounding.py")
    if workflow in {"grounded", "rag", "verified"}:
        names.update({"grounding.py", "workflow.py", "token_accounting.py"})
    if workflow in {"rag", "verified"}:
        names.update({"retrieval.py", "embeddings.py"})
    if workflow == "verified":
        names.update({"verified.py", "semantics.py"})
    if not names:
        return None
    files = {
        name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
        for name in sorted(names)
    }
    return {"files": files, "sha256": hashlib.sha256(_canonical_json(files).encode()).hexdigest()}


def run_benchmark(
    root: Path = DEFAULT_ROOT,
    *,
    strategy: str = "agent",
    model: str | None = None,
    question_ids: list[int] | None = None,
    limit: int | None = None,
    budget=None,
    provider_factory=None,
    checkpoint: Path | None = None,
    provider_name: str = "openai",
    provider_options: dict | None = None,
    resume: bool = False,
    preview_rows: int = 20,
    preview_bytes: int = 8192,
    run_metadata: dict | None = None,
    workflow: str = "legacy",
    grounding: str = "none",
    retrieval_options: dict | None = None,
    verification_options: dict | None = None,
) -> dict:
    """Measure a frozen question selection with atomic, strictly bound checkpoints.

    Resumption preserves all completed/failed/abstained records exactly and never
    retries them to improve the score. Only not-yet-recorded questions are run.
    Provider factories are an injection seam; they never imply free local inference.
    """
    from dcma.nlq.agent import Budget, run_query
    from dcma.nlq.contracts import QueryRequest, QueryResult
    from dcma.nlq.database import SQLiteDatabase
    from dcma.nlq.providers import create_provider, ollama_model_metadata, validate_ollama_host

    started = time.monotonic()
    if workflow not in {"legacy", "grounded", "rag", "verified"}:
        raise ValueError("Unknown benchmark workflow")
    verification_config = None
    if workflow == "verified":
        from dcma.nlq.verified import validate_verification_options

        verification_config = validate_verification_options(verification_options)
    elif verification_options is not None:
        raise ValueError("Verification settings require the verified workflow")
    uses_retrieval = workflow == "rag" or (
        workflow == "verified" and verification_config["context_mode"] == "rag"
    )
    if not uses_retrieval and retrieval_options is not None:
        raise ValueError("Retrieval options require the rag workflow")
    retrieval_config = None
    if uses_retrieval:
        from dcma.nlq.embeddings import validate_retrieval_options

        retrieval_config = validate_retrieval_options(retrieval_options)
    if grounding not in {"none", "published"}:
        raise ValueError("Unknown metadata grounding mode")
    if strategy not in {"agent", "single_pass"}:
        raise ValueError("Unknown benchmark strategy")
    if provider_name not in {"openai", "ollama"}:
        raise ValueError("Unknown model provider")
    if type(preview_rows) is not int or not 1 <= preview_rows <= 1000:
        raise ValueError("preview_rows must be an integer in [1,1000]")
    if type(preview_bytes) is not int or not 1 <= preview_bytes <= 1_048_576:
        raise ValueError("preview_bytes must be an integer in [1,1048576]")
    if resume and checkpoint is None:
        raise ValueError("Resuming requires a checkpoint path")
    if provider_options is not None and not isinstance(provider_options, dict):
        raise TypeError("provider_options must be a dictionary")
    if run_metadata is not None and not isinstance(run_metadata, dict):
        raise TypeError("run_metadata must be a dictionary")
    options = dict(provider_options or {})
    metadata = dict(run_metadata or {})
    if set(options) - {
        "ollama_host",
        "num_ctx",
        "think",
        "require_plan",
        "temperature",
        "top_p",
        "top_k",
        "allow_retrieval",
    }:
        raise ValueError("Unrecognized provider options")
    if "think" in options and type(options["think"]) is not bool:
        raise TypeError("think must be a boolean")
    if "temperature" in options and (
        isinstance(options["temperature"], bool)
        or not isinstance(options["temperature"], (int, float))
        or not math.isfinite(options["temperature"])
        or not 0 <= options["temperature"] <= 2
    ):
        raise ValueError("temperature must be finite and in [0,2]")
    if options.get("top_p") is not None and (
        isinstance(options["top_p"], bool)
        or not isinstance(options["top_p"], (int, float))
        or not math.isfinite(options["top_p"])
        or not 0 < options["top_p"] <= 1
    ):
        raise ValueError("top_p must be in (0,1]")
    if options.get("top_k") is not None and (
        type(options["top_k"]) is not int or not 1 <= options["top_k"] <= 1000
    ):
        raise ValueError("top_k must be an integer in [1,1000]")
    if "require_plan" in options and type(options["require_plan"]) is not bool:
        raise TypeError("require_plan must be a boolean")
    if "allow_retrieval" in options and type(options["allow_retrieval"]) is not bool:
        raise TypeError("allow_retrieval must be a boolean")
    if not uses_retrieval and options.get("allow_retrieval"):
        raise ValueError("Retrieval actions require the rag workflow")
    if workflow in {"grounded", "rag", "verified"}:
        if options.get("require_plan") is False:
            raise ValueError("Grounded and RAG workflows require typed plans")
        options["require_plan"] = True
        if uses_retrieval:
            if options.get("allow_retrieval") is False:
                raise ValueError("RAG workflow requires retrieval actions")
            options["allow_retrieval"] = True
            if workflow == "rag":
                from dcma.nlq.workflow import run_rag_query

                selected_runner = run_rag_query
        else:
            from dcma.nlq.workflow import run_grounded_query

            selected_runner = run_grounded_query
        if workflow == "verified":
            from dcma.nlq.verified import run_verified_query

            selected_runner = run_verified_query
    else:
        selected_runner = run_query
    native_provider = provider_factory is None
    if native_provider and provider_name == "openai":
        if (
            options.get("think", False)
            or options.get("temperature", 0) != 0
            or options.get("top_p") is not None
            or options.get("top_k") is not None
        ):
            raise ValueError("Generation controls are supported only by the local provider")
        model = model or os.environ.get("OPENAI_MODEL")
        if not model:
            raise ValueError("Set OPENAI_MODEL or pass an explicit model")
    if native_provider and provider_name == "ollama":
        model = model or os.environ.get("OLLAMA_MODEL") or "qwen3:8b"
        retained_options = {
            key: value
            for key, value in options.items()
            if key in {"require_plan", "temperature", "top_p", "top_k", "allow_retrieval"}
        }
        options = {
            "ollama_host": options.get("ollama_host")
            or os.environ.get("OLLAMA_HOST")
            or "http://127.0.0.1:11434",
            "num_ctx": options.get("num_ctx", 40960),
            "think": options.get("think", False),
            **retained_options,
        }
        options["ollama_host"] = validate_ollama_host(options["ollama_host"])
        attested = ollama_model_metadata(model, options["ollama_host"], num_ctx=options["num_ctx"])
        if any(metadata[key] != value for key, value in attested.items() if key in metadata):
            raise ValueError("Supplied run metadata differs from the verified local model")
        metadata.update(attested)
    if native_provider and retrieval_config and retrieval_config["backend"] == "hybrid":
        from dcma.nlq.embeddings import create_embedding_provider

        embedding = create_embedding_provider(retrieval_config)
        attested_embedding = embedding.attest(timeout_seconds=10)
        if not isinstance(attested_embedding, dict) or not attested_embedding.get("model_digest"):
            raise ValueError("Embedding model attestation is unavailable")
        supplied = metadata.get("embedding_model_metadata")
        if supplied is not None and supplied != attested_embedding:
            raise ValueError("Supplied embedding identity differs from the verified local model")
        metadata["embedding_model_metadata"] = attested_embedding
    checkpoint = Path(checkpoint) if checkpoint is not None else None

    dataset = BirdDataset(root)
    rows = selected_rows(dataset, question_ids, limit)
    if not rows:
        raise ValueError("A benchmark must select at least one published question")
    paths = {name: dataset.database_path(name) for name in {r["db_id"] for r in rows}}
    catalogs = {}
    if grounding == "published":
        from dcma.nlq.grounding import PublishedCatalog

        catalogs = {name: PublishedCatalog.from_bird(root, name) for name in paths}
    budget = budget or Budget()
    fingerprint = _solver_fingerprint()
    extension_fingerprint = _extension_fingerprint(workflow, grounding)
    database_hashes = {name: sha256(path) for name, path in paths.items()}
    configuration = {
        "dataset": dataset.lock["dataset"],
        "revision": dataset.lock["revision"],
        "dataset_lock_sha256": hashlib.sha256(_canonical_json(dataset.lock).encode()).hexdigest(),
        "question_ids": [row["question_id"] for row in rows],
        "strategy": strategy,
        "workflow": workflow,
        "grounding": grounding,
        "retrieval_options": retrieval_config,
        "verification_options": verification_config,
        "catalog_provenance": {name: catalog.provenance for name, catalog in catalogs.items()},
        "model": model,
        "provider_name": provider_name,
        "provider_options": options,
        "provider_factory": None
        if native_provider
        else f"{provider_factory.__module__}.{getattr(provider_factory, '__qualname__', type(provider_factory).__qualname__)}",
        "budget": vars(budget),
        "preview_rows": preview_rows,
        "preview_bytes": preview_bytes,
        "metadata_bytes": 65_536,
        "solver_code": fingerprint,
        "extension_code": extension_fingerprint,
        "database_sha256": database_hashes,
        "run_metadata": metadata,
    }
    # Copy caller-owned mutable options/metadata so they cannot drift during a run.
    configuration = json.loads(_canonical_json(configuration))
    options = configuration["provider_options"]
    publisher_comparator(root)  # Fail before model calls if scoring infrastructure is untrusted.

    with _checkpoint_lock(checkpoint):
        if checkpoint and checkpoint.exists() and not resume:
            raise ValueError("Checkpoint already exists; pass resume=True or choose a new path")
        if resume:
            runs = _load_checkpoint(checkpoint, configuration, rows)
        else:
            runs = []
            if checkpoint:
                _atomic_checkpoint(
                    checkpoint,
                    {"checkpoint_version": 1, "configuration": configuration, "runs": runs},
                    create=True,
                )
        reused = len(runs)
        for row in rows[reused:]:
            # Only the public allowlist crosses the solver boundary, never gold SQL.
            public = _public_request(row)
            provider = (
                provider_factory()
                if provider_factory
                else create_provider(provider=provider_name, model=model, **options)
            )
            catalog_options = {"catalog": catalogs[row["db_id"]]} if catalogs else {}
            runner_options = {"retrieval_options": retrieval_config} if uses_retrieval else {}
            if workflow == "verified":
                runner_options["verification_options"] = verification_config
            result = selected_runner(
                SQLiteDatabase(
                    paths[row["db_id"]],
                    max_rows=preview_rows,
                    max_result_bytes=preview_bytes,
                    max_metadata_bytes=65_536,
                    **catalog_options,
                ),
                QueryRequest(**public),
                strategy,
                provider,
                budget,
                **runner_options,
            )
            QueryResult.model_validate(result)
            if result["request"] != public:
                raise ValueError("Solver result request differs from its pinned input")
            _validate_native_result(result, configuration)
            if _solver_fingerprint() != fingerprint:
                raise ValueError("Solver code changed during measurement; benchmark aborted")
            if _extension_fingerprint(workflow, grounding) != extension_fingerprint:
                raise ValueError(
                    "Grounded extension code changed during measurement; benchmark aborted"
                )
            runs.append(
                {
                    "question_id": row["question_id"],
                    "database_id": row["db_id"],
                    "sql": result.get("sql") if result["status"] == "completed" else None,
                    "run": result,
                }
            )
            if checkpoint:
                _atomic_checkpoint(
                    checkpoint,
                    {"checkpoint_version": 1, "configuration": configuration, "runs": runs},
                )
            print(f"Question {row['question_id']}: {result['status']}", flush=True)
        if _solver_fingerprint() != fingerprint:
            raise ValueError("Solver code changed during measurement; benchmark aborted")
        if _extension_fingerprint(workflow, grounding) != extension_fingerprint:
            raise ValueError(
                "Grounded extension code changed during measurement; benchmark aborted"
            )
        if any(sha256(path) != database_hashes[name] for name, path in paths.items()):
            raise ValueError("Source database changed during measurement; benchmark aborted")
        scores = score_predictions(runs, root, question_ids=question_ids, limit=limit)

    metrics = [entry["run"].get("metrics", {}) for entry in runs]
    latencies = [
        m["seconds"]
        for m in metrics
        if isinstance(m.get("seconds"), (int, float)) and not isinstance(m["seconds"], bool)
    ]
    local = native_provider and provider_name == "ollama"
    status_counts = dict(Counter(entry["run"]["status"] for entry in runs))

    def reported_total(field):
        return sum(
            m.get(field, 0)
            for m in metrics
            if type(m.get(field, 0)) is int and m.get(field, 0) >= 0
        )

    return {
        "dataset": dataset.lock["dataset"],
        "revision": dataset.lock["revision"],
        "purpose": "Local evaluation on a published development benchmark, not external blind testing",
        "strategy": strategy,
        "workflow": workflow,
        "grounding": grounding,
        "model": model,
        "provider": provider_name,
        "budget": vars(budget),
        "configuration": configuration,
        "scores": scores,
        "operations": {
            "resumed_runs": reused,
            "new_runs": len(runs) - reused,
            "seconds_this_invocation": round(time.monotonic() - started, 3),
            "reported_run_seconds": round(sum(latencies), 3),
            "median_seconds": statistics.median(latencies) if latencies else None,
            "p95_seconds": sorted(latencies)[max(0, math.ceil(len(latencies) * 0.95) - 1)]
            if latencies
            else None,
            "reported_input_tokens": reported_total("input_tokens"),
            "reported_output_tokens": reported_total("output_tokens"),
            "embedding_input_tokens": reported_total("embedding_input_tokens"),
            "embedding_calls": reported_total("embedding_calls"),
            "embedding_usage_unavailable_calls": reported_total(
                "embedding_usage_unavailable_calls"
            ),
            "total_inference_tokens": reported_total("input_tokens")
            + reported_total("output_tokens")
            + reported_total("embedding_input_tokens"),
            "inference_usage_complete": reported_total("usage_unavailable_calls") == 0
            and reported_total("embedding_usage_unavailable_calls") == 0,
            "embedding_index_scope": "Cold metadata corpus vectors per question; no global index cache"
            if retrieval_config and retrieval_config["backend"] == "hybrid"
            else None,
            "usage_unavailable_calls": reported_total("usage_unavailable_calls"),
            "tool_calls": reported_total("tool_calls"),
            "tool_errors": reported_total("tool_errors"),
            "repairs": reported_total("repairs"),
            "run_statuses": status_counts,
            "failed_runs": status_counts.get("failed", 0),
            "abstained_runs": status_counts.get("abstained", 0),
            "cost_usd": 0.0 if local else None,
            "cost_scope": "Model provider API fees only; runtime, hardware, and electricity excluded",
            "api_fee_usd": 0.0 if local else None,
            "cost_note": "Native local Ollama has no paid API fee; hardware/runtime costs are not measured"
            if local
            else "No invented pricing; provider API fees are unknown, retain reported token usage per run",
        },
        "runs": runs,
    }
