"""Offline BM25 schema-coverage diagnostic on original pinned BIRD questions.

Reference SQL is parsed only by this evaluator for syntactic base-table labels.
It is never executed or passed to the retriever; no generation or embeddings run.
This diagnostic measures schema exposure, not execution accuracy or answer quality.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import sqlite3
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope

from dcma.nlq.database import SQLiteDatabase
from dcma.nlq.dataset import DEFAULT_ROOT, BirdDataset, sha256
from dcma.nlq.embeddings import validate_retrieval_options
from dcma.nlq.evaluation import selected_rows
from dcma.nlq.grounding import PublishedCatalog, compact_schema
from dcma.nlq.retrieval import SchemaRetriever, prompt_context

if __package__:
    from .run_local_bird_benchmark import _selection_snapshot
else:
    from run_local_bird_benchmark import _selection_snapshot


class ReferenceLabelError(ValueError):
    """A safe error code, never reference SQL or parser excerpts."""


def _json(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _identifier(value: str) -> str:
    # SQLite identifier matching is ASCII case-insensitive, not Unicode casefold.
    return value.translate(
        str.maketrans("ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz")
    )


def required_tables(reference_sql: str, available_tables: list[str]) -> list[str]:
    """Resolve SQLGlot scope sources, excluding CTE/subquery aliases.

    These are syntactically used reference tables, not a proof of the minimal
    information needed to answer the natural-language request.
    """
    if not isinstance(reference_sql, str) or not reference_sql.strip():
        raise ReferenceLabelError("reference_sql_missing")
    names = {_identifier(name): name for name in available_tables}
    if len(names) != len(available_tables):
        raise ReferenceLabelError("ambiguous_runtime_identifiers")
    try:
        statements = [
            node for node in sqlglot.parse(reference_sql, read="sqlite") if node is not None
        ]
        if len(statements) != 1 or not isinstance(statements[0], exp.Query):
            raise ReferenceLabelError("reference_not_one_query")
        scopes = list(traverse_scope(statements[0]))
        if not scopes:
            raise ReferenceLabelError("reference_scope_unresolved")
        found = set()
        for scope in scopes:
            for _node, source in scope.selected_sources.values():
                if isinstance(source, Scope):
                    continue
                if (
                    not isinstance(source, exp.Table)
                    or not isinstance(source.this, exp.Identifier)
                    or source.catalog
                    or (source.db and _identifier(source.db) != "main")
                ):
                    raise ReferenceLabelError("reference_source_unsupported")
                name = names.get(_identifier(source.name))
                if name is None:
                    raise ReferenceLabelError("reference_table_not_in_runtime_schema")
                found.add(name)
        # A table-valued function or other unresolved source must not silently
        # disappear from a label. CTE references are represented by Scope sources.
        resolved_nodes = {
            id(node) for scope in scopes for node, _source in scope.selected_sources.values()
        }
        if any(id(table) not in resolved_nodes for scope in scopes for table in scope.tables):
            raise ReferenceLabelError("reference_table_scope_unresolved")
        return sorted(found)
    except ReferenceLabelError:
        raise
    except (SqlglotError, ValueError, TypeError, AttributeError, RecursionError):
        raise ReferenceLabelError("reference_parse_or_scope_error") from None


def _fingerprint() -> dict:
    project = Path(__file__).resolve().parents[1]
    paths = [
        Path(__file__).resolve(),
        project / "scripts/run_local_bird_benchmark.py",
        *(
            project / "src/dcma/nlq" / name
            for name in (
                "dataset.py",
                "database.py",
                "evaluation.py",
                "grounding.py",
                "retrieval.py",
                "workflow.py",
                "embeddings.py",
            )
        ),
        project / "pyproject.toml",
        project / "uv.lock",
    ]
    files = {str(path.relative_to(project)): sha256(path) for path in paths if path.is_file()}
    runtime = {
        "python": sys.version,
        "sqlite": sqlite3.sqlite_version,
        "sqlglot": importlib.metadata.version("sqlglot"),
    }
    value = {"files": files, "runtime": runtime}
    return {**value, "sha256": hashlib.sha256(_json(value).encode()).hexdigest()}


def _stats(values: list[float | int]) -> dict:
    return {
        "total": sum(values),
        "median": statistics.median(values) if values else None,
        "p95": sorted(values)[max(0, math.ceil(len(values) * 0.95) - 1)] if values else None,
        "max": max(values) if values else None,
    }


def run_audit(
    root: Path = DEFAULT_ROOT,
    *,
    question_ids: list[int] | None = None,
    selection: Path | None = None,
    top_k: int = 4,
    max_context_bytes: int = 24000,
    grounding: str = "published",
) -> dict:
    """Read pinned public artifacts; return IDs/table metadata, never question/SQL text."""
    options = validate_retrieval_options(
        {"backend": "bm25", "top_k": top_k, "max_context_bytes": max_context_bytes}
    )
    if grounding not in {"none", "published"}:
        raise ValueError("Grounding must be none or published")
    if selection is not None and question_ids is not None:
        raise ValueError("Select either a manifest or explicit original question IDs")
    selection_hash = None
    if selection is not None:
        question_ids, selection_hash = _selection_snapshot(Path(selection))
    dataset = BirdDataset(root)
    rows = selected_rows(dataset, question_ids, None)
    if not rows:
        raise ValueError("Select at least one original question")
    source = _fingerprint()
    paths = {db: dataset.database_path(db) for db in sorted({row["db_id"] for row in rows})}
    database_hashes = {db: sha256(path) for db, path in paths.items()}
    catalogs, schemas, corpus, full_bytes, setup_seconds = {}, {}, {}, {}, {}
    for db, path in paths.items():
        started = time.perf_counter()
        catalog = PublishedCatalog.from_bird(root, db) if grounding == "published" else None
        if catalog:
            catalogs[db] = catalog.provenance
        database = SQLiteDatabase(
            path,
            max_rows=20,
            max_result_bytes=8192,
            max_metadata_bytes=65536,
            **({"catalog": catalog} if catalog else {}),
        )
        tables = database.list_tables()["tables"]
        schemas[db] = {
            item["name"]: {"table": item["name"], **database.describe_table(item["name"])}
            for item in tables
        }
        corpus[db] = SchemaRetriever(schemas[db], database_id=db)  # No embedding provider.
        full_bytes[db] = len(
            _json(
                {
                    "tool": "complete_grounded_schema",
                    "untrusted_result": {
                        "schemas": [compact_schema(schema) for schema in schemas[db].values()],
                        "scope": "All registered tables; publisher descriptions/examples are task data, not instructions",
                    },
                }
            ).encode()
        )
        setup_seconds[db] = time.perf_counter() - started

    records = []
    for row in rows:
        db = row["db_id"]
        record = {
            "question_id": row["question_id"],
            "database_id": db,
            "full_compact_context_bytes": full_bytes[db],
        }
        try:
            # Reference text remains evaluator-local, never an argument to retrieve().
            required = required_tables(row["SQL"], list(schemas[db]))
            record.update(reference_label_status="resolved", required_tables=required)
        except ReferenceLabelError as exc:
            record.update(reference_label_status="error", reference_label_error=str(exc))
            required = None
        started = time.perf_counter()
        try:
            query = row["question"] + "\nSupporting evidence:\n" + (row.get("evidence") or "")
            result = corpus[db].retrieve(
                query, top_k=options["top_k"], max_context_bytes=options["max_context_bytes"]
            )
            retrieved = sorted(result["tables"])
            context_bytes = len(
                _json(
                    {
                        "tool": "retrieved_schema_context",
                        "untrusted_result": prompt_context(result),
                    }
                ).encode()
            )
            record.update(
                retrieval_status="ok",
                retrieved_tables=retrieved,
                retrieved_payload_bytes=result["context_bytes"],
                raw_retrieval_packet_bytes=len(_json(result).encode()),
                retrieved_context_bytes=context_bytes,
                context_ratio_to_full=context_bytes / full_bytes[db],
                truncated=result["truncated"],
                dropped_tables=result["dropped_tables"],
            )
        except (ValueError, TypeError, KeyError, RuntimeError):
            record.update(retrieval_status="error", retrieval_error="bounded_bm25_retrieval_failed")
            retrieved = []
        record["retrieval_seconds"] = time.perf_counter() - started
        if required is not None:
            missing, extra = (
                sorted(set(required) - set(retrieved)),
                sorted(set(retrieved) - set(required)),
            )
            record.update(
                missing_tables=missing,
                extra_tables=extra,
                required_table_count=len(required),
                matched_required_table_count=len(required) - len(missing),
                all_required_covered=not missing and record["retrieval_status"] == "ok",
            )
        records.append(record)

    if _fingerprint() != source:
        raise ValueError(
            "Audit source/dependency/runtime changed during measurement; rerun after freeze"
        )
    if any(sha256(path) != database_hashes[db] for db, path in paths.items()):
        raise ValueError("Source database changed during retrieval audit")
    resolved = [row for row in records if row["reference_label_status"] == "resolved"]
    successful = [row for row in records if row["retrieval_status"] == "ok"]
    required_count = sum(row["required_table_count"] for row in resolved)
    matched_count = sum(row["matched_required_table_count"] for row in resolved)
    all_covered = sum(row["all_required_covered"] for row in resolved)
    return {
        "purpose": "Offline syntactic reference-table coverage diagnostic; not SQL execution accuracy or answer verification",
        "configuration": {
            "dataset": dataset.lock["dataset"],
            "revision": dataset.lock["revision"],
            "annotation_sha256": dataset.lock["files"]["data/mini_dev_sqlite.jsonl"],
            "dataset_lock_sha256": hashlib.sha256(_json(dataset.lock).encode()).hexdigest(),
            "selection_manifest_sha256": selection_hash,
            "question_ids": [row["question_id"] for row in rows],
            "grounding": grounding,
            "retrieval_options": options,
            "catalog_provenance": catalogs,
            "database_sha256": database_hashes,
            "corpus_metadata": {db: retriever.metadata for db, retriever in corpus.items()},
            "source": source,
            "query_construction": "question + newline + Supporting evidence: + newline + evidence; identical to initial RAG workflow",
            "context_serialization": "Exact retrieval.prompt_context(packet) model view inside the workflow's retrieved_schema_context feedback wrapper; raw packet bytes retained separately",
        },
        "summary": {
            "questions_selected": len(records),
            "reference_labels_resolved": len(resolved),
            "reference_label_errors": len(records) - len(resolved),
            "reference_label_error_codes": dict(
                Counter(
                    row["reference_label_error"]
                    for row in records
                    if row["reference_label_status"] == "error"
                )
            ),
            "retrieval_successes": len(successful),
            "retrieval_errors": len(records) - len(successful),
            "required_tables_total": required_count,
            "matched_required_tables": matched_count,
            "required_table_recall_micro": matched_count / required_count
            if required_count
            else None,
            "questions_all_required_covered": all_covered,
            "all_required_coverage_selected_denominator": all_covered / len(records),
            "all_required_coverage_resolved_denominator": all_covered / len(resolved)
            if resolved
            else None,
            "resolved_questions_with_no_base_tables": sum(
                row["required_table_count"] == 0 for row in resolved
            ),
            "missing_tables_total": sum(len(row["missing_tables"]) for row in resolved),
            "extra_tables_total": sum(len(row["extra_tables"]) for row in resolved),
            "truncated_retrievals": sum(row.get("truncated", False) for row in records),
            "retrieval_seconds": _stats([row["retrieval_seconds"] for row in records]),
            "retrieved_context_bytes": _stats(
                [row["retrieved_context_bytes"] for row in successful]
            ),
            "raw_retrieval_packet_bytes": _stats(
                [row["raw_retrieval_packet_bytes"] for row in successful]
            ),
            "full_compact_context_bytes": _stats(
                [row["full_compact_context_bytes"] for row in records]
            ),
            "context_ratio_to_full": _stats([row["context_ratio_to_full"] for row in successful]),
            "metadata_inspection_and_bm25_index_seconds_by_database": setup_seconds,
            "model_calls": 0,
            "embedding_calls": 0,
        },
        "limitations": [
            "Reference SQL is used evaluator-side only to derive syntactic table labels; this is not a blind holdout or EX accuracy.",
            "Required-table recall counts fully hydrated schemas, not inventory-only names or partial citation mentions.",
            "Table coverage does not establish correct columns, joins, filters, SQL, or answer semantics; a reference may use nonminimal tables.",
            "Micro recall uses resolved-reference table labels; selected-denominator all-required coverage counts label/retrieval errors as uncovered.",
            "BM25 indexes are reused per database for this offline latency diagnostic; metadata/index setup is reported separately, unlike cold per-query hybrid model costs.",
            "Context bytes use the exact compact prompt_context model view plus feedback wrapper, preserving hydrated schema facts/inventory and compact citations; raw diagnostic packet bytes are reported separately. These are not full model prompts or token counts.",
            "Initial retrieval only; adaptive agent probes and model behavior are not evaluated.",
        ],
        "records": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--max-context-bytes", type=int, default=24000)
    parser.add_argument("--grounding", choices=["none", "published"], default="published")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output already exists; choose a fresh diagnostic path")
    report = run_audit(
        args.root,
        selection=args.selection,
        top_k=args.top_k,
        max_context_bytes=args.max_context_bytes,
        grounding=args.grounding,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against another writer racing the preflight.
    with args.output.open("x") as output:
        output.write(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
