"""Create metadata-only project holdout IDs, never benchmark questions or labels.

Only ID/database metadata determines ranking. Question strings are temporarily
hashed internally to identify exact/whitespace-equivalent prior API requests;
they are never printed, written, used for ranking, or sent to any model. SQL,
evidence, difficulty, outcomes and reference results are discarded by parsing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import tempfile
import unicodedata
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

from dcma.nlq.dataset import DEFAULT_ROOT, read_lock

_FIELDS = frozenset(
    {
        "configuration",
        "dataset",
        "revision",
        "provider_name",
        "provider",
        "provider_factory",
        "model",
        "runs",
        "run",
        "request",
        "question_id",
        "database_id",
        "db_id",
        "question",
        "metrics",
        "turns",
        "input_tokens",
        "output_tokens",
    }
)


def canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def projected_json(snapshot):
    def project(pairs):
        result = {}
        for key, value in pairs:
            if key in _FIELDS:
                if key in result:
                    raise ValueError("Duplicate retained history metadata key")
                result[key] = value
        return result

    return json.loads(snapshot, object_pairs_hook=project)


def regular_bytes(path, maximum=128 * 1024**2):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > maximum:
        raise ValueError("Expected a bounded regular local metadata artifact")
    return path.read_bytes()


def request_fingerprint(request):
    for _ in range(3):
        if not isinstance(request, dict):
            return None
        if isinstance(request.get("request"), dict):
            request = request["request"]
        else:
            break
    if not isinstance(request, dict):
        return None
    database, question = request.get("database_id", request.get("db_id")), request.get("question")
    if (
        not isinstance(database, str)
        or not isinstance(question, str)
        or len(question.encode()) > 20000
    ):
        return None
    # Conservative exposure matching, not semantic similarity or task selection.
    normalized = " ".join(unicodedata.normalize("NFKC", question).casefold().split())
    return digest([database, normalized])


def annotation_metadata(root, lock):
    path = root / "upstream/data/mini_dev_sqlite.jsonl"
    snapshot = regular_bytes(path, 16 * 1024**2)
    if hashlib.sha256(snapshot).hexdigest() != lock["files"]["data/mini_dev_sqlite.jsonl"]:
        raise ValueError("Pinned original annotation integrity failure")
    rows, fingerprints = [], defaultdict(set)
    for line in snapshot.splitlines():
        if not line.strip():
            continue
        record = projected_json(line)
        identifier, database = record.get("question_id"), record.get("db_id")
        if type(identifier) is not int or database not in lock["database_source"]["images"]:
            raise ValueError("Invalid original ID/database metadata")
        rows.append({"question_id": identifier, "db_id": database})
        fingerprint = request_fingerprint(record)
        if fingerprint is None:
            raise ValueError("Original question fingerprint is unavailable")
        fingerprints[fingerprint].add(identifier)
    if len(rows) != 500 or [row["question_id"] for row in rows] != list(range(500)):
        raise ValueError("Expected original ordered500 IDs")
    return rows, dict(fingerprints)


def positive_calls(value):
    metrics = value.get("metrics", {}) if isinstance(value, dict) else {}
    return isinstance(metrics, dict) and any(
        type(metrics.get(key)) is int and metrics[key] > 0
        for key in ("turns", "input_tokens", "output_tokens")
    )


def scan_json(path, lock, by_id, fingerprints):
    snapshot = regular_bytes(path)
    data = projected_json(snapshot)
    found = set()
    config = data.get("configuration", {}) if isinstance(data, dict) else {}
    native = (
        isinstance(config, dict)
        and config.get("dataset") == lock["dataset"]
        and config.get("revision") == lock["revision"]
        and config.get("provider_name") in {"ollama", "openai"}
        and isinstance(config.get("model"), str)
        and config["model"].strip()
    )
    if native and isinstance(data.get("runs"), list):
        for record in data["runs"]:
            identifier = record.get("question_id")
            if (
                type(identifier) is not int
                or identifier not in by_id
                or record.get("database_id", by_id[identifier]) != by_id[identifier]
            ):
                raise ValueError("Native history has an invalid original ID/database binding")
            # A recorded native attempt is conservatively exposure, including a
            # failure that might have occurred before actual inference.
            found.add(identifier)
        return found, "native_recorded_attempts_conservative", hashlib.sha256(snapshot).hexdigest()
    if isinstance(data, dict) and positive_calls(data):
        found.update(fingerprints.get(request_fingerprint(data.get("request")), set()))
        return found, "single_query_model_attempt", hashlib.sha256(snapshot).hexdigest()
    return found, "not_model_inference_evidence", hashlib.sha256(snapshot).hexdigest()


def scan_jobs(path, fingerprints):
    """Read existing JobStore requests and model-start evidence, never job outcomes."""
    requests, audit_rows = [], []
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=2) as con:
        con.execute("PRAGMA query_only=ON")
        con.execute("PRAGMA trusted_schema=OFF")
        tables = {
            row[0]
            for row in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name IN ('jobs','events')"
            )
        }
        if "jobs" not in tables:
            return set(), {
                "requests_with_inference_evidence": 0,
                "matched_requests": 0,
                "unmatched_requests": 0,
                "metadata_snapshot_sha256": digest([]),
            }
        started = set()
        if "events" in tables:
            started = {
                row[0]
                for row in con.execute(
                    "SELECT DISTINCT job FROM events WHERE json_valid(payload) AND json_extract(payload,'$.kind')='model_started'"
                )
            }
        for identifier, request, result in con.execute(
            "SELECT id, request, result FROM jobs LIMIT 100001"
        ):
            if len(audit_rows) >= 100000:
                raise ValueError("Job history exceeds bounded audit size")
            decoded = projected_json(request)
            projected_result = projected_json(result) if result else {}
            model_attempt = identifier in started or positive_calls(projected_result)
            fingerprint = request_fingerprint(decoded)
            audit_rows.append(
                [hashlib.sha256(str(identifier).encode()).hexdigest(), fingerprint, model_attempt]
            )
            if model_attempt:
                requests.append(fingerprint)
    found = set()
    matched = 0
    for fingerprint in requests:
        ids = fingerprints.get(fingerprint, set())
        found.update(ids)
        matched += bool(ids)
    return found, {
        "requests_with_inference_evidence": len(requests),
        "matched_requests": matched,
        "unmatched_requests": len(requests) - matched,
        "requests_without_inference_evidence": len(audit_rows) - len(requests),
        "metadata_snapshot_sha256": digest(audit_rows),
    }


def scan_history(checkouts, lock, rows, fingerprints):
    found, sources, scanned, ignored = set(), [], 0, 0
    by_id = {row["question_id"]: row["db_id"] for row in rows}
    contents = set()
    for number, checkout in enumerate(checkouts):
        directory = checkout / ".runs"
        if not directory.is_dir():
            raise ValueError("Explicit project checkout lacks its history directory")
        for path in sorted(directory.rglob("*.json")):
            if path.is_symlink():
                raise ValueError("History audit cannot silently skip symlink artifacts")
            scanned += 1
            if scanned > 10000:
                raise ValueError("History audit exceeds bounded artifact count")
            ids, kind, snapshot_sha = scan_json(path, lock, by_id, fingerprints)
            if kind == "not_model_inference_evidence":
                ignored += 1
                continue
            found.update(ids)
            contents.add(snapshot_sha)
            sources.append(
                {
                    "checkout": number,
                    "path": str(path.relative_to(checkout)),
                    "kind": kind,
                    "snapshot_sha256": snapshot_sha,
                    "question_ids": sorted(ids),
                }
            )
        for path in sorted(directory.rglob("*.sqlite3")):
            if path.is_symlink() or not path.is_file() or path.stat().st_size > 128 * 1024**2:
                raise ValueError("Expected bounded regular local JobStore history")
            ids, details = scan_jobs(path, fingerprints)
            found.update(ids)
            contents.add(details["metadata_snapshot_sha256"])
            sources.append(
                {
                    "checkout": number,
                    "path": str(path.relative_to(checkout)),
                    "kind": "readonly_jobstore_request_fingerprint",
                    "question_ids": sorted(ids),
                    **details,
                }
            )
    return found, {
        "checkout_labels": [path.name for path in checkouts],
        "json_artifacts_scanned": scanned,
        "non_inference_or_reference_artifacts_ignored": ignored,
        "unique_inference_history_snapshots": len(contents),
        "observed_model_attempt_question_ids": sorted(found),
        "sources": sources,
    }


def select(rows, excluded, count=24, seed=42):
    if type(count) is not int or count < 1 or type(seed) is not int:
        raise ValueError("Holdout count and seed must be integers")
    groups = defaultdict(list)
    for row in rows:
        if row["question_id"] not in excluded:
            groups[row["db_id"]].append(row["question_id"])
    if count < len(groups) or count > sum(map(len, groups.values())):
        raise ValueError("Holdout must fit eligible IDs and cover every database")
    remaining, available = count - len(groups), {name: len(ids) - 1 for name, ids in groups.items()}
    total = sum(available.values())
    quotas = {
        name: 1 + (remaining * size // total if total else 0) for name, size in available.items()
    }
    order = sorted(
        groups, key=lambda name: (-(remaining * available[name] % total) if total else 0, name)
    )
    for name in order[: count - sum(quotas.values())]:
        quotas[name] += 1
    chosen = set()
    for name, ids in groups.items():
        ranked = sorted(
            ids,
            key=lambda identifier: (
                hashlib.sha256(
                    f"dcma-bird-project-holdout-v1:{seed}:{name}:{identifier}".encode()
                ).digest(),
                identifier,
            ),
        )
        chosen.update(ranked[: quotas[name]])
    return (
        [row["question_id"] for row in rows if row["question_id"] in chosen],
        dict(sorted(quotas.items())),
        dict(sorted((name, len(ids)) for name, ids in groups.items())),
    )


def prepare(root, development_manifest, checkouts, *, count=24, seed=42):
    lock = read_lock()
    snapshot = regular_bytes(development_manifest, 131072)
    development = json.loads(snapshot)
    ids = development.get("question_ids")
    debug = development.get("excluded_question_ids")
    if (
        development.get("dataset") != lock["dataset"]
        or development.get("revision") != lock["revision"]
        or development.get("annotation_sha256") != lock["files"]["data/mini_dev_sqlite.jsonl"]
        or not isinstance(ids, list)
        or len(ids) != 100
        or len(set(ids)) != 100
        or any(type(identifier) is not int or not 0 <= identifier < 500 for identifier in ids)
        or not isinstance(debug, list)
        or any(type(identifier) is not int or not 0 <= identifier < 500 for identifier in debug)
    ):
        raise ValueError(
            "Expected the frozen original100 development manifest and debug exclusions"
        )
    rows, fingerprints = annotation_metadata(root, lock)
    history, audit = scan_history(checkouts, lock, rows, fingerprints)
    excluded = set(ids) | set(debug) | history
    chosen, counts, eligible = select(rows, excluded, count, seed)
    if len(counts) != len(lock["database_source"]["images"]):
        raise ValueError("Exclusion history leaves a database without holdout coverage")
    return {
        "dataset": lock["dataset"],
        "revision": lock["revision"],
        "annotation_sha256": lock["files"]["data/mini_dev_sqlite.jsonl"],
        "parent_development_manifest_sha256": hashlib.sha256(snapshot).hexdigest(),
        "preparation_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "count": count,
        "seed": seed,
        "question_ids": chosen,
        "database_counts": counts,
        "eligible_counts": eligible,
        "excluded_question_ids": sorted(excluded),
        "exclusion_groups": {
            "original_development100": sorted(ids),
            "explicit_debug_ids": sorted(set(debug)),
            "observed_model_attempt_ids": sorted(history),
            "history_ids_additional_to_dev_and_debug": sorted(history - set(ids) - set(debug)),
        },
        "exclusion_audit": audit,
        "method": {
            "stratification": "ID/database metadata only; never question, SQL, difficulty or outcomes",
            "allocation": "Minimum1 per11 databases then Hamilton proportional allocation over remaining eligible IDs",
            "ranking": "sha256('dcma-bird-project-holdout-v1:{seed}:{database_id}:{question_id}')",
            "output_order": "Original publisher ID order",
            "history_matching": "Native saved attempt IDs plus internally hashed normalized question+database for model-started requests; no natural-language text retained",
        },
        "claims": {
            "recorded_project_inference_and_dev_history_disjoint_at_audit_snapshot": True,
            "model_training_contamination": "unknown",
            "official_blind_test": False,
            "holdout_inference_performed": False,
            "holdout_grading_performed": False,
        },
        "limitations": [
            "Public original publisher development questions; not an official hidden test",
            "Model pretraining exposure is unknown",
            "Recorded native attempts are conservatively excluded even if a call might have failed before inference",
            "Exact/normalized request fingerprints cannot detect every paraphrase or unrecorded external/manual exposure",
            "Reference/environment/evaluator-only checks do not count as model inference and are not excluded unless model history also identifies an ID",
            "History snapshot may change; rerun exposure validation before any holdout inference and freeze protocol first",
        ],
    }


def publish(value, path):
    if path.exists() or path.is_symlink():
        raise FileExistsError("Holdout manifest already exists and cannot be overwritten")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=".holdout-", suffix=".tmp", dir=path.parent)
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w") as stream:
            stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument(
        "--development-manifest", type=Path, default=Path("benchmarks/bird-qwen3-sample100.json")
    )
    parser.add_argument(
        "--checkout",
        type=Path,
        action="append",
        required=True,
        help=(
            "Project checkout whose .runs history is audited; repeat for every relevant "
            "checkout. There is no default or automatic history discovery."
        ),
    )
    parser.add_argument("--count", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists() or args.output.is_symlink():
        parser.error("Holdout manifest already exists; never overwrite it")
    try:
        checkouts = args.checkout
        if len({path.resolve() for path in checkouts}) != len(checkouts):
            raise ValueError("History checkout roots must be distinct")
        value = prepare(
            args.root, args.development_manifest, checkouts, count=args.count, seed=args.seed
        )
        value["audit_created_utc"] = datetime.now(UTC).isoformat()
        publish(value, args.output)
        print(
            canonical(
                {
                    "manifest": str(args.output),
                    "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                    "count": value["count"],
                    "excluded_count": len(value["excluded_question_ids"]),
                    "database_counts": value["database_counts"],
                    "additional_history_exclusions": value["exclusion_groups"][
                        "history_ids_additional_to_dev_and_debug"
                    ],
                }
            )
        )
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error):
        parser.error("Cannot verify original metadata/history safely; manifest was not overwritten")


if __name__ == "__main__":
    main()
