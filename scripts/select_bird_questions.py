"""Select existing BIRD question IDs; never create questions, SQL, rows, or labels."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from dcma.nlq.cli import write_report
from dcma.nlq.dataset import DEFAULT_ROOT, BirdDataset

DEFAULT_EXCLUDED = (0, 49, 118, 149, 163, 194, 240, 295, 332, 382, 468)
METHOD = {
    "stratification": "Database ID only; no questions, SQL, difficulty, or outcomes used",
    "allocation": "Proportional Hamilton largest remainder; database-name tie breaks",
    "ranking": "sha256('dcma-bird-local-v1:{seed}:{database_id}:{question_id}')",
    "output_order": "Original publisher source order",
    "minimum_coverage": "Every source database must retain at least one selected eligible ID",
}


def select(
    rows: list[dict], count: int = 100, seed: int = 42, excluded=DEFAULT_EXCLUDED
) -> list[int]:
    """Deterministically select original IDs using metadata only.

    Hamilton allocation is not silently adjusted to force coverage: if the chosen
    count would give a database zero questions, callers must increase the count.
    Exclusions may include valid upstream IDs absent from a software test subset.
    """
    if type(count) is not int:
        raise TypeError("count must be an integer, not a boolean or non-finite number")
    if count < 1:
        raise ValueError("count must be positive")
    if type(seed) is not int:
        raise TypeError("seed must be an integer, not a boolean or non-finite number")
    excluded = list(excluded)
    if any(type(identifier) is not int or identifier < 0 for identifier in excluded):
        raise TypeError("Excluded question IDs must be nonnegative integers")
    excluded_ids = set(excluded)
    groups = defaultdict(list)
    seen = set()
    for row in rows:
        if not isinstance(row, dict):
            raise TypeError("Source rows must be metadata mappings")
        identifier, database = row.get("question_id"), row.get("db_id")
        if type(identifier) is not int or identifier < 0:
            raise TypeError("Source question IDs must be nonnegative integers")
        if identifier in seen:
            raise ValueError("Duplicate source question ID")
        if not isinstance(database, str) or not database.strip():
            raise TypeError("Source database IDs must be nonempty strings")
        seen.add(identifier)
        groups.setdefault(database, [])
        if identifier not in excluded_ids:
            groups[database].append(identifier)
    eligible = sum(len(group) for group in groups.values())
    if count > eligible:
        raise ValueError("Not enough eligible source questions for the requested count")
    quotas = {database: count * len(group) // eligible for database, group in groups.items()}
    remainder_order = sorted(
        groups, key=lambda database: (-(count * len(groups[database]) % eligible), database)
    )
    for database in remainder_order[: count - sum(quotas.values())]:
        quotas[database] += 1
    if any(quota < 1 for quota in quotas.values()):
        raise ValueError(
            "Proportional selection omits a database; increase count or retain eligible IDs"
        )
    selected = set()
    for database, group in groups.items():
        ranking = sorted(
            group,
            key=lambda identifier: (
                hashlib.sha256(
                    f"dcma-bird-local-v1:{seed}:{database}:{identifier}".encode()
                ).digest(),
                identifier,
            ),
        )
        selected.update(ranking[: quotas[database]])
    return [row["question_id"] for row in rows if row["question_id"] in selected]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("Selection manifest already exists; choose a new output path")
    dataset = BirdDataset(args.root)
    rows = dataset.rows()  # Verifies annotations against the pinned publisher digest.
    try:
        identifiers = select(rows, args.count, args.seed)
    except (TypeError, ValueError) as exc:
        parser.error(str(exc))
    chosen = set(identifiers)
    excluded = set(DEFAULT_EXCLUDED)
    report = {
        "dataset": dataset.lock["dataset"],
        "revision": dataset.lock["revision"],
        "annotation_sha256": dataset.lock["files"]["data/mini_dev_sqlite.jsonl"],
        "method": METHOD,
        "seed": args.seed,
        "count": len(identifiers),
        "excluded_question_ids": list(DEFAULT_EXCLUDED),
        "question_ids": identifiers,
        "database_counts": dict(
            sorted(Counter(row["db_id"] for row in rows if row["question_id"] in chosen).items())
        ),
        "eligible_counts": dict(
            sorted(
                Counter(row["db_id"] for row in rows if row["question_id"] not in excluded).items()
            )
        ),
    }
    # No question text, evidence, SQL, difficulty, results, or labels are written.
    write_report(report, args.output)


if __name__ == "__main__":
    main()
