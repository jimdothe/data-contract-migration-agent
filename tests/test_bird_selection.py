"""Selection mechanics use ID/database metadata only, not synthetic benchmark content."""

from __future__ import annotations

import hashlib
import runpy
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def selection():
    filename = Path(__file__).resolve().parents[1] / "scripts/select_bird_questions.py"
    return SimpleNamespace(**runpy.run_path(str(filename)))


def metadata_rows(counts):
    rows = []
    for database, count in counts.items():
        start = 1000 + len(rows)
        rows.extend({"question_id": start + offset, "db_id": database} for offset in range(count))
    return rows


def test_reproducible_exact_count_proportional_coverage_and_source_order(selection):
    rows = metadata_rows({"alpha": 40, "beta": 30, "gamma": 20, "delta": 10})
    first = selection.select(rows, count=50)
    assert first == selection.select(rows, count=50)
    assert len(first) == len(set(first)) == 50
    ids = set(first)
    assert first == [row["question_id"] for row in rows if row["question_id"] in ids]
    counts = Counter(row["db_id"] for row in rows if row["question_id"] in ids)
    assert counts == {"alpha": 20, "beta": 15, "gamma": 10, "delta": 5}


def test_hamilton_ties_are_broken_by_sorted_database_name(selection):
    rows = metadata_rows({"zeta": 3, "beta": 3, "alpha": 3})
    ids = set(selection.select(rows, count=5, excluded=[]))
    assert Counter(row["db_id"] for row in rows if row["question_id"] in ids) == {
        "alpha": 2,
        "beta": 2,
        "zeta": 1,
    }


def test_within_database_selection_uses_declared_hash_and_seed(selection):
    rows = metadata_rows({"one": 20})
    expected = sorted(
        [row["question_id"] for row in rows],
        key=lambda identifier: (
            hashlib.sha256(f"dcma-bird-local-v1:42:one:{identifier}".encode()).digest(),
            identifier,
        ),
    )[:5]
    result = selection.select(rows, count=5, excluded=[])
    assert set(result) == set(expected)
    assert result != selection.select(rows, count=5, seed=43, excluded=[])


def test_all_debug_ids_are_excluded_and_all_eleven_databases_retained(selection):
    rows = [
        {"question_id": identifier, "db_id": "db-" + str(identifier % 11)}
        for identifier in range(500)
    ]
    result = selection.select(rows)
    assert len(result) == 100
    assert not set(result) & set(selection.DEFAULT_EXCLUDED)
    counts = Counter(row["db_id"] for row in rows if row["question_id"] in set(result))
    assert len(counts) == 11 and min(counts.values()) >= 1
    assert selection.DEFAULT_EXCLUDED == (0, 49, 118, 149, 163, 194, 240, 295, 332, 382, 468)


@pytest.mark.parametrize("value", [True, False, 1.0, float("nan"), float("inf"), "100", None])
def test_count_rejects_bool_noninteger_and_nonfinite_values(selection, value):
    with pytest.raises(TypeError):
        selection.select(metadata_rows({"one": 20}), count=value)


@pytest.mark.parametrize("value", [True, False, 42.0, float("nan"), float("inf"), "42", None])
def test_seed_rejects_bool_noninteger_and_nonfinite_values(selection, value):
    with pytest.raises(TypeError):
        selection.select(metadata_rows({"one": 20}), count=10, seed=value)


@pytest.mark.parametrize("count", [0, -1, 21])
def test_nonpositive_or_insufficient_count_is_rejected(selection, count):
    with pytest.raises(ValueError):
        selection.select(metadata_rows({"one": 20}), count=count)


def test_exclusion_cannot_silently_drop_an_entire_database(selection):
    rows = [{"question_id": 1, "db_id": "one"}, {"question_id": 2, "db_id": "two"}]
    with pytest.raises(ValueError, match="omits a database"):
        selection.select(rows, count=1, excluded=[1])


def test_hamilton_does_not_silently_distort_quota_to_force_coverage(selection):
    with pytest.raises(ValueError, match="omits a database"):
        selection.select(metadata_rows({"large": 499, "tiny": 1}), count=100, excluded=[])


@pytest.mark.parametrize("identifier", [True, 1.0, float("nan"), "1"])
def test_invalid_source_and_exclusion_ids_rejected(selection, identifier):
    with pytest.raises(TypeError):
        selection.select([{"question_id": identifier, "db_id": "one"}], count=1)
    with pytest.raises(TypeError):
        selection.select(metadata_rows({"one": 5}), count=1, excluded=[identifier])


def test_duplicate_source_ids_rejected(selection):
    with pytest.raises(ValueError, match="Duplicate"):
        selection.select(
            [{"question_id": 1, "db_id": "one"}, {"question_id": 1, "db_id": "two"}], count=1
        )


def test_cli_manifest_contains_only_ids_counts_and_pinned_provenance(
    selection, tmp_path, monkeypatch
):
    rows = metadata_rows({"one": 70, "two": 50})
    scope = selection.main.__globals__
    written = []

    class DatasetDouble:
        def __init__(self, root):
            self.lock = {
                "dataset": "software metadata double; not benchmark content",
                "revision": "pinned-software-test-revision",
                "files": {"data/mini_dev_sqlite.jsonl": "a" * 64},
            }

        def rows(self):
            return rows

    monkeypatch.setitem(scope, "BirdDataset", DatasetDouble)
    monkeypatch.setitem(scope, "write_report", lambda report, path: written.append((report, path)))
    target = tmp_path / "selection.json"
    monkeypatch.setattr(sys, "argv", ["select_bird_questions.py", "--output", str(target)])
    selection.main()
    report, path = written[0]
    assert path == target
    assert set(report) == {
        "dataset",
        "revision",
        "annotation_sha256",
        "method",
        "seed",
        "count",
        "excluded_question_ids",
        "question_ids",
        "database_counts",
        "eligible_counts",
    }
    assert report["count"] == len(report["question_ids"]) == 100
    assert report["annotation_sha256"] == "a" * 64
    assert sum(report["database_counts"].values()) == 100
    assert report["eligible_counts"] == {"one": 70, "two": 50}
    assert "SQL" not in report and "question" not in report and "difficulty" not in report


def test_existing_manifest_refused_before_dataset_access(selection, tmp_path, monkeypatch):
    target = tmp_path / "existing.json"
    target.write_text("preexisting software fixture metadata")

    def forbidden_dataset(_root):
        pytest.fail("Existing output must be rejected before loading annotations")

    monkeypatch.setitem(selection.main.__globals__, "BirdDataset", forbidden_dataset)
    monkeypatch.setattr(sys, "argv", ["select_bird_questions.py", "--output", str(target)])
    with pytest.raises(SystemExit) as error:
        selection.main()
    assert error.value.code == 2
    assert target.read_text() == "preexisting software fixture metadata"
