"""Comparison/report metadata fixtures only; no benchmark questions or gold SQL."""

from __future__ import annotations

import copy
import importlib.util
from pathlib import Path

import pytest

_SPEC = importlib.util.spec_from_file_location(
    "compare_bird_runs", Path(__file__).parents[1] / "scripts" / "compare_bird_runs.py"
)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
compare, wilson = _MODULE.compare, _MODULE.wilson


def report(strategy, labels):
    correct = sum(labels)
    return {
        "dataset": "fixture-metadata",
        "revision": "pinned-revision",
        "model": "same-model",
        "strategy": strategy,
        "configuration": {
            "dataset": "fixture-metadata",
            "revision": "pinned-revision",
            "model": "same-model",
            "strategy": strategy,
            "question_ids": list(range(len(labels))),
            "provider_name": "ollama",
            "provider_options": {"num_ctx": 8192},
            "solver_fingerprint": "same-code",
            "budgets": {"max_turns": 4},
        },
        "operations": {"model_calls": len(labels)},
        "scores": {
            "valid_evaluation": True,
            "correct": correct,
            "execution_accuracy": correct / len(labels),
            "questions_evaluated": len(labels),
            "questions_selected": len(labels),
            "questions": len(labels),
            "results": [{"question_id": i, "correct": label} for i, label in enumerate(labels)],
            "evaluation": "strict EX",
            "metric_limitations": "public development data",
            "source_databases_unchanged": True,
            "outcomes": {},
            "breakdown": {},
        },
    }


@pytest.fixture
def pair():
    return report("single_pass", [True, False, True, False]), report(
        "agent", [True, True, False, False]
    )


def test_paired_outcomes_and_descriptive_intervals(pair):
    summary = compare(*pair)
    assert summary["questions_per_strategy"] == 4
    assert summary["paired_outcomes"] == {
        "both_correct": 1,
        "agent_only_correct": 1,
        "baseline_only_correct": 1,
        "both_wrong": 1,
    }
    assert summary["agent_minus_baseline_percentage_points"] == 0
    assert summary["strategies"]["single_pass"]["execution_accuracy"] == 0.5
    assert summary["strategies"]["agent"]["descriptive_wilson_95_interval"] == pytest.approx(
        wilson(2, 4)
    )
    assert summary["source_databases_unchanged"] is True
    assert "not a blind test" in summary["scope_note"]


def test_percentage_point_change_is_not_relative_percent():
    result = compare(
        report("single_pass", [True, False, False, False]),
        report("agent", [True, True, False, False]),
    )
    assert result["agent_minus_baseline_percentage_points"] == 25


def test_grounded_comparison_describes_equal_upfront_context(pair):
    for item in pair:
        item["configuration"].update(workflow="grounded", grounding="published")
    note = compare(*pair)["comparison_note"]
    assert "complete upfront schema/catalog facts" in note
    assert "bounded probes and repairs" in note
    assert "agent discovers schema" not in note


def test_legacy_comparison_keeps_information_asymmetry_explicit(pair):
    assert "agent discovers schema with tools" in compare(*pair)["comparison_note"]


@pytest.mark.parametrize(
    "field,value",
    [
        ("model", "different-model"),
        ("revision", "different-revision"),
        ("provider_name", "openai"),
        ("solver_fingerprint", "changed-code"),
        ("provider_options", {"num_ctx": 40960}),
        ("budgets", {"max_turns": 10}),
        ("question_ids", [0, 1, 2, 99]),
    ],
)
def test_rejects_mismatched_configuration(pair, field, value):
    left, right = pair
    right["configuration"][field] = value
    with pytest.raises(ValueError):
        compare(left, right)


def test_rejects_incorrect_strategy_order(pair):
    with pytest.raises(ValueError):
        compare(pair[1], pair[0])


@pytest.mark.parametrize("bad_label", [None, "unknown", 1, 0])
def test_unknown_or_nonboolean_correctness_is_never_counted_wrong(pair, bad_label):
    pair[1]["scores"]["results"][0]["correct"] = bad_label
    with pytest.raises(ValueError):
        compare(*pair)


def test_rejects_invalid_evaluation(pair):
    pair[1]["scores"]["valid_evaluation"] = False
    with pytest.raises(ValueError):
        compare(*pair)


def test_rejects_missing_question(pair):
    pair[1]["scores"]["results"].pop()
    with pytest.raises(ValueError):
        compare(*pair)


def test_rejects_duplicate_ids_even_if_unique_set_is_complete(pair):
    pair[1]["scores"]["results"].append(copy.deepcopy(pair[1]["scores"]["results"][0]))
    with pytest.raises(ValueError):
        compare(*pair)


def test_rejects_ids_outside_selected_configuration_even_if_reports_match(pair):
    for selected in pair:
        selected["scores"]["results"][-1]["question_id"] = 999
    with pytest.raises(ValueError):
        compare(*pair)


@pytest.mark.parametrize("field,value", [("correct", 4), ("execution_accuracy", 1.0)])
def test_rejects_aggregate_scores_inconsistent_with_per_question_results(pair, field, value):
    pair[1]["scores"][field] = value
    with pytest.raises(ValueError):
        compare(*pair)


def test_rejects_mutated_source_database(pair):
    pair[1]["scores"]["source_databases_unchanged"] = False
    with pytest.raises(ValueError):
        compare(*pair)


@pytest.mark.parametrize("field", ["dataset", "revision", "model"])
def test_rejects_report_header_inconsistent_with_frozen_configuration(pair, field):
    pair[1][field] = "contradictory-header"
    with pytest.raises(ValueError):
        compare(*pair)


def test_rejects_mismatched_metric_policy(pair):
    pair[1]["scores"]["evaluation"] = "different metric"
    with pytest.raises(ValueError):
        compare(*pair)


@pytest.mark.parametrize("field", ["valid_evaluation", "source_databases_unchanged"])
def test_rejects_nonboolean_validity_claim(pair, field):
    pair[1]["scores"][field] = "false"
    with pytest.raises(ValueError):
        compare(*pair)


def test_rejects_empty_selection_without_dividing_by_zero(pair):
    for item in pair:
        item["configuration"]["question_ids"] = []
        item["scores"].update(results=[], questions=0, correct=0, execution_accuracy=0)
    with pytest.raises(ValueError):
        compare(*pair)


def test_wilson_known_interval_and_extremes():
    assert wilson(50, 100) == pytest.approx([0.4038315303659956, 0.5961684696340044])
    assert wilson(0, 10)[0] == pytest.approx(0, abs=1e-15)
    assert wilson(10, 10)[1] == pytest.approx(1)


@pytest.mark.parametrize("correct,total", [(0, 0), (-1, 10), (11, 10), (1, -1)])
def test_wilson_rejects_invalid_counts(correct, total):
    with pytest.raises(ValueError):
        wilson(correct, total)
