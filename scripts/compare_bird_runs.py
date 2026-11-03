"""Compare two completed local reports; never generate questions or model outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


def wilson(correct: int, total: int) -> list[float]:
    """Descriptive 95% binomial interval, not a guarantee of customer performance."""
    if (
        type(total) is not int
        or type(correct) is not int
        or not 0 <= correct <= total
        or total <= 0
    ):
        raise ValueError("Need integer counts with 0 <= correct <= total and total > 0")
    z = 1.959963984540054
    p = correct / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [center - half, center + half]


def compare(baseline: dict, agent: dict) -> dict:
    if baseline["strategy"] != "single_pass" or agent["strategy"] != "agent":
        raise ValueError("Need single-pass and agent reports in that order")
    first = dict(baseline["configuration"])
    second = dict(agent["configuration"])
    first.pop("strategy")
    second.pop("strategy")
    if first != second:
        raise ValueError("Reports differ in data, model, settings, code, or selected question IDs")
    if not all(r["scores"]["valid_evaluation"] is True for r in (baseline, agent)):
        raise ValueError("Cannot summarize an invalid evaluation")
    if baseline["scores"]["evaluation"] != agent["scores"]["evaluation"]:
        raise ValueError("Reports use different evaluation methods")
    for report in (baseline, agent):
        if any(report[key] != first[key] for key in ("dataset", "revision", "model")):
            raise ValueError("Report identity differs from its frozen configuration")
        scores = report["scores"]
        ids = [r["question_id"] for r in scores["results"]]
        expected = first["question_ids"]
        if (
            not expected
            or len(ids) != len(set(ids))
            or len(expected) != len(set(expected))
            or set(ids) != set(expected)
            or scores["questions"] != len(expected)
            or scores["source_databases_unchanged"] is not True
        ):
            raise ValueError(
                "Evaluation does not cover the unchanged selected dataset exactly once"
            )
        for result in scores["results"]:
            if type(result["correct"]) is not bool:
                raise ValueError("Unknown correctness cannot be counted as wrong")
        correct = sum(r["correct"] for r in scores["results"])
        if scores["correct"] != correct or scores["execution_accuracy"] != correct / len(ids):
            raise ValueError("Aggregate accuracy differs from per-question outcomes")
    left = {r["question_id"]: r for r in baseline["scores"]["results"]}
    right = {r["question_id"]: r for r in agent["scores"]["results"]}
    if set(left) != set(right) or len(left) != len(first["question_ids"]):
        raise ValueError("Paired evaluation must cover every selected question exactly once")
    paired = {
        "both_correct": 0,
        "agent_only_correct": 0,
        "baseline_only_correct": 0,
        "both_wrong": 0,
    }
    for identifier in left:
        a, b = left[identifier]["correct"], right[identifier]["correct"]
        if type(a) is not bool or type(b) is not bool:
            raise ValueError("Unknown correctness cannot be counted as wrong")
        key = (
            "both_correct"
            if a and b
            else "baseline_only_correct"
            if a
            else "agent_only_correct"
            if b
            else "both_wrong"
        )
        paired[key] += 1
    n = len(left)
    return {
        "dataset": baseline["dataset"],
        "revision": baseline["revision"],
        "model": baseline["model"],
        "questions_per_strategy": n,
        "configuration": first,
        "metric": baseline["scores"]["evaluation"],
        "metric_limitations": baseline["scores"]["metric_limitations"],
        "scope_note": (
            "All 500 public development questions; not a blind test or official leaderboard submission."
            if n == 500
            else f"Only a {n}-question public development subset, not the full 500-question score; not a blind test or official leaderboard submission."
        ),
        "comparison_note": (
            "Same model, questions, run caps and complete upfront schema/catalog facts; "
            "the agent can additionally make bounded probes and repairs. "
            "Actual observations and inference cost can differ."
            if first.get("workflow", "legacy") == "grounded"
            else "Same model, questions and run caps; baseline receives full schema, "
            "agent discovers schema with tools. Actual information and inference cost differ."
        ),
        "strategies": {
            report["strategy"]: {
                "correct": report["scores"]["correct"],
                "execution_accuracy": report["scores"]["execution_accuracy"],
                "descriptive_wilson_95_interval": wilson(report["scores"]["correct"], n),
                "operations": report["operations"],
                "outcomes": report["scores"]["outcomes"],
                "breakdown": report["scores"]["breakdown"],
            }
            for report in (baseline, agent)
        },
        "agent_minus_baseline_percentage_points": 100
        * (agent["scores"]["execution_accuracy"] - baseline["scores"]["execution_accuracy"]),
        "paired_outcomes": paired,
        "source_databases_unchanged": all(
            r["scores"]["source_databases_unchanged"] for r in (baseline, agent)
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("agent", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Summary already exists; select a new output path")
    summary = compare(json.loads(args.baseline.read_text()), json.loads(args.agent.read_text()))
    summary["report_sha256"] = {
        key: hashlib.sha256(path.read_bytes()).hexdigest()
        for key, path in (("single_pass", args.baseline), ("agent", args.agent))
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "questions_per_strategy",
                    "agent_minus_baseline_percentage_points",
                    "paired_outcomes",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
