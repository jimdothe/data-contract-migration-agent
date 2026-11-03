"""Score structured assessments against the fixed development cases.

Labels are authored independently in benchmarks/cases.json. Metadata is used
only to validate citations, dependency edges and snapshot provenance.
"""

from __future__ import annotations

import argparse
import json
from itertools import pairwise
from pathlib import Path

from dcma.acquire import ROOT
from dcma.contracts import Assessment, ChangeRequest, Finding
from dcma.oracle import load_cases, validate_baseline

IMPACTED = {"confirmed_breaking", "potentially_breaking"}


def evidence_valid(finding: Finding, baseline: Path, manifest: dict, request) -> bool:
    config_nodes = {
        node["name"]: node
        for node in manifest["nodes"].values()
        if node["resource_type"] == "model"
    }
    if finding.model not in config_nodes:
        return False
    allowed = {node["original_file_path"] for node in config_nodes.values()}
    allowed.update(source["original_file_path"] for source in manifest["sources"].values())
    for evidence in finding.evidence:
        if evidence.path not in allowed:
            return False
        path = (baseline / evidence.path).resolve()
        if not path.is_relative_to(baseline.resolve()) or not path.is_file():
            return False
        lines = path.read_text().splitlines()
        if evidence.end_line > len(lines):
            return False
        excerpt = "\n".join(lines[evidence.start_line - 1 : evidence.end_line])
        if not evidence.quote.strip() or evidence.quote not in excerpt:
            return False
    sources = {
        uid
        for uid, source in manifest["sources"].items()
        if source["schema"] == request.schema_name
        and source.get("identifier", source["name"]) == request.table
    }
    path = finding.dependency_path
    if not path:
        return finding.classification in ("compatible", "unknown")
    if path[0] not in sources or path[-1] != config_nodes[finding.model]["unique_id"]:
        return False
    child_map = manifest["child_map"]
    return all(child in child_map.get(parent, []) for parent, child in pairwise(path))


def score_assessment(raw: dict, case: dict, workspace=None) -> dict:
    report = Assessment.model_validate(raw)
    if report.request.model_dump() != ChangeRequest.model_validate(case["request"]).model_dump():
        raise ValueError("The report request does not match the benchmark case")
    if workspace is None:
        baseline, config, manifest = validate_baseline(report.request.project_id)
        provenance = json.loads((baseline / "provenance.json").read_text())
    else:
        baseline = workspace.project.root
        config = {"model_order": list(workspace.models)}
        manifest = workspace.manifest
        provenance = {
            "manifest_sha256": workspace.manifest_hash,
            "baseline_database_sha256": workspace.database_hash,
        }
    snapshot_valid = (
        report.manifest_sha256 == provenance["manifest_sha256"]
        and report.baseline_database_sha256 == provenance["baseline_database_sha256"]
    )
    expected = case["expected"]
    findings = {finding.model: finding for finding in report.findings}
    predicted_impacts = {
        name
        for name, finding in findings.items()
        if finding.classification in IMPACTED and expected.get(name) != "unknown"
    }
    expected_impacts = {name for name, label in expected.items() if label in IMPACTED}
    tp = len(predicted_impacts & expected_impacts)
    fp = len(predicted_impacts - expected_impacts)
    fn = len(expected_impacts - predicted_impacts)
    valid_evidence = {
        name: evidence_valid(finding, baseline, manifest, report.request)
        for name, finding in findings.items()
    }
    labels_correct = sum(
        name in findings and findings[name].classification == label
        for name, label in expected.items()
    )
    coverage_valid = set(report.coverage.inspected_models) == set(config["model_order"])
    evidence_correct = bool(valid_evidence) and all(valid_evidence.values())
    false_safe = sum(
        name in findings and findings[name].classification == "compatible"
        for name in expected_impacts
    )
    return {
        "case_id": report.request.request_id,
        "success": snapshot_valid
        and coverage_valid
        and evidence_correct
        and labels_correct == len(expected)
        and set(findings) == set(expected),
        "snapshot_valid": snapshot_valid,
        "coverage_valid": coverage_valid,
        "correct_classifications": labels_correct,
        "expected_classifications": len(expected),
        "true_positive": tp,
        "false_positive": fp,
        "false_negative": fn,
        "precision": tp / (tp + fp) if tp + fp else 1.0,
        "recall": tp / (tp + fn) if tp + fn else 1.0,
        "false_safe_count": false_safe,
        "unknown_ground_truth_count": sum(label == "unknown" for label in expected.values()),
        "unwarranted_safe_count": sum(
            label == "unknown"
            and name in findings
            and findings[name].classification == "compatible"
            for name, label in expected.items()
        ),
        "unknown_count": sum(f.classification == "unknown" for f in report.findings),
        "citation_and_path_validity": valid_evidence,
        "evidence_validity_rate": sum(valid_evidence.values()) / len(valid_evidence)
        if valid_evidence
        else 0.0,
    }


def score_suite(reports: list[dict], cases: list[dict], workspaces: dict | None = None) -> dict:
    expected = {case["request"]["request_id"]: case for case in cases}
    supplied = {}
    for report in reports:
        case_id = report.get("request", {}).get("request_id")
        if case_id not in expected:
            raise ValueError(f"Unknown case ID: {case_id}")
        if case_id in supplied:
            raise ValueError(f"Duplicate case report: {case_id}")
        supplied[case_id] = report
    results = []
    for case_id, case in expected.items():
        missing_metrics = {
            "true_positive": 0,
            "false_positive": 0,
            "false_negative": sum(label in IMPACTED for label in case["expected"].values()),
            "correct_classifications": 0,
            "expected_classifications": len(case["expected"]),
            "unknown_ground_truth_count": sum(
                label == "unknown" for label in case["expected"].values()
            ),
        }
        if case_id not in supplied:
            results.append(
                {"case_id": case_id, "success": False, "error": "missing_report", **missing_metrics}
            )
            continue
        try:
            results.append(
                score_assessment(supplied[case_id], case, (workspaces or {}).get(case_id))
            )
        except (ValueError, KeyError) as exc:
            results.append(
                {"case_id": case_id, "success": False, "error": str(exc), **missing_metrics}
            )
    tp = sum(result["true_positive"] for result in results)
    fp = sum(result["false_positive"] for result in results)
    fn = sum(result["false_negative"] for result in results)
    return {
        "evaluation": "benchmark-derived impact assessment",
        "total_cases": len(cases),
        "submitted_cases": len(reports),
        "successful_cases": sum(result["success"] for result in results),
        "success_rate": sum(result["success"] for result in results) / len(cases),
        "false_safe_count": sum(result.get("false_safe_count", 0) for result in results),
        "unknown_ground_truth_count": sum(
            result.get("unknown_ground_truth_count", 0) for result in results
        ),
        "unwarranted_safe_count": sum(
            result.get("unwarranted_safe_count", 0) for result in results
        ),
        "micro_impact_precision": tp / (tp + fp) if tp + fp else 1.0,
        "micro_impact_recall": tp / (tp + fn) if tp + fn else 1.0,
        "classification_accuracy": sum(r["correct_classifications"] for r in results)
        / sum(r["expected_classifications"] for r in results),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--reports", type=Path, required=True, help="JSON array of Assessment objects, one per case"
    )
    parser.add_argument("--output", type=Path, default=ROOT / ".runs/assessment-scores.json")
    args = parser.parse_args()
    reports = json.loads(args.reports.read_text())
    if not isinstance(reports, list):
        parser.error("--reports must contain a JSON array")
    result = score_suite(reports, load_cases())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=2))


if __name__ == "__main__":
    main()
