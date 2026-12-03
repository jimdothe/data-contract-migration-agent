"""Score the LLM side of migration benchmark runs.

The workflow strategy constrains final labels to the rules engine, so the
benchmark's own success rate measures the guarded application. This script
reads each run's per-case trace and assessment to report what the model itself
did: first-attempt validity, label disagreements with the rules engine before
repair, invented model or citation IDs, citation relevance, unverifiable names
in its prose, and latency.

Usage:
    uv run python scripts/score_llm_runs.py --rules RULES.json RUN.json [RUN.json ...] \
        --output summary.json --markdown summary.md
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASELINES = ROOT / ".data/catalog/baselines"

NO_DEPENDENCY_REASONS = (
    "No dependency on this source exists",
    "The source column does not reach consumed projections",
)
QUOTED = re.compile(r"""[`'"]([A-Za-z_][A-Za-z0-9_.]*)[`'"]""")
NEGATED_USE = re.compile(
    r"\b(not used|not referenced|isn't used|is unused|unused|does not (use|reference|select|consume)|"
    r"not (selected|consumed|present|included))\b",
    re.IGNORECASE,
)
SQL_WORDS = {
    w.lower()
    for w in [
        "select",
        "from",
        "where",
        "join",
        "left",
        "right",
        "inner",
        "outer",
        "on",
        "group",
        "by",
        "order",
        "having",
        "union",
        "all",
        "distinct",
        "as",
        "and",
        "or",
        "not",
        "null",
        "is",
        "in",
        "case",
        "when",
        "then",
        "else",
        "end",
        "cast",
        "coalesce",
        "count",
        "sum",
        "avg",
        "min",
        "max",
        "with",
        "ref",
        "source",
        "config",
        "unpivot",
        "pivot",
        "over",
        "partition",
        "row_number",
        "rank",
        "date",
        "timestamp",
        "varchar",
        "text",
        "string",
        "integer",
        "int",
        "bigint",
        "smallint",
        "double",
        "float",
        "real",
        "decimal",
        "numeric",
        "boolean",
        "bool",
        "char",
        "true",
        "false",
        "nullable",
        "not_null",
        "rename",
        "drop",
        "type",
        "widen",
        "narrow",
        "compatible",
        "breaking",
        "risky",
        "unknown",
        "finish",
        "lineage",
        "read_model",
        "trace_column",
        "inspect_schema",
        "profile_source",
        "mechanical_assessment",
        "main",
    ]
}


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    k = (len(ordered) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(ordered) - 1)
    return round(ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo), 3)


class ProjectIndex:
    def __init__(self) -> None:
        self._cache: dict[str, dict] = {}

    def get(self, project_id: str) -> dict:
        if project_id not in self._cache:
            base = BASELINES / project_id
            manifest = json.loads((base / "target/manifest.json").read_text())
            catalog = json.loads((base / "target/catalog.json").read_text())
            names: set[str] = set()
            files: dict[str, str] = {}
            for node in manifest["nodes"].values():
                if node.get("resource_type") == "model":
                    names.add(node["name"].lower())
                    path = base / node["original_file_path"]
                    if path.is_file():
                        files[node["name"]] = path.read_text()
                for column in node.get("columns", {}):
                    names.add(column.lower())
            for source in manifest["sources"].values():
                names.update(
                    {
                        source["name"].lower(),
                        source.get("identifier", source["name"]).lower(),
                        source["source_name"].lower(),
                        source["schema"].lower(),
                    }
                )
            for group in ("nodes", "sources"):
                for entry in catalog[group].values():
                    names.update(c.lower() for c in entry.get("columns", {}))
                    names.add(entry.get("metadata", {}).get("name", "").lower())
            # Identifiers written in the SQL itself (CTE names, aliases, columns).
            for sql in files.values():
                names.update(t.lower() for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", sql))
            self._cache[project_id] = {"names": names, "files": files, "base": base}
        return self._cache[project_id]


def classify_validation_error(message: str) -> str:
    if message.startswith("Invalid structured migration decision"):
        return "invalid_structure"
    if message.startswith("Mechanical policy for"):
        return "label_disagreement"
    if "unknown model" in message:
        return "invented_model_or_citation"
    if message.startswith("Citation ID"):
        return "invalid_citation"
    if message.startswith("Required inspection actions"):
        return "skipped_required_inspection"
    return "other_validation"


def overlaps(a: dict, b: dict) -> bool:
    return (
        a["path"] == b["path"]
        and a["start_line"] <= b["end_line"]
        and b["start_line"] <= a["end_line"]
    )


def score_run(run_file: Path, rules: dict, index: ProjectIndex) -> dict:
    data = json.loads(run_file.read_text())
    rules_by_case = {
        r["case_id"]: {f["model"]: f for f in r["assessment"]["findings"]}
        for r in rules["runs"]
        if "assessment" in r
    }
    runs = data["runs"]
    completed = [r for r in runs if "metrics" in r]
    failed = [r for r in runs if "metrics" not in r]

    validation = Counter()
    cases_with = Counter()
    for run in runs:
        kinds = {
            classify_validation_error(e.get("error", ""))
            for e in run.get("trace", [])
            if e.get("kind") == "validation_failed"
        }
        for e in run.get("trace", []):
            if e.get("kind") == "validation_failed":
                validation[classify_validation_error(e.get("error", ""))] += 1
        for kind in kinds:
            cases_with[kind] += 1

    findings_total = 0
    relevant_needed = relevant_hit = 0
    rules_needed = rules_hit = 0
    prose_unknown_findings = 0
    contradicted = 0
    dependency_contradicted = 0
    dependency_examples: list[dict] = []
    unknown_examples: list[dict] = []
    contradiction_examples: list[dict] = []
    citation_counts = []
    for run in completed:
        assessment = run["assessment"]
        request = assessment["request"]
        project = index.get(request["project_id"])
        column = request["column"].lower()
        known = project["names"] | {
            column,
            (request.get("new_name") or "").lower(),
            request["table"].lower(),
            request["schema_name"].lower(),
        }
        rules_findings = rules_by_case.get(run["case_id"], {})
        for finding in assessment["findings"]:
            findings_total += 1
            evidence = finding["evidence"]
            citation_counts.append(len(evidence))
            sql = project["files"].get(finding["model"], "")
            column_in_sql = re.search(rf"\b{re.escape(column)}\b", sql, re.IGNORECASE)
            # Relevance: when the model's SQL names the changed column, does any
            # cited line name it too?
            if column_in_sql:
                relevant_needed += 1
                if any(
                    re.search(rf"\b{re.escape(column)}\b", e["quote"], re.IGNORECASE)
                    for e in evidence
                ):
                    relevant_hit += 1
            # Agreement with the rules engine's citations, only where the rules
            # engine pointed past the file header (non-compatible findings).
            rule = rules_findings.get(finding["model"])
            if rule and rule["classification"] != "compatible" and rule["evidence"]:
                rules_needed += 1
                if any(overlaps(e, r) for e in evidence for r in rule["evidence"]):
                    rules_hit += 1
            # Unverifiable quoted identifiers in the model's prose.
            text = " ".join([finding.get("reason", "")])
            unknown = sorted(
                {
                    t
                    for t in QUOTED.findall(text)
                    if t.lower() not in known
                    and t.lower() not in SQL_WORDS
                    and t.split(".")[-1].lower() not in known
                    and not t.lower().endswith(".sql")
                }
            )
            if unknown:
                prose_unknown_findings += 1
                if len(unknown_examples) < 12:
                    unknown_examples.append(
                        {
                            "case_id": run["case_id"],
                            "model": finding["model"],
                            "names": unknown,
                            "reason": text[:300],
                        }
                    )
            # Claims the column is unused while the model's SQL names it.
            if column_in_sql and NEGATED_USE.search(text) and column in text.lower():
                contradicted += 1
                if len(contradiction_examples) < 12:
                    contradiction_examples.append(
                        {
                            "case_id": run["case_id"],
                            "model": finding["model"],
                            "classification": finding["classification"],
                            "reason": text[:300],
                        }
                    )
            # Stricter check: the same claim where the rules engine's lineage-aware
            # column trace found a real dependency. Same-named columns from other
            # tables no longer count as contradictions.
            rule_reason = (rules_findings.get(finding["model"]) or {}).get("reason", "")
            if (
                NEGATED_USE.search(text)
                and column in text.lower()
                and rule_reason
                and not rule_reason.startswith(NO_DEPENDENCY_REASONS)
            ):
                dependency_contradicted += 1
                if len(dependency_examples) < 12:
                    dependency_examples.append(
                        {
                            "case_id": run["case_id"],
                            "model": finding["model"],
                            "classification": finding["classification"],
                            "rules_reason": rule_reason[:160],
                            "reason": text[:300],
                        }
                    )

    seconds_completed = [r["metrics"]["seconds"] for r in completed]
    seconds_all = seconds_completed + [r["failed_usage"]["seconds"] for r in failed]
    n = len(runs)
    first_valid = sum(1 for r in completed if r["metrics"].get("first_attempt_valid"))

    def rate(a: int, b: int) -> float | None:
        return round(a / b, 4) if b else None

    return {
        "run_file": str(run_file),
        "model": data.get("model"),
        "strategy": data.get("strategy"),
        "evidence_mode": data["settings"].get("evidence_mode"),
        "num_ctx": data["settings"].get("num_ctx"),
        "model_digest": (data.get("provider_metadata") or [{}])[0].get("model_digest"),
        "think": data["settings"].get("think"),
        "measurement_integrity_valid": data["provenance"].get("measurement_integrity_valid"),
        "cases": n,
        "completed": len(completed),
        "failed_closed": len(failed),
        "failure_codes": dict(
            Counter(f"{r.get('error_type', '?')}:{r.get('failure_code', '?')}" for r in failed)
        ),
        "first_attempt_valid_rate": rate(first_valid, n),
        "cases_needing_repair": sum(1 for r in completed if r["metrics"].get("repairs", 0) > 0),
        "validation_events": dict(validation),
        "cases_with_event": dict(cases_with),
        "label_disagreement_case_rate": rate(cases_with["label_disagreement"], n),
        "invented_model_or_citation_case_rate": rate(
            cases_with["invented_model_or_citation"] + cases_with["invalid_citation"], n
        ),
        "guarded_application": {
            k: data["scores"].get(k)
            for k in (
                "success_rate",
                "classification_accuracy",
                "false_safe_count",
                "micro_impact_recall",
            )
        },
        "findings": findings_total,
        "citations_per_finding_median": statistics.median(citation_counts)
        if citation_counts
        else None,
        "column_citation_relevance": {
            "eligible": relevant_needed,
            "hit": relevant_hit,
            "rate": rate(relevant_hit, relevant_needed),
        },
        "rules_citation_overlap": {
            "eligible": rules_needed,
            "hit": rules_hit,
            "rate": rate(rules_hit, rules_needed),
        },
        "prose_unverifiable_name_findings": {
            "count": prose_unknown_findings,
            "rate": rate(prose_unknown_findings, findings_total),
        },
        "prose_contradicts_sql": {
            "count": contradicted,
            "rate": rate(contradicted, findings_total),
        },
        "latency_seconds": {
            "completed_p50": percentile(seconds_completed, 0.5),
            "completed_p95": percentile(seconds_completed, 0.95),
            "all_cases_p50": percentile(seconds_all, 0.5),
            "all_cases_p95": percentile(seconds_all, 0.95),
            "max": max(seconds_all) if seconds_all else None,
        },
        "tokens_median": {
            "input": statistics.median(r["metrics"]["input_tokens"] for r in completed)
            if completed
            else None,
            "output": statistics.median(r["metrics"]["output_tokens"] for r in completed)
            if completed
            else None,
        },
        "prose_contradicts_dependency": {
            "count": dependency_contradicted,
            "rate": rate(dependency_contradicted, findings_total),
        },
        "examples": {
            "unverifiable_names": unknown_examples,
            "contradictions": contradiction_examples,
            "dependency_contradictions": dependency_examples,
        },
    }


def markdown(results: list[dict]) -> str:
    def pct(v):
        return "—" if v is None else f"{v * 100:.1f}%"

    rows = [
        ("Cases completed / failed closed", lambda r: f"{r['completed']} / {r['failed_closed']}"),
        ("First answer passed every check", lambda r: pct(r["first_attempt_valid_rate"])),
        (
            "Cases where first label disagreed with rules",
            lambda r: pct(r["label_disagreement_case_rate"]),
        ),
        (
            "Cases with invented model or citation ID",
            lambda r: pct(r["invented_model_or_citation_case_rate"]),
        ),
        (
            "Malformed output events",
            lambda r: str(r["validation_events"].get("invalid_structure", 0)),
        ),
        (
            "Cited a line naming the changed column (when SQL names it)",
            lambda r: pct(r["column_citation_relevance"]["rate"]),
        ),
        (
            "Citation overlaps rules engine (non-compatible findings)",
            lambda r: pct(r["rules_citation_overlap"]["rate"]),
        ),
        (
            "Findings with unverifiable quoted names in prose",
            lambda r: pct(r["prose_unverifiable_name_findings"]["rate"]),
        ),
        (
            "Findings claiming column unused though SQL names it",
            lambda r: pct(r["prose_contradicts_sql"]["rate"]),
        ),
        (
            "Findings claiming column unused though rules found a dependency",
            lambda r: pct(r["prose_contradicts_dependency"]["rate"]),
        ),
        (
            "Latency p50 / p95, completed (s)",
            lambda r: (
                f"{r['latency_seconds']['completed_p50']} / {r['latency_seconds']['completed_p95']}"
            ),
        ),
        ("Guarded app success rate", lambda r: pct(r["guarded_application"]["success_rate"])),
        (
            "Median input / output tokens, completed",
            lambda r: f"{r['tokens_median']['input']} / {r['tokens_median']['output']}",
        ),
        (
            "Failure codes",
            lambda r: (
                ", ".join(f"{k} {v}" for k, v in sorted(r["failure_codes"].items())) or "none"
            ),
        ),
    ]
    head = (
        "| Measure | "
        + " | ".join(f"{r['model']} · {r['strategy']} · {r['evidence_mode']}" for r in results)
        + " |"
    )
    sep = "|---|" + "---:|" * len(results)
    body = [f"| {name} | " + " | ".join(fn(r) for r in results) + " |" for name, fn in rows]
    return "\n".join([head, sep, *body]) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--rules", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--markdown", type=Path)
    args = parser.parse_args()
    rules = json.loads(args.rules.read_text())
    index = ProjectIndex()
    results = [score_run(path, rules, index) for path in args.runs]
    text = json.dumps(results, indent=2)
    if args.output:
        args.output.write_text(text + "\n")
    if args.markdown:
        args.markdown.write_text(markdown(results))
    print(markdown(results))


if __name__ == "__main__":
    main()
