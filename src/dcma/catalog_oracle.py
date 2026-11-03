"""Generate distinct catalog mutations and label them through database execution.

The predictor, ColumnAnalyzer and LLM are never consulted for ground truth.
Labels are snapshot-scoped observations, not universal migration guarantees.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tempfile
import threading
import time
from collections import deque
from pathlib import Path

import duckdb

from dcma.acquire import ROOT, digest
from dcma.catalog import CATALOG_ROOT
from dcma.catalog_prepare import recipe_sha256, verify_prepared
from dcma.contracts import ChangeRequest
from dcma.oracle import mutation_sql, rebuild
from dcma.prepare import quote

POLICY = "execution-derived-snapshot-v1"


def pack_evidence(summary: dict) -> dict:
    """Deduplicate repeated DESCRIBE schemas without discarding execution evidence."""
    if summary.get("evidence_format") == "schema-dictionary-v1":
        return summary
    schemas = dict(summary.get("schema_definitions", {}))

    def visit(value):
        if isinstance(value, list):
            return [visit(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {}
        for key, item in value.items():
            if key in ("before_columns", "after_columns"):
                fingerprint = hashlib.sha256(
                    json.dumps(item, separators=(",", ":")).encode()
                ).hexdigest()
                schemas[fingerprint] = item
                result[key.replace("columns", "schema_sha256")] = fingerprint
            else:
                result[key] = visit(item)
        return result

    result = visit(summary)
    result["evidence_format"] = "schema-dictionary-v1"
    result["schema_definitions"] = schemas
    return result


def validate_measurement(result: dict) -> None:
    for group in (result.get("ddl_only_outcomes", {}), result.get("outcomes", {})):
        for outcome in group.values():
            error = outcome.get("error", "").lower()
            if any(
                message in error
                for message in (
                    "interrupt",
                    "out of memory",
                    "memory limit",
                    "io error",
                    "i/o error",
                    "no space left",
                    "permission denied",
                    "could not allocate",
                )
            ):
                raise ValueError("Resource/IO failure is not evidence of a breaking migration")


def candidate_requests(record: dict, per_project: int) -> list[dict]:
    root = CATALOG_ROOT / "baselines" / record["project_id"]
    manifest = json.loads((root / "target/manifest.json").read_text())
    sources = sorted(
        {(s["schema"], s.get("identifier", s["name"])) for s in manifest["sources"].values()}
    )
    categories = {
        name: []
        for name in ("rename", "numeric_to_text", "integer_widening", "not_null", "allow_null")
    }
    with duckdb.connect(str(root / record["database_file"]), read_only=True) as con:
        con.execute("SET threads=1")
        for schema, table in sources:
            relation = f"{quote(schema)}.{quote(table)}"
            columns = con.execute(f"DESCRIBE {relation}").fetchall()
            counts = con.execute(
                "SELECT COUNT(*), "
                + ", ".join(f"COUNT(*)-COUNT({quote(c[0])})" for c in columns)
                + f" FROM {relation}"
            ).fetchone()
            if not counts[0]:
                continue
            for column, nulls in zip(columns, counts[1:]):
                name, dtype = column[:2]
                for category, values in categories.items():
                    if category == "numeric_to_text" and not dtype.startswith(
                        (
                            "INTEGER",
                            "BIGINT",
                            "SMALLINT",
                            "TINYINT",
                            "DOUBLE",
                            "DECIMAL",
                            "FLOAT",
                            "REAL",
                        )
                    ):
                        continue
                    if category == "integer_widening" and dtype != "INTEGER":
                        continue
                    if category in ("not_null", "allow_null") and nulls:
                        continue
                    key = f"{record['project_id']}/{schema}/{table}/{name}/{category}"
                    suffix = hashlib.sha256(key.encode()).hexdigest()[:12]
                    request = {
                        "request_id": f"{record['project_id']}-{category}-{suffix}",
                        "project_id": record["project_id"],
                        "schema_name": schema,
                        "table": table,
                        "column": name,
                    }
                    if category == "rename":
                        request.update(kind="rename", new_name="dcma_renamed_" + suffix)
                    elif category in ("numeric_to_text", "integer_widening"):
                        request.update(
                            kind="type",
                            new_type="VARCHAR" if category == "numeric_to_text" else "BIGINT",
                        )
                    else:
                        request.update(kind="nullability", nullable=category == "allow_null")
                    item = {
                        "request": ChangeRequest.model_validate(request).model_dump(
                            exclude_none=True
                        ),
                        "category": category,
                        "family": record["family"],
                        "split": record["split"],
                        "source_rows": counts[0],
                        "current_source_nulls": nulls,
                    }
                    if category == "allow_null":
                        item.update(precondition="not_null", challenge="first_row_null")
                    values.append(item)
    for values in categories.values():
        values.sort(key=lambda item: item["request"]["request_id"])
    result = []
    while any(categories.values()) and len(result) < per_project:
        for values in categories.values():
            if values and len(result) < per_project:
                result.append(values.pop(0))
    return result


def reachable_models(manifest: dict, request: ChangeRequest) -> set[str]:
    sources = [
        uid
        for uid, node in manifest["sources"].items()
        if node["schema"] == request.schema_name
        and node.get("identifier", node["name"]) == request.table
    ]
    visited = set(sources)
    queue = deque(sources)
    while queue:
        for child in manifest["child_map"].get(queue.popleft(), []):
            if child not in visited:
                visited.add(child)
                queue.append(child)
    return {
        node["name"]
        for uid, node in manifest["nodes"].items()
        if uid in visited and node["resource_type"] == "model"
    }


def label_outcomes(
    outcomes: dict, request: ChangeRequest, reachable: set[str], challenged: bool
) -> dict:
    result = {}
    for model, outcome in outcomes.items():
        status = outcome["status"]
        if status in ("failed", "blocked"):
            label = "confirmed_breaking"
        elif status == "changed":
            label = (
                "confirmed_breaking"
                if outcome.get("shape_compatible") is False
                else "potentially_breaking"
            )
        elif status == "unchanged":
            # One non-breaking permitted-null witness is not proof of future safety.
            label = "unknown" if challenged and model in reachable else "compatible"
        else:
            raise ValueError("Unknown oracle observation")
        result[model] = label
    return result


def observe(record: dict, case: dict | None, work_root: Path) -> dict:
    root = CATALOG_ROOT / "baselines" / record["project_id"]
    database = root / record["database_file"]
    manifest = json.loads((root / "target/manifest.json").read_text())
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="catalog-oracle-", dir=work_root) as directory:
        copy = Path(directory) / record["database_file"]
        shutil.copyfile(database, copy)
        with duckdb.connect(str(copy)) as con:
            con.execute("SET threads=1")
            con.execute("SET memory_limit='1GB'")
            con.execute(
                f"ATTACH '{str(database).replace(chr(39), chr(39) * 2)}' AS reference (READ_ONLY)"
            )
            timer = threading.Timer(45, con.interrupt)
            timer.start()
            try:
                if case is None:
                    first = rebuild(con, record, manifest)
                    second = rebuild(con, record, manifest)
                    return {
                        "passed": all(
                            v["status"] == "unchanged"
                            for group in (first, second)
                            for v in group.values()
                        ),
                        "first": first,
                        "second": second,
                        "seconds": round(time.monotonic() - started, 3),
                    }
                request = ChangeRequest.model_validate(case["request"])
                precondition = None
                if case.get("precondition"):
                    precondition = f"ALTER TABLE {quote(request.schema_name)}.{quote(request.table)} ALTER COLUMN {quote(request.column)} SET NOT NULL"
                    con.execute(precondition)
                mutation = mutation_sql(request)
                con.execute(mutation)
                ddl_only = rebuild(con, record, manifest)
                challenge = None
                outcomes = ddl_only
                if case.get("challenge"):
                    if not all(v["status"] == "unchanged" for v in ddl_only.values()):
                        raise ValueError(
                            "Null relaxation changed unchanged rows; unstable or invalid fixture"
                        )
                    challenge = f"UPDATE {quote(request.schema_name)}.{quote(request.table)} SET {quote(request.column)}=NULL WHERE rowid=0"
                    changed_rows = con.execute(challenge).fetchone()[0]
                    if changed_rows != 1:
                        raise ValueError(
                            "Permitted-null witness must change exactly one original row"
                        )
                    outcomes = rebuild(con, record, manifest)
                expected = label_outcomes(
                    outcomes, request, reachable_models(manifest, request), bool(challenge)
                )
                return {
                    "expected": expected,
                    "observations": {name: value["status"] for name, value in outcomes.items()},
                    "mutation_sql": mutation,
                    "precondition_sql": precondition,
                    "challenge_sql": challenge,
                    "ddl_only_outcomes": ddl_only,
                    "outcomes": outcomes,
                    "seconds": round(time.monotonic() - started, 3),
                }
            finally:
                timer.cancel()


def generate(per_project: int = 30) -> dict:
    preparation = json.loads((ROOT / "reports/catalog-preparation.json").read_text())
    records = preparation["projects"]
    lock_path = ROOT / "benchmarks/catalog-lock.json"
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else None
    previous = json.loads((ROOT / "reports/catalog-oracle.json").read_text()) if lock else None
    if lock:
        for record in records:
            if (
                recipe_sha256(record)
                != lock["projects"][record["project_id"]]["input_recipe_sha256"]
            ):
                raise ValueError("Frozen project recipe differs; create a new benchmark version")
    planned = []
    for record in records:
        verify_prepared(CATALOG_ROOT / "baselines" / record["project_id"])
        planned.extend(candidate_requests(record, per_project))
    frozen = {
        "policy": POLICY,
        "selection": "Deterministic round-robin operation/column selection before oracle outcomes; no predictor consulted.",
        "requests": planned,
    }
    requests_path = ROOT / "benchmarks/catalog-requests.json"
    if lock and digest(requests_path) != lock["requests_sha256"]:
        raise ValueError("Frozen request checksum differs")
    if requests_path.exists() and json.loads(requests_path.read_text()) != frozen:
        raise ValueError(
            "Frozen candidate requests differ; version the suite instead of silently replacing it"
        )
    requests_path.write_text(json.dumps(frozen, indent=2) + "\n")
    cases, observations, controls, exclusions = [], [], [], []
    work_root = ROOT / ".runs/catalog-oracle"
    work_root.mkdir(parents=True, exist_ok=True)
    cache_root = CATALOG_ROOT / "oracle-cache"
    cache_root.mkdir(exist_ok=True)
    for record in records:
        project_id = record["project_id"]
        if lock and project_id not in lock["eligible_projects"]:
            controls.extend(c for c in previous["controls"] if c["project_id"] == project_id)
            exclusions.extend(e for e in previous["excluded"] if e.get("project_id") == project_id)
            continue
        control = observe(record, None, work_root)
        controls.append({"project_id": project_id, **control})
        if not control["passed"]:
            if lock:
                raise ValueError(
                    "A frozen eligible project failed its rebuild control; previous suite is preserved"
                )
            exclusions.append(
                {
                    "project_id": project_id,
                    "reason": "Unchanged rebuild control is not reproducible",
                }
            )
            continue
        own = [case for case in planned if case["request"]["project_id"] == project_id]
        for index, case in enumerate(own, 1):
            cache_key = hashlib.sha256(
                json.dumps(
                    {
                        "policy": POLICY,
                        "baseline": record["baseline_database_sha256"],
                        "manifest": record["manifest_sha256"],
                        "case": case,
                    },
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            cache = cache_root / (cache_key + ".json")
            try:
                if cache.exists():
                    result = json.loads(cache.read_text())
                else:
                    result = observe(record, case, work_root)
                    cache.write_text(json.dumps(result, indent=2) + "\n")
                validate_measurement(result)
                cases.append(
                    {
                        **case,
                        "expected": result["expected"],
                        "observations": result["observations"],
                        "label_policy": POLICY,
                        "label_origin": "Independent execution oracle; automatically labeled, not human-reviewed.",
                        "input_recipe_sha256": recipe_sha256(record),
                    }
                )
                observations.append({"case_id": case["request"]["request_id"], **result})
            except (ValueError, duckdb.Error) as exc:
                exclusions.append(
                    {"case_id": case["request"]["request_id"], "reason": str(exc)[:800]}
                )
            if index % 5 == 0:
                print(
                    f"{project_id}: verified {index}/{len(own)} proposed changes (cache permitted)",
                    flush=True,
                )
        if (
            digest(CATALOG_ROOT / "baselines" / project_id / record["database_file"])
            != record["baseline_database_sha256"]
        ):
            raise ValueError("Oracle modified an immutable baseline")
        suite = {
            "schema_version": 1,
            "split": "mixed_family_splits",
            "label_policy": POLICY,
            "source": "Pinned Spider2 catalog SQL/data; migration requests are project-generated, not official Spider tasks.",
            "limitations": [
                "Snapshot-scoped execution labels; no universal future-value guarantee.",
                "Unchanged permitted-null witnesses on dependent models are unknown, not proof of compatibility.",
                "Automatically labeled cases still need independent human review.",
                "Family assignment preceded generation; this locally constructed split is not an external blind benchmark.",
            ],
            "cases": cases,
        }
        suite_text = json.dumps(suite, indent=2) + "\n"
        if not lock:
            (ROOT / "benchmarks/catalog-cases.json").write_text(suite_text)
        summary = {
            "label_policy": POLICY,
            "planned_cases": len(planned),
            "verified_cases": len(cases),
            "projects": sorted({case["request"]["project_id"] for case in cases}),
            "splits": {
                split: sum(c["split"] == split for c in cases)
                for split in ("development", "validation", "held_out_family")
            },
            "families": {
                split: sorted({c["family"] for c in cases if c["split"] == split})
                for split in ("development", "validation", "held_out_family")
            },
            "controls": controls,
            "excluded": exclusions,
            "results": observations,
        }
        if lock:
            # Frozen ineligible controls may already use schema dictionary refs.
            summary["schema_definitions"] = previous.get("schema_definitions", {})
        if not lock:
            (ROOT / "reports/catalog-oracle.json").write_text(
                json.dumps(pack_evidence(summary), indent=2) + "\n"
            )
    if lock:
        if hashlib.sha256(suite_text.encode()).hexdigest() != lock["cases_sha256"]:
            raise ValueError("Frozen suite changed; create a new benchmark version instead")
        (ROOT / "reports/catalog-oracle.json").write_text(
            json.dumps(pack_evidence(summary), indent=2) + "\n"
        )
    return summary


def freeze_suite() -> dict:
    suite_path = ROOT / "benchmarks/catalog-cases.json"
    requests_path = ROOT / "benchmarks/catalog-requests.json"
    suite = json.loads(suite_path.read_text())
    report = json.loads((ROOT / "reports/catalog-oracle.json").read_text())
    preparation = json.loads((ROOT / "reports/catalog-preparation.json").read_text())
    path = ROOT / "benchmarks/catalog-lock.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    # A one-time metadata-only upgrade from local binary/artifact identities to
    # portable source/SQL/recipe identities. Expected labels are never changed.
    if previous and previous["version"] == 1:
        if digest(suite_path) != previous["cases_sha256"]:
            raise ValueError("Cannot migrate bindings on a modified suite")
        records = {p["project_id"]: p for p in preparation["projects"]}
        for case in suite["cases"]:
            record = records[case["request"]["project_id"]]
            if (
                case.pop("manifest_sha256") != record["manifest_sha256"]
                or case.pop("baseline_database_sha256") != record["baseline_database_sha256"]
            ):
                raise ValueError("Original scenario binding differs from preparation")
            case["input_recipe_sha256"] = recipe_sha256(record)
        suite_path.write_text(json.dumps(suite, indent=2) + "\n")
    if len(suite["cases"]) != report["verified_cases"] or len(report["results"]) != len(
        suite["cases"]
    ):
        raise ValueError("Cannot freeze incomplete verification evidence")
    for result in report["results"]:
        validate_measurement(result)
    lock = {
        "version": 2,
        "label_policy": POLICY,
        "cases_sha256": digest(suite_path),
        "requests_sha256": digest(requests_path),
        "eligible_projects": report["projects"],
        "cases": len(suite["cases"]),
        "splits": report["splits"],
        "projects": {
            p["project_id"]: {
                "family": p["family"],
                "split": p["split"],
                "input_recipe_sha256": recipe_sha256(p),
            }
            for p in preparation["projects"]
        },
        "warning": "Local family split, automatically execution-labeled; not external blind evaluation or official Spider tasks.",
    }
    if previous and previous["version"] != 1 and previous != lock:
        raise ValueError("Refusing to replace a different frozen catalog suite")
    path.write_text(json.dumps(lock, indent=2) + "\n")
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-project", type=int, default=30)
    parser.add_argument(
        "--freeze-existing",
        action="store_true",
        help="Validate and lock the already completed expansion",
    )
    args = parser.parse_args()
    if args.per_project < 1:
        parser.error("--per-project must be positive")
    if args.freeze_existing:
        report_path = ROOT / "reports/catalog-oracle.json"
        report_path.write_text(
            json.dumps(pack_evidence(json.loads(report_path.read_text())), indent=2) + "\n"
        )
        print(json.dumps(freeze_suite(), indent=2))
        return
    report = generate(args.per_project)
    freeze_suite()
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("controls", "results", "schema_definitions")
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
