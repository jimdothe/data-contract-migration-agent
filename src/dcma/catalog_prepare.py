"""Build executable, source-only catalog subgraphs without completing task targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import threading
from pathlib import Path
from zipfile import ZipFile

import duckdb
import yaml

from dcma.acquire import REVISION, ROOT, START_ARCHIVE_SHA256, digest
from dcma.adapters import Database
from dcma.catalog import CATALOG_ROOT, PREFIX
from dcma.prepare import dbt_command, quote
from dcma.workspace import Project

SOURCE = re.compile(r"\{\{\s*source\(\s*(['\"])([\w]+)\1\s*,\s*(['\"])([\w]+)\3\s*\)\s*\}\}")
REF = re.compile(r"\{\{\s*ref\(\s*(['\"])([\w]+)\1\s*\)\s*\}\}")
CONFIG = re.compile(r"\{\{\s*config\(.*?\)\s*\}\}", re.DOTALL)


def normalize_sql(text: str) -> tuple[str, list[str]]:
    changes = []
    if CONFIG.search(text):
        text = CONFIG.sub("", text)
        changes.append(
            "Removed model config; all selected outputs are normalized to main-schema tables."
        )
    replacements = (
        (r"\bcurrent_timestamp\s*(?:\(\s*\))?", "TIMESTAMP '2025-01-01 00:00:00'"),
        (r"\bnow\s*\(\s*\)", "TIMESTAMP '2025-01-01 00:00:00'"),
        (r"\bcurrent_date\s*(?:\(\s*\))?", "DATE '2025-01-01'"),
    )
    for pattern, value in replacements:
        # Clock words in string literals, quoted identifiers and comments are data.
        segments = re.split(
            r"('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|--[^\n]*|/\*.*?\*/)", text, flags=re.DOTALL
        )
        count = 0
        for index in range(0, len(segments), 2):
            segments[index], matches = re.subn(pattern, value, segments[index], flags=re.IGNORECASE)
            count += matches
        text = "".join(segments)
        if count:
            changes.append(f"Pinned {count} clock expression(s) to 2025-01-01.")
    return text, changes


def render_sql(text: str, resolved: dict[tuple[str, str], str]) -> tuple[str, set, set]:
    sources = {(match.group(2), match.group(4)) for match in SOURCE.finditer(text)}
    parents = {match.group(2) for match in REF.finditer(text)}
    missing = sources - resolved.keys()
    if missing:
        raise ValueError(f"Missing declared raw source(s): {sorted(missing)}")
    rendered = SOURCE.sub(lambda m: f"main.{quote(resolved[(m.group(2), m.group(4))])}", text)
    rendered = REF.sub(lambda m: f"main.{quote(m.group(2))}", rendered)
    if any(marker in rendered for marker in ("{{", "{%", "{#")):
        raise ValueError("Requires upstream macros, variables or templating outside source/ref")
    if re.search(r"\b(random|uuid|gen_random_uuid)\s*\(", rendered, re.IGNORECASE):
        raise ValueError("Nondeterministic expression needs a separately reviewed fixture")
    with duckdb.connect() as parser:
        statements = parser.extract_statements(rendered)
        if len(statements) != 1 or statements[0].type.name != "SELECT":
            raise ValueError("Not a complete single SELECT transformation")
    return rendered, parents, sources


def verify_prepared(path: Path) -> dict:
    result = json.loads((path / "provenance.json").read_text())
    files = {
        result["database_file"]: result["baseline_database_sha256"],
        "target/manifest.json": result["manifest_sha256"],
        "target/catalog.json": result["catalog_sha256"],
    }
    files.update({item["path"]: item["prepared_sha256"] for item in result["prepared_files"]})
    for file, expected in files.items():
        if digest(path / file) != expected:
            raise ValueError(f"Prepared catalog integrity failure: {file}")
    return result


def project_from_record(record: dict, *, dependency_lock_sha256: str | None = None) -> Project:
    path = CATALOG_ROOT / "baselines" / record["project_id"]
    verify_prepared(path)
    return Project(
        record["project_id"],
        path,
        path / "target/manifest.json",
        path / "target/catalog.json",
        Database("duckdb://" + str(path / record["database_file"])),
        input_recipe_sha256=recipe_sha256(record, dependency_lock_sha256=dependency_lock_sha256),
    )


def recipe_sha256(record: dict, *, dependency_lock_sha256: str | None = None) -> str:
    """Portable semantic inputs; generated dbt invocation IDs/absolute paths vary."""
    lock_hash = (
        dependency_lock_sha256 if dependency_lock_sha256 is not None else digest(ROOT / "uv.lock")
    )
    if not isinstance(lock_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", lock_hash):
        raise ValueError("dependency_lock_sha256 must be a lowercase SHA256 digest")
    value = {
        "revision": record["revision"],
        "recipe": record["recipe"],
        "source_database_sha256": record["source_database_sha256"],
        "files": sorted(
            (item["path"], item["prepared_sha256"]) for item in record["prepared_files"]
        ),
        "model_order": record["model_order"],
        "dependency_lock_sha256": lock_hash,
    }
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def prepare_project(item: dict) -> dict:
    project_id = item["project_id"]
    root = CATALOG_ROOT / "baselines" / project_id
    if (root / "provenance.json").exists():
        return verify_prepared(root)
    if root.exists():
        raise ValueError("Incomplete preparation exists; preserve it before retrying")
    if not item["database_member"]:
        raise ValueError("Catalog entry has no starting database")
    upstream = CATALOG_ROOT / "upstream" / PREFIX / project_id
    raw_path = CATALOG_ROOT / "starting" / item["database_member"]
    if not raw_path.exists():
        raw_path.parent.mkdir(parents=True, exist_ok=True)
        with (
            ZipFile(ROOT / ".data/downloads/DBT_start_db.zip") as zipped,
            zipped.open(item["database_member"]) as source,
            raw_path.open("wb") as target,
        ):
            shutil.copyfileobj(source, target)
    with duckdb.connect(str(raw_path), read_only=True) as raw:
        tables = {
            name.lower(): (schema, name)
            for schema, name in raw.execute(
                "SELECT schema_name, table_name FROM duckdb_tables() WHERE NOT internal"
            ).fetchall()
        }
    declarations = {}
    for file in sorted((upstream / "models").rglob("*.y*ml")):
        try:
            data = yaml.safe_load(file.read_text()) or {}
        except yaml.YAMLError:
            continue
        if not isinstance(data, dict):
            continue
        for source in data.get("sources", []):
            for table in source.get("tables", []):
                physical = table.get("identifier", table["name"])
                if isinstance(physical, str) and physical.lower() in tables:
                    declarations[(source["name"], table["name"])] = tables[physical.lower()]
    resolved = {key: name for key, (_schema, name) in declarations.items()}
    candidates, exclusions = {}, []
    files = sorted((upstream / "models").rglob("*.sql"))
    for file in files:
        name = file.stem
        if name in candidates:
            raise ValueError("Ambiguous duplicate model names")
        try:
            text, changes = normalize_sql(file.read_text())
            rendered, parents, sources = render_sql(text, resolved)
            candidates[name] = {
                "path": str(file.relative_to(upstream)),
                "text": text,
                "rendered": rendered,
                "parents": parents,
                "sources": sources,
                "changes": changes,
                "upstream_sha256": digest(file),
            }
        except (ValueError, duckdb.Error) as exc:
            exclusions.append({"model": name, "reason": str(exc)[:500]})
    pending = dict(candidates)
    order = []
    while pending:
        ready = sorted(name for name, node in pending.items() if node["parents"] <= set(order))
        if not ready:
            exclusions.extend(
                {"model": name, "reason": "Missing, excluded or cyclic required model"}
                for name in pending
            )
            break
        order.extend(ready)
        for name in ready:
            pending.pop(name)
    if not order:
        raise ValueError("No complete macro-free source-backed model closure")
    root.mkdir(parents=True)
    database_file = re.sub(r"\d{3}$", "", project_id) + ".duckdb"
    database = root / database_file
    source_keys = set().union(*(candidates[name]["sources"] for name in order))
    source_relations = {resolved[key] for key in source_keys}
    built, row_counts = [], {}
    with duckdb.connect(str(database)) as con:
        con.execute("SET threads=1")
        con.execute("SET memory_limit='1GB'")
        con.execute(
            f"ATTACH '{str(raw_path).replace(chr(39), chr(39) * 2)}' AS original (READ_ONLY)"
        )
        for key in sorted(source_keys):
            schema, name = declarations[key]
            if name in row_counts:
                continue
            con.execute(
                f"CREATE TABLE {quote(name)} AS SELECT * FROM original.{quote(schema)}.{quote(name)}"
            )
            row_counts[name] = con.execute(f"SELECT COUNT(*) FROM {quote(name)}").fetchone()[0]
        con.execute("DETACH original")
        for name in order:
            node = candidates[name]
            if name.lower() in {table.lower() for table in source_relations}:
                exclusions.append(
                    {"model": name, "reason": "Model output would shadow a raw source table"}
                )
                continue
            if not node["parents"] <= set(built):
                exclusions.append({"model": name, "reason": "Required ancestor failed execution"})
                continue
            timer = threading.Timer(15, con.interrupt)
            timer.start()
            try:
                con.execute(f"CREATE TABLE {quote(name)} AS {node['rendered'].rstrip(';')}")
                built.append(name)
            except duckdb.Error as exc:
                exclusions.append({"model": name, "reason": str(exc)[:500]})
            finally:
                timer.cancel()
    if not built:
        raise ValueError("No complete model executed against original source rows")
    used_keys = set().union(*(candidates[name]["sources"] for name in built))
    if not used_keys:
        raise ValueError("No declared source dependency in executable subgraph")
    prepared_files = []
    for name in built:
        node = candidates[name]
        path = root / node["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(node["text"])
        prepared_files.append(
            {
                "path": node["path"],
                "upstream_sha256": node["upstream_sha256"],
                "prepared_sha256": digest(path),
                "changes": node["changes"],
            }
        )
    groups = {}
    for group, table in sorted(used_keys):
        groups.setdefault(group, []).append({"name": table, "identifier": resolved[(group, table)]})
    source_file = root / "models/dcma_sources.yml"
    source_file.parent.mkdir(exist_ok=True)
    source_file.write_text(
        yaml.safe_dump(
            {
                "version": 2,
                "sources": [
                    {"name": name, "schema": "main", "tables": tables}
                    for name, tables in groups.items()
                ],
            },
            sort_keys=False,
        )
    )
    prepared_files.append(
        {
            "path": "models/dcma_sources.yml",
            "prepared_sha256": digest(source_file),
            "changes": [
                "Only original declared raw sources used by executable models; schema normalized to main."
            ],
        }
    )
    dbt_name = "catalog_" + project_id
    (root / "dbt_project.yml").write_text(
        yaml.safe_dump(
            {
                "name": dbt_name,
                "version": "1.0.0",
                "config-version": 2,
                "profile": "benchmark",
                "model-paths": ["models"],
                "models": {dbt_name: {"+materialized": "table"}},
            },
            sort_keys=False,
        )
    )
    (root / "profiles.yml").write_text(
        yaml.safe_dump(
            {
                "benchmark": {
                    "target": "dev",
                    "outputs": {
                        "dev": {
                            "type": "duckdb",
                            "path": str(database),
                            "schema": "main",
                            "threads": 1,
                            "settings": {"threads": 1},
                        },
                    },
                }
            },
            sort_keys=False,
        )
    )
    commands = [dbt_command(root, "build"), dbt_command(root, "docs")]
    result = {
        "project_id": project_id,
        "family": item["family"],
        "split": item["split"],
        "revision": REVISION,
        "database_file": database_file,
        "archive_member": item["database_member"],
        "source_database_sha256": digest(raw_path),
        "source_row_counts": {resolved[key]: row_counts[resolved[key]] for key in used_keys},
        "model_order": built,
        "excluded_models": exclusions,
        "prepared_files": prepared_files,
        "upstream_files": item["source_files"],
        "commands": commands,
        "source_policy": "Only declared raw sources copied; no prebuilt model outputs or gold answers used.",
        "recipe": "macro-free-complete-subgraph-v1",
        "manifest_sha256": digest(root / "target/manifest.json"),
        "catalog_sha256": digest(root / "target/catalog.json"),
        "baseline_database_sha256": digest(database),
    }
    (root / "provenance.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def prepare_catalog(limit: int = 12) -> dict:
    audit = json.loads((ROOT / "reports/catalog-audit.json").read_text())
    if digest(ROOT / ".data/downloads/DBT_start_db.zip") != START_ARCHIVE_SHA256:
        raise ValueError("Starting archive integrity failure")
    families = {}
    for item in audit["projects"]:
        if item["family"] in ("tpch", "mrr"):
            continue
        families.setdefault(item["family"], []).append(item)
    # Interleave split buckets before preparation; never choose by agent score.
    queues = {
        split: sorted(
            [
                min(items, key=lambda p: p["project_id"])
                for items in families.values()
                if items[0]["split"] == split
            ],
            key=lambda p: (p["sql_files"], p["project_id"]),
        )
        for split in ("development", "validation", "held_out_family")
    }
    selected, failures = [], []
    while any(queues.values()) and len(selected) < limit:
        for split, queue in queues.items():
            if not queue or len(selected) >= limit:
                continue
            item = queue.pop(0)
            try:
                result = prepare_project(item)
                selected.append(result)
                print(
                    f"{item['project_id']} ({split}): {len(result['model_order'])} executable models",
                    flush=True,
                )
            except (ValueError, RuntimeError, duckdb.Error, OSError) as exc:
                failures.append(
                    {"project_id": item["project_id"], "split": split, "reason": str(exc)[:1200]}
                )
                print(
                    f"{item['project_id']}: excluded from prepared scope ({type(exc).__name__})",
                    flush=True,
                )
            report = {
                "revision": REVISION,
                "recipe": "macro-free-complete-subgraph-v1",
                "projects": selected,
                "excluded_projects": failures,
            }
            (ROOT / "reports/catalog-preparation.json").write_text(
                json.dumps(report, indent=2) + "\n"
            )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-projects", type=int, default=12)
    args = parser.parse_args()
    report = prepare_catalog(args.max_projects)
    print(
        json.dumps(
            {
                "prepared_projects": len(report["projects"]),
                "excluded_projects": len(report["excluded_projects"]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
