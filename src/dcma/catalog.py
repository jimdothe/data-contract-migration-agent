"""Audit the pinned Spider2 catalog and acquire verified source-only candidates.

No upstream setup scripts, packages, macros or generated answers are executed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

from dcma.acquire import REVISION, ROOT, START_ARCHIVE_SHA256, digest

CATALOG_ROOT = ROOT / ".data/catalog"
PREFIX = "spider2-dbt/examples/"


def family_for(project_id: str) -> str:
    name = re.sub(r"\d{3}$", "", project_id)
    # Related business/data/model families stay together, even with distinct names.
    overrides = {
        "xero_new": "xero",
        "shopify_holistic_reporting": "shopify",
        "movie_recomm": "netflix",
        "google_play": "app_reporting",
        "apple_store": "app_reporting",
        "google_ads": "advertising",
        "social_media": "advertising",
    }
    return overrides.get(name, name)


def split_for(family: str) -> str:
    if family in ("tpch", "mrr"):
        return "development"
    bucket = int(hashlib.sha256(("dcma-catalog-v1:" + family).encode()).hexdigest()[:8], 16) % 10
    return "development" if bucket < 5 else "validation" if bucket < 7 else "held_out_family"


def fetch_verified(entry: dict) -> dict:
    relative = entry["path"]
    destination = CATALOG_ROOT / "upstream" / relative
    if not destination.exists():
        with urlopen(
            f"https://raw.githubusercontent.com/xlang-ai/Spider2/{REVISION}/{relative}", timeout=30
        ) as response:
            data = response.read()
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(data)
    data = destination.read_bytes()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    if blob != entry["sha"]:
        raise ValueError(f"Pinned Git blob mismatch: {relative}")
    return {"path": relative, "git_blob": blob, "sha256": hashlib.sha256(data).hexdigest()}


def acquire_catalog() -> dict:
    CATALOG_ROOT.mkdir(parents=True, exist_ok=True)
    tree_path = CATALOG_ROOT / "tree.json"
    if not tree_path.exists():
        with urlopen(
            f"https://api.github.com/repos/xlang-ai/Spider2/git/trees/{REVISION}?recursive=1",
            timeout=30,
        ) as response:
            tree_path.write_bytes(response.read())
    tree = json.loads(tree_path.read_text())
    if tree.get("truncated"):
        raise ValueError("Incomplete upstream tree")
    catalog_entry = next(e for e in tree["tree"] if e["path"] == PREFIX + "spider2-dbt.jsonl")
    catalog_record = fetch_verified(catalog_entry)
    catalog = [
        json.loads(line)
        for line in (CATALOG_ROOT / "upstream" / catalog_entry["path"]).read_text().splitlines()
        if line.strip()
    ]
    archive = ROOT / ".data/downloads/DBT_start_db.zip"
    if digest(archive) != START_ARCHIVE_SHA256:
        raise ValueError("Acquire the verified starting database archive first")
    with ZipFile(archive) as zipped:
        members = {
            Path(e.filename).parts[0]: e
            for e in zipped.infolist()
            if e.filename.endswith(".duckdb") and "__MACOSX" not in e.filename
        }
    ids = {item["instance_id"] for item in catalog}
    entries = [
        e
        for e in tree["tree"]
        if e["type"] == "blob"
        and e["path"].startswith(PREFIX)
        and len(Path(e["path"]).parts) > 3
        and Path(e["path"]).parts[2] in ids
        and Path(e["path"]).parts[3]
        in ("models", "macros", "dbt_project.yml", "packages.yml", "profiles.yml")
        and Path(e["path"]).suffix in (".sql", ".yml", ".yaml")
    ]
    records = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        for index, record in enumerate(executor.map(fetch_verified, entries), 1):
            records.append(record)
            if index % 100 == 0:
                print(f"Verified {index}/{len(entries)} catalog source files", flush=True)
    projects = []
    for item in catalog:
        project_id = item["instance_id"]
        own = [r for r in records if r["path"].startswith(PREFIX + project_id + "/")]
        member = members.get(project_id)
        projects.append(
            {
                "project_id": project_id,
                "family": family_for(project_id),
                "split": split_for(family_for(project_id)),
                "database_member": member.filename if member else None,
                "database_bytes": member.file_size if member else None,
                "sql_files": sum(
                    r["path"].endswith(".sql") and "/models/" in r["path"] for r in own
                ),
                "source_files": own,
            }
        )
    report = {
        "revision": REVISION,
        "catalog": catalog_record,
        "catalog_count": len(catalog),
        "project_family_count": len({p["family"] for p in projects}),
        "starting_archive_sha256": START_ARCHIVE_SHA256,
        "split_policy": "Family-level salted SHA256 assignment before case generation; existing TPCH/MRR remain development. Related named families grouped conservatively.",
        "projects": projects,
        "archive_only_projects": sorted(set(members) - ids),
        "warning": "Catalog presence is not executable coverage; incomplete starters and unsupported macros require explicit exclusion.",
    }
    (ROOT / "reports/catalog-audit.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = acquire_catalog()
    print(json.dumps({k: v for k, v in report.items() if k != "projects"}, indent=2))


if __name__ == "__main__":
    main()
