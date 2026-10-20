"""Fetch the selected Spider projects without running upstream setup scripts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import gdown

ROOT = Path(__file__).resolve().parents[2]
REVISION = "cafb867313aab4e674652054198f383cf4018943"
PROJECTS = ("tpch001", "mrr001")
ARCHIVES = {
    "DBT_start_db.zip": "1N3f7BSWC4foj-V-1C9n8M2XmgV7FOcqL",
    "dbt_gold.zip": "1s0USV_iQLo4oe05QqAMnhGGp5jeejCzp",
}
START_ARCHIVE_SHA256 = "143d0d4f6410f233a8969a27b4295695a4d7f3f7381143922bbc4486381c4375"
START_DATABASE_SHA256 = {
    "tpch001": "e5fda8991f9f3373b32a236ae1a7feffb629f1cbb9e17471338d89e114f003bd",
    "mrr001": "6a032ad5dd81f3b366871318bc6c1edd37cdcba7580cd1d3dbeee29526b0a8e1",
}


def digest(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def fetch_sources(root: Path) -> list[dict]:
    url = f"https://api.github.com/repos/xlang-ai/Spider2/git/trees/{REVISION}?recursive=1"
    with urlopen(url, timeout=60) as response:
        tree = json.load(response)["tree"]
    records = []
    for entry in tree:
        path = entry["path"]
        selected = any(path.startswith(f"spider2-dbt/examples/{project}/") for project in PROJECTS)
        if entry["type"] != "blob" or not (
            selected or path in ("LICENSE", "spider2-dbt/README.md")
        ):
            continue
        target = root / "upstream" / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            with urlopen(
                f"https://raw.githubusercontent.com/xlang-ai/Spider2/{REVISION}/{path}",
                timeout=60,
            ) as response:
                target.write_bytes(response.read())
        # Validate cached bytes against Git's object hash, not just against this download.
        data = target.read_bytes()
        blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if blob != entry["sha"]:
            raise ValueError(f"Upstream file hash mismatch: {path}")
        records.append({"path": path, "git_blob": blob, "sha256": digest(target)})
    return records


def fetch_archive(root: Path, name: str) -> dict:
    archive = root / "downloads" / name
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        result = gdown.download(id=ARCHIVES[name], output=str(archive), quiet=False)
        if result is None:
            raise RuntimeError(f"Download failed: {name}")
    archive_sha = digest(archive)
    if name == "DBT_start_db.zip" and archive_sha != START_ARCHIVE_SHA256:
        raise ValueError("Starting archive checksum differs from the recorded pilot input")
    records = []
    with ZipFile(archive) as zipped:
        for project in PROJECTS:
            members = [
                item
                for item in zipped.infolist()
                if project in Path(item.filename).parts
                and item.filename.endswith(".duckdb")
                and "__MACOSX" not in Path(item.filename).parts
            ]
            if len(members) != 1:
                raise ValueError(f"Expected one database for {project}: {members}")
            member = members[0]
            category = "reference" if name == "dbt_gold.zip" else "starting"
            target = root / category / project / Path(member.filename).name
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                with zipped.open(member) as source, target.open("wb") as dest:
                    for block in iter(lambda: source.read(1024 * 1024), b""):
                        dest.write(block)
            if name == "DBT_start_db.zip" and digest(target) != START_DATABASE_SHA256[project]:
                raise ValueError(f"Starting database checksum mismatch: {project}")
            records.append(
                {
                    "project": project,
                    "archive_member": member.filename,
                    "file": str(target.relative_to(root)),
                    "sha256": digest(target),
                    "bytes": target.stat().st_size,
                }
            )
    return {
        "name": name,
        "google_drive_id": ARCHIVES[name],
        "sha256": archive_sha,
        "bytes": archive.stat().st_size,
        "extracted": records,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--include-gold", action="store_true")
    args = parser.parse_args()
    root = ROOT / ".data"
    sources = fetch_sources(root)
    print(f"Verified {len(sources)} selected upstream files", flush=True)
    archives = [fetch_archive(root, "DBT_start_db.zip")]
    if args.include_gold:
        archives.append(fetch_archive(root, "dbt_gold.zip"))
    lock = {"revision": REVISION, "sources": sources, "archives": archives}
    (root / "source-lock.json").write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({"revision": REVISION, "archives": archives}, indent=2))


if __name__ == "__main__":
    main()
