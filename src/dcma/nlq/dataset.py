"""Verbatim BIRD Mini-Dev acquisition and separated solver/evaluator views.

Only published annotations and SQLite bytes are acquired. OCI layers are read as
archives, not executed. Gold SQL never appears in public question objects.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tarfile
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROOT = Path(os.environ.get("BIRD_DATA_ROOT", Path.cwd() / ".data/bird-mini-dev")).resolve()
LOCK_PATH = ROOT / "benchmarks/bird-mini-dev.lock.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_lock() -> dict:
    packaged = Path(__file__).with_name("bird-mini-dev.lock.json")
    return json.loads((packaged if packaged.is_file() else LOCK_PATH).read_text())


def download(url: str, target: Path, expected: str, headers: dict | None = None) -> None:
    """Atomic, checksum-verified public artifact download; refuse changed caches."""
    if target.exists():
        if sha256(target) != expected:
            raise ValueError(f"Artifact integrity failure: {target.name}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as dest:
        temporary = Path(dest.name)
        try:
            with urlopen(Request(url, headers=headers or {}), timeout=60) as response:
                shutil.copyfileobj(response, dest)
            dest.flush()
            if sha256(temporary) != expected:
                raise ValueError(f"Downloaded artifact checksum mismatch: {target.name}")
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)


class BirdDataset:
    """Evaluator-side dataset. Send only public_question() to a solver."""

    def __init__(self, root: Path = DEFAULT_ROOT):
        self.root = Path(root).resolve()
        self.lock = read_lock()

    def rows(self) -> list[dict]:
        path = self.root / "upstream/data/mini_dev_sqlite.jsonl"
        if sha256(path) != self.lock["files"]["data/mini_dev_sqlite.jsonl"]:
            raise ValueError("BIRD annotation integrity failure")
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(rows) != 500 or [r["question_id"] for r in rows] != list(range(500)):
            raise ValueError("Expected original 500 ordered question IDs")
        if {r["db_id"] for r in rows} != set(self.lock["database_source"]["images"]):
            raise ValueError("Database identity differs from pinned release")
        return rows

    def public_question(self, question_id: int) -> dict:
        if isinstance(question_id, bool) or not isinstance(question_id, int):
            raise TypeError("Question ID must be an integer")
        row = next((r for r in self.rows() if r["question_id"] == question_id), None)
        if row is None:
            raise ValueError("Unknown BIRD question ID")
        return {
            "database_id": row["db_id"],
            "question": row["question"],
            "evidence": row["evidence"] or "",
        }

    def database_path(self, database_id: str, verify: bool = True) -> Path:
        if database_id not in self.lock["database_source"]["images"]:
            raise ValueError("Database is not in the pinned release")
        path = self.root / "databases" / database_id / (database_id + ".sqlite")
        if not path.is_file() or not path.resolve().is_relative_to(self.root):
            raise ValueError("Database not acquired; run bird-agent acquire")
        if verify:
            record = json.loads((self.root / "database-provenance.json").read_text())
            if record.get("dataset_revision") != self.lock["revision"]:
                raise ValueError("Database provenance belongs to a different release")
            current = record["databases"][database_id]
            image = self.lock["database_source"]["images"][database_id]
            for field in ("image_manifest_digest", "layer_digest", "member"):
                if current.get(field) != image[field]:
                    raise ValueError("Database provenance does not match pinned image")
            expected = image["database_sha256"]
            if current.get("sha256") != expected or sha256(path) != expected:
                raise ValueError("Database integrity failure")
        return path


def _json_url(url: str, headers: dict | None = None) -> tuple[bytes, dict]:
    with urlopen(Request(url, headers=headers or {}), timeout=30) as response:
        raw = response.read()
    return raw, json.loads(raw)


def acquire(root: Path = DEFAULT_ROOT, database_ids: list[str] | None = None) -> dict:
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    lock = read_lock()
    base = f"https://huggingface.co/datasets/{lock['dataset']}/resolve/{lock['revision']}/"
    for relative, digest in lock["files"].items():
        download(base + relative, root / "upstream" / relative, digest)
    evaluator = lock["evaluator"]
    url = (
        f"https://raw.githubusercontent.com/{evaluator['repository']}/"
        f"{evaluator['revision']}/{evaluator['path']}"
    )
    download(url, root / "upstream/evaluation_ex.py", evaluator["sha256"])
    BirdDataset(root).rows()
    images = lock["database_source"]["images"]
    selected = sorted(images if database_ids is None else set(database_ids))
    if not set(selected) <= set(images):
        raise ValueError("Unrecognized database ID")
    record_path = root / "database-provenance.json"
    record = (
        json.loads(record_path.read_text())
        if record_path.exists()
        else {"dataset_revision": lock["revision"], "databases": {}}
    )
    if record["dataset_revision"] != lock["revision"]:
        raise ValueError("Existing acquisition belongs to another release")
    repo = lock["database_source"]["repository"]
    token = None
    for name in selected:
        image = images[name]
        destination = root / "databases" / name / (name + ".sqlite")
        if destination.exists():
            BirdDataset(root).database_path(name)
            continue
        if token is None:
            _, auth = _json_url(
                f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull"
            )
            token = auth["token"]
        headers = {
            "Authorization": "Bearer " + token,
            "Accept": "application/vnd.docker.distribution.manifest.v2+json",
        }
        raw, manifest = _json_url(
            f"https://registry-1.docker.io/v2/{repo}/manifests/{image['image_manifest_digest']}",
            headers,
        )
        if "sha256:" + hashlib.sha256(raw).hexdigest() != image["image_manifest_digest"]:
            raise ValueError("OCI manifest integrity failure")
        if manifest["layers"][-1]["digest"] != image["layer_digest"]:
            raise ValueError("Pinned seed layer no longer matches image")
        layer = root / "downloads" / (image["layer_digest"].removeprefix("sha256:") + ".tar.gz")
        download(
            f"https://registry-1.docker.io/v2/{repo}/blobs/{image['layer_digest']}",
            layer,
            image["layer_digest"].removeprefix("sha256:"),
            headers,
        )
        if layer.stat().st_size != image["layer_bytes"]:
            raise ValueError("OCI layer size mismatch")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(layer, "r:gz") as archive:
            member = archive.getmember(image["member"])
            if not member.isfile() or member.size > 4 * 1024**3:
                raise ValueError("Invalid publisher database member")
            with (
                archive.extractfile(member) as source,
                tempfile.NamedTemporaryFile(dir=destination.parent, delete=False) as out,
            ):
                temporary = Path(out.name)
                shutil.copyfileobj(source, out)
            try:
                with temporary.open("rb") as stream:
                    if stream.read(16) != b"SQLite format 3\x00":
                        raise ValueError("Publisher artifact is not SQLite")
                if sha256(temporary) != image["database_sha256"]:
                    raise ValueError("Extracted database differs from pinned seed bytes")
                temporary.replace(destination)
            finally:
                temporary.unlink(missing_ok=True)
        record["databases"][name] = {
            "sha256": sha256(destination),
            "bytes": destination.stat().st_size,
            "layer_digest": image["layer_digest"],
            "image_manifest_digest": image["image_manifest_digest"],
            "member": image["member"],
        }
        # Checkpoint each database. Never silently trust an interrupted acquisition.
        record_path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"Acquired original BIRD database: {name}", flush=True)
    config = {
        "databases": [
            {
                "id": name,
                "path": str(root / "databases" / name / (name + ".sqlite")),
                "label": name.replace("_", " ").title(),
            }
            for name in sorted(record["databases"])
        ]
    }
    (root / "connections.json").write_text(json.dumps(config, indent=2) + "\n")
    return {
        "dataset": lock["dataset"],
        "revision": lock["revision"],
        "questions": 500,
        "databases_acquired": sorted(record["databases"]),
        "connection_config": str(root / "connections.json"),
        "policy": lock["source_policy"],
    }


def audit(root: Path = DEFAULT_ROOT) -> dict:
    dataset = BirdDataset(root)
    rows = dataset.rows()
    databases = []
    for name in sorted({r["db_id"] for r in rows}):
        path = dataset.database_path(name)
        with sqlite3.connect(path.as_uri() + "?mode=ro", uri=True) as con:
            tables = con.execute(
                "SELECT count(*) FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchone()[0]
        databases.append(
            {"id": name, "tables": tables, "sha256": sha256(path), "bytes": path.stat().st_size}
        )
    return {
        "dataset": dataset.lock["dataset"],
        "revision": dataset.lock["revision"],
        "question_count": len(rows),
        "database_count": len(databases),
        "databases": databases,
        "generated_benchmark_records": 0,
        "references_available_only_to_evaluator": True,
    }
